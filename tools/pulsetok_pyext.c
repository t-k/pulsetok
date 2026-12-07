#define PY_SSIZE_T_CLEAN
#include <Python.h>
#include <limits.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdint.h>
#include <stdlib.h>
#include <unistd.h>

#include "pulsetok.h"

#define PTOK_PY_ID_CACHE_MAX_ID 524288U
#define PTOK_PY_INLINE_TIDS 4U

typedef struct {
  uint64_t uid;
  size_t depth;
} ptok_py_tid_slot_t;

typedef struct {
  PyObject_HEAD
  ptok_vocab_t *vocab;
  ptok_encoder_t *enc;
  ptok_encoder_t *par_enc;
  uint32_t *tok_buf;
  size_t tok_cap;
  uint32_t *par_tok_buf;
  size_t par_tok_cap;
  uint8_t *byte_buf;
  size_t byte_cap;
  PyObject **py_id_cache;
  size_t py_id_cache_len;
  pid_t owner_pid;
  ptok_py_tid_slot_t inline_tids[PTOK_PY_INLINE_TIDS];
  size_t inline_tids_used;
  ptok_py_tid_slot_t *extra_tids;
  size_t extra_tids_len;
  size_t extra_tids_cap;
  int enc_busy;
  uint64_t enc_owner_uid;
  int enc_clear_pending;
  int tok_buf_busy;
  uint64_t tok_buf_owner_uid;
  int par_enc_busy;
  uint64_t par_owner_uid;
  int par_clear_pending;
} PyPulsetokObject;

/* Monotonic 64-bit per-thread UID (never recycled across thread exit or glibc `__reclaim_stacks` after `fork()`) */
static _Atomic(uint64_t) g_next_py_tid_uid = 1ULL;
static _Thread_local uint64_t g_tls_py_tid_uid = 0ULL;

static inline uint64_t py_current_thread_uid(void) {
  uint64_t u = g_tls_py_tid_uid;
  if (__builtin_expect(u == 0ULL, 0)) {
    u = atomic_fetch_add_explicit(&g_next_py_tid_uid, 1ULL, memory_order_relaxed);
    g_tls_py_tid_uid = u;
  }
  return u;
}

static pid_t g_last_fork_child_pid = 0;
static uint64_t g_last_fork_survivor_uid = 0ULL;
static pthread_once_t g_atfork_once = PTHREAD_ONCE_INIT;

static void ptok_py_atfork_child(void) {
  g_last_fork_child_pid = getpid();
  g_last_fork_survivor_uid = py_current_thread_uid();
}

static void ptok_py_register_atfork(void) {
  (void)pthread_atfork(NULL, NULL, ptok_py_atfork_child);
}

/* Reconcile `PyPulsetokObject` state in a child process after `os.fork()`.
   Always invoked while holding the CPython GIL. Only the thread calling `os.fork()`
   (`g_last_fork_survivor_uid`) survives in the child; all other parent threads vanished.
   Note: forking while another thread is mid-parallel encode is unsupported; as a defensive
   safeguard against freeing half-mutated pointers, in-flight `par_enc`/`par_tok_buf` owned
   by a vanished thread are intentionally detached rather than freed in the child. */
static void sync_py_encoder_after_fork(PyPulsetokObject *self) {
  pid_t cur_pid = getpid();
  if (self->owner_pid == 0) {
    self->owner_pid = cur_pid;
    return;
  }
  if (__builtin_expect(self->owner_pid == cur_pid, 1)) {
    return;
  }
  uint64_t survivor = (g_last_fork_child_pid == cur_pid)
    ? g_last_fork_survivor_uid
    : py_current_thread_uid();

  size_t keep_inline = 0U;
  for (size_t i = 0U; i < self->inline_tids_used; i++) {
    if (self->inline_tids[i].uid == survivor) {
      self->inline_tids[keep_inline++] = self->inline_tids[i];
    }
  }
  self->inline_tids_used = keep_inline;

  size_t keep_extra = 0U;
  for (size_t i = 0U; i < self->extra_tids_len; i++) {
    if (self->extra_tids[i].uid == survivor) {
      self->extra_tids[keep_extra++] = self->extra_tids[i];
    }
  }
  self->extra_tids_len = keep_extra;

  if (self->enc_busy && self->enc_owner_uid != survivor) {
    self->enc_busy = 0;
    self->enc_clear_pending = 0;
  }
  if (self->tok_buf_busy && self->tok_buf_owner_uid != survivor) {
    self->tok_buf = NULL;
    self->tok_cap = 0U;
    self->tok_buf_busy = 0;
  }
  if (self->par_enc_busy && self->par_owner_uid != survivor) {
    self->par_enc = NULL;
    self->par_tok_buf = NULL;
    self->par_tok_cap = 0U;
    self->par_enc_busy = 0;
    self->par_clear_pending = 0;
  }
  self->owner_pid = cur_pid;
}

static size_t total_py_active_calls(const PyPulsetokObject *self) {
  size_t total = 0U;
  for (size_t i = 0U; i < self->inline_tids_used; i++) {
    total += self->inline_tids[i].depth;
  }
  for (size_t i = 0U; i < self->extra_tids_len; i++) {
    total += self->extra_tids[i].depth;
  }
  return total;
}

static int enter_py_call(PyPulsetokObject *self) {
  uint64_t me = py_current_thread_uid();
  for (size_t i = 0U; i < self->inline_tids_used; i++) {
    if (self->inline_tids[i].uid == me) {
      self->inline_tids[i].depth++;
      return 0;
    }
  }
  for (size_t i = 0U; i < self->extra_tids_len; i++) {
    if (self->extra_tids[i].uid == me) {
      self->extra_tids[i].depth++;
      return 0;
    }
  }
  if (self->inline_tids_used < PTOK_PY_INLINE_TIDS) {
    self->inline_tids[self->inline_tids_used].uid = me;
    self->inline_tids[self->inline_tids_used].depth = 1U;
    self->inline_tids_used++;
    return 0;
  }
  if (self->extra_tids_len == self->extra_tids_cap) {
    size_t new_cap = self->extra_tids_cap == 0U ? 8U : (self->extra_tids_cap * 2U);
    if (new_cap > ((size_t)-1) / sizeof(ptok_py_tid_slot_t)) {
      PyErr_NoMemory();
      return -1;
    }
    ptok_py_tid_slot_t *nb = (ptok_py_tid_slot_t *)realloc(
      self->extra_tids, new_cap * sizeof(ptok_py_tid_slot_t));
    if (nb == NULL) {
      PyErr_NoMemory();
      return -1;
    }
    self->extra_tids = nb;
    self->extra_tids_cap = new_cap;
  }
  self->extra_tids[self->extra_tids_len].uid = me;
  self->extra_tids[self->extra_tids_len].depth = 1U;
  self->extra_tids_len++;
  return 0;
}

static void leave_py_call(PyPulsetokObject *self) {
  uint64_t me = py_current_thread_uid();
  for (size_t i = 0U; i < self->inline_tids_used; i++) {
    if (self->inline_tids[i].uid == me) {
      if (self->inline_tids[i].depth > 1U) {
        self->inline_tids[i].depth--;
      } else {
        self->inline_tids_used--;
        self->inline_tids[i] = self->inline_tids[self->inline_tids_used];
      }
      return;
    }
  }
  for (size_t i = 0U; i < self->extra_tids_len; i++) {
    if (self->extra_tids[i].uid == me) {
      if (self->extra_tids[i].depth > 1U) {
        self->extra_tids[i].depth--;
      } else {
        self->extra_tids_len--;
        self->extra_tids[i] = self->extra_tids[self->extra_tids_len];
      }
      return;
    }
  }
}

static void free_py_id_cache(PyPulsetokObject *self) {
  if (self->py_id_cache != NULL) {
    for (size_t i = 0U; i < self->py_id_cache_len; i++) {
      Py_XDECREF(self->py_id_cache[i]);
    }
    free(self->py_id_cache);
    self->py_id_cache = NULL;
    self->py_id_cache_len = 0U;
  }
}

static int ensure_py_id_cache(PyPulsetokObject *self) {
  if (self->py_id_cache != NULL || self->vocab == NULL) {
    return 0;
  }
  uint32_t max_id = ptok_vocab_max_token_id(self->vocab);
  if (max_id > PTOK_PY_ID_CACHE_MAX_ID) {
    return 0;
  }
  size_t n = (size_t)max_id + 1U;
  PyObject **tbl = (PyObject **)calloc(n, sizeof(PyObject *));
  if (tbl == NULL) {
    PyErr_NoMemory();
    return -1;
  }
  self->py_id_cache = tbl;
  self->py_id_cache_len = n;
  return 0;
}

static PyObject *build_pylist_from_toks(PyPulsetokObject *self, const uint32_t *toks, size_t n_toks) {
  if (n_toks > 0U && ensure_py_id_cache(self) < 0) {
    return NULL;
  }
  PyObject *lst = PyList_New((Py_ssize_t)n_toks);
  if (lst == NULL) {
    return NULL;
  }
  PyObject **cache = self->py_id_cache;
  size_t cache_len = self->py_id_cache_len;
  for (size_t i = 0U; i < n_toks; i++) {
    uint32_t tid = toks[i];
    PyObject *item = NULL;
    if ((size_t)tid < cache_len) {
      item = cache[tid];
      if (item != NULL) {
        Py_INCREF(item);
      } else {
        item = PyLong_FromUnsignedLong((unsigned long)tid);
        if (item == NULL) {
          Py_DECREF(lst);
          return NULL;
        }
        Py_INCREF(item);
        cache[tid] = item;
      }
    } else {
      item = PyLong_FromUnsignedLong((unsigned long)tid);
      if (item == NULL) {
        Py_DECREF(lst);
        return NULL;
      }
    }
    PyList_SET_ITEM(lst, (Py_ssize_t)i, item);
  }
  return lst;
}

static void PyPulsetok_dealloc(PyPulsetokObject *self) {
  sync_py_encoder_after_fork(self);
  free_py_id_cache(self);
  free(self->extra_tids);
  free(self->byte_buf);
  free(self->par_tok_buf);
  free(self->tok_buf);
  ptok_encoder_free(self->par_enc);
  ptok_encoder_free(self->enc);
  ptok_vocab_free(self->vocab);
  Py_TYPE(self)->tp_free((PyObject *)self);
}

static int ensure_par_tok_buf(PyPulsetokObject *self, size_t need) {
  if (need <= self->par_tok_cap) {
    return 0;
  }
  if (need > ((size_t)-1) / sizeof(uint32_t)) {
    PyErr_NoMemory();
    return -1;
  }
  uint32_t *nb = (uint32_t *)realloc(self->par_tok_buf, need * sizeof(uint32_t));
  if (nb == NULL) {
    PyErr_NoMemory();
    return -1;
  }
  self->par_tok_buf = nb;
  self->par_tok_cap = need;
  return 0;
}

static int ensure_tok_buf(PyPulsetokObject *self, size_t need) {
  if (need <= self->tok_cap) {
    return 0;
  }
  if (need > ((size_t)-1) / sizeof(uint32_t)) {
    PyErr_NoMemory();
    return -1;
  }
  uint32_t *nb = (uint32_t *)realloc(self->tok_buf, need * sizeof(uint32_t));
  if (nb == NULL) {
    PyErr_NoMemory();
    return -1;
  }
  self->tok_buf = nb;
  self->tok_cap = need;
  return 0;
}

static int ensure_byte_buf(PyPulsetokObject *self, size_t need) {
  if (need <= self->byte_cap) {
    return 0;
  }
  uint8_t *nb = (uint8_t *)realloc(self->byte_buf, need);
  if (nb == NULL) {
    PyErr_NoMemory();
    return -1;
  }
  self->byte_buf = nb;
  self->byte_cap = need;
  return 0;
}

static int PyPulsetok_init(PyPulsetokObject *self, PyObject *args, PyObject *kwds) {
  static char *kwlist[] = {"ptok_path", "verify_crc", "hf_json", NULL};
  const char *path = NULL;
  int verify_crc = 1;
  int hf_json = 0;
  if (!PyArg_ParseTupleAndKeywords(args, kwds, "s|pp", kwlist, &path, &verify_crc, &hf_json)) {
    return -1;
  }
  sync_py_encoder_after_fork(self);
  if (total_py_active_calls(self) > 0U) {
    PyErr_SetString(PyExc_RuntimeError, "cannot re-initialize Encoder while an encode/decode call is active");
    return -1;
  }
  free_py_id_cache(self);
  ptok_encoder_free(self->par_enc);
  ptok_encoder_free(self->enc);
  ptok_vocab_free(self->vocab);
  self->par_enc = NULL;
  self->enc = NULL;
  self->vocab = NULL;
  self->enc_clear_pending = 0;
  self->par_clear_pending = 0;

  ptok_status_t st = hf_json
    ? ptok_vocab_load_hf_json_file(path, &self->vocab)
    : ptok_vocab_mmap_image_file(path, verify_crc != 0, &self->vocab);
  if (st != PTOK_OK) {
    PyErr_Format(PyExc_ValueError, "pulsetok vocab load failed (status=%d)", (int)st);
    return -1;
  }
  st = ptok_encoder_create(self->vocab, &self->enc);
  if (st != PTOK_OK) {
    ptok_vocab_free(self->vocab);
    self->vocab = NULL;
    PyErr_NoMemory();
    return -1;
  }
  return 0;
}

static PyObject *PyPulsetok_from_hf_json_str(PyTypeObject *type, PyObject *arg) {
  Py_ssize_t jlen = 0;
  const char *jstr = PyUnicode_AsUTF8AndSize(arg, &jlen);
  if (jstr == NULL) {
    return NULL;
  }
  PyPulsetokObject *obj = (PyPulsetokObject *)type->tp_alloc(type, 0);
  if (obj == NULL) {
    return NULL;
  }
  obj->owner_pid = getpid();
  ptok_status_t st = ptok_vocab_load_hf_json_mem((const uint8_t *)jstr, (size_t)jlen, &obj->vocab);
  if (st != PTOK_OK) {
    Py_DECREF(obj);
    PyErr_Format(PyExc_ValueError, "ptok_vocab_load_hf_json_mem failed (status=%d)", (int)st);
    return NULL;
  }
  st = ptok_encoder_create(obj->vocab, &obj->enc);
  if (st != PTOK_OK) {
    Py_DECREF(obj);
    return PyErr_NoMemory();
  }
  return (PyObject *)obj;
}

static PyObject *encode_ordinary_impl(PyPulsetokObject *self, PyObject *arg, int clear_first, int return_list) {
  sync_py_encoder_after_fork(self);
  if (self->vocab == NULL || self->enc == NULL) {
    PyErr_SetString(PyExc_RuntimeError, "Encoder is uninitialized");
    return NULL;
  }
  if (enter_py_call(self) < 0) {
    return NULL;
  }
  Py_ssize_t slen = 0;
  const char *s = PyUnicode_AsUTF8AndSize(arg, &slen);
  if (s == NULL) {
    leave_py_call(self);
    return NULL;
  }
  size_t n_bytes = (size_t)slen;
  size_t need_cap = n_bytes + 64U;
  if (ptok_vocab_profile(self->vocab) == PTOK_PROFILE_METASPACE_SPLIT ||
      ptok_vocab_profile(self->vocab) == PTOK_PROFILE_METASPACE_NOSPLIT) {
    if (n_bytes <= (((size_t)-1) - 64U) / 3U) {
      need_cap = n_bytes * 3U + 64U;
    }
  }
  if (!self->enc_busy && !self->tok_buf_busy) {
    if (ensure_tok_buf(self, need_cap) < 0) {
      leave_py_call(self);
      return NULL;
    }
    uint64_t me = py_current_thread_uid();
    self->enc_busy = 1;
    self->enc_owner_uid = me;
    self->tok_buf_busy = 1;
    self->tok_buf_owner_uid = me;
    if (clear_first || self->enc_clear_pending) {
      ptok_encoder_clear_cache(self->enc);
      self->enc_clear_pending = 0;
    }
    size_t out_len = 0U;
    ptok_status_t st = ptok_encode_ordinary_reuse(
      self->enc, (const uint8_t *)s, n_bytes, self->tok_buf, self->tok_cap, &out_len);
    if (self->enc_clear_pending) {
      ptok_encoder_clear_cache(self->enc);
      self->enc_clear_pending = 0;
    }
    self->enc_busy = 0;
    if (st != PTOK_OK) {
      self->tok_buf_busy = 0;
      leave_py_call(self);
      PyErr_Format(PyExc_RuntimeError, "ptok_encode_ordinary_reuse failed (%d)", (int)st);
      return NULL;
    }
    PyObject *ret = return_list
      ? build_pylist_from_toks(self, self->tok_buf, out_len)
      : PyLong_FromSize_t(out_len);
    self->tok_buf_busy = 0;
    leave_py_call(self);
    return ret;
  }

  /* Re-entrant fallback (e.g., CPython GC callback invoking `Encoder` during `PyList_New`):
     never reallocates or overwrites `self->tok_buf` or `self->enc` while the outer call is live! */
  if (need_cap > ((size_t)-1) / sizeof(uint32_t)) {
    leave_py_call(self);
    return PyErr_NoMemory();
  }
  uint32_t *local_buf = (uint32_t *)malloc(need_cap * sizeof(uint32_t));
  if (local_buf == NULL) {
    leave_py_call(self);
    return PyErr_NoMemory();
  }
  if (clear_first) {
    if (self->enc_busy) {
      self->enc_clear_pending = 1;
    } else {
      ptok_encoder_clear_cache(self->enc);
    }
  }
  size_t out_len = 0U;
  ptok_status_t st = ptok_encode_ordinary(
    self->vocab, (const uint8_t *)s, n_bytes, local_buf, need_cap, &out_len);
  if (st != PTOK_OK) {
    leave_py_call(self);
    free(local_buf);
    PyErr_Format(PyExc_RuntimeError, "ptok_encode_ordinary failed (%d)", (int)st);
    return NULL;
  }
  PyObject *ret = return_list
    ? build_pylist_from_toks(self, local_buf, out_len)
    : PyLong_FromSize_t(out_len);
  leave_py_call(self);
  free(local_buf);
  return ret;
}

static PyObject *PyPulsetok_encode_ordinary(PyPulsetokObject *self, PyObject *arg) {
  return encode_ordinary_impl(self, arg, 0, 1);
}

static PyObject *PyPulsetok_encode_ordinary_cold(PyPulsetokObject *self, PyObject *arg) {
  return encode_ordinary_impl(self, arg, 1, 1);
}

static PyObject *PyPulsetok_encode_to_buffer(PyPulsetokObject *self, PyObject *arg) {
  return encode_ordinary_impl(self, arg, 0, 0);
}

static PyObject *PyPulsetok_encode_to_buffer_cold(PyPulsetokObject *self, PyObject *arg) {
  return encode_ordinary_impl(self, arg, 1, 0);
}

static PyObject *encode_parallel_impl(PyPulsetokObject *self, PyObject *args, int return_list) {
  sync_py_encoder_after_fork(self);
  if (self->vocab == NULL) {
    PyErr_SetString(PyExc_RuntimeError, "Encoder is uninitialized");
    return NULL;
  }
  if (enter_py_call(self) < 0) {
    return NULL;
  }
  PyObject *text_obj = NULL;
  Py_ssize_t n_threads = 0;
  if (!PyArg_ParseTuple(args, "O|n", &text_obj, &n_threads)) {
    leave_py_call(self);
    return NULL;
  }
  if (n_threads < 0) {
    leave_py_call(self);
    PyErr_SetString(PyExc_ValueError, "n_threads must be >= 0");
    return NULL;
  }
  Py_ssize_t slen = 0;
  const char *s = PyUnicode_AsUTF8AndSize(text_obj, &slen);
  if (s == NULL) {
    leave_py_call(self);
    return NULL;
  }
  size_t n_bytes = (size_t)slen;
  size_t need_cap = n_bytes + 64U;
  const ptok_vocab_t *v = self->vocab;
  if (ptok_vocab_profile(v) == PTOK_PROFILE_METASPACE_SPLIT ||
      ptok_vocab_profile(v) == PTOK_PROFILE_METASPACE_NOSPLIT) {
    if (n_bytes <= (((size_t)-1) - 64U) / 3U) {
      need_cap = n_bytes * 3U + 64U;
    }
  }
  if (need_cap > ((size_t)-1) / sizeof(uint32_t)) {
    leave_py_call(self);
    return PyErr_NoMemory();
  }
  if (!self->par_enc_busy) {
    if (self->par_enc == NULL) {
      if (ptok_encoder_create(v, &self->par_enc) != PTOK_OK) {
        leave_py_call(self);
        return PyErr_NoMemory();
      }
    }
    if (self->par_clear_pending) {
      ptok_encoder_clear_cache(self->par_enc);
      self->par_clear_pending = 0;
    }
    if (ensure_par_tok_buf(self, need_cap) < 0) {
      leave_py_call(self);
      return NULL;
    }
    ptok_encoder_t *penc = self->par_enc;
    uint32_t *pbuf = self->par_tok_buf;
    size_t pcap = self->par_tok_cap;
    Py_INCREF(text_obj);
    self->par_enc_busy = 1;
    self->par_owner_uid = py_current_thread_uid();

    size_t out_len = 0U;
    ptok_status_t st = PTOK_OK;
    Py_BEGIN_ALLOW_THREADS
    st = ptok_encode_ordinary_parallel_reuse(
      penc, (const uint8_t *)s, n_bytes, (size_t)n_threads,
      pbuf, pcap, &out_len);
    Py_END_ALLOW_THREADS

    if (st == PTOK_ERR_BUFFER_TOO_SMALL && out_len <= ((size_t)-1) / sizeof(uint32_t)) {
      if (ensure_par_tok_buf(self, out_len) < 0) {
        if (self->par_clear_pending) {
          ptok_encoder_clear_cache(self->par_enc);
          self->par_clear_pending = 0;
        }
        self->par_enc_busy = 0;
        Py_DECREF(text_obj);
        leave_py_call(self);
        return NULL;
      }
      pbuf = self->par_tok_buf;
      pcap = self->par_tok_cap;
      Py_BEGIN_ALLOW_THREADS
      st = ptok_encode_ordinary_parallel_reuse(
        penc, (const uint8_t *)s, n_bytes, (size_t)n_threads,
        pbuf, pcap, &out_len);
      Py_END_ALLOW_THREADS
    }

    PyObject *ret_obj = NULL;
    if (st != PTOK_OK) {
      PyErr_Format(PyExc_RuntimeError, "ptok_encode_ordinary_parallel_reuse failed (%d)", (int)st);
    } else if (!return_list) {
      ret_obj = PyLong_FromSize_t(out_len);
    } else {
      ret_obj = build_pylist_from_toks(self, self->par_tok_buf, out_len);
    }

    if (self->par_clear_pending) {
      ptok_encoder_clear_cache(self->par_enc);
      self->par_clear_pending = 0;
    }
    self->par_enc_busy = 0;
    Py_DECREF(text_obj);
    leave_py_call(self);
    return ret_obj;
  }

  /* Concurrent fallback when another Python thread is already executing on `self->par_enc` */
  uint32_t *local_buf = (uint32_t *)malloc(need_cap * sizeof(uint32_t));
  if (local_buf == NULL) {
    leave_py_call(self);
    return PyErr_NoMemory();
  }
  Py_INCREF(text_obj);

  size_t out_len = 0U;
  ptok_status_t st = PTOK_OK;
  Py_BEGIN_ALLOW_THREADS
  st = ptok_encode_ordinary_parallel(
    v, (const uint8_t *)s, n_bytes, (size_t)n_threads,
    local_buf, need_cap, &out_len);
  Py_END_ALLOW_THREADS

  if (st == PTOK_ERR_BUFFER_TOO_SMALL && out_len <= ((size_t)-1) / sizeof(uint32_t)) {
    uint32_t *grown = (uint32_t *)realloc(local_buf, out_len * sizeof(uint32_t));
    if (grown == NULL) {
      Py_DECREF(text_obj);
      leave_py_call(self);
      free(local_buf);
      return PyErr_NoMemory();
    }
    local_buf = grown;
    need_cap = out_len;
    Py_BEGIN_ALLOW_THREADS
    st = ptok_encode_ordinary_parallel(
      v, (const uint8_t *)s, n_bytes, (size_t)n_threads,
      local_buf, need_cap, &out_len);
    Py_END_ALLOW_THREADS
  }

  PyObject *ret_obj = NULL;
  if (st != PTOK_OK) {
    PyErr_Format(PyExc_RuntimeError, "ptok_encode_ordinary_parallel failed (%d)", (int)st);
  } else if (!return_list) {
    ret_obj = PyLong_FromSize_t(out_len);
  } else {
    ret_obj = build_pylist_from_toks(self, local_buf, out_len);
  }
  Py_DECREF(text_obj);
  leave_py_call(self);
  free(local_buf);
  return ret_obj;
}

static PyObject *PyPulsetok_encode_ordinary_parallel(PyPulsetokObject *self, PyObject *args) {
  return encode_parallel_impl(self, args, 1);
}

static PyObject *PyPulsetok_encode_to_buffer_parallel(PyPulsetokObject *self, PyObject *args) {
  return encode_parallel_impl(self, args, 0);
}

static PyObject *PyPulsetok_clear_cache(PyPulsetokObject *self, PyObject *Py_UNUSED(ignored)) {
  sync_py_encoder_after_fork(self);
  if (self->enc != NULL) {
    if (self->enc_busy) {
      self->enc_clear_pending = 1;
    } else {
      ptok_encoder_clear_cache(self->enc);
    }
  }
  if (self->par_enc != NULL) {
    if (self->par_enc_busy) {
      self->par_clear_pending = 1;
    } else {
      ptok_encoder_clear_cache(self->par_enc);
    }
  }
  Py_RETURN_NONE;
}

static PyObject *decode_toks_to_pybytes(
  PyPulsetokObject *self,
  const uint32_t *toks,
  size_t n_toks,
  int use_shared_byte_buf,
  int decode_text_mode
) {
  ptok_status_t (*dec_fn)(const ptok_vocab_t *, const uint32_t *, size_t, uint8_t *, size_t, size_t *) =
    decode_text_mode ? ptok_decode_text : ptok_decode_bytes;

  if (use_shared_byte_buf) {
    size_t guess_cap = n_toks <= (((size_t)-1) - 64U) / 8U ? (n_toks * 8U + 64U) : (n_toks + 64U);
    if (ensure_byte_buf(self, guess_cap) < 0) {
      return NULL;
    }
    size_t out_len = 0U;
    ptok_status_t st = dec_fn(
      self->vocab, toks, n_toks, self->byte_buf, self->byte_cap, &out_len);
    if (st == PTOK_ERR_BUFFER_TOO_SMALL) {
      if (out_len > (size_t)PY_SSIZE_T_MAX) {
        return PyErr_NoMemory();
      }
      if (ensure_byte_buf(self, out_len + 1U) < 0) {
        return NULL;
      }
      st = dec_fn(
        self->vocab, toks, n_toks, self->byte_buf, self->byte_cap, &out_len);
    }
    if (st == PTOK_ERR_INVALID_TOKEN_ID) {
      PyErr_SetString(PyExc_KeyError, "invalid or unassigned token ID");
      return NULL;
    }
    if (st != PTOK_OK) {
      PyErr_Format(PyExc_RuntimeError, "pulsetok decode failed (%d)", (int)st);
      return NULL;
    }
    if (out_len > (size_t)PY_SSIZE_T_MAX) {
      return PyErr_NoMemory();
    }
    return PyBytes_FromStringAndSize((const char *)self->byte_buf, (Py_ssize_t)out_len);
  }

  size_t exact_len = 0U;
  ptok_status_t st = dec_fn(self->vocab, toks, n_toks, NULL, 0U, &exact_len);
  if (st == PTOK_ERR_INVALID_TOKEN_ID) {
    PyErr_SetString(PyExc_KeyError, "invalid or unassigned token ID");
    return NULL;
  }
  if (st != PTOK_OK && st != PTOK_ERR_BUFFER_TOO_SMALL) {
    PyErr_Format(PyExc_RuntimeError, "pulsetok decode failed (%d)", (int)st);
    return NULL;
  }
  if (exact_len > (size_t)PY_SSIZE_T_MAX) {
    return PyErr_NoMemory();
  }
  PyObject *res = PyBytes_FromStringAndSize(NULL, (Py_ssize_t)exact_len);
  if (res == NULL) {
    return NULL;
  }
  if (exact_len > 0U) {
    size_t written = 0U;
    st = dec_fn(
      self->vocab, toks, n_toks, (uint8_t *)PyBytes_AS_STRING(res), exact_len, &written);
    if (st != PTOK_OK || written != exact_len) {
      Py_DECREF(res);
      PyErr_Format(PyExc_RuntimeError, "pulsetok decode failed (%d)", (int)st);
      return NULL;
    }
  }
  return res;
}

static PyObject *decode_seq_impl(PyPulsetokObject *self, PyObject *arg, int decode_text_mode) {
  sync_py_encoder_after_fork(self);
  if (self->vocab == NULL) {
    PyErr_SetString(PyExc_RuntimeError, "Encoder is uninitialized");
    return NULL;
  }
  if (enter_py_call(self) < 0) {
    return NULL;
  }
  if (!self->tok_buf_busy && (PyList_CheckExact(arg) || PyTuple_CheckExact(arg))) {
    Py_ssize_t n = PyList_CheckExact(arg) ? PyList_GET_SIZE(arg) : PyTuple_GET_SIZE(arg);
    PyObject **items = PySequence_Fast_ITEMS(arg);
    size_t n_toks = (size_t)n;
    if (ensure_tok_buf(self, n_toks + 1U) < 0) {
      leave_py_call(self);
      return NULL;
    }
    self->tok_buf_busy = 1;
    self->tok_buf_owner_uid = py_current_thread_uid();
    int all_exact_long = 1;
    uint32_t *dst_toks = self->tok_buf;
    for (size_t i = 0U; i < n_toks; i++) {
      PyObject *it = items[i];
      if (!PyLong_CheckExact(it)) {
        all_exact_long = 0;
        break;
      }
      int overflow = 0;
      long lv = PyLong_AsLongAndOverflow(it, &overflow);
      if (overflow != 0 || lv < 0L || (unsigned long)lv > 0xFFFFFFFFUL) {
        unsigned long uv = PyLong_AsUnsignedLong(it);
        if (uv > 0xFFFFFFFFUL || (uv == (unsigned long)-1 && PyErr_Occurred())) {
          if (!PyErr_Occurred()) {
            PyErr_SetString(PyExc_KeyError, "token ID out of uint32 range");
          }
          self->tok_buf_busy = 0;
          leave_py_call(self);
          return NULL;
        }
        dst_toks[i] = (uint32_t)uv;
      } else {
        dst_toks[i] = (uint32_t)lv;
      }
    }
    if (all_exact_long) {
      PyObject *res = decode_toks_to_pybytes(self, dst_toks, n_toks, 0, decode_text_mode);
      self->tok_buf_busy = 0;
      leave_py_call(self);
      return res;
    }
    self->tok_buf_busy = 0;
  }

  PyObject *tup = PySequence_Tuple(arg);
  if (tup == NULL) {
    leave_py_call(self);
    return NULL;
  }
  size_t n_toks = (size_t)PyTuple_GET_SIZE(tup);
  if (n_toks > ((size_t)-1) / sizeof(uint32_t) - 1U) {
    Py_DECREF(tup);
    leave_py_call(self);
    return PyErr_NoMemory();
  }
  uint32_t *local_toks = (uint32_t *)malloc((n_toks + 1U) * sizeof(uint32_t));
  if (local_toks == NULL) {
    Py_DECREF(tup);
    leave_py_call(self);
    return PyErr_NoMemory();
  }
  for (size_t i = 0U; i < n_toks; i++) {
    PyObject *idx_obj = PyNumber_Index(PyTuple_GET_ITEM(tup, (Py_ssize_t)i));
    if (idx_obj == NULL) {
      free(local_toks);
      Py_DECREF(tup);
      leave_py_call(self);
      return NULL;
    }
    unsigned long v = PyLong_AsUnsignedLong(idx_obj);
    Py_DECREF(idx_obj);
    if (v > 0xFFFFFFFFUL || (v == (unsigned long)-1 && PyErr_Occurred())) {
      if (!PyErr_Occurred()) {
        PyErr_SetString(PyExc_KeyError, "token ID out of uint32 range");
      }
      free(local_toks);
      Py_DECREF(tup);
      leave_py_call(self);
      return NULL;
    }
    local_toks[i] = (uint32_t)v;
  }
  PyObject *res = decode_toks_to_pybytes(self, local_toks, n_toks, 0, decode_text_mode);
  free(local_toks);
  Py_DECREF(tup);
  leave_py_call(self);
  return res;
}

static PyObject *PyPulsetok_decode_bytes(PyPulsetokObject *self, PyObject *arg) {
  return decode_seq_impl(self, arg, 0);
}

static PyObject *PyPulsetok_decode_text_bytes(PyPulsetokObject *self, PyObject *arg) {
  return decode_seq_impl(self, arg, 1);
}

static PyMethodDef PyPulsetok_methods[] = {
  {"from_hf_json_str", (PyCFunction)PyPulsetok_from_hf_json_str, METH_O | METH_CLASS, "Load Encoder from HuggingFace tokenizer.json string."},
  {"encode_ordinary", (PyCFunction)PyPulsetok_encode_ordinary, METH_O, "Encode text ignoring special tokens (warm cache)."},
  {"encode_ordinary_cold", (PyCFunction)PyPulsetok_encode_ordinary_cold, METH_O, "Clear piece cache and encode text ignoring special tokens."},
  {"encode_ordinary_parallel", (PyCFunction)PyPulsetok_encode_ordinary_parallel, METH_VARARGS, "Multi-threaded ordinary encode using verified newline/space boundaries."},
  {"encode_to_buffer", (PyCFunction)PyPulsetok_encode_to_buffer, METH_O, "Encode text into reusable C u32 buffer (warm cache)."},
  {"encode_to_buffer_cold", (PyCFunction)PyPulsetok_encode_to_buffer_cold, METH_O, "Clear piece cache and encode text into reusable C u32 buffer."},
  {"encode_to_buffer_parallel", (PyCFunction)PyPulsetok_encode_to_buffer_parallel, METH_VARARGS, "Multi-threaded ordinary encode using a call-private C u32 buffer; returns token count (int)."},
  {"clear_cache", (PyCFunction)PyPulsetok_clear_cache, METH_NOARGS, "Clear per-encoder piece memoization cache."},
  {"decode_bytes", (PyCFunction)PyPulsetok_decode_bytes, METH_O, "Decode token IDs to exact raw bytes."},
  {"decode_text_bytes", (PyCFunction)PyPulsetok_decode_text_bytes, METH_O, "Decode token IDs including Metaspace restoration."},
  {NULL, NULL, 0, NULL}
};

static PyTypeObject PyPulsetokType = {
  PyVarObject_HEAD_INIT(NULL, 0)
  .tp_name = "_pulsetok_pyext.Encoder",
  .tp_basicsize = sizeof(PyPulsetokObject),
  .tp_itemsize = 0,
  .tp_dealloc = (destructor)PyPulsetok_dealloc,
  .tp_flags = Py_TPFLAGS_DEFAULT,
  .tp_doc = "C11 CPython wrapper around pulsetok",
  .tp_methods = PyPulsetok_methods,
  .tp_init = (initproc)PyPulsetok_init,
  .tp_new = PyType_GenericNew,
};

static struct PyModuleDef pulsetok_module = {
  PyModuleDef_HEAD_INIT,
  "_pulsetok_pyext",
  "Minimal C11 CPython extension for pulsetok benchmarking & integration",
  -1,
  NULL, NULL, NULL, NULL, NULL
};

PyMODINIT_FUNC PyInit__pulsetok_pyext(void) {
  (void)pthread_once(&g_atfork_once, ptok_py_register_atfork);
  if (PyType_Ready(&PyPulsetokType) < 0) {
    return NULL;
  }
  PyObject *m = PyModule_Create(&pulsetok_module);
  if (m == NULL) {
    return NULL;
  }
  Py_INCREF(&PyPulsetokType);
  if (PyModule_AddObject(m, "Encoder", (PyObject *)&PyPulsetokType) < 0) {
    Py_DECREF(&PyPulsetokType);
    Py_DECREF(m);
    return NULL;
  }
  return m;
}
