#define PY_SSIZE_T_CLEAN
#include <Python.h>
#include <limits.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#include "ptok_plat.h"
#include "pulsetok.h"

#define PTOK_PY_ID_CACHE_MAX_ID 524288U
#define PTOK_PY_INLINE_TIDS 4U
#define PTOK_PY_MAX_BATCH_THREADS 32U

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
  int64_t owner_pid;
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
  uint8_t *owned_image; /* Image copy that `vocab` borrows (from `from_ptok_bytes`), or NULL */
  int cache_bytes_set; /* `set_cache_bytes` was called: new encoders take `cache_bytes` */
  size_t cache_bytes;
} PyPulsetokObject;

/* Monotonic 64-bit per-thread UID (never recycled across thread exit or glibc `__reclaim_stacks` after `fork()`) */
static ptok_atomic_u64 g_next_py_tid_uid = PTOK_ATOMIC_INIT(1ULL);
static PTOK_TLS uint64_t g_tls_py_tid_uid = 0ULL;

static inline uint64_t py_current_thread_uid(void) {
  uint64_t u = g_tls_py_tid_uid;
  if (PTOK_UNLIKELY(u == 0ULL)) {
    u = ptok_atomic_u64_fetch_add(&g_next_py_tid_uid, 1ULL);
    g_tls_py_tid_uid = u;
  }
  return u;
}

#ifndef _WIN32
static int64_t g_last_fork_child_pid = 0;
static uint64_t g_last_fork_survivor_uid = 0ULL;
static pthread_once_t g_atfork_once = PTHREAD_ONCE_INIT;

static void ptok_py_atfork_child(void) {
  g_last_fork_child_pid = ptok_getpid();
  g_last_fork_survivor_uid = py_current_thread_uid();
}

static void ptok_py_register_atfork(void) {
  (void)pthread_atfork(NULL, NULL, ptok_py_atfork_child);
}
#endif

static void sync_py_encoder_after_fork(PyPulsetokObject *self) {
#ifdef _WIN32
  if (self->owner_pid == 0) {
    self->owner_pid = ptok_getpid();
  }
#else
  int64_t cur_pid = ptok_getpid();
  if (self->owner_pid == 0) {
    self->owner_pid = cur_pid;
    return;
  }
  if (PTOK_LIKELY(self->owner_pid == cur_pid)) {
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
#endif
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

static inline size_t estimate_token_cap_for_vocab(const ptok_vocab_t *v, size_t n_bytes) {
  size_t need_cap = n_bytes + 64U;
  ptok_profile_t prof = ptok_vocab_profile(v);
  if (prof == PTOK_PROFILE_METASPACE_SPLIT || prof == PTOK_PROFILE_METASPACE_NOSPLIT ||
      prof >= PTOK_PROFILE_BERT) {
    if (n_bytes <= (((size_t)-1) - 64U) / 4U) {
      need_cap = n_bytes * 4U + 64U;
    }
  }
  return need_cap;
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
  free(self->owned_image);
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
  free(self->owned_image);
  self->par_enc = NULL;
  self->enc = NULL;
  self->vocab = NULL;
  self->owned_image = NULL;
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

static PyObject *PyPulsetok_from_ptok_bytes(PyTypeObject *type, PyObject *arg) {
  Py_buffer view;
  if (PyObject_GetBuffer(arg, &view, PyBUF_SIMPLE) != 0) {
    return NULL;
  }
  if (view.len <= 0) {
    PyBuffer_Release(&view);
    PyErr_SetString(PyExc_ValueError, "empty PTOK image");
    return NULL;
  }
  /* The vocabulary borrows the image, so keep an aligned copy for the object's lifetime. */
  uint8_t *copy = (uint8_t *)malloc((size_t)view.len);
  if (copy == NULL) {
    PyBuffer_Release(&view);
    return PyErr_NoMemory();
  }
  memcpy(copy, view.buf, (size_t)view.len);
  size_t len = (size_t)view.len;
  PyBuffer_Release(&view);
  PyPulsetokObject *obj = (PyPulsetokObject *)type->tp_alloc(type, 0);
  if (obj == NULL) {
    free(copy);
    return NULL;
  }
  obj->owner_pid = ptok_getpid();
  obj->owned_image = copy;
  ptok_status_t st = ptok_vocab_from_image_borrowed(copy, len, true, &obj->vocab);
  if (st != PTOK_OK) {
    Py_DECREF(obj);
    PyErr_Format(PyExc_ValueError, "pulsetok vocab load failed (status=%d)", (int)st);
    return NULL;
  }
  st = ptok_encoder_create(obj->vocab, &obj->enc);
  if (st != PTOK_OK) {
    Py_DECREF(obj);
    return PyErr_NoMemory();
  }
  return (PyObject *)obj;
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
  obj->owner_pid = ptok_getpid();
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

static int parse_custom_specials_seq(
  PyObject *spec_seq_obj,
  PyObject **out_fast_seq,
  ptok_special_def_t **out_defs,
  size_t *out_n_defs
) {
  *out_fast_seq = NULL;
  *out_defs = NULL;
  *out_n_defs = 0U;
  if (spec_seq_obj == NULL || spec_seq_obj == Py_None) {
    return 0;
  }
  PyObject *fast = PySequence_Fast(spec_seq_obj, "custom_specials must be a sequence of (str, int)");
  if (fast == NULL) {
    return -1;
  }
  size_t n = (size_t)PySequence_Fast_GET_SIZE(fast);
  if (n > PTOK_MAX_SPECIAL_TOKENS) {
    Py_DECREF(fast);
    PyErr_SetString(PyExc_ValueError, "too many special tokens (exceeds PTOK_MAX_SPECIAL_TOKENS)");
    return -1;
  }
  ptok_special_def_t *defs = NULL;
  if (n > 0U) {
    defs = (ptok_special_def_t *)malloc(n * sizeof(ptok_special_def_t));
    if (defs == NULL) {
      Py_DECREF(fast);
      PyErr_NoMemory();
      return -1;
    }
    PyObject **items = PySequence_Fast_ITEMS(fast);
    for (size_t i = 0U; i < n; i++) {
      const char *tstr = NULL;
      unsigned long tid_ul = 0UL;
      if (!PyArg_ParseTuple(items[i], "sk", &tstr, &tid_ul) || tid_ul > 2097152UL) {
        if (!PyErr_Occurred()) {
          PyErr_SetString(PyExc_ValueError, "special token ID out of range");
        }
        free(defs);
        Py_DECREF(fast);
        return -1;
      }
      defs[i].token_str = tstr;
      defs[i].token_id = (uint32_t)tid_ul;
    }
  }
  *out_fast_seq = fast;
  *out_defs = defs;
  *out_n_defs = n;
  return 0;
}

static PyObject *PyPulsetok_from_tiktoken_file(PyTypeObject *type, PyObject *args) {
  const char *preset_name = NULL;
  const char *tiktoken_path = NULL;
  PyObject *custom_specs_obj = Py_None;
  if (!PyArg_ParseTuple(args, "ss|O", &preset_name, &tiktoken_path, &custom_specs_obj)) {
    return NULL;
  }
  ptok_profile_t prof = PTOK_PROFILE_CL100K;
  const ptok_special_def_t *specs = NULL;
  size_t n_specs = 0U;
  if (ptok_preset_lookup(preset_name, &prof, &specs, &n_specs) != PTOK_OK) {
    PyErr_Format(PyExc_ValueError, "unknown tiktoken preset: %s", preset_name);
    return NULL;
  }
  PyObject *fast_seq = NULL;
  ptok_special_def_t *custom_defs = NULL;
  size_t n_custom = 0U;
  if (custom_specs_obj != Py_None) {
    if (parse_custom_specials_seq(custom_specs_obj, &fast_seq, &custom_defs, &n_custom) < 0) {
      return NULL;
    }
    specs = custom_defs;
    n_specs = n_custom;
  }

  PyPulsetokObject *obj = (PyPulsetokObject *)type->tp_alloc(type, 0);
  if (obj == NULL) {
    free(custom_defs);
    Py_XDECREF(fast_seq);
    return NULL;
  }
  obj->owner_pid = ptok_getpid();
  ptok_status_t st = ptok_vocab_load_tiktoken_file(tiktoken_path, prof, specs, n_specs, &obj->vocab);
  free(custom_defs);
  Py_XDECREF(fast_seq);
  if (st != PTOK_OK) {
    Py_DECREF(obj);
    PyErr_Format(PyExc_ValueError, "ptok_vocab_load_tiktoken_file failed (status=%d)", (int)st);
    return NULL;
  }
  st = ptok_encoder_create(obj->vocab, &obj->enc);
  if (st != PTOK_OK) {
    Py_DECREF(obj);
    return PyErr_NoMemory();
  }
  return (PyObject *)obj;
}

static PyObject *PyPulsetok_from_tiktoken_mem(PyTypeObject *type, PyObject *args) {
  const char *preset_name = NULL;
  Py_buffer data_view;
  PyObject *custom_specs_obj = Py_None;
  if (!PyArg_ParseTuple(args, "sy*|O", &preset_name, &data_view, &custom_specs_obj)) {
    return NULL;
  }
  ptok_profile_t prof = PTOK_PROFILE_CL100K;
  const ptok_special_def_t *specs = NULL;
  size_t n_specs = 0U;
  if (ptok_preset_lookup(preset_name, &prof, &specs, &n_specs) != PTOK_OK) {
    PyBuffer_Release(&data_view);
    PyErr_Format(PyExc_ValueError, "unknown tiktoken preset: %s", preset_name);
    return NULL;
  }
  PyObject *fast_seq = NULL;
  ptok_special_def_t *custom_defs = NULL;
  size_t n_custom = 0U;
  if (custom_specs_obj != Py_None) {
    if (parse_custom_specials_seq(custom_specs_obj, &fast_seq, &custom_defs, &n_custom) < 0) {
      PyBuffer_Release(&data_view);
      return NULL;
    }
    specs = custom_defs;
    n_specs = n_custom;
  }

  PyPulsetokObject *obj = (PyPulsetokObject *)type->tp_alloc(type, 0);
  if (obj == NULL) {
    free(custom_defs);
    Py_XDECREF(fast_seq);
    PyBuffer_Release(&data_view);
    return NULL;
  }
  obj->owner_pid = ptok_getpid();
  ptok_status_t st = ptok_vocab_load_tiktoken_mem(
    (const uint8_t *)data_view.buf, (size_t)data_view.len, prof, specs, n_specs, &obj->vocab);
  free(custom_defs);
  Py_XDECREF(fast_seq);
  PyBuffer_Release(&data_view);
  if (st != PTOK_OK) {
    Py_DECREF(obj);
    PyErr_Format(PyExc_ValueError, "ptok_vocab_load_tiktoken_mem failed (status=%d)", (int)st);
    return NULL;
  }
  st = ptok_encoder_create(obj->vocab, &obj->enc);
  if (st != PTOK_OK) {
    Py_DECREF(obj);
    return PyErr_NoMemory();
  }
  return (PyObject *)obj;
}

static PyObject *PyPulsetok_save_ptok(PyPulsetokObject *self, PyObject *arg) {
  sync_py_encoder_after_fork(self);
  if (self->vocab == NULL) {
    PyErr_SetString(PyExc_RuntimeError, "Encoder is uninitialized");
    return NULL;
  }
  if (enter_py_call(self) < 0) {
    return NULL;
  }
  const char *out_path = PyUnicode_AsUTF8(arg);
  if (out_path == NULL) {
    leave_py_call(self);
    return NULL;
  }
  ptok_status_t st = ptok_vocab_save_image_file(self->vocab, out_path);
  leave_py_call(self);
  if (st != PTOK_OK) {
    PyErr_Format(PyExc_OSError, "ptok_vocab_save_image_file failed (status=%d)", (int)st);
    return NULL;
  }
  Py_RETURN_NONE;
}

static PyObject *PyPulsetok_to_ptok_bytes(PyPulsetokObject *self, PyObject *Py_UNUSED(ignored)) {
  sync_py_encoder_after_fork(self);
  if (self->vocab == NULL) {
    PyErr_SetString(PyExc_RuntimeError, "Encoder is uninitialized");
    return NULL;
  }
  if (enter_py_call(self) < 0) {
    return NULL;
  }
  uint8_t *img = NULL;
  size_t img_len = 0U;
  ptok_status_t st = ptok_vocab_save_image_mem(self->vocab, &img, &img_len);
  if (st == PTOK_ERR_OOM) {
    leave_py_call(self);
    return PyErr_NoMemory();
  }
  if (st != PTOK_OK) {
    leave_py_call(self);
    PyErr_Format(PyExc_RuntimeError, "ptok_vocab_save_image_mem failed (status=%d)", (int)st);
    return NULL;
  }
  PyObject *res = PyBytes_FromStringAndSize((const char *)img, (Py_ssize_t)img_len);
  free(img);
  leave_py_call(self);
  return res;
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
  size_t need_cap = estimate_token_cap_for_vocab(self->vocab, n_bytes);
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
    if (st == PTOK_ERR_BUFFER_TOO_SMALL && out_len <= ((size_t)-1) / sizeof(uint32_t)) {
      if (ensure_tok_buf(self, out_len) < 0) {
        self->enc_busy = 0;
        self->tok_buf_busy = 0;
        leave_py_call(self);
        return NULL;
      }
      st = ptok_encode_ordinary_reuse(
        self->enc, (const uint8_t *)s, n_bytes, self->tok_buf, self->tok_cap, &out_len);
    }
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

  /* Re-entrant fallback */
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
  if (st == PTOK_ERR_BUFFER_TOO_SMALL && out_len <= ((size_t)-1) / sizeof(uint32_t)) {
    uint32_t *grown = (uint32_t *)realloc(local_buf, out_len * sizeof(uint32_t));
    if (grown == NULL) {
      leave_py_call(self);
      free(local_buf);
      return PyErr_NoMemory();
    }
    local_buf = grown;
    need_cap = out_len;
    st = ptok_encode_ordinary(
      self->vocab, (const uint8_t *)s, n_bytes, local_buf, need_cap, &out_len);
  }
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

static int parse_bitset_opts_args(
  int mode_int,
  PyObject *allowed_obj,
  PyObject *disallowed_obj,
  int use_custom_disallowed,
  ptok_special_bitset_opts_t *out_opts
) {
  if (mode_int < 0 || mode_int > 3) {
    PyErr_SetString(PyExc_ValueError, "invalid special_mode");
    return -1;
  }
  memset(out_opts, 0, sizeof(*out_opts));
  out_opts->special_mode = (ptok_special_mode_t)mode_int;
  out_opts->use_custom_disallowed = (use_custom_disallowed != 0);

  if (allowed_obj != NULL && allowed_obj != Py_None) {
    if (!PyBytes_CheckExact(allowed_obj)) {
      PyErr_SetString(PyExc_TypeError, "allowed_bytes must be bytes or None");
      return -1;
    }
    Py_ssize_t alen = PyBytes_GET_SIZE(allowed_obj);
    size_t copy_len = (size_t)alen <= sizeof(out_opts->allowed_words)
      ? (size_t)alen
      : sizeof(out_opts->allowed_words);
    if (copy_len > 0U) {
      memcpy(out_opts->allowed_words, PyBytes_AS_STRING(allowed_obj), copy_len);
    }
  }
  if (disallowed_obj != NULL && disallowed_obj != Py_None) {
    if (!PyBytes_CheckExact(disallowed_obj)) {
      PyErr_SetString(PyExc_TypeError, "disallowed_bytes must be bytes or None");
      return -1;
    }
    Py_ssize_t dlen = PyBytes_GET_SIZE(disallowed_obj);
    size_t copy_len = (size_t)dlen <= sizeof(out_opts->disallowed_words)
      ? (size_t)dlen
      : sizeof(out_opts->disallowed_words);
    if (copy_len > 0U) {
      memcpy(out_opts->disallowed_words, PyBytes_AS_STRING(disallowed_obj), copy_len);
    }
  }
  return 0;
}

/* Output mode: `0 = list[int]`, `1 = raw u32 bytes`, `2 = count (int)`.
   On `PTOK_ERR_DISALLOWED_SPECIAL`, returns 1-tuple `(err_byte_offset,)`. */
static PyObject *encode_bitset_common(PyPulsetokObject *self, PyObject *args, int out_mode) {
  sync_py_encoder_after_fork(self);
  if (self->vocab == NULL || self->enc == NULL) {
    PyErr_SetString(PyExc_RuntimeError, "Encoder is uninitialized");
    return NULL;
  }
  if (enter_py_call(self) < 0) {
    return NULL;
  }
  PyObject *text_obj = NULL;
  int mode_int = 0;
  PyObject *allowed_obj = Py_None;
  PyObject *disallowed_obj = Py_None;
  int use_custom_dis = 0;
  if (!PyArg_ParseTuple(
        args, "Oi|OOp", &text_obj, &mode_int, &allowed_obj, &disallowed_obj, &use_custom_dis)) {
    leave_py_call(self);
    return NULL;
  }
  ptok_special_bitset_opts_t bopts;
  if (parse_bitset_opts_args(mode_int, allowed_obj, disallowed_obj, use_custom_dis, &bopts) < 0) {
    leave_py_call(self);
    return NULL;
  }
  Py_ssize_t slen = 0;
  const char *s = PyUnicode_AsUTF8AndSize(text_obj, &slen);
  if (s == NULL) {
    leave_py_call(self);
    return NULL;
  }
  size_t n_bytes = (size_t)slen;
  size_t need_cap = estimate_token_cap_for_vocab(self->vocab, n_bytes);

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
    if (self->enc_clear_pending) {
      ptok_encoder_clear_cache(self->enc);
      self->enc_clear_pending = 0;
    }
    size_t out_len = 0U;
    size_t err_off = 0U;
    ptok_status_t st = ptok_encode_bitset_reuse(
      self->enc, (const uint8_t *)s, n_bytes, &bopts,
      self->tok_buf, self->tok_cap, &out_len, &err_off);
    if (st == PTOK_ERR_BUFFER_TOO_SMALL && out_len <= ((size_t)-1) / sizeof(uint32_t)) {
      if (ensure_tok_buf(self, out_len) < 0) {
        self->enc_busy = 0;
        self->tok_buf_busy = 0;
        leave_py_call(self);
        return NULL;
      }
      st = ptok_encode_bitset_reuse(
        self->enc, (const uint8_t *)s, n_bytes, &bopts,
        self->tok_buf, self->tok_cap, &out_len, &err_off);
    }
    if (self->enc_clear_pending) {
      ptok_encoder_clear_cache(self->enc);
      self->enc_clear_pending = 0;
    }
    self->enc_busy = 0;
    if (st == PTOK_ERR_DISALLOWED_SPECIAL) {
      self->tok_buf_busy = 0;
      leave_py_call(self);
      return Py_BuildValue("(n)", (Py_ssize_t)err_off);
    }
    if (st != PTOK_OK) {
      self->tok_buf_busy = 0;
      leave_py_call(self);
      PyErr_Format(PyExc_RuntimeError, "ptok_encode_bitset_reuse failed (%d)", (int)st);
      return NULL;
    }
    PyObject *ret = NULL;
    if (out_mode == 0) {
      ret = build_pylist_from_toks(self, self->tok_buf, out_len);
    } else if (out_mode == 1) {
      if (out_len > (size_t)PY_SSIZE_T_MAX / sizeof(uint32_t)) {
        PyErr_NoMemory();
      } else {
        ret = PyBytes_FromStringAndSize(
          (const char *)self->tok_buf, (Py_ssize_t)(out_len * sizeof(uint32_t)));
      }
    } else {
      ret = PyLong_FromSize_t(out_len);
    }
    self->tok_buf_busy = 0;
    leave_py_call(self);
    return ret;
  }

  /* Re-entrant fallback */
  if (need_cap > ((size_t)-1) / sizeof(uint32_t)) {
    leave_py_call(self);
    return PyErr_NoMemory();
  }
  uint32_t *local_buf = (uint32_t *)malloc(need_cap * sizeof(uint32_t));
  if (local_buf == NULL) {
    leave_py_call(self);
    return PyErr_NoMemory();
  }
  size_t out_len = 0U;
  size_t err_off = 0U;
  ptok_status_t st = ptok_encode_bitset(
    self->vocab, (const uint8_t *)s, n_bytes, &bopts,
    local_buf, need_cap, &out_len, &err_off);
  if (st == PTOK_ERR_BUFFER_TOO_SMALL && out_len <= ((size_t)-1) / sizeof(uint32_t)) {
    uint32_t *grown = (uint32_t *)realloc(local_buf, out_len * sizeof(uint32_t));
    if (grown == NULL) {
      leave_py_call(self);
      free(local_buf);
      return PyErr_NoMemory();
    }
    local_buf = grown;
    need_cap = out_len;
    st = ptok_encode_bitset(
      self->vocab, (const uint8_t *)s, n_bytes, &bopts,
      local_buf, need_cap, &out_len, &err_off);
  }
  if (st == PTOK_ERR_DISALLOWED_SPECIAL) {
    leave_py_call(self);
    free(local_buf);
    return Py_BuildValue("(n)", (Py_ssize_t)err_off);
  }
  if (st != PTOK_OK) {
    leave_py_call(self);
    free(local_buf);
    PyErr_Format(PyExc_RuntimeError, "ptok_encode_bitset failed (%d)", (int)st);
    return NULL;
  }
  PyObject *ret = NULL;
  if (out_mode == 0) {
    ret = build_pylist_from_toks(self, local_buf, out_len);
  } else if (out_mode == 1) {
    if (out_len > (size_t)PY_SSIZE_T_MAX / sizeof(uint32_t)) {
      PyErr_NoMemory();
    } else {
      ret = PyBytes_FromStringAndSize(
        (const char *)local_buf, (Py_ssize_t)(out_len * sizeof(uint32_t)));
    }
  } else {
    ret = PyLong_FromSize_t(out_len);
  }
  leave_py_call(self);
  free(local_buf);
  return ret;
}

static PyObject *PyPulsetok_encode_bitset(PyPulsetokObject *self, PyObject *args) {
  return encode_bitset_common(self, args, 0);
}

static PyObject *PyPulsetok_encode_to_u32_bytes(PyPulsetokObject *self, PyObject *args) {
  return encode_bitset_common(self, args, 1);
}

static PyObject *PyPulsetok_count_bitset(PyPulsetokObject *self, PyObject *args) {
  return encode_bitset_common(self, args, 2);
}

/* Multi-threaded GIL-free C11 batch encoder across `list[str]` */
typedef struct {
  const uint8_t *ptr;
  size_t len;
  uint32_t *out_toks;
  size_t n_toks;
  size_t err_off;
  ptok_status_t status;
} py_batch_doc_t;

typedef struct {
  const ptok_vocab_t *vocab;
  int cache_bytes_set;
  size_t cache_bytes;
  const ptok_special_bitset_opts_t *opts;
  bool ordinary_only;
  bool count_only;
  py_batch_doc_t *docs;
  uint32_t n_docs;
  ptok_atomic_u32 next_doc;
  ptok_atomic_u32 aborted;
} py_batch_ctx_t;

static void *py_batch_worker_main(void *arg) {
  py_batch_ctx_t *ctx = (py_batch_ctx_t *)arg;
  ptok_encoder_t *enc = NULL;
  if (ptok_encoder_create(ctx->vocab, &enc) != PTOK_OK ||
      (ctx->cache_bytes_set && ptok_encoder_set_cache_bytes(enc, ctx->cache_bytes) != PTOK_OK)) {
    ptok_encoder_free(enc);
    enc = NULL;
    uint32_t idx = ptok_atomic_u32_fetch_add(&ctx->next_doc, 1U);
    if (idx < ctx->n_docs) {
      ctx->docs[idx].status = PTOK_ERR_OOM;
    }
    ptok_atomic_u32_store_rel(&ctx->aborted, 1U);
    return NULL;
  }

  uint32_t *scratch = NULL;
  size_t scratch_cap = 0U;

  for (;;) {
    if (ptok_atomic_u32_load_acq(&ctx->aborted) != 0U) {
      break;
    }
    uint32_t idx = ptok_atomic_u32_fetch_add(&ctx->next_doc, 1U);
    if (idx >= ctx->n_docs) {
      break;
    }
    py_batch_doc_t *d = &ctx->docs[idx];
    size_t cap = estimate_token_cap_for_vocab(ctx->vocab, d->len);
    if (ctx->count_only) {
      if (cap > scratch_cap) {
        if (cap > ((size_t)-1) / sizeof(uint32_t)) {
          d->status = PTOK_ERR_OOM;
          ptok_atomic_u32_store_rel(&ctx->aborted, 1U);
          break;
        }
        uint32_t *nb = (uint32_t *)realloc(scratch, cap * sizeof(uint32_t));
        if (nb == NULL) {
          d->status = PTOK_ERR_OOM;
          ptok_atomic_u32_store_rel(&ctx->aborted, 1U);
          break;
        }
        scratch = nb;
        scratch_cap = cap;
      }
      size_t out_len = 0U;
      size_t err_off = 0U;
      ptok_status_t st = ctx->ordinary_only
        ? ptok_encode_ordinary_reuse(enc, d->ptr, d->len, NULL, 0U, &out_len)
        : ptok_encode_bitset_reuse(enc, d->ptr, d->len, ctx->opts, scratch, scratch_cap, &out_len, &err_off);
      if (st == PTOK_ERR_BUFFER_TOO_SMALL && ctx->ordinary_only) {
        st = PTOK_OK;
      } else if (st == PTOK_ERR_BUFFER_TOO_SMALL && out_len <= ((size_t)-1) / sizeof(uint32_t)) {
        uint32_t *nb = (uint32_t *)realloc(scratch, out_len * sizeof(uint32_t));
        if (nb == NULL) {
          d->status = PTOK_ERR_OOM;
          ptok_atomic_u32_store_rel(&ctx->aborted, 1U);
          break;
        }
        scratch = nb;
        scratch_cap = out_len;
        st = ptok_encode_bitset_reuse(enc, d->ptr, d->len, ctx->opts, scratch, scratch_cap, &out_len, &err_off);
      }
      d->n_toks = out_len;
      d->err_off = err_off;
      d->status = st;
      if (st != PTOK_OK) {
        ptok_atomic_u32_store_rel(&ctx->aborted, 1U);
      }
      continue;
    }

    if (cap > ((size_t)-1) / sizeof(uint32_t)) {
      d->status = PTOK_ERR_OOM;
      ptok_atomic_u32_store_rel(&ctx->aborted, 1U);
      break;
    }
    uint32_t *buf = (uint32_t *)malloc(cap * sizeof(uint32_t));
    if (buf == NULL) {
      d->status = PTOK_ERR_OOM;
      ptok_atomic_u32_store_rel(&ctx->aborted, 1U);
      break;
    }
    size_t out_len = 0U;
    size_t err_off = 0U;
    ptok_status_t st = ctx->ordinary_only
      ? ptok_encode_ordinary_reuse(enc, d->ptr, d->len, buf, cap, &out_len)
      : ptok_encode_bitset_reuse(enc, d->ptr, d->len, ctx->opts, buf, cap, &out_len, &err_off);
    if (st == PTOK_ERR_BUFFER_TOO_SMALL && out_len <= ((size_t)-1) / sizeof(uint32_t)) {
      uint32_t *nb = (uint32_t *)realloc(buf, out_len * sizeof(uint32_t));
      if (nb == NULL) {
        free(buf);
        d->status = PTOK_ERR_OOM;
        ptok_atomic_u32_store_rel(&ctx->aborted, 1U);
        break;
      }
      buf = nb;
      cap = out_len;
      st = ctx->ordinary_only
        ? ptok_encode_ordinary_reuse(enc, d->ptr, d->len, buf, cap, &out_len)
        : ptok_encode_bitset_reuse(enc, d->ptr, d->len, ctx->opts, buf, cap, &out_len, &err_off);
    }
    if (st != PTOK_OK) {
      free(buf);
      d->err_off = err_off;
      d->status = st;
      ptok_atomic_u32_store_rel(&ctx->aborted, 1U);
      continue;
    }
    d->out_toks = buf;
    d->n_toks = out_len;
    d->status = PTOK_OK;
  }

  free(scratch);
  ptok_encoder_free(enc);
  return NULL;
}

static PyObject *PyPulsetok_encode_batch_c(PyPulsetokObject *self, PyObject *args) {
  sync_py_encoder_after_fork(self);
  if (self->vocab == NULL) {
    PyErr_SetString(PyExc_RuntimeError, "Encoder is uninitialized");
    return NULL;
  }
  if (enter_py_call(self) < 0) {
    return NULL;
  }
  PyObject *texts_obj = NULL;
  Py_ssize_t num_threads = 8;
  int mode_int = 3;
  PyObject *allowed_obj = Py_None;
  PyObject *disallowed_obj = Py_None;
  int use_custom_dis = 0;
  int count_only = 0;
  if (!PyArg_ParseTuple(
        args, "Oni|OOpp",
        &texts_obj, &num_threads, &mode_int,
        &allowed_obj, &disallowed_obj, &use_custom_dis, &count_only)) {
    leave_py_call(self);
    return NULL;
  }
  ptok_special_bitset_opts_t bopts;
  if (parse_bitset_opts_args(mode_int, allowed_obj, disallowed_obj, use_custom_dis, &bopts) < 0) {
    leave_py_call(self);
    return NULL;
  }
  /* Always snapshot into an immutable `tuple` (`PySequence_Tuple`) so concurrent Python threads
     mutating a `list` while the GIL is released in `Py_BEGIN_ALLOW_THREADS` cannot free strings! */
  PyObject *snap_tup = PySequence_Tuple(texts_obj);
  if (snap_tup == NULL) {
    leave_py_call(self);
    return NULL;
  }
  size_t n_docs = (size_t)PyTuple_GET_SIZE(snap_tup);
  if (n_docs == 0U) {
    Py_DECREF(snap_tup);
    leave_py_call(self);
    return PyList_New(0);
  }
  if (n_docs > 0x7FFFFFFFU) {
    Py_DECREF(snap_tup);
    leave_py_call(self);
    return PyErr_NoMemory();
  }

  py_batch_doc_t *docs = (py_batch_doc_t *)calloc(n_docs, sizeof(py_batch_doc_t));
  if (docs == NULL) {
    Py_DECREF(snap_tup);
    leave_py_call(self);
    return PyErr_NoMemory();
  }
  for (size_t i = 0U; i < n_docs; i++) {
    Py_ssize_t slen = 0;
    const char *sp = PyUnicode_AsUTF8AndSize(PyTuple_GET_ITEM(snap_tup, (Py_ssize_t)i), &slen);
    if (sp == NULL) {
      free(docs);
      Py_DECREF(snap_tup);
      leave_py_call(self);
      return NULL;
    }
    docs[i].ptr = (const uint8_t *)sp;
    docs[i].len = (size_t)slen;
    docs[i].status = PTOK_OK;
  }

  size_t nth = num_threads <= 0 ? ptok_online_cpus() : (size_t)num_threads;
  if (nth > PTOK_PY_MAX_BATCH_THREADS) nth = PTOK_PY_MAX_BATCH_THREADS;
  if (nth > n_docs) nth = n_docs;
  if (nth == 0U) nth = 1U;

  py_batch_ctx_t ctx;
  memset(&ctx, 0, sizeof(ctx));
  ctx.vocab = self->vocab;
  ctx.cache_bytes_set = self->cache_bytes_set;
  ctx.cache_bytes = self->cache_bytes;
  ctx.opts = &bopts;
  ctx.ordinary_only = (bopts.special_mode == PTOK_SPECIAL_IGNORE_ALL);
  ctx.count_only = (count_only != 0);
  ctx.docs = docs;
  ctx.n_docs = (uint32_t)n_docs;
  ptok_atomic_u32_init(&ctx.next_doc, 0U);
  ptok_atomic_u32_init(&ctx.aborted, 0U);

  Py_BEGIN_ALLOW_THREADS
  if (nth <= 1U) {
    (void)py_batch_worker_main(&ctx);
  } else {
    ptok_thread_t tids[PTOK_PY_MAX_BATCH_THREADS];
    bool spawned[PTOK_PY_MAX_BATCH_THREADS];
    memset(spawned, 0, sizeof(spawned));
    for (size_t w = 1U; w < nth; w++) {
      if (ptok_thread_create(&tids[w], py_batch_worker_main, &ctx) == 0) {
        spawned[w] = true;
      }
    }
    (void)py_batch_worker_main(&ctx);
    for (size_t w = 1U; w < nth; w++) {
      if (spawned[w]) {
        ptok_thread_join(tids[w]);
      }
    }
  }
  Py_END_ALLOW_THREADS

  Py_DECREF(snap_tup);

  /* Inspect first error in deterministic document index order `0 .. n_docs - 1` */
  for (size_t i = 0U; i < n_docs; i++) {
    if (docs[i].status != PTOK_OK) {
      ptok_status_t err_st = docs[i].status;
      size_t err_off = docs[i].err_off;
      for (size_t k = 0U; k < n_docs; k++) {
        free(docs[k].out_toks);
      }
      free(docs);
      leave_py_call(self);
      if (err_st == PTOK_ERR_DISALLOWED_SPECIAL) {
        return Py_BuildValue("(nn)", (Py_ssize_t)i, (Py_ssize_t)err_off);
      }
      if (err_st == PTOK_ERR_OOM) {
        return PyErr_NoMemory();
      }
      PyErr_Format(PyExc_RuntimeError, "pulsetok batch encode failed (%d)", (int)err_st);
      return NULL;
    }
  }

  PyObject *out_list = PyList_New((Py_ssize_t)n_docs);
  if (out_list == NULL) {
    for (size_t k = 0U; k < n_docs; k++) free(docs[k].out_toks);
    free(docs);
    leave_py_call(self);
    return NULL;
  }

  for (size_t i = 0U; i < n_docs; i++) {
    PyObject *elem = count_only
      ? PyLong_FromSize_t(docs[i].n_toks)
      : build_pylist_from_toks(self, docs[i].out_toks, docs[i].n_toks);
    free(docs[i].out_toks);
    docs[i].out_toks = NULL;
    if (elem == NULL) {
      for (size_t k = i + 1U; k < n_docs; k++) free(docs[k].out_toks);
      free(docs);
      Py_DECREF(out_list);
      leave_py_call(self);
      return NULL;
    }
    PyList_SET_ITEM(out_list, (Py_ssize_t)i, elem);
  }
  free(docs);
  leave_py_call(self);
  return out_list;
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
  const ptok_vocab_t *v = self->vocab;
  size_t need_cap = estimate_token_cap_for_vocab(v, n_bytes);
  if (need_cap > ((size_t)-1) / sizeof(uint32_t)) {
    leave_py_call(self);
    return PyErr_NoMemory();
  }
  if (!self->par_enc_busy) {
    if (self->par_enc == NULL) {
      if (ptok_encoder_create(v, &self->par_enc) != PTOK_OK ||
          (self->cache_bytes_set && ptok_encoder_set_cache_bytes(self->par_enc, self->cache_bytes) != PTOK_OK)) {
        ptok_encoder_free(self->par_enc);
        self->par_enc = NULL;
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

static PyObject *PyPulsetok_set_cache_bytes(PyPulsetokObject *self, PyObject *arg) {
  sync_py_encoder_after_fork(self);
  size_t n = PyLong_AsSize_t(arg);
  if (n == (size_t)-1 && PyErr_Occurred()) {
    return NULL;
  }
  if (self->enc_busy || self->par_enc_busy) {
    PyErr_SetString(PyExc_RuntimeError, "the encoder is in use by another thread");
    return NULL;
  }
  ptok_encoder_t *encs[2] = {self->enc, self->par_enc};
  for (size_t i = 0U; i < 2U; i++) {
    if (encs[i] == NULL) {
      continue;
    }
    ptok_status_t st = ptok_encoder_set_cache_bytes(encs[i], n);
    if (st == PTOK_ERR_INVALID_ARG) {
      PyErr_SetString(PyExc_ValueError, "the cache size must be at most 1 GiB (1073741824 bytes)");
      return NULL;
    }
    if (st != PTOK_OK) {
      return PyErr_NoMemory();
    }
  }
  self->cache_bytes_set = 1;
  self->cache_bytes = n;
  Py_RETURN_NONE;
}

static PyObject *PyPulsetok_cache_bytes(PyPulsetokObject *self, PyObject *Py_UNUSED(ignored)) {
  return PyLong_FromSize_t(self->enc == NULL ? 0U : ptok_encoder_cache_bytes(self->enc));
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

static PyObject *PyPulsetok_encode_single_token(PyPulsetokObject *self, PyObject *arg) {
  sync_py_encoder_after_fork(self);
  if (self->vocab == NULL) {
    PyErr_SetString(PyExc_RuntimeError, "Encoder is uninitialized");
    return NULL;
  }
  if (enter_py_call(self) < 0) {
    return NULL;
  }
  const uint8_t *ptr = NULL;
  size_t len = 0U;
  if (PyUnicode_Check(arg)) {
    Py_ssize_t slen = 0;
    const char *sp = PyUnicode_AsUTF8AndSize(arg, &slen);
    if (sp == NULL) {
      leave_py_call(self);
      return NULL;
    }
    ptr = (const uint8_t *)sp;
    len = (size_t)slen;
  } else if (PyBytes_Check(arg)) {
    ptr = (const uint8_t *)PyBytes_AS_STRING(arg);
    len = (size_t)PyBytes_GET_SIZE(arg);
  } else {
    leave_py_call(self);
    PyErr_SetString(PyExc_TypeError, "encode_single_token expects str or bytes");
    return NULL;
  }

  uint32_t tid = 0U;
  ptok_status_t st = ptok_encode_single_token(self->vocab, ptr, len, &tid);
  leave_py_call(self);
  if (st != PTOK_OK) {
    PyErr_SetObject(PyExc_KeyError, arg);
    return NULL;
  }
  return PyLong_FromUnsignedLong((unsigned long)tid);
}

static PyObject *PyPulsetok_lookup_mergeable_token(PyPulsetokObject *self, PyObject *arg) {
  sync_py_encoder_after_fork(self);
  if (self->vocab == NULL) {
    PyErr_SetString(PyExc_RuntimeError, "Encoder is uninitialized");
    return NULL;
  }
  if (enter_py_call(self) < 0) {
    return NULL;
  }
  const uint8_t *ptr = NULL;
  size_t len = 0U;
  if (PyUnicode_Check(arg)) {
    Py_ssize_t slen = 0;
    const char *sp = PyUnicode_AsUTF8AndSize(arg, &slen);
    if (sp == NULL) {
      leave_py_call(self);
      return NULL;
    }
    ptr = (const uint8_t *)sp;
    len = (size_t)slen;
  } else if (PyBytes_Check(arg)) {
    ptr = (const uint8_t *)PyBytes_AS_STRING(arg);
    len = (size_t)PyBytes_GET_SIZE(arg);
  } else {
    leave_py_call(self);
    PyErr_SetString(PyExc_TypeError, "lookup_mergeable_token expects str or bytes");
    return NULL;
  }
  uint32_t tid = 0U;
  ptok_status_t st = ptok_encode_mergeable_token(self->vocab, ptr, len, &tid);
  leave_py_call(self);
  if (st != PTOK_OK) {
    Py_RETURN_NONE;
  }
  return PyLong_FromUnsignedLong((unsigned long)tid);
}

static PyObject *PyPulsetok_decode_single_token_bytes(PyPulsetokObject *self, PyObject *arg) {
  sync_py_encoder_after_fork(self);
  if (self->vocab == NULL) {
    PyErr_SetString(PyExc_RuntimeError, "Encoder is uninitialized");
    return NULL;
  }
  if (enter_py_call(self) < 0) {
    return NULL;
  }
  PyObject *idx_obj = PyNumber_Index(arg);
  if (idx_obj == NULL) {
    leave_py_call(self);
    return NULL;
  }
  unsigned long uv = PyLong_AsUnsignedLong(idx_obj);
  Py_DECREF(idx_obj);
  if (uv > 0xFFFFFFFFUL || (uv == (unsigned long)-1 && PyErr_Occurred())) {
    PyErr_Clear();
    PyErr_SetObject(PyExc_KeyError, arg);
    leave_py_call(self);
    return NULL;
  }
  const uint8_t *bptr = NULL;
  size_t blen = 0U;
  if (ptok_decode_single_token(self->vocab, (uint32_t)uv, &bptr, &blen) != PTOK_OK) {
    PyErr_SetObject(PyExc_KeyError, arg);
    leave_py_call(self);
    return NULL;
  }
  PyObject *res = PyBytes_FromStringAndSize((const char *)bptr, (Py_ssize_t)blen);
  leave_py_call(self);
  return res;
}

static PyObject *PyPulsetok_decode_tokens_bytes(PyPulsetokObject *self, PyObject *arg) {
  sync_py_encoder_after_fork(self);
  if (self->vocab == NULL) {
    PyErr_SetString(PyExc_RuntimeError, "Encoder is uninitialized");
    return NULL;
  }
  if (enter_py_call(self) < 0) {
    return NULL;
  }
  /* Snapshot into an immutable `tuple` (`PySequence_Tuple`) so `items[i].__index__()` cannot
     mutate or reallocate the sequence buffer during iteration. */
  PyObject *snap_tup = PySequence_Tuple(arg);
  if (snap_tup == NULL) {
    leave_py_call(self);
    return NULL;
  }
  Py_ssize_t n = PyTuple_GET_SIZE(snap_tup);
  PyObject *out = PyList_New(n);
  if (out == NULL) {
    Py_DECREF(snap_tup);
    leave_py_call(self);
    return NULL;
  }
  for (Py_ssize_t i = 0; i < n; i++) {
    PyObject *item = PyTuple_GET_ITEM(snap_tup, i);
    PyObject *idx_obj = PyNumber_Index(item);
    if (idx_obj == NULL) {
      Py_DECREF(out);
      Py_DECREF(snap_tup);
      leave_py_call(self);
      return NULL;
    }
    unsigned long uv = PyLong_AsUnsignedLong(idx_obj);
    Py_DECREF(idx_obj);
    if (uv > 0xFFFFFFFFUL || (uv == (unsigned long)-1 && PyErr_Occurred())) {
      PyErr_Clear();
      PyErr_SetObject(PyExc_KeyError, item);
      Py_DECREF(out);
      Py_DECREF(snap_tup);
      leave_py_call(self);
      return NULL;
    }
    const uint8_t *bptr = NULL;
    size_t blen = 0U;
    if (ptok_decode_single_token(self->vocab, (uint32_t)uv, &bptr, &blen) != PTOK_OK) {
      PyErr_SetObject(PyExc_KeyError, item);
      Py_DECREF(out);
      Py_DECREF(snap_tup);
      leave_py_call(self);
      return NULL;
    }
    PyObject *bobj = PyBytes_FromStringAndSize((const char *)bptr, (Py_ssize_t)blen);
    if (bobj == NULL) {
      Py_DECREF(out);
      Py_DECREF(snap_tup);
      leave_py_call(self);
      return NULL;
    }
    PyList_SET_ITEM(out, i, bobj);
  }
  Py_DECREF(snap_tup);
  leave_py_call(self);
  return out;
}

static PyObject *PyPulsetok_token_byte_values(PyPulsetokObject *self, PyObject *Py_UNUSED(ignored)) {
  sync_py_encoder_after_fork(self);
  if (self->vocab == NULL) {
    PyErr_SetString(PyExc_RuntimeError, "Encoder is uninitialized");
    return NULL;
  }
  if (enter_py_call(self) < 0) {
    return NULL;
  }
  uint32_t max_id = ptok_vocab_max_token_id(self->vocab);
  size_t n_specs = ptok_vocab_special_count(self->vocab);
  uint8_t *is_spec = (uint8_t *)calloc((size_t)max_id + 1U, 1U);
  if (is_spec == NULL) {
    leave_py_call(self);
    return PyErr_NoMemory();
  }
  for (size_t s = 0U; s < n_specs; s++) {
    uint32_t sid = 0U;
    bool sp_flag = false;
    if (ptok_vocab_special_info(self->vocab, s, NULL, NULL, &sid, &sp_flag) == PTOK_OK &&
        sp_flag && sid <= max_id) {
      is_spec[sid] = 1U;
    }
  }
  PyObject *out = PyList_New(0);
  if (out == NULL) {
    free(is_spec);
    leave_py_call(self);
    return NULL;
  }
  for (uint32_t tid = 0U; tid <= max_id; tid++) {
    if (is_spec[tid]) {
      continue;
    }
    const uint8_t *bptr = NULL;
    size_t blen = 0U;
    if (ptok_decode_single_token(self->vocab, tid, &bptr, &blen) == PTOK_OK) {
      PyObject *bobj = PyBytes_FromStringAndSize((const char *)bptr, (Py_ssize_t)blen);
      if (bobj == NULL) {
        free(is_spec);
        Py_DECREF(out);
        leave_py_call(self);
        return NULL;
      }
      int rc = PyList_Append(out, bobj);
      Py_DECREF(bobj);
      if (rc < 0) {
        free(is_spec);
        Py_DECREF(out);
        leave_py_call(self);
        return NULL;
      }
    }
  }
  free(is_spec);
  leave_py_call(self);
  return out;
}

static PyObject *PyPulsetok_special_tokens_list(PyPulsetokObject *self, PyObject *Py_UNUSED(ignored)) {
  sync_py_encoder_after_fork(self);
  if (self->vocab == NULL) {
    PyErr_SetString(PyExc_RuntimeError, "Encoder is uninitialized");
    return NULL;
  }
  if (enter_py_call(self) < 0) {
    return NULL;
  }
  size_t n = ptok_vocab_special_count(self->vocab);
  PyObject *out = PyList_New((Py_ssize_t)n);
  if (out == NULL) {
    leave_py_call(self);
    return NULL;
  }
  for (size_t i = 0U; i < n; i++) {
    const uint8_t *bptr = NULL;
    size_t blen = 0U;
    uint32_t tid = 0U;
    bool is_spec = true;
    const uint8_t *rptr = NULL;
    size_t rlen = 0U;
    if (ptok_vocab_special_info(self->vocab, i, &bptr, &blen, &tid, &is_spec) != PTOK_OK ||
        ptok_vocab_special_raw_key(self->vocab, i, &rptr, &rlen) != PTOK_OK) {
      Py_DECREF(out);
      leave_py_call(self);
      PyErr_SetString(PyExc_RuntimeError, "ptok_vocab_special_info failed");
      return NULL;
    }
    PyObject *tup = Py_BuildValue(
      "(y#kOy#)",
      (const char *)bptr, (Py_ssize_t)blen,
      (unsigned long)tid,
      is_spec ? Py_True : Py_False,
      (const char *)rptr, (Py_ssize_t)rlen);
    if (tup == NULL) {
      Py_DECREF(out);
      leave_py_call(self);
      return NULL;
    }
    PyList_SET_ITEM(out, (Py_ssize_t)i, tup);
  }
  leave_py_call(self);
  return out;
}

static PyObject *PyPulsetok_max_token_value(PyPulsetokObject *self, PyObject *Py_UNUSED(ignored)) {
  if (self->vocab == NULL) {
    PyErr_SetString(PyExc_RuntimeError, "Encoder is uninitialized");
    return NULL;
  }
  return PyLong_FromUnsignedLong((unsigned long)ptok_vocab_max_token_id(self->vocab));
}

static PyObject *PyPulsetok_mergeable_count(PyPulsetokObject *self, PyObject *Py_UNUSED(ignored)) {
  if (self->vocab == NULL) {
    PyErr_SetString(PyExc_RuntimeError, "Encoder is uninitialized");
    return NULL;
  }
  return PyLong_FromSize_t(ptok_vocab_mergeable_count(self->vocab));
}

static PyObject *PyPulsetok_assigned_count(PyPulsetokObject *self, PyObject *Py_UNUSED(ignored)) {
  if (self->vocab == NULL) {
    PyErr_SetString(PyExc_RuntimeError, "Encoder is uninitialized");
    return NULL;
  }
  return PyLong_FromSize_t(ptok_vocab_assigned_count(self->vocab));
}

static PyObject *PyPulsetok_model_kind(PyPulsetokObject *self, PyObject *Py_UNUSED(ignored)) {
  if (self->vocab == NULL) {
    PyErr_SetString(PyExc_RuntimeError, "Encoder is uninitialized");
    return NULL;
  }
  return PyLong_FromLong((long)ptok_vocab_model_kind(self->vocab));
}

static PyObject *PyPulsetok_profile(PyPulsetokObject *self, PyObject *Py_UNUSED(ignored)) {
  if (self->vocab == NULL) {
    PyErr_SetString(PyExc_RuntimeError, "Encoder is uninitialized");
    return NULL;
  }
  return PyLong_FromLong((long)ptok_vocab_profile(self->vocab));
}

static PyObject *PyPulsetok_is_byte_level(PyPulsetokObject *self, PyObject *Py_UNUSED(ignored)) {
  if (self->vocab == NULL) {
    PyErr_SetString(PyExc_RuntimeError, "Encoder is uninitialized");
    return NULL;
  }
  if (ptok_vocab_is_byte_level(self->vocab)) {
    Py_RETURN_TRUE;
  }
  Py_RETURN_FALSE;
}

static PyObject *PyPulsetok_post_processor_info(PyPulsetokObject *self, PyObject *Py_UNUSED(ignored)) {
  sync_py_encoder_after_fork(self);
  if (self->vocab == NULL) {
    PyErr_SetString(PyExc_RuntimeError, "Encoder is uninitialized");
    return NULL;
  }
  if (enter_py_call(self) < 0) {
    return NULL;
  }
  bool unsupported = false;
  const uint32_t *pre_ids = NULL;
  size_t n_pre = 0U;
  const uint32_t *suf_ids = NULL;
  size_t n_suf = 0U;
  if (ptok_vocab_post_processor(
        self->vocab, &unsupported, &pre_ids, &n_pre, &suf_ids, &n_suf) != PTOK_OK) {
    leave_py_call(self);
    PyErr_SetString(PyExc_RuntimeError, "ptok_vocab_post_processor failed");
    return NULL;
  }
  PyObject *pre_tup = PyTuple_New((Py_ssize_t)n_pre);
  if (pre_tup == NULL) {
    leave_py_call(self);
    return NULL;
  }
  for (size_t i = 0U; i < n_pre; i++) {
    PyObject *v = PyLong_FromUnsignedLong((unsigned long)pre_ids[i]);
    if (v == NULL) {
      Py_DECREF(pre_tup);
      leave_py_call(self);
      return NULL;
    }
    PyTuple_SET_ITEM(pre_tup, (Py_ssize_t)i, v);
  }
  PyObject *suf_tup = PyTuple_New((Py_ssize_t)n_suf);
  if (suf_tup == NULL) {
    Py_DECREF(pre_tup);
    leave_py_call(self);
    return NULL;
  }
  for (size_t i = 0U; i < n_suf; i++) {
    PyObject *v = PyLong_FromUnsignedLong((unsigned long)suf_ids[i]);
    if (v == NULL) {
      Py_DECREF(pre_tup);
      Py_DECREF(suf_tup);
      leave_py_call(self);
      return NULL;
    }
    PyTuple_SET_ITEM(suf_tup, (Py_ssize_t)i, v);
  }
  PyObject *unsup_obj = unsupported ? Py_True : Py_False;
  Py_INCREF(unsup_obj);
  PyObject *ret = PyTuple_Pack(3, unsup_obj, pre_tup, suf_tup);
  Py_DECREF(unsup_obj);
  Py_DECREF(pre_tup);
  Py_DECREF(suf_tup);
  leave_py_call(self);
  return ret;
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

  size_t exact_len = 0U;
  ptok_status_t st;
  const size_t scratch_limit = 1024U * 1024U;
  if (use_shared_byte_buf && !decode_text_mode && n_toks >= 64U &&
      n_toks <= (scratch_limit - 64U) / 8U) {
    size_t guess_cap = n_toks * 8U + 64U;
    if (ensure_byte_buf(self, guess_cap) == 0) {
      st = dec_fn(self->vocab, toks, n_toks, self->byte_buf, self->byte_cap, &exact_len);
      if (st == PTOK_OK) {
        return PyBytes_FromStringAndSize((const char *)self->byte_buf, (Py_ssize_t)exact_len);
      }
    } else {
      /* Scratch is optional. A smaller exact allocation may still succeed. */
      PyErr_Clear();
      st = dec_fn(self->vocab, toks, n_toks, NULL, 0U, &exact_len);
    }
  } else {
    st = dec_fn(self->vocab, toks, n_toks, NULL, 0U, &exact_len);
  }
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
      unsigned long value = PyLong_AsUnsignedLong(it);
      if (value > UINT32_MAX || (value == (unsigned long)-1 && PyErr_Occurred())) {
        if (!PyErr_Occurred()) {
          PyErr_SetString(PyExc_KeyError, "token ID out of uint32 range");
        }
        self->tok_buf_busy = 0;
        leave_py_call(self);
        return NULL;
      }
      dst_toks[i] = (uint32_t)value;
    }
    if (all_exact_long) {
      PyObject *res = decode_toks_to_pybytes(self, dst_toks, n_toks, 1, decode_text_mode);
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
  {"from_tiktoken_file", (PyCFunction)PyPulsetok_from_tiktoken_file, METH_VARARGS | METH_CLASS, "Load Encoder from .tiktoken file and preset."},
  {"from_tiktoken_mem", (PyCFunction)PyPulsetok_from_tiktoken_mem, METH_VARARGS | METH_CLASS, "Load Encoder from .tiktoken bytes and preset."},
  {"from_ptok_bytes", (PyCFunction)PyPulsetok_from_ptok_bytes, METH_O | METH_CLASS, "Load Encoder from an in-memory PTOK image (copied)."},
  {"save_ptok", (PyCFunction)PyPulsetok_save_ptok, METH_O, "Serialize compiled PTOK binary image to disk."},
  {"to_ptok_bytes", (PyCFunction)PyPulsetok_to_ptok_bytes, METH_NOARGS, "Serialize compiled PTOK binary image to Python bytes."},
  {"encode_ordinary", (PyCFunction)PyPulsetok_encode_ordinary, METH_O, "Encode text ignoring special tokens (warm cache)."},
  {"encode_ordinary_cold", (PyCFunction)PyPulsetok_encode_ordinary_cold, METH_O, "Clear piece cache and encode text ignoring special tokens."},
  {"encode_ordinary_parallel", (PyCFunction)PyPulsetok_encode_ordinary_parallel, METH_VARARGS, "Multi-threaded ordinary encode using verified newline/space boundaries."},
  {"encode_bitset", (PyCFunction)PyPulsetok_encode_bitset, METH_VARARGS, "Encode text with 2,048-bit special-token allow/disallow bitsets."},
  {"encode_to_u32_bytes", (PyCFunction)PyPulsetok_encode_to_u32_bytes, METH_VARARGS, "Encode text with bitset special policy directly to raw uint32 bytes."},
  {"count_bitset", (PyCFunction)PyPulsetok_count_bitset, METH_VARARGS, "Count tokens with bitset special policy."},
  {"encode_batch_c", (PyCFunction)PyPulsetok_encode_batch_c, METH_VARARGS, "Multi-threaded GIL-free C11 batch encode/count across list[str]."},
  {"encode_to_buffer", (PyCFunction)PyPulsetok_encode_to_buffer, METH_O, "Encode text into reusable C u32 buffer (warm cache)."},
  {"encode_to_buffer_cold", (PyCFunction)PyPulsetok_encode_to_buffer_cold, METH_O, "Clear piece cache and encode text into reusable C u32 buffer."},
  {"encode_to_buffer_parallel", (PyCFunction)PyPulsetok_encode_to_buffer_parallel, METH_VARARGS, "Multi-threaded ordinary encode using a call-private C u32 buffer; returns token count (int)."},
  {"encode_single_token", (PyCFunction)PyPulsetok_encode_single_token, METH_O, "Look up exact single token ID for str or bytes."},
  {"lookup_mergeable_token", (PyCFunction)PyPulsetok_lookup_mergeable_token, METH_O, "Look up mergeable model.vocab token ID for str or bytes, or None."},
  {"decode_single_token_bytes", (PyCFunction)PyPulsetok_decode_single_token_bytes, METH_O, "Return exact raw bytes for a single token ID."},
  {"decode_tokens_bytes", (PyCFunction)PyPulsetok_decode_tokens_bytes, METH_O, "Return list[bytes] for a sequence of token IDs."},
  {"token_byte_values", (PyCFunction)PyPulsetok_token_byte_values, METH_NOARGS, "Return list[bytes] for all mergeable tokens."},
  {"special_tokens_list", (PyCFunction)PyPulsetok_special_tokens_list, METH_NOARGS, "Return list[(match_bytes, id, is_special, raw_key_bytes)] in bitset index order."},
  {"max_token_value", (PyCFunction)PyPulsetok_max_token_value, METH_NOARGS, "Return maximum assigned token ID."},
  {"mergeable_count", (PyCFunction)PyPulsetok_mergeable_count, METH_NOARGS, "Return mergeable vocabulary token count."},
  {"assigned_count", (PyCFunction)PyPulsetok_assigned_count, METH_NOARGS, "Return total distinct assigned token ID count."},
  {"model_kind", (PyCFunction)PyPulsetok_model_kind, METH_NOARGS, "Return model kind enum value."},
  {"profile", (PyCFunction)PyPulsetok_profile, METH_NOARGS, "Return pre-tokenizer profile enum value."},
  {"is_byte_level", (PyCFunction)PyPulsetok_is_byte_level, METH_NOARGS, "Return whether vocabulary uses ByteLevel byte mapping."},
  {"post_processor_info", (PyCFunction)PyPulsetok_post_processor_info, METH_NOARGS, "Return (unsupported, prefix_ids, suffix_ids) post-processor tuple."},
  {"clear_cache", (PyCFunction)PyPulsetok_clear_cache, METH_NOARGS, "Clear per-encoder piece memoization cache."},
  {"set_cache_bytes", (PyCFunction)PyPulsetok_set_cache_bytes, METH_O, "Resize the piece cache (bytes; 0 = off) and empty it."},
  {"cache_bytes", (PyCFunction)PyPulsetok_cache_bytes, METH_NOARGS, "Return the piece cache size in bytes (0 = off)."},
  {"decode_bytes", (PyCFunction)PyPulsetok_decode_bytes, METH_O, "Decode token IDs to exact raw bytes."},
  {"decode_text_bytes", (PyCFunction)PyPulsetok_decode_text_bytes, METH_O, "Decode token IDs including Metaspace/WordPiece/ByteFallback restoration."},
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
  "Formally verified zero-dependency C11 CPython extension for pulsetok",
  -1,
  NULL, NULL, NULL, NULL, NULL
};

PyMODINIT_FUNC PyInit__pulsetok_pyext(void) {
#ifndef _WIN32
  (void)pthread_once(&g_atfork_once, ptok_py_register_atfork);
#endif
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
