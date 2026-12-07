#define PY_SSIZE_T_CLEAN
#include <Python.h>
#include <limits.h>
#include <stdint.h>
#include <stdlib.h>

#include "pulsetok.h"

typedef struct {
  PyObject_HEAD
  ptok_vocab_t *vocab;
  ptok_encoder_t *enc;
  uint32_t *tok_buf;
  size_t tok_cap;
  uint8_t *byte_buf;
  size_t byte_cap;
  size_t in_flight_parallel;
} PyPulsetokObject;

static void PyPulsetok_dealloc(PyPulsetokObject *self) {
  free(self->byte_buf);
  free(self->tok_buf);
  ptok_encoder_free(self->enc);
  ptok_vocab_free(self->vocab);
  Py_TYPE(self)->tp_free((PyObject *)self);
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
  if (self->in_flight_parallel > 0U) {
    PyErr_SetString(PyExc_RuntimeError, "cannot re-initialize Encoder while parallel encode is running");
    return -1;
  }
  ptok_vocab_free(self->vocab);
  ptok_encoder_free(self->enc);
  self->vocab = NULL;
  self->enc = NULL;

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
  Py_ssize_t slen = 0;
  const char *s = PyUnicode_AsUTF8AndSize(arg, &slen);
  if (s == NULL) {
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
  if (ensure_tok_buf(self, need_cap) < 0) {
    return NULL;
  }
  if (clear_first) {
    ptok_encoder_clear_cache(self->enc);
  }
  size_t out_len = 0U;
  ptok_status_t st = ptok_encode_ordinary_reuse(
    self->enc, (const uint8_t *)s, n_bytes, self->tok_buf, self->tok_cap, &out_len);
  if (st != PTOK_OK) {
    PyErr_Format(PyExc_RuntimeError, "ptok_encode_ordinary_reuse failed (%d)", (int)st);
    return NULL;
  }
  if (!return_list) {
    return PyLong_FromSize_t(out_len);
  }
  PyObject *lst = PyList_New((Py_ssize_t)out_len);
  if (lst == NULL) {
    return NULL;
  }
  const uint32_t *toks = self->tok_buf;
  for (size_t i = 0U; i < out_len; i++) {
    PyObject *item = PyLong_FromUnsignedLong((unsigned long)toks[i]);
    if (item == NULL) {
      Py_DECREF(lst);
      return NULL;
    }
    PyList_SET_ITEM(lst, (Py_ssize_t)i, item);
  }
  return lst;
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
  PyObject *text_obj = NULL;
  Py_ssize_t n_threads = 0;
  if (!PyArg_ParseTuple(args, "O|n", &text_obj, &n_threads)) {
    return NULL;
  }
  if (n_threads < 0) {
    PyErr_SetString(PyExc_ValueError, "n_threads must be >= 0");
    return NULL;
  }
  Py_ssize_t slen = 0;
  const char *s = PyUnicode_AsUTF8AndSize(text_obj, &slen);
  if (s == NULL) {
    return NULL;
  }
  size_t n_bytes = (size_t)slen;
  size_t need_cap = n_bytes + 64U;
  const ptok_vocab_t *v = self->vocab;
  if (v == NULL) {
    PyErr_SetString(PyExc_RuntimeError, "Encoder is uninitialized");
    return NULL;
  }
  if (ptok_vocab_profile(v) == PTOK_PROFILE_METASPACE_SPLIT ||
      ptok_vocab_profile(v) == PTOK_PROFILE_METASPACE_NOSPLIT) {
    if (n_bytes <= (((size_t)-1) - 64U) / 3U) {
      need_cap = n_bytes * 3U + 64U;
    }
  }
  if (need_cap > ((size_t)-1) / sizeof(uint32_t)) {
    return PyErr_NoMemory();
  }
  /* Allocate a call-private token buffer and pin `text_obj` + `self->in_flight_parallel`
     so concurrent Python threads calling `encode_ordinary_parallel` on the same `Encoder`
     never race on `self->tok_buf` or `self->vocab`! */
  uint32_t *local_buf = (uint32_t *)malloc(need_cap * sizeof(uint32_t));
  if (local_buf == NULL) {
    return PyErr_NoMemory();
  }
  Py_INCREF(text_obj);
  self->in_flight_parallel++;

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
      self->in_flight_parallel--;
      Py_DECREF(text_obj);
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

  self->in_flight_parallel--;
  Py_DECREF(text_obj);

  if (st != PTOK_OK) {
    free(local_buf);
    PyErr_Format(PyExc_RuntimeError, "ptok_encode_ordinary_parallel failed (%d)", (int)st);
    return NULL;
  }
  if (!return_list) {
    if (out_len > ((size_t)PY_SSIZE_T_MAX) / sizeof(uint32_t)) {
      free(local_buf);
      return PyErr_NoMemory();
    }
    PyObject *raw_u32 = PyBytes_FromStringAndSize(
      (const char *)local_buf, (Py_ssize_t)(out_len * sizeof(uint32_t)));
    free(local_buf);
    return raw_u32;
  }
  PyObject *lst = PyList_New((Py_ssize_t)out_len);
  if (lst == NULL) {
    free(local_buf);
    return NULL;
  }
  for (size_t i = 0U; i < out_len; i++) {
    PyObject *item = PyLong_FromUnsignedLong((unsigned long)local_buf[i]);
    if (item == NULL) {
      free(local_buf);
      Py_DECREF(lst);
      return NULL;
    }
    PyList_SET_ITEM(lst, (Py_ssize_t)i, item);
  }
  free(local_buf);
  return lst;
}

static PyObject *PyPulsetok_encode_ordinary_parallel(PyPulsetokObject *self, PyObject *args) {
  return encode_parallel_impl(self, args, 1);
}

static PyObject *PyPulsetok_encode_to_buffer_parallel(PyPulsetokObject *self, PyObject *args) {
  return encode_parallel_impl(self, args, 0);
}

static PyObject *PyPulsetok_clear_cache(PyPulsetokObject *self, PyObject *Py_UNUSED(ignored)) {
  ptok_encoder_clear_cache(self->enc);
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
  if (PyList_CheckExact(arg) || PyTuple_CheckExact(arg)) {
    Py_ssize_t n = PyList_CheckExact(arg) ? PyList_GET_SIZE(arg) : PyTuple_GET_SIZE(arg);
    PyObject **items = PySequence_Fast_ITEMS(arg);
    int all_exact_long = 1;
    for (Py_ssize_t i = 0; i < n; i++) {
      if (!PyLong_CheckExact(items[i])) {
        all_exact_long = 0;
        break;
      }
    }
    if (all_exact_long) {
      size_t n_toks = (size_t)n;
      if (ensure_tok_buf(self, n_toks + 1U) < 0) {
        return NULL;
      }
      for (size_t i = 0U; i < n_toks; i++) {
        unsigned long v = PyLong_AsUnsignedLong(items[i]);
        if (v > 0xFFFFFFFFUL || (v == (unsigned long)-1 && PyErr_Occurred())) {
          if (!PyErr_Occurred()) {
            PyErr_SetString(PyExc_KeyError, "token ID out of uint32 range");
          }
          return NULL;
        }
        self->tok_buf[i] = (uint32_t)v;
      }
      return decode_toks_to_pybytes(self, self->tok_buf, n_toks, 1, decode_text_mode);
    }
  }

  PyObject *tup = PySequence_Tuple(arg);
  if (tup == NULL) {
    return NULL;
  }
  size_t n_toks = (size_t)PyTuple_GET_SIZE(tup);
  if (n_toks > ((size_t)-1) / sizeof(uint32_t) - 1U) {
    Py_DECREF(tup);
    return PyErr_NoMemory();
  }
  uint32_t *local_toks = (uint32_t *)malloc((n_toks + 1U) * sizeof(uint32_t));
  if (local_toks == NULL) {
    Py_DECREF(tup);
    return PyErr_NoMemory();
  }
  for (size_t i = 0U; i < n_toks; i++) {
    PyObject *idx_obj = PyNumber_Index(PyTuple_GET_ITEM(tup, (Py_ssize_t)i));
    if (idx_obj == NULL) {
      free(local_toks);
      Py_DECREF(tup);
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
      return NULL;
    }
    local_toks[i] = (uint32_t)v;
  }
  PyObject *res = decode_toks_to_pybytes(self, local_toks, n_toks, 0, decode_text_mode);
  free(local_toks);
  Py_DECREF(tup);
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
  {"encode_to_buffer_parallel", (PyCFunction)PyPulsetok_encode_to_buffer_parallel, METH_VARARGS, "Multi-threaded ordinary encode into reusable C u32 buffer."},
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
