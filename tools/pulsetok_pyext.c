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
  static char *kwlist[] = {"ptok_path", "verify_crc", NULL};
  const char *path = NULL;
  int verify_crc = 1;
  if (!PyArg_ParseTupleAndKeywords(args, kwds, "s|p", kwlist, &path, &verify_crc)) {
    return -1;
  }
  ptok_vocab_free(self->vocab);
  ptok_encoder_free(self->enc);
  self->vocab = NULL;
  self->enc = NULL;

  ptok_status_t st = ptok_vocab_mmap_image_file(path, verify_crc != 0, &self->vocab);
  if (st != PTOK_OK) {
    PyErr_Format(PyExc_ValueError, "ptok_vocab_mmap_image_file failed (status=%d)", (int)st);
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

static PyObject *encode_ordinary_impl(PyPulsetokObject *self, PyObject *arg, int clear_first, int return_list) {
  Py_ssize_t slen = 0;
  const char *s = PyUnicode_AsUTF8AndSize(arg, &slen);
  if (s == NULL) {
    return NULL;
  }
  size_t n_bytes = (size_t)slen;
  if (ensure_tok_buf(self, n_bytes + 1U) < 0) {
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

static PyObject *PyPulsetok_clear_cache(PyPulsetokObject *self, PyObject *Py_UNUSED(ignored)) {
  ptok_encoder_clear_cache(self->enc);
  Py_RETURN_NONE;
}

static PyObject *PyPulsetok_decode_bytes(PyPulsetokObject *self, PyObject *arg) {
  PyObject *seq = PySequence_Fast(arg, "tokens must be a sequence of ints");
  if (seq == NULL) {
    return NULL;
  }
  Py_ssize_t n = PySequence_Fast_GET_SIZE(seq);
  PyObject **items = PySequence_Fast_ITEMS(seq);
  size_t n_toks = (size_t)n;
  if (ensure_tok_buf(self, n_toks + 1U) < 0) {
    Py_DECREF(seq);
    return NULL;
  }
  for (size_t i = 0U; i < n_toks; i++) {
    unsigned long v = PyLong_AsUnsignedLong(items[i]);
    if (v > 0xFFFFFFFFUL || (v == (unsigned long)-1 && PyErr_Occurred())) {
      if (!PyErr_Occurred()) {
        PyErr_SetString(PyExc_KeyError, "token ID out of uint32 range");
      }
      Py_DECREF(seq);
      return NULL;
    }
    self->tok_buf[i] = (uint32_t)v;
  }
  Py_DECREF(seq);

  size_t guess_cap = n_toks * 8U + 64U;
  if (ensure_byte_buf(self, guess_cap) < 0) {
    return NULL;
  }
  size_t out_len = 0U;
  ptok_status_t st = ptok_decode_bytes(
    self->vocab, self->tok_buf, n_toks, self->byte_buf, self->byte_cap, &out_len);
  if (st == PTOK_ERR_BUFFER_TOO_SMALL) {
    if (ensure_byte_buf(self, out_len + 1U) < 0) {
      return NULL;
    }
    st = ptok_decode_bytes(
      self->vocab, self->tok_buf, n_toks, self->byte_buf, self->byte_cap, &out_len);
  }
  if (st == PTOK_ERR_INVALID_TOKEN_ID) {
    PyErr_SetString(PyExc_KeyError, "invalid or unassigned token ID");
    return NULL;
  }
  if (st != PTOK_OK) {
    PyErr_Format(PyExc_RuntimeError, "ptok_decode_bytes failed (%d)", (int)st);
    return NULL;
  }
  return PyBytes_FromStringAndSize((const char *)self->byte_buf, (Py_ssize_t)out_len);
}

static PyMethodDef PyPulsetok_methods[] = {
  {"encode_ordinary", (PyCFunction)PyPulsetok_encode_ordinary, METH_O, "Encode text ignoring special tokens (warm cache)."},
  {"encode_ordinary_cold", (PyCFunction)PyPulsetok_encode_ordinary_cold, METH_O, "Clear piece cache and encode text ignoring special tokens."},
  {"encode_to_buffer", (PyCFunction)PyPulsetok_encode_to_buffer, METH_O, "Encode text into reusable C u32 buffer (warm cache)."},
  {"encode_to_buffer_cold", (PyCFunction)PyPulsetok_encode_to_buffer_cold, METH_O, "Clear piece cache and encode text into reusable C u32 buffer."},
  {"clear_cache", (PyCFunction)PyPulsetok_clear_cache, METH_NOARGS, "Clear per-encoder piece memoization cache."},
  {"decode_bytes", (PyCFunction)PyPulsetok_decode_bytes, METH_O, "Decode token IDs to exact raw bytes."},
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
