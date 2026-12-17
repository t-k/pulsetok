/* Bounded proof of the 16-byte step of the `tokenizer.json` string reader (json_take_plain16).
 *
 * The SIMD scan is replaced by its scalar form; `verification/pequiv.json` proves the two equal.
 */
#define PTOK_CBMC 1
#define PTOK_SCALAR_SCANS 1

#include <assert.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#include "ptok_vocab.c"
#include "ptok_hf_json.c"

size_t nondet_size_t(void);
bool nondet_bool(void);

#define INPUT_MAX 20U

/* For every input of 16..20 bytes, cursor with at least 16 bytes left, arena length, capacity and allocation result:
   the cursor advances over exactly the leading bytes that need no unescaping or validation, the arena gains exactly
   those bytes and keeps its old ones, and a failed allocation leaves the cursor and the arena length as they were. */
void proof_json_take_plain16(void) {
  size_t len = nondet_size_t();
  size_t pos = nondet_size_t();
  __CPROVER_assume(len >= 16U && len <= INPUT_MAX);
  __CPROVER_assume(pos <= len - 16U);
  uint8_t *input = (uint8_t *)malloc(len); /* exact size: a read past `len` fails the bounds check */
  __CPROVER_assume(input != NULL);

  json_cursor_t c = {input, len, pos, 0U};
  byte_arena_t arena = {NULL, 0U, 0U};
  bool keep = nondet_bool();
  size_t cap = nondet_size_t();
  size_t used = nondet_size_t();
  __CPROVER_assume(cap <= INPUT_MAX && used <= cap);
  uint8_t before[INPUT_MAX];
  if (cap != 0U) {
    arena.data = (uint8_t *)malloc(cap);
    __CPROVER_assume(arena.data != NULL);
    for (size_t i = 0U; i < used; i++) before[i] = arena.data[i];
  }
  arena.len = used;
  arena.cap = cap;

  bool ok = json_take_plain16(&c, keep ? &arena : NULL);

  if (!ok) {
    assert(keep && c.pos == pos && arena.len == used);
  } else {
    size_t n = c.pos - pos;
    assert(n <= 16U && c.pos <= len);
    for (size_t i = 0U; i < 16U; i++) {
      uint8_t b = input[pos + i];
      bool plain = b >= 0x20U && b < 0x80U && b != 0x22U && b != 0x5CU;
      if (i < n) assert(plain);
      if (i == n) assert(!plain);
    }
    assert(arena.len == (keep ? used + n : used));
    assert(arena.len <= arena.cap);
    for (size_t i = 0U; i < n && keep; i++) assert(arena.data[used + i] == input[pos + i]);
  }
  for (size_t i = 0U; i < used; i++) assert(arena.data[i] == before[i]);
  free(arena.data);
  free(input);
}
