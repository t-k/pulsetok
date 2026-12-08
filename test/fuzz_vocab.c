#include "pulsetok.h"

#include <stdlib.h>
#include <string.h>

int LLVMFuzzerTestOneInput(const uint8_t *data, size_t size);

int LLVMFuzzerTestOneInput(const uint8_t *data, size_t size) {
  ptok_vocab_t *vocab = NULL;
  if (ptok_vocab_load_hf_json_mem(data, size, &vocab) == PTOK_OK) {
    uint8_t *image = NULL;
    size_t image_size = 0U;
    if (ptok_vocab_save_image_mem(vocab, &image, &image_size) == PTOK_OK) {
      ptok_vocab_t *reopened = NULL;
      ptok_status_t status = ptok_vocab_from_image_borrowed(image, image_size, true, &reopened);
      if (status != PTOK_OK && status != PTOK_ERR_OOM) {
        abort();
      }
      ptok_vocab_free(reopened);
      free(image);
    }
    ptok_vocab_free(vocab);
  }

  /* Copy into aligned storage to exercise the borrowed-image loader. */
  uint8_t *image = malloc(size == 0U ? 1U : size);
  if (image != NULL) {
    if (size != 0U) {
      memcpy(image, data, size);
    }
    if (ptok_vocab_from_image_borrowed(image, size, true, &vocab) == PTOK_OK) {
      ptok_vocab_free(vocab);
    }
    free(image);
  }
  return 0;
}
