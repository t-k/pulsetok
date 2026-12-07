#ifndef PTOK_KRML_RUNTIME_H
#define PTOK_KRML_RUNTIME_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>

#ifdef PTOK_CBMC
#define KRML_HOST_EPRINTF(...) ((void)0)
#else
#include <stdio.h>
#define KRML_HOST_EPRINTF(...) fprintf(stderr, __VA_ARGS__)
#endif
#define KRML_HOST_EXIT(status) exit(status)
#define KRML_MAYBE_UNUSED_VAR(value) ((void)(value))

#endif
