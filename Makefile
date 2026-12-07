ifeq ($(origin CC),default)
CC := /usr/bin/clang
endif
CFLAGS ?= -std=c11 -O3 -flto -Wall -Wextra -Werror
CPPFLAGS ?= -Inative/runtime -Inative/include -Inative/generated -Inative/src

GEN_SRCS := native/generated/PtokWire.c
CORE_SRCS := native/src/ptok_utf8_ucat.c native/src/ptok_pretok.c native/src/ptok_vocab.c native/src/ptok_unigram.c native/src/ptok_hf_json.c native/src/ptok_bpe.c
LIB_SRCS := $(GEN_SRCS) $(CORE_SRCS)

.PHONY: all build test diff-test bench verify-ucat verify-pict verify-tla verify-smt verify-fstar verify-pal verify-cbmc verify-mutation verify-all clean

all: build

build: build/test_main build/ptok_cli build/libpulsetok.dylib

build/test_main: $(LIB_SRCS) test/test_main.c
	@mkdir -p build
	$(CC) $(CFLAGS) $(CPPFLAGS) $(LIB_SRCS) test/test_main.c -o build/test_main

build/ptok_cli: $(LIB_SRCS) tools/ptok_cli.c
	@mkdir -p build
	$(CC) $(CFLAGS) $(CPPFLAGS) $(LIB_SRCS) tools/ptok_cli.c -o build/ptok_cli

build/libpulsetok.dylib: $(LIB_SRCS)
	@mkdir -p build
	$(CC) $(CFLAGS) -dynamiclib -fPIC $(CPPFLAGS) $(LIB_SRCS) -o build/libpulsetok.dylib

test: build/test_main build/ptok_cli
	./build/test_main

diff-test: build/ptok_cli build/libpulsetok.dylib
	sh scripts/run-diff-test.sh

bench: build/ptok_cli build/libpulsetok.dylib
	sh scripts/run-bench.sh

verify-ucat:
	sh scripts/verify-ucat.sh

verify-pict:
	sh scripts/verify-pict.sh

verify-tla:
	sh scripts/verify-tla.sh

verify-smt:
	sh scripts/verify-smt.sh

verify-fstar:
	sh scripts/verify-fstar.sh

verify-pal:
	sh scripts/verify-pal.sh

verify-cbmc:
	sh scripts/verify-cbmc.sh

verify-mutation:
	sh scripts/verify-mutation.sh

verify-all: verify-ucat verify-pict verify-tla verify-smt verify-fstar verify-pal verify-cbmc test diff-test

clean:
	rm -rf build
