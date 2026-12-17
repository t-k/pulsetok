UNAME_S := $(shell uname -s 2>/dev/null || echo Unknown)
ifeq ($(origin CC),default)
ifeq ($(UNAME_S),Darwin)
CC := /usr/bin/clang
else
CC := cc
endif
endif

ifeq ($(UNAME_S),Darwin)
SHLIB_EXT := dylib
SHLIB_FLAGS := -dynamiclib -fPIC
LDFLAGS_PLAT :=
else
SHLIB_EXT := so
SHLIB_FLAGS := -shared -fPIC
LDFLAGS_PLAT := -pthread
endif

CFLAGS ?= -std=c11 -O3 -flto -Wall -Wextra -Werror
CPPFLAGS ?= -Inative/runtime -Inative/include -Inative/generated -Inative/src
FUZZ_CC ?= clang
FUZZ_RUNS ?= 2000
FUZZ_SECONDS ?= 25

GEN_SRCS := native/generated/PtokWire.c
CORE_SRCS := native/src/ptok_utf8_ucat.c native/src/ptok_pretok.c native/src/ptok_unorm.c native/src/ptok_vocab.c native/src/ptok_unigram.c native/src/ptok_hf_json.c native/src/ptok_bpe.c
LIB_SRCS := $(GEN_SRCS) $(CORE_SRCS)
LIB_HEADERS := $(wildcard native/include/*.h native/runtime/*.h native/generated/*.h native/src/*.h)
SHLIB_TARGET := build/libpulsetok.$(SHLIB_EXT)

.PHONY: all build test diff-test bench fuzz-smoke verify-gates verify-ucat verify-pict verify-tla verify-smt verify-pequiv verify-superopt verify-fstar verify-pal verify-cbmc verify-mutation verify-all clean

all: build

build: build/test_main build/ptok_cli $(SHLIB_TARGET)

build/test_main: $(LIB_SRCS) $(LIB_HEADERS) test/test_main.c
	@mkdir -p build
	$(CC) $(CFLAGS) $(CPPFLAGS) $(LIB_SRCS) test/test_main.c $(LDFLAGS_PLAT) -o build/test_main

build/ptok_cli: $(LIB_SRCS) $(LIB_HEADERS) tools/ptok_cli.c
	@mkdir -p build
	$(CC) $(CFLAGS) $(CPPFLAGS) -DPTOK_CLI_BT_CHECK $(LIB_SRCS) tools/ptok_cli.c $(LDFLAGS_PLAT) -o build/ptok_cli

$(SHLIB_TARGET): $(LIB_SRCS) $(LIB_HEADERS)
	@mkdir -p build
	$(CC) $(CFLAGS) $(SHLIB_FLAGS) $(CPPFLAGS) $(LIB_SRCS) $(LDFLAGS_PLAT) -o $(SHLIB_TARGET)

# The same tests with a four-slot BERT chunk cache, so that every lookup shares its set with other chunks, a
# four-slot pair-validity memo, and the backtracking tables as CBMC builds them: no UTF-8 tables, and a 16-slot
# first edge table that the fixture vocabulary outgrows.
build/test_main_small_cache: $(LIB_SRCS) $(LIB_HEADERS) test/test_main.c
	@mkdir -p build
	$(CC) $(CFLAGS) $(CPPFLAGS) -DPTOK_BERT_CHUNK_CACHE_CAP=4U -DPTOK_BERT_WIDE_CACHE_CAP=2U -DPTOK_BT_MEMO_BITS=2U -DPTOK_BT_UTF8_TABLES=0 -DPTOK_BT_EDGE_INIT_CAP=16U \
	  $(LIB_SRCS) test/test_main.c $(LDFLAGS_PLAT) -o build/test_main_small_cache

# Backtracking tables refused by their node limit: every piece takes the merge paths.
build/test_main_no_bt: $(LIB_SRCS) $(LIB_HEADERS) test/test_main.c
	@mkdir -p build
	$(CC) $(CFLAGS) $(CPPFLAGS) -DPTOK_BT_MAX_NODES=8U \
	  $(LIB_SRCS) test/test_main.c $(LDFLAGS_PLAT) -o build/test_main_no_bt

test: build/test_main build/test_main_small_cache build/test_main_no_bt build/ptok_cli
	./build/test_main
	./build/test_main_small_cache
	./build/test_main_no_bt

diff-test: build/ptok_cli $(SHLIB_TARGET)
	sh scripts/run-diff-test.sh

bench: build/ptok_cli $(SHLIB_TARGET)
	sh scripts/run-bench.sh

build/fuzz_vocab: $(LIB_SRCS) $(LIB_HEADERS) test/fuzz_vocab.c
	@mkdir -p build
	$(FUZZ_CC) -std=c11 -O1 -g -Wall -Wextra -Werror -fno-omit-frame-pointer \
	  -fsanitize=fuzzer,address,undefined -fno-sanitize-recover=all \
	  $(CPPFLAGS) $(LIB_SRCS) test/fuzz_vocab.c $(LDFLAGS_PLAT) -o $@

fuzz-smoke: build/fuzz_vocab build/ptok_cli
	sh scripts/run-fuzz-smoke.sh "$(FUZZ_RUNS)" "$(FUZZ_SECONDS)"

verify-ucat:
	sh scripts/verify-ucat.sh

verify-gates:
	sh scripts/test-verify-gates.sh

verify-pict:
	sh scripts/verify-pict.sh

verify-tla:
	sh scripts/verify-tla.sh

verify-smt:
	sh scripts/verify-smt.sh

verify-pequiv:
	sh scripts/verify-pequiv.sh

verify-superopt:
	sh scripts/verify-superopt.sh

verify-fstar:
	sh scripts/verify-fstar.sh

verify-pal:
	sh scripts/verify-pal.sh

verify-cbmc:
	sh scripts/verify-cbmc.sh

verify-mutation:
	sh scripts/verify-mutation.sh

verify-all: verify-gates verify-ucat verify-pict verify-tla verify-smt verify-fstar verify-pal verify-cbmc test diff-test

clean:
	rm -rf build
