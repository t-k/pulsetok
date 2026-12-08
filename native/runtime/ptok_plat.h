#ifndef PTOK_PLAT_H
#define PTOK_PLAT_H

#if !defined(C2PULSE)

#if !defined(_WIN32)
#if defined(__APPLE__) && !defined(_DARWIN_C_SOURCE)
#define _DARWIN_C_SOURCE 1
#endif
#ifndef _POSIX_C_SOURCE
#define _POSIX_C_SOURCE 200809L
#endif
#ifndef _DEFAULT_SOURCE
#define _DEFAULT_SOURCE 1
#endif
#endif

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

#if defined(__GNUC__) || defined(__clang__)
#define PTOK_LIKELY(x)   __builtin_expect(!!(x), 1)
#define PTOK_UNLIKELY(x) __builtin_expect(!!(x), 0)
#else
#define PTOK_LIKELY(x)   (x)
#define PTOK_UNLIKELY(x) (x)
#endif

#if defined(PTOK_CBMC)
#define PTOK_TLS
static inline uint32_t ptok_clz32_nonzero(uint32_t x) {
  uint32_t n = 0U;
  if ((x & 0xFFFF0000U) == 0U) { n += 16U; x <<= 16U; }
  if ((x & 0xFF000000U) == 0U) { n += 8U;  x <<= 8U;  }
  if ((x & 0xF0000000U) == 0U) { n += 4U;  x <<= 4U;  }
  if ((x & 0xC0000000U) == 0U) { n += 2U;  x <<= 2U;  }
  if ((x & 0x80000000U) == 0U) { n += 1U; }
  return n;
}
#elif defined(_MSC_VER) && !defined(__clang__)
#define PTOK_TLS __declspec(thread)
#include <intrin.h>
static inline uint32_t ptok_clz32_nonzero(uint32_t x) {
  unsigned long idx = 0UL;
  _BitScanReverse(&idx, (unsigned long)x);
  return 31U - (uint32_t)idx;
}
#else
#define PTOK_TLS _Thread_local
static inline uint32_t ptok_clz32_nonzero(uint32_t x) {
  return (uint32_t)__builtin_clz(x);
}
#endif

#ifndef PTOK_CBMC

/* --- Portable Atomics (C11 `<stdatomic.h>` or MSVC `Interlocked*` fallback) --- */
#if defined(_MSC_VER) && defined(__STDC_NO_ATOMICS__) && !defined(__clang__)
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>

typedef struct { volatile LONG v; } ptok_atomic_u32;
typedef struct { volatile LONGLONG v; } ptok_atomic_u64;
typedef struct { volatile PVOID v; } ptok_atomic_ptr;
#define PTOK_ATOMIC_INIT(val) { (val) }

static inline void ptok_atomic_u32_init(ptok_atomic_u32 *a, uint32_t val) { a->v = (LONG)val; }
static inline uint32_t ptok_atomic_u32_load_acq(const ptok_atomic_u32 *a) {
  return (uint32_t)InterlockedCompareExchange((volatile LONG *)&a->v, 0L, 0L);
}
static inline void ptok_atomic_u32_store_rel(ptok_atomic_u32 *a, uint32_t val) {
  InterlockedExchange(&a->v, (LONG)val);
}
static inline uint32_t ptok_atomic_u32_fetch_add(ptok_atomic_u32 *a, uint32_t d) {
  return (uint32_t)InterlockedExchangeAdd(&a->v, (LONG)d);
}
static inline uint32_t ptok_atomic_u32_fetch_sub(ptok_atomic_u32 *a, uint32_t d) {
  return (uint32_t)InterlockedExchangeAdd(&a->v, -(LONG)d);
}

static inline void ptok_atomic_u64_init(ptok_atomic_u64 *a, uint64_t val) { a->v = (LONGLONG)val; }
static inline uint64_t ptok_atomic_u64_load_acq(const ptok_atomic_u64 *a) {
  return (uint64_t)InterlockedCompareExchange64((volatile LONGLONG *)&a->v, 0, 0);
}
static inline uint64_t ptok_atomic_u64_load_rlx(const ptok_atomic_u64 *a) {
  return (uint64_t)InterlockedCompareExchange64((volatile LONGLONG *)&a->v, 0, 0);
}
static inline void ptok_atomic_u64_store_rel(ptok_atomic_u64 *a, uint64_t val) {
  InterlockedExchange64(&a->v, (LONGLONG)val);
}
static inline uint64_t ptok_atomic_u64_fetch_add(ptok_atomic_u64 *a, uint64_t d) {
  return (uint64_t)InterlockedExchangeAdd64(&a->v, (LONGLONG)d);
}
static inline uint64_t ptok_atomic_u64_fetch_sub(ptok_atomic_u64 *a, uint64_t d) {
  return (uint64_t)InterlockedExchangeAdd64(&a->v, -(LONGLONG)d);
}

static inline void *ptok_atomic_ptr_load_acq(const ptok_atomic_ptr *a) {
  return InterlockedCompareExchangePointer((volatile PVOID *)&a->v, NULL, NULL);
}
static inline void *ptok_atomic_ptr_load_rlx(const ptok_atomic_ptr *a) {
  return InterlockedCompareExchangePointer((volatile PVOID *)&a->v, NULL, NULL);
}
static inline bool ptok_atomic_ptr_cas_null(ptok_atomic_ptr *a, void *desired, void **out_actual) {
  void *prev = InterlockedCompareExchangePointer(&a->v, desired, NULL);
  if (prev == NULL) {
    return true;
  }
  *out_actual = prev;
  return false;
}

#else /* Standard C11 `<stdatomic.h>` */
#include <stdatomic.h>

typedef _Atomic(uint32_t) ptok_atomic_u32;
typedef _Atomic(uint64_t) ptok_atomic_u64;
typedef _Atomic(void *) ptok_atomic_ptr;
#define PTOK_ATOMIC_INIT(val) (val)

static inline void ptok_atomic_u32_init(ptok_atomic_u32 *a, uint32_t val) { atomic_init(a, val); }
static inline uint32_t ptok_atomic_u32_load_acq(const ptok_atomic_u32 *a) {
  return atomic_load_explicit(a, memory_order_acquire);
}
static inline void ptok_atomic_u32_store_rel(ptok_atomic_u32 *a, uint32_t val) {
  atomic_store_explicit(a, val, memory_order_release);
}
static inline uint32_t ptok_atomic_u32_fetch_add(ptok_atomic_u32 *a, uint32_t d) {
  return atomic_fetch_add_explicit(a, d, memory_order_acq_rel);
}
static inline uint32_t ptok_atomic_u32_fetch_sub(ptok_atomic_u32 *a, uint32_t d) {
  return atomic_fetch_sub_explicit(a, d, memory_order_acq_rel);
}

static inline void ptok_atomic_u64_init(ptok_atomic_u64 *a, uint64_t val) { atomic_init(a, val); }
static inline uint64_t ptok_atomic_u64_load_acq(const ptok_atomic_u64 *a) {
  return atomic_load_explicit(a, memory_order_acquire);
}
static inline uint64_t ptok_atomic_u64_load_rlx(const ptok_atomic_u64 *a) {
  return atomic_load_explicit(a, memory_order_relaxed);
}
static inline void ptok_atomic_u64_store_rel(ptok_atomic_u64 *a, uint64_t val) {
  atomic_store_explicit(a, val, memory_order_release);
}
static inline uint64_t ptok_atomic_u64_fetch_add(ptok_atomic_u64 *a, uint64_t d) {
  return atomic_fetch_add_explicit(a, d, memory_order_acq_rel);
}
static inline uint64_t ptok_atomic_u64_fetch_sub(ptok_atomic_u64 *a, uint64_t d) {
  return atomic_fetch_sub_explicit(a, d, memory_order_acq_rel);
}

static inline void *ptok_atomic_ptr_load_acq(const ptok_atomic_ptr *a) {
  return atomic_load_explicit(a, memory_order_acquire);
}
static inline void *ptok_atomic_ptr_load_rlx(const ptok_atomic_ptr *a) {
  return atomic_load_explicit(a, memory_order_relaxed);
}
static inline bool ptok_atomic_ptr_cas_null(ptok_atomic_ptr *a, void *desired, void **out_actual) {
  void *expected = NULL;
  if (atomic_compare_exchange_strong_explicit(
        a, &expected, desired, memory_order_acq_rel, memory_order_acquire)) {
    return true;
  }
  *out_actual = expected;
  return false;
}
#endif

/* --- Threads, Sync Primitives, PID & Read-Only Memory Mapping --- */
typedef void *(*ptok_thread_fn_t)(void *);

#if defined(_WIN32)
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <process.h>
#include <windows.h>

typedef HANDLE ptok_thread_t;
typedef SRWLOCK ptok_mutex_t;
typedef CONDITION_VARIABLE ptok_cond_t;

typedef struct {
  ptok_thread_fn_t fn;
  void *arg;
} ptok_win32_trampoline_t;

static inline unsigned __stdcall ptok_win32_thread_start(void *raw) {
  ptok_win32_trampoline_t *tr = (ptok_win32_trampoline_t *)raw;
  ptok_thread_fn_t fn = tr->fn;
  void *arg = tr->arg;
  free(tr);
  (void)fn(arg);
  return 0U;
}

static inline int ptok_thread_create(ptok_thread_t *out_th, ptok_thread_fn_t fn, void *arg) {
  ptok_win32_trampoline_t *tr = (ptok_win32_trampoline_t *)malloc(sizeof(ptok_win32_trampoline_t));
  if (tr == NULL) {
    return -1;
  }
  tr->fn = fn;
  tr->arg = arg;
  uintptr_t h = _beginthreadex(NULL, 0U, ptok_win32_thread_start, tr, 0U, NULL);
  if (h == 0U) {
    free(tr);
    return -1;
  }
  *out_th = (HANDLE)h;
  return 0;
}

static inline void ptok_thread_join(ptok_thread_t th) {
  if (th != NULL) {
    WaitForSingleObject(th, INFINITE);
    CloseHandle(th);
  }
}

static inline int ptok_mutex_init(ptok_mutex_t *mu) {
  InitializeSRWLock(mu);
  return 0;
}
static inline void ptok_mutex_destroy(ptok_mutex_t *mu) { (void)mu; }
static inline void ptok_mutex_lock(ptok_mutex_t *mu) { AcquireSRWLockExclusive(mu); }
static inline void ptok_mutex_unlock(ptok_mutex_t *mu) { ReleaseSRWLockExclusive(mu); }

static inline int ptok_cond_init(ptok_cond_t *cv) {
  InitializeConditionVariable(cv);
  return 0;
}
static inline void ptok_cond_destroy(ptok_cond_t *cv) { (void)cv; }
static inline void ptok_cond_wait(ptok_cond_t *cv, ptok_mutex_t *mu) {
  (void)SleepConditionVariableSRW(cv, mu, INFINITE, 0);
}
static inline void ptok_cond_broadcast(ptok_cond_t *cv) {
  WakeAllConditionVariable(cv);
}

static inline int64_t ptok_getpid(void) {
  return (int64_t)_getpid();
}

static inline size_t ptok_online_cpus(void) {
  SYSTEM_INFO si;
  GetSystemInfo(&si);
  return si.dwNumberOfProcessors > 0U ? (size_t)si.dwNumberOfProcessors : 4U;
}

static inline void ptok_cpu_relax(void) {
  YieldProcessor();
}
static inline void ptok_thread_yield(void) {
  Sleep(0);
}

static inline wchar_t *ptok_utf8_to_wide_alloc(const char *s) {
  if (s == NULL) {
    return NULL;
  }
  int n = MultiByteToWideChar(CP_UTF8, MB_ERR_INVALID_CHARS, s, -1, NULL, 0);
  if (n <= 0) {
    return NULL;
  }
  wchar_t *w = (wchar_t *)malloc((size_t)n * sizeof(wchar_t));
  if (w == NULL) {
    return NULL;
  }
  if (MultiByteToWideChar(CP_UTF8, MB_ERR_INVALID_CHARS, s, -1, w, n) != n) {
    free(w);
    return NULL;
  }
  return w;
}

static inline FILE *ptok_fopen_utf8(const char *path, const char *mode) {
  wchar_t *wp = ptok_utf8_to_wide_alloc(path);
  wchar_t *wm = ptok_utf8_to_wide_alloc(mode);
  FILE *fp = NULL;
  if (wp != NULL && wm != NULL) {
    fp = _wfopen(wp, wm);
  }
  free(wp);
  free(wm);
  return fp;
}

static inline bool ptok_mmap_readonly(
  const char *path,
  size_t min_bytes,
  void **out_addr,
  size_t *out_len
) {
  wchar_t *wp = ptok_utf8_to_wide_alloc(path);
  if (wp == NULL) {
    return false;
  }
  HANDLE hf = CreateFileW(
    wp, GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_DELETE,
    NULL, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, NULL);
  free(wp);
  if (hf == INVALID_HANDLE_VALUE) {
    return false;
  }
  LARGE_INTEGER fsz;
  if (!GetFileSizeEx(hf, &fsz) || fsz.QuadPart < (LONGLONG)min_bytes ||
      (uint64_t)fsz.QuadPart > 0x7FFFFFFFULL || (uint64_t)fsz.QuadPart > (uint64_t)((size_t)-1)) {
    CloseHandle(hf);
    return false;
  }
  HANDLE hmap = CreateFileMappingW(hf, NULL, PAGE_READONLY, 0, 0, NULL);
  CloseHandle(hf);
  if (hmap == NULL) {
    return false;
  }
  void *addr = MapViewOfFile(hmap, FILE_MAP_READ, 0, 0, 0);
  CloseHandle(hmap);
  if (addr == NULL) {
    return false;
  }
  *out_addr = addr;
  *out_len = (size_t)fsz.QuadPart;
  return true;
}

static inline void ptok_munmap_readonly(void *addr, size_t len) {
  (void)len;
  if (addr != NULL) {
    UnmapViewOfFile(addr);
  }
}

#else /* POSIX (macOS, Linux glibc/musl, BSD) */
#include <fcntl.h>
#include <pthread.h>
#include <sched.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

typedef pthread_t ptok_thread_t;
typedef pthread_mutex_t ptok_mutex_t;
typedef pthread_cond_t ptok_cond_t;

static inline int ptok_thread_create(ptok_thread_t *out_th, ptok_thread_fn_t fn, void *arg) {
  return pthread_create(out_th, NULL, fn, arg);
}
static inline void ptok_thread_join(ptok_thread_t th) {
  (void)pthread_join(th, NULL);
}
static inline int ptok_mutex_init(ptok_mutex_t *mu) {
  return pthread_mutex_init(mu, NULL);
}
static inline void ptok_mutex_destroy(ptok_mutex_t *mu) {
  (void)pthread_mutex_destroy(mu);
}
static inline void ptok_mutex_lock(ptok_mutex_t *mu) {
  (void)pthread_mutex_lock(mu);
}
static inline void ptok_mutex_unlock(ptok_mutex_t *mu) {
  (void)pthread_mutex_unlock(mu);
}
static inline int ptok_cond_init(ptok_cond_t *cv) {
  return pthread_cond_init(cv, NULL);
}
static inline void ptok_cond_destroy(ptok_cond_t *cv) {
  (void)pthread_cond_destroy(cv);
}
static inline void ptok_cond_wait(ptok_cond_t *cv, ptok_mutex_t *mu) {
  (void)pthread_cond_wait(cv, mu);
}
static inline void ptok_cond_broadcast(ptok_cond_t *cv) {
  (void)pthread_cond_broadcast(cv);
}
static inline int64_t ptok_getpid(void) {
  return (int64_t)getpid();
}
static inline size_t ptok_online_cpus(void) {
#if defined(_SC_NPROCESSORS_ONLN)
  long ncpu = sysconf(_SC_NPROCESSORS_ONLN);
  return ncpu > 0L ? (size_t)ncpu : 4U;
#else
  return 4U;
#endif
}
static inline void ptok_cpu_relax(void) {
#if defined(__aarch64__)
  __asm__ volatile("yield" ::: "memory");
#elif defined(__x86_64__)
  __asm__ volatile("pause" ::: "memory");
#endif
}
static inline void ptok_thread_yield(void) {
  (void)sched_yield();
}

static inline FILE *ptok_fopen_utf8(const char *path, const char *mode) {
  return fopen(path, mode);
}

static inline bool ptok_mmap_readonly(
  const char *path,
  size_t min_bytes,
  void **out_addr,
  size_t *out_len
) {
  int fd = open(path, O_RDONLY);
  if (fd < 0) {
    return false;
  }
  struct stat st_buf;
  if (fstat(fd, &st_buf) != 0 || st_buf.st_size < (off_t)min_bytes ||
      (uint64_t)st_buf.st_size > 0x7FFFFFFFULL || (uint64_t)st_buf.st_size > (uint64_t)((size_t)-1)) {
    close(fd);
    return false;
  }
  size_t map_len = (size_t)st_buf.st_size;
  void *addr = mmap(NULL, map_len, PROT_READ, MAP_PRIVATE, fd, 0);
  close(fd);
  if (addr == MAP_FAILED) {
    return false;
  }
  *out_addr = addr;
  *out_len = map_len;
  return true;
}

static inline void ptok_munmap_readonly(void *addr, size_t len) {
  if (addr != NULL) {
    (void)munmap(addr, len);
  }
}
#endif /* _WIN32 / POSIX */

#endif /* !PTOK_CBMC */

#endif /* !C2PULSE */

#endif /* PTOK_PLAT_H */
