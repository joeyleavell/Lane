// lane_os.h: files, the environment and the command line for std.fs and
// std.os, on Win32. Shared by the CPU runtime and the compiler's interpreter
// (with LANE_HELPER static), so executables and `lane run` behave alike.
//
// Strings are UTF-8 (pointer and length, not NUL-terminated); they are
// converted to UTF-16 for Windows. Memory comes from the caller's allocator
// (an arena), which returns NULL when it is full.

#ifndef LANE_OS_H
#define LANE_OS_H

#include <errno.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#ifndef LANE_HELPER
#define LANE_HELPER
#endif

// std.fs.Error, in the same order.
enum { LANE_FS_OK, LANE_FS_NOT_FOUND, LANE_FS_ACCESS_DENIED, LANE_FS_IS_DIRECTORY, LANE_FS_TOO_LARGE, LANE_FS_OTHER };

typedef void *(*LaneAlloc)(void *ctx, uint64_t size);

// UTF-8 to a NUL-terminated UTF-16 string (malloc'd; NULL if invalid).
static wchar_t *lane_os_wide(const char *s, uint64_t n) {
    if (n > 0x7FFFFFFF) return NULL;
    int wn = n ? MultiByteToWideChar(CP_UTF8, MB_ERR_INVALID_CHARS, s, (int)n, NULL, 0) : 0;
    if (n && !wn) return NULL;
    wchar_t *w = malloc(sizeof(wchar_t) * ((size_t)wn + 1));
    if (!w) return NULL;
    if (wn) MultiByteToWideChar(CP_UTF8, MB_ERR_INVALID_CHARS, s, (int)n, w, wn);
    w[wn] = 0;
    return w;
}

// UTF-16 (NUL-terminated) to UTF-8 in memory from alloc. Returns false if alloc fails.
static int lane_os_utf8(const wchar_t *w, LaneAlloc alloc, void *ctx, uint8_t **out, uint64_t *out_len) {
    int n = WideCharToMultiByte(CP_UTF8, 0, w, -1, NULL, 0, NULL, NULL);   // with the NUL
    uint8_t *p = alloc(ctx, n > 1 ? (uint64_t)n - 1 : 1);
    if (!p) return 0;
    if (n > 1) {
        char *tmp = malloc((size_t)n);
        WideCharToMultiByte(CP_UTF8, 0, w, -1, tmp, n, NULL, NULL);
        memcpy(p, tmp, (size_t)n - 1);
        free(tmp);
    }
    *out = p;
    *out_len = n > 1 ? (uint64_t)n - 1 : 0;
    return 1;
}

static uint32_t lane_os_error(DWORD e, const wchar_t *path) {
    if (e == ERROR_FILE_NOT_FOUND || e == ERROR_PATH_NOT_FOUND || e == ERROR_INVALID_NAME) return LANE_FS_NOT_FOUND;
    if (e == ERROR_ACCESS_DENIED || e == ERROR_SHARING_VIOLATION) {
        DWORD attrs = path ? GetFileAttributesW(path) : INVALID_FILE_ATTRIBUTES;
        if (attrs != INVALID_FILE_ATTRIBUTES && (attrs & FILE_ATTRIBUTE_DIRECTORY)) return LANE_FS_IS_DIRECTORY;
        return LANE_FS_ACCESS_DENIED;
    }
    return LANE_FS_OTHER;
}

// Reads a whole file into memory from alloc.
LANE_HELPER uint32_t lane_os_read_file(const char *path, uint64_t path_len, LaneAlloc alloc, void *ctx, uint8_t **out, uint64_t *out_len) {
    *out = NULL;
    *out_len = 0;
    wchar_t *w = lane_os_wide(path, path_len);
    if (!w) return LANE_FS_NOT_FOUND;
    HANDLE h = CreateFileW(w, GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_WRITE, NULL, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, NULL);
    if (h == INVALID_HANDLE_VALUE) { uint32_t e = lane_os_error(GetLastError(), w); free(w); return e; }
    LARGE_INTEGER size;
    if (!GetFileSizeEx(h, &size)) { uint32_t e = lane_os_error(GetLastError(), w); CloseHandle(h); free(w); return e; }
    free(w);
    uint8_t *p = alloc(ctx, size.QuadPart ? (uint64_t)size.QuadPart : 1);
    if (!p) { CloseHandle(h); return LANE_FS_TOO_LARGE; }
    uint64_t done = 0;
    while (done < (uint64_t)size.QuadPart) {
        DWORD chunk = (uint64_t)size.QuadPart - done > 0x40000000 ? 0x40000000 : (DWORD)((uint64_t)size.QuadPart - done), got = 0;
        if (!ReadFile(h, p + done, chunk, &got, NULL) || !got) { CloseHandle(h); return LANE_FS_OTHER; }
        done += got;
    }
    CloseHandle(h);
    *out = p;
    *out_len = done;
    return LANE_FS_OK;
}

// Creates or replaces a file with the given bytes.
LANE_HELPER uint32_t lane_os_write_file(const char *path, uint64_t path_len, const uint8_t *data, uint64_t len) {
    wchar_t *w = lane_os_wide(path, path_len);
    if (!w) return LANE_FS_NOT_FOUND;
    HANDLE h = CreateFileW(w, GENERIC_WRITE, 0, NULL, CREATE_ALWAYS, FILE_ATTRIBUTE_NORMAL, NULL);
    if (h == INVALID_HANDLE_VALUE) { uint32_t e = lane_os_error(GetLastError(), w); free(w); return e; }
    free(w);
    uint64_t done = 0;
    while (done < len) {
        DWORD chunk = len - done > 0x40000000 ? 0x40000000 : (DWORD)(len - done), put = 0;
        if (!WriteFile(h, data + done, chunk, &put, NULL) || !put) { CloseHandle(h); return LANE_FS_OTHER; }
        done += put;
    }
    CloseHandle(h);
    return LANE_FS_OK;
}

// An environment variable: 1 if it is set (its value in *out), else 0.
LANE_HELPER int lane_os_env_get(const char *name, uint64_t name_len, LaneAlloc alloc, void *ctx, uint8_t **out, uint64_t *out_len) {
    *out = NULL;
    *out_len = 0;
    wchar_t *w = lane_os_wide(name, name_len);
    if (!w) return 0;
    DWORD n = GetEnvironmentVariableW(w, NULL, 0);
    if (!n) { free(w); return 0; }
    wchar_t *v = malloc(sizeof(wchar_t) * n);
    GetEnvironmentVariableW(w, v, n);
    free(w);
    int ok = lane_os_utf8(v, alloc, ctx, out, out_len);
    free(v);
    return ok;
}

// The program's arguments after its name, as UTF-8 slices in memory from
// alloc: an array of (pointer, length) pairs. argv[0] is skipped.
typedef struct LaneOsStr {
    const uint8_t *ptr;
    uint64_t       len;
} LaneOsStr;

LANE_HELPER int lane_os_args_from(wchar_t **argv, int argc, LaneAlloc alloc, void *ctx, LaneOsStr **out, uint64_t *count) {
    *out = NULL;
    *count = 0;
    uint64_t n = argc > 1 ? (uint64_t)argc - 1 : 0;
    LaneOsStr *list = alloc(ctx, sizeof(LaneOsStr) * (n ? n : 1));
    if (!list) return 0;
    for (uint64_t i = 0; i < n; i++) {
        uint8_t *p;
        uint64_t len;
        if (!lane_os_utf8(argv[i + 1], alloc, ctx, &p, &len)) return 0;
        list[i] = (LaneOsStr){ p, len };
    }
    *out = list;
    *count = n;
    return 1;
}

// std.str and io.print_float: a double as text, C's %.*g (mode 0) or %.*f
// (mode 1), with nan, inf and -inf spelled that way. At most cap bytes;
// returns how many. The caller runs it with the default MXCSR.
LANE_HELPER uint64_t lane_os_fmt_f64(char *out, uint64_t cap, double v, uint32_t mode, uint32_t precision) {
    char tmp[512];
    int n;
    if (v != v) n = snprintf(tmp, sizeof tmp, "nan");
    else if (v == INFINITY) n = snprintf(tmp, sizeof tmp, "inf");
    else if (v == -INFINITY) n = snprintf(tmp, sizeof tmp, "-inf");
    else n = snprintf(tmp, sizeof tmp, mode ? "%.*f" : "%.*g", (int)(precision > 100 ? 100 : precision), v);
    if (n < 0) n = 0;
    if ((uint64_t)n > cap) n = (int)cap;
    memcpy(out, tmp, (size_t)n);
    return (uint64_t)n;
}

// Decimal text to a double, correctly rounded (strtod); 0 when it is not a
// number of that form throughout, or too large for a double.
LANE_HELPER int lane_os_parse_f64(const char *s, uint64_t n, double *out) {
    char tmp[512];
    if (n == 0 || n >= sizeof tmp) return 0;
    memcpy(tmp, s, (size_t)n);
    tmp[n] = 0;
    char *end;
    errno = 0;
    double v = strtod(tmp, &end);
    if (end != tmp + n) return 0;
    if (errno == ERANGE && (v == HUGE_VAL || v == -HUGE_VAL)) return 0;
    *out = v;
    return 1;
}

// std.cpu's atomics (cpu.atomic_*): op LANE_ATOMIC_*, on 4 or 8 bytes at p.
// x86 keeps loads acquire and stores release; a seq_cst store and every
// read-modify-write are locked instructions (full fences).
enum { LANE_ATOMIC_LOAD, LANE_ATOMIC_STORE, LANE_ATOMIC_ADD, LANE_ATOMIC_EXCHANGE, LANE_ATOMIC_CAS };
enum { LANE_ORDER_RELAXED, LANE_ORDER_ACQUIRE, LANE_ORDER_RELEASE, LANE_ORDER_ACQ_REL, LANE_ORDER_SEQ_CST };

LANE_HELPER uint64_t lane_os_atomic(uint32_t op, uint32_t bytes, void *p, uint64_t a, uint64_t b, uint32_t order) {
    if (bytes == 4) {
        volatile LONG *q = (volatile LONG *)p;
        switch (op) {
        case LANE_ATOMIC_LOAD: { uint32_t v = (uint32_t)*q; _ReadWriteBarrier(); return v; }
        case LANE_ATOMIC_STORE:
            if (order == LANE_ORDER_SEQ_CST) InterlockedExchange(q, (LONG)a);
            else { _ReadWriteBarrier(); *q = (LONG)a; }
            return 0;
        case LANE_ATOMIC_ADD: return (uint32_t)InterlockedExchangeAdd(q, (LONG)a);
        case LANE_ATOMIC_EXCHANGE: return (uint32_t)InterlockedExchange(q, (LONG)a);
        case LANE_ATOMIC_CAS: return (uint32_t)InterlockedCompareExchange(q, (LONG)b, (LONG)a);
        }
    } else {
        volatile LONG64 *q = (volatile LONG64 *)p;
        switch (op) {
        case LANE_ATOMIC_LOAD: { uint64_t v = (uint64_t)*q; _ReadWriteBarrier(); return v; }
        case LANE_ATOMIC_STORE:
            if (order == LANE_ORDER_SEQ_CST) InterlockedExchange64(q, (LONG64)a);
            else { _ReadWriteBarrier(); *q = (LONG64)a; }
            return 0;
        case LANE_ATOMIC_ADD: return (uint64_t)InterlockedExchangeAdd64(q, (LONG64)a);
        case LANE_ATOMIC_EXCHANGE: return (uint64_t)InterlockedExchange64(q, (LONG64)a);
        case LANE_ATOMIC_CAS: return (uint64_t)InterlockedCompareExchange64(q, (LONG64)b, (LONG64)a);
        }
    }
    (void)order;
    return 0;
}

#endif
