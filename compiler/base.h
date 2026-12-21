// base.h: fixed-width types, strings, arenas, files and timing.
// The whole compiler is one translation unit (see main.c), so this header is
// included exactly once and needs no include guard beyond #pragma once.
#pragma once

#include <stdarg.h>
#include <stdint.h>
#include <stddef.h>
#include <stdbool.h>
#include <string.h>
#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <xmmintrin.h>

typedef uint8_t  u8;
typedef uint16_t u16;
typedef uint32_t u32;
typedef uint64_t u64;
typedef int8_t   i8;
typedef int16_t  i16;
typedef int32_t  i32;
typedef int64_t  i64;
typedef float    f32;
typedef double   f64;

#define KB(n) ((u64)(n) << 10)
#define MB(n) ((u64)(n) << 20)
#define GB(n) ((u64)(n) << 30)
#define ARRAY_COUNT(a) (sizeof(a) / sizeof((a)[0]))

// ---------------------------------------------------------------------------
// Strings: pointer + length, never NUL-terminated by contract.

typedef struct Str {
    const char *ptr;
    i64         len;
} Str;

#define STR(lit) ((Str){ (lit), (i64)sizeof(lit) - 1 })

static bool str_eq(Str a, Str b) {
    return a.len == b.len && memcmp(a.ptr, b.ptr, (size_t)a.len) == 0;
}

// ---------------------------------------------------------------------------
// Arena: one large virtual reservation, committed in chunks as it grows.
// All compiler memory comes from arenas; nothing is freed individually.

typedef struct Arena {
    u8 *base;
    u64 used;
    u64 committed;
    u64 reserved;
} Arena;

static Arena arena_reserve(u64 size);
static void  arena_release(Arena *a);
static void *arena_push(Arena *a, u64 size, u64 align);   // zeroed memory
static void  arena_reset(Arena *a, u64 mark);

#define arena_array(a, T, n) ((T *)arena_push((a), sizeof(T) * (u64)(n), _Alignof(T)))
#define arena_item(a, T)     arena_array(a, T, 1)

// ---------------------------------------------------------------------------
// Platform

static bool read_entire_file(Arena *a, const char *path, Str *out);
static u64  time_now_ns(void);
static u64 g_time_read, g_time_lex, g_time_parse, g_time_manifest, g_time_load;   // LANE_TIME

// The compiler version (lane version; written into debug info).
#define LANE_VERSION "0.0.22-bootstrap"
