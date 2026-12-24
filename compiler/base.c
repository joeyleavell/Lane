// base.c: Windows implementations of the base.h platform layer.

#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <windows.h>
#include <psapi.h>
#include <shellapi.h>
#pragma comment(lib, "shell32.lib")   // CommandLineToArgvW (lane run arguments)

#define ARENA_COMMIT_CHUNK MB(1)

// Commits memory (at `at`, or anywhere when NULL), or ends the compiler saying what it was for. Windows
// refuses for a moment while its page file grows or another program lets go of memory: tried for 1 s.
static void *memory_commit(void *at, u64 size, const char *what) {
    for (u32 i = 0; i < 50; i++) {
        void *p = VirtualAlloc(at, (SIZE_T)size, at ? MEM_COMMIT : MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE);
        if (p) return p;
        Sleep(20);
    }
    fprintf(stderr, "fatal: out of memory %s\n", what);
    exit(1);
}

static Arena arena_reserve(u64 size) {
    Arena a = {0};
    a.base = (u8 *)VirtualAlloc(NULL, (SIZE_T)size, MEM_RESERVE, PAGE_NOACCESS);
    if (!a.base) {
        fprintf(stderr, "fatal: could not reserve %llu bytes of address space\n", (unsigned long long)size);
        exit(1);
    }
    a.reserved = size;
    return a;
}

static void arena_release(Arena *a) {
    if (a->base) VirtualFree(a->base, 0, MEM_RELEASE);
    memset(a, 0, sizeof(*a));
}

static void *arena_push(Arena *a, u64 size, u64 align) {
    u64 start = (a->used + (align - 1)) & ~(align - 1);
    u64 end   = start + size;
    if (end > a->reserved) {
        fprintf(stderr, "fatal: arena exhausted (%llu of %llu bytes)\n",
                (unsigned long long)end, (unsigned long long)a->reserved);
        exit(1);
    }
    if (end > a->committed) {
        u64 new_commit = (end + ARENA_COMMIT_CHUNK - 1) & ~(ARENA_COMMIT_CHUNK - 1);
        if (new_commit > a->reserved) new_commit = a->reserved;
        memory_commit(a->base + a->committed, new_commit - a->committed, "committing arena");
        a->committed = new_commit;   // freshly committed pages are already zero
    }
    a->used = end;
    return a->base + start;          // never reused below `used`, so it is still zero
}

static void arena_reset(Arena *a, u64 mark) {
    // Re-zero the region being handed back so arena_push keeps returning zeroed memory.
    if (mark < a->used) memset(a->base + mark, 0, (size_t)(a->used - mark));
    a->used = mark;
}

static bool read_entire_file(Arena *a, const char *path, Str *out) {
    HANDLE h = CreateFileA(path, GENERIC_READ, FILE_SHARE_READ, NULL, OPEN_EXISTING,
                           FILE_ATTRIBUTE_NORMAL | FILE_FLAG_SEQUENTIAL_SCAN, NULL);
    if (h == INVALID_HANDLE_VALUE) return false;

    LARGE_INTEGER size;
    if (!GetFileSizeEx(h, &size) || size.QuadPart > 0x7FFFFFFF) {
        CloseHandle(h);
        return false;
    }

    // One extra zero byte so the lexer can always peek one past the end.
    char *buf = (char *)arena_push(a, (u64)size.QuadPart + 1, 16);
    DWORD read = 0;
    BOOL ok = ReadFile(h, buf, (DWORD)size.QuadPart, &read, NULL);
    CloseHandle(h);
    if (!ok || read != (DWORD)size.QuadPart) return false;

    out->ptr = buf;
    out->len = (i64)read;
    return true;
}

static u64 time_now_ns(void) {
    static LARGE_INTEGER freq;
    if (!freq.QuadPart) QueryPerformanceFrequency(&freq);
    LARGE_INTEGER t;
    QueryPerformanceCounter(&t);
    return (u64)((double)t.QuadPart * 1e9 / (double)freq.QuadPart);
}
