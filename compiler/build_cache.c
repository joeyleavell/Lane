// Per-output build records. Only fixed-size digests are read from disk.
// A missing, truncated or unreadable record (or artifact) is a cache miss.
#include <bcrypt.h>
#pragma comment(lib, "bcrypt.lib")

typedef struct BuildHash {
    BCRYPT_HASH_HANDLE handle;
    bool ok;
} BuildHash;

typedef struct BuildRecord {
    u8 inputs[32], sources[32], artifacts[32];
} BuildRecord;

static BuildHash build_hash_start(void) {
    static BCRYPT_ALG_HANDLE alg;
    BuildHash h = {0};
    if (!alg && BCryptOpenAlgorithmProvider(&alg, BCRYPT_SHA256_ALGORITHM, NULL, 0) < 0) return h;
    h.ok = BCryptCreateHash(alg, &h.handle, NULL, 0, NULL, 0, 0) >= 0;
    return h;
}

static bool build_hash_end(BuildHash *h, u8 digest[32]) {
    bool ok = h->ok && BCryptFinishHash(h->handle, digest, 32, 0) >= 0;
    if (h->handle) BCryptDestroyHash(h->handle);
    return ok;
}

static void build_hash_bytes(BuildHash *h, const void *p, u64 n) {
    if (!h->ok) return;
    h->ok = n <= UINT32_MAX && BCryptHashData(h->handle, (PUCHAR)&n, sizeof n, 0) >= 0
         && (!n || BCryptHashData(h->handle, (PUCHAR)p, (ULONG)n, 0) >= 0);
}

static void build_hash_string(BuildHash *h, const char *s) {
    build_hash_bytes(h, s, strlen(s));
}

static void build_hash_file(BuildHash *h, const char *path) {
    build_hash_string(h, path);
    HANDLE f = CreateFileA(path, GENERIC_READ, FILE_SHARE_READ, NULL, OPEN_EXISTING, FILE_FLAG_SEQUENTIAL_SCAN, NULL);
    if (f == INVALID_HANDLE_VALUE) { h->ok = false; return; }
    u8 buf[65536];
    DWORD n;
    while (h->ok) {
        if (!ReadFile(f, buf, sizeof buf, &n, NULL)) { h->ok = false; break; }
        if (!n) break;
        build_hash_bytes(h, buf, n);
    }
    CloseHandle(f);
}

// A file's contents through a fast 256-bit hash (four multiply-mix lanes), then its digest into h:
// for build outputs (tens of MB each build), where SHA-256 took 26 ms of the editor's build.
// It only tells changed outputs apart; nothing adversarial reaches it.
static u64 fast_mix(u64 x) { x ^= x >> 32; x *= 0xD6E8FEB86659FD93ull; x ^= x >> 32; x *= 0xD6E8FEB86659FD93ull; return x ^ (x >> 32); }
static void build_hash_file_fast(BuildHash *h, const char *path) {
    build_hash_string(h, path);
    HANDLE f = CreateFileA(path, GENERIC_READ, FILE_SHARE_READ, NULL, OPEN_EXISTING, FILE_FLAG_SEQUENTIAL_SCAN, NULL);
    if (f == INVALID_HANDLE_VALUE) { h->ok = false; return; }
    static u8 buf[1 << 20];   // (one build thread hashes)
    u64 lane[4] = { 0x243F6A8885A308D3ull, 0x13198A2E03707344ull, 0xA4093822299F31D0ull, 0x082EFA98EC4E6C89ull }, total = 0;
    DWORD n;
    while (h->ok) {
        if (!ReadFile(f, buf, sizeof buf, &n, NULL)) { h->ok = false; break; }
        if (!n) break;
        DWORD whole = n & ~31u;
        for (DWORD i = 0; i < whole; i += 32) {
            for (u32 k = 0; k < 4; k++) {
                u64 w;
                memcpy(&w, buf + i + 8 * k, 8);
                lane[k] = (lane[k] ^ w) * 0x9E3779B97F4A7C15ull;
                lane[k] ^= lane[k] >> 29;
            }
        }
        for (DWORD i = whole; i < n; i++) lane[i & 3] = (lane[i & 3] ^ buf[i]) * 0x100000001B3ull;
        total += n;
    }
    CloseHandle(f);
    u64 out[4];
    for (u32 k = 0; k < 4; k++) out[k] = fast_mix(lane[k] ^ total ^ (u64)k << 56);
    build_hash_bytes(h, out, sizeof out);
}

// Both caches use the same dependency graph. std.fmt itself declares sinks.
static bool next_dependency(Checker *c, u32 index, u32 *cursor, u32 *dep) {
    Module *m = c->modules[index];
    while (*cursor < m->sym_count) {
        Symbol *s = c->syms[m->syms[(*cursor)++]];
        if (s->kind == SYM_IMPORT) { *dep = s->import_module; return true; }
    }
    if ((*cursor)++ == m->sym_count && m->uses_fmt && c->fmt_module && c->fmt_module != index + 1) {
        *dep = c->fmt_module - 1;
        return true;
    }
    return false;
}

// One digest per module, shared by every output that imports it.
static bool build_hash_module(Checker *c, u32 index) {
    Module *m = c->modules[index];
    if (m->hashed) return true;
    if (m->hashing) return false;
    m->hashing = true;
    BuildHash own = build_hash_start();
    build_hash_string(&own, m->key);
    for (u32 i = 0; i < m->unit_count; i++) {
        Unit *u = &m->units[i];
        build_hash_string(&own, u->path);
        build_hash_bytes(&own, u->text.ptr, u->text.len);
    }
    if (!build_hash_end(&own, m->source_hash)) return false;
    BuildHash full = build_hash_start();
    build_hash_bytes(&full, m->source_hash, 32);
    u32 cursor = 0, dep;
    while (next_dependency(c, index, &cursor, &dep)) {
        if (!build_hash_module(c, dep)) { full.ok = false; break; }
        build_hash_bytes(&full, c->modules[dep]->implementation, 32);
    }
    m->hashed = build_hash_end(&full, m->implementation);
    return m->hashed;
}

static bool build_sources(Checker *c, const char *root, u8 digest[32]) {
    for (u32 i = 0; i < c->module_count; i++) {
        if (_stricmp(c->modules[i]->key, root)) continue;
        if (!build_hash_module(c, i)) return false;
        memcpy(digest, c->modules[i]->implementation, 32);
        return true;
    }
    return false; // e.g. a root outside the project tree
}

static bool build_compiler_digest(u8 digest[32]) {
    char path[MAX_PATH];
    DWORD n = GetModuleFileNameA(NULL, path, MAX_PATH);
    if (!n || n >= MAX_PATH) return false;
    BuildHash h = build_hash_start();
    build_hash_file(&h, path);
    return build_hash_end(&h, digest);
}

static bool build_key(const u8 compiler[32], const char *dir, const char *kind,
                      bool debug, u32 lanes, const void *targets, u64 target_bytes, u8 key[32]) {
    BuildHash h = build_hash_start();
    build_hash_bytes(&h, compiler, 32);
    build_hash_string(&h, dir);
    build_hash_string(&h, kind);
    if (!strcmp(kind, "exe") || !strcmp(kind, "dll")) {
        char path[MAX_PATH];
        build_hash_bytes(&h, &debug, sizeof debug);
        build_hash_bytes(&h, &n2_opt, sizeof n2_opt);
        bool llvm = llvm_selected();
        build_hash_bytes(&h, &llvm, sizeof llvm);
        if (llvm) {   // the release backend: which clang, and its flags
            WIN32_FILE_ATTRIBUTE_DATA fa;   // (its path, size and time: hashing 100 MB of clang each build would be slow)
            if (find_llvm_tool("clang.exe", path, sizeof path) && GetFileAttributesExA(path, GetFileExInfoStandard, &fa)) {
                build_hash_string(&h, path);
                build_hash_bytes(&h, &fa.nFileSizeLow, sizeof fa.nFileSizeLow);
                build_hash_bytes(&h, &fa.ftLastWriteTime, sizeof fa.ftLastWriteTime);
            } else h.ok = false;
            const char *flags = getenv("LANE_LLVM_FLAGS");
            build_hash_string(&h, flags ? flags : "");
        }
        build_hash_bytes(&h, targets, target_bytes);
        if (find_runtime_obj(path, sizeof path)) build_hash_file(&h, path);
        else h.ok = false;
        if (find_lld_link(path, sizeof path)) build_hash_string(&h, path);
        else h.ok = false;
        const char *vars[] = {"LANE_NO_INLINE", "LANE_NO_REGALLOC", "LIB", "VULKAN_SDK"};
        for (u32 i = 0; i < ARRAY_COUNT(vars); i++) {
            const char *value = getenv(vars[i]);
            build_hash_string(&h, value ? value : "");
        }
    } else {
        build_hash_bytes(&h, &lanes, sizeof lanes);
        build_hash_string(&h, getenv("LANE_GPU_MASKED") ? "masked" : "default");
    }
    return build_hash_end(&h, key);
}

// bin: "exe" or "dll" for a native output (its object, binary and PDB); NULL for SPIR-V.
static bool build_artifacts(Arena *arena, const char *dir, Str name, const char *bin, u8 digest[32]) {
    BuildHash h = build_hash_start();
    char path[1600];
    if (bin) {
        snprintf(path, sizeof path, "%s\\.compiler", dir);
        build_hash_file_fast(&h, path);
        const char *ext[] = {"obj", bin, "pdb"};
        for (u32 i = 0; i < ARRAY_COUNT(ext); i++) {
            snprintf(path, sizeof path, "%s\\%.*s.%s", dir, (int)name.len, name.ptr, ext[i]);
            build_hash_file_fast(&h, path);
        }
    } else {
        PathList files = {0};
        snprintf(path, sizeof path, "%s\\*", dir);
        WIN32_FIND_DATAA fd;
        HANDLE f = FindFirstFileA(path, &fd);
        if (f == INVALID_HANDLE_VALUE) h.ok = false;
        else {
            do {
                if (fd.dwFileAttributes & FILE_ATTRIBUTE_DIRECTORY) continue;
                if (ends_with(fd.cFileName, ".spv") || ends_with(fd.cFileName, ".json"))
                    path_list_add(arena, &files, fd.cFileName);
            } while (FindNextFileA(f, &fd));
            if (GetLastError() != ERROR_NO_MORE_FILES) h.ok = false;
            FindClose(f);
        }
        if (files.count) qsort(files.items, files.count, sizeof(char *), compare_cstr);
        for (u32 i = 0; i < files.count; i++) {
            snprintf(path, sizeof path, "%s\\%s", dir, files.items[i]);
            build_hash_file_fast(&h, path);
        }
    }
    return build_hash_end(&h, digest);
}

static bool build_cached(Arena *arena, const char *path, const char *dir, Str name, const char *exe, BuildRecord *record) {
    FILE *f = fopen(path, "rb");
    if (!f) return false;
    BuildRecord old;
    bool ok = fread(&old, sizeof old, 1, f) == 1 && fgetc(f) == EOF && !ferror(f);
    fclose(f);
    return ok && !memcmp(old.inputs, record->inputs, sizeof old.inputs)
        && !memcmp(old.sources, record->sources, sizeof old.sources)
        && build_artifacts(arena, dir, name, exe, record->artifacts)
        && !memcmp(old.artifacts, record->artifacts, sizeof old.artifacts);
}

static void build_remember(Arena *arena, const char *path, const char *dir, Str name, const char *exe, BuildRecord *record) {
    if (!build_artifacts(arena, dir, name, exe, record->artifacts)) return;
    FILE *f = fopen(path, "wb");
    if (!f) return;
    bool ok = fwrite(record, sizeof *record, 1, f) == 1;
    if (fclose(f) || !ok) DeleteFileA(path);
}
