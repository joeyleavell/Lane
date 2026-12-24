// native_exe.c: executables. A program's `main` and everything it reaches
// compile to one COFF object file, linked by lld-link with the CPU runtime
// (runtime/cpu/lane_cpu.c, built next to lane.exe as lane_cpu.obj).
//
// The object has three sections:
//   .text   the code; lane_main is the program's main
//   .data   __lane_data (constant data: strings, constant arrays), then
//           __lane_globals (module variables, with the values the
//           interpreter computes for their initializers at build time)
//   .rdata  __lane_strings: "file:line:col: ..." messages for failures
// Absolute addresses in the code are ADDR64 relocations.

// The extern "C" functions the CPU runtime defines.
static const char *const native_runtime_externs[] = {
    "lane_arena_reserve", "lane_arena_release", "lane_arena_push", "lane_pool_create",
    "lane_print", "lane_print_i64", "lane_print_u64", "lane_print_f64", "lane_time_ns",
    "lane_fs_read", "lane_fs_write", "lane_os_args", "lane_os_env", "lane_fmt_f64", "lane_parse_f64",
    "lane_atomic_load_32", "lane_atomic_load_64", "lane_atomic_store_32", "lane_atomic_store_64",
    "lane_atomic_add_32", "lane_atomic_add_64", "lane_atomic_exchange_32", "lane_atomic_exchange_64",
    "lane_atomic_cas_32", "lane_atomic_cas_64", "lane_thread_spawn", "lane_thread_join", "lane_c_callback",
};

// The libraries extern "C" functions name with @link, for the linker.
static char native_libs[32][72];
static u32 native_lib_count;

static void native_add_lib(Str name) {
    for (u32 i = 0; i < native_lib_count; i++) {
        if (strlen(native_libs[i]) == (size_t)name.len + 4 && memcmp(native_libs[i], name.ptr, (size_t)name.len) == 0) return;
    }
    if (native_lib_count < ARRAY_COUNT(native_libs)) snprintf(native_libs[native_lib_count++], 72, "%.*s.lib", (int)name.len, name.ptr);
}

static bool native_runtime_has(Str name) {
    for (u32 i = 0; i < ARRAY_COUNT(native_runtime_externs); i++) {
        if (str_eq(name, (Str){ native_runtime_externs[i], (i64)strlen(native_runtime_externs[i]) })) return true;
    }
    return false;
}

// ---------------------------------------------------------------------------
// COFF

typedef struct CoffReloc {
    u32 at;
    u32 sym;
    u16 type;   // 0: IMAGE_REL_AMD64_ADDR64; else the COFF type (3: ADDR32NB)
} CoffReloc;

typedef struct CoffBuf {
    u8 *p;
    u64 n, cap;
} CoffBuf;

static void cb_bytes(CoffBuf *b, const void *data, u64 n) {
    if (b->n + n > b->cap) {
        u64 cap = (b->cap + n) * 2 + 4096;
        u8 *p = realloc(b->p, cap);
        b->p = p;
        b->cap = cap;
    }
    if (data) memcpy(b->p + b->n, data, n); else memset(b->p + b->n, 0, n);
    b->n += n;
}

static void cb_u16(CoffBuf *b, u16 v) { cb_bytes(b, &v, 2); }
static void cb_u32(CoffBuf *b, u32 v) { cb_bytes(b, &v, 4); }

typedef struct CoffSection {
    const char *name;
    const u8   *data;
    u32         size;
    CoffReloc  *relocs;
    u32         reloc_count;
    u32         flags;
    u32         data_at, reloc_at;   // file offsets
} CoffSection;

typedef struct CoffSymbol {
    const char *name;
    u32         value;
    i16         section;   // 1-based; 0: undefined
    u8          external;
    u8          function;
} CoffSymbol;

static bool coff_write(const char *path, CoffSection *secs, u32 nsec, CoffSymbol *syms, u32 nsym) {
    CoffBuf b = { 0 };
    CoffBuf strtab = { 0 };
    cb_u32(&strtab, 0);   // size, patched below
    // Layout: header, section headers, each section's data then its relocations, symbols, strings.
    u64 at = 20 + 40ull * nsec;
    for (u32 i = 0; i < nsec; i++) {
        secs[i].data_at = (u32)at;
        at += secs[i].size;
        secs[i].reloc_at = (u32)at;
        bool overflow = secs[i].reloc_count >= 0xFFFF;
        at += 10ull * (secs[i].reloc_count + overflow);
    }
    u32 symtab_at = (u32)at;
    cb_u16(&b, 0x8664);              // Machine: x64
    cb_u16(&b, (u16)nsec);
    cb_u32(&b, 0);                   // TimeDateStamp: 0, so builds are reproducible
    cb_u32(&b, symtab_at);
    cb_u32(&b, nsym);
    cb_u16(&b, 0);                   // no optional header
    cb_u16(&b, 0);
    for (u32 i = 0; i < nsec; i++) {
        char name[8] = { 0 };
        memcpy(name, secs[i].name, strlen(secs[i].name));
        cb_bytes(&b, name, 8);
        cb_u32(&b, 0);               // VirtualSize
        cb_u32(&b, 0);               // VirtualAddress
        cb_u32(&b, secs[i].size);
        cb_u32(&b, secs[i].size ? secs[i].data_at : 0);
        bool overflow = secs[i].reloc_count >= 0xFFFF;
        cb_u32(&b, secs[i].reloc_count ? secs[i].reloc_at : 0);
        cb_u32(&b, 0);               // line numbers
        cb_u16(&b, overflow ? 0xFFFF : (u16)secs[i].reloc_count);
        cb_u16(&b, 0);
        cb_u32(&b, secs[i].flags | (overflow ? 0x01000000u : 0));   // IMAGE_SCN_LNK_NRELOC_OVFL
    }
    for (u32 i = 0; i < nsec; i++) {
        cb_bytes(&b, secs[i].data, secs[i].size);
        if (secs[i].reloc_count >= 0xFFFF) {   // the real count, in the first record
            cb_u32(&b, secs[i].reloc_count + 1);
            cb_u32(&b, 0);
            cb_u16(&b, 0);
        }
        for (u32 r = 0; r < secs[i].reloc_count; r++) {
            cb_u32(&b, secs[i].relocs[r].at);
            cb_u32(&b, secs[i].relocs[r].sym);
            cb_u16(&b, secs[i].relocs[r].type ? secs[i].relocs[r].type : 1);   // default IMAGE_REL_AMD64_ADDR64
        }
    }
    for (u32 i = 0; i < nsym; i++) {
        u32 len = (u32)strlen(syms[i].name);
        if (len <= 8) {
            char name[8] = { 0 };
            memcpy(name, syms[i].name, len);
            cb_bytes(&b, name, 8);
        } else {
            cb_u32(&b, 0);
            cb_u32(&b, (u32)strtab.n);
            cb_bytes(&strtab, syms[i].name, len + 1);
        }
        cb_u32(&b, syms[i].value);
        cb_u16(&b, (u16)syms[i].section);
        cb_u16(&b, syms[i].function ? 0x20 : 0);
        u8 cls = syms[i].external ? 2 : 3;   // IMAGE_SYM_CLASS_EXTERNAL / STATIC
        cb_bytes(&b, &cls, 1);
        u8 aux = 0;
        cb_bytes(&b, &aux, 1);
    }
    u32 strsize = (u32)strtab.n;
    memcpy(strtab.p, &strsize, 4);
    cb_bytes(&b, strtab.p, strtab.n);
    FILE *f = fopen(path, "wb");
    bool ok = f && fwrite(b.p, 1, b.n, f) == b.n;
    if (f && fclose(f)) ok = false;
    free(b.p);
    free(strtab.p);
    return ok;
}

// ---------------------------------------------------------------------------
// CodeView debug info (.debug$S): for each function a symbol (its name, code
// range and frame) and a line table, plus the file table. lld-link turns it
// into a PDB, which debuggers and the runtime's crash report read.
//
// Records: S_OBJNAME, S_COMPILE3, then per function S_GPROC32, S_FRAMEPROC,
// S_END. Addresses are relocations against .text: IMAGE_REL_AMD64_SECREL
// (offset) and IMAGE_REL_AMD64_SECTION (section index).

enum { CV_SYMBOLS = 0xF1, CV_LINES = 0xF2, CV_STRINGS = 0xF3, CV_FILES = 0xF4 };
enum { S_END = 0x0006, S_FRAMEPROC = 0x1012, S_OBJNAME = 0x1101, S_GPROC32 = 0x1110, S_COMPILE3 = 0x113C };
enum { REL_SECTION = 0x0A, REL_SECREL = 0x0B };

static void cb_pad4(CoffBuf *b) { while (b->n & 3) cb_bytes(b, NULL, 1); }
static void cb_u8(CoffBuf *b, u8 v) { cb_bytes(b, &v, 1); }

// A symbol record: u16 length, u16 kind, data, padded to 4 bytes. Returns
// the offset of its data in b.
static u32 cv_record_begin(CoffBuf *b, u16 kind) {
    cb_u16(b, 0);   // length, patched by cv_record_end
    cb_u16(b, kind);
    return (u32)b->n;
}
static void cv_record_end(CoffBuf *b, u32 data_at) {
    cb_pad4(b);
    u16 len = (u16)(b->n - data_at + 2);
    memcpy(b->p + data_at - 4, &len, 2);
}

// A subsection: u32 kind, u32 length, data (padded to 4 bytes).
static u32 cv_sub_begin(CoffBuf *b, u32 kind) { cb_u32(b, kind); cb_u32(b, 0); return (u32)b->n; }
static void cv_sub_end(CoffBuf *b, u32 data_at) {
    u32 len = (u32)(b->n - data_at);
    memcpy(b->p + data_at - 4, &len, 4);
    cb_pad4(b);
}

// ---------------------------------------------------------------------------
// CodeView types (.debug$T). Indices from 0x1000; scalars are predefined.
// Two layouts of a Lane type: memory (resident locals, pointees) and slot
// (an SSA value in the frame or registers: one member per leaf, a varying
// leaf as its 8 lanes).

enum { LF_POINTER = 0x1002, LF_FIELDLIST = 0x1203, LF_INDEX = 0x1404, LF_ARRAY = 0x1503, LF_STRUCTURE = 0x1505, LF_MEMBER = 0x150D };
enum { T_BOOL08 = 0x30, T_BOOL32 = 0x32, T_REAL32 = 0x40, T_REAL64 = 0x41, T_REAL16 = 0x46, T_INT1 = 0x68, T_UINT1 = 0x69,
       T_INT2 = 0x72, T_UINT2 = 0x73, T_INT4 = 0x74, T_UINT4 = 0x75, T_INT8 = 0x76, T_UINT8 = 0x77, T_64PVOID = 0x603 };

typedef struct CvTypes {
    NGen   *G;
    CoffBuf b;
    u32     next;
    u32    *mem, *slot_u, *slot_v;   // per TypeId: index, or 0 when not made yet
    u32     cap;
} CvTypes;

static void cvt_numeric(CoffBuf *b, u64 v) {
    if (v < 0x8000) cb_u16(b, (u16)v);
    else if (v <= 0xFFFFFFFFull) { cb_u16(b, 0x8004); cb_u32(b, (u32)v); }   // LF_ULONG
    else { cb_u16(b, 0x800A); cb_bytes(b, &v, 8); }                          // LF_UQUADWORD
}

static u32 cvt_begin(CvTypes *T, u16 kind) { cb_u16(&T->b, 0); cb_u16(&T->b, kind); return (u32)T->b.n; }
static u32 cvt_end(CvTypes *T, u32 at) {
    while (T->b.n & 3) cb_u8(&T->b, (u8)(0xF0 | (4 - (T->b.n & 3))));   // LF_PAD3, LF_PAD2, LF_PAD1
    u64 full = T->b.n - at + 2;
    if (full > 0xFFFF) full = 0xFFFF;   // (never: long field lists are split; a wrapped length crashed lld-link)
    u16 len = (u16)full;
    memcpy(T->b.p + at - 4, &len, 2);
    return T->next++;
}

static u32 cvt_pointer(CvTypes *T, u32 to) {
    u32 r = cvt_begin(T, LF_POINTER);
    cb_u32(&T->b, to);
    cb_u32(&T->b, 0x0C | 8u << 13);   // 64-bit pointer, 8 bytes
    return cvt_end(T, r);
}

static u32 cvt_array(CvTypes *T, u32 elem, u64 size) {
    u32 r = cvt_begin(T, LF_ARRAY);
    cb_u32(&T->b, elem);
    cb_u32(&T->b, T_UINT8);
    cvt_numeric(&T->b, size);
    cb_u8(&T->b, 0);
    return cvt_end(T, r);
}

typedef struct CvMember {
    const char *name;
    u32         type;
    u64         offset;
} CvMember;

// A structure (fields first, then the record). `name` must be unique per layout.
// A record's length is 16 bits, so a long field list (a big struct's slot layout: a member
// per leaf, a varying leaf's 8 lanes each) is split into records that continue through
// LF_INDEX, the last first (a record refers only to earlier ones). One record of more than
// 64 KB wrapped its length and crashed lld-link writing the PDB (LaneEngine's renderer,
// 5.8 KB, with a frame graph of 128 barriers).
static u32 cvt_struct(CvTypes *T, const char *name, CvMember *m, u32 n, u64 size) {
    CoffBuf mb = { 0 };
    u64 *start = malloc(sizeof(u64) * (n + 1));
    for (u32 i = 0; i < n; i++) {
        start[i] = mb.n;
        cb_u16(&mb, LF_MEMBER);
        cb_u16(&mb, 3);   // public
        cb_u32(&mb, m[i].type);
        cvt_numeric(&mb, m[i].offset);
        cb_bytes(&mb, m[i].name, strlen(m[i].name) + 1);
        while (mb.n & 3) cb_u8(&mb, (u8)(0xF0 | (4 - (mb.n & 3))));
    }
    start[n] = mb.n;
    // chunks of whole members, each under 0xFF00 bytes with its LF_INDEX
    u32 *cut = malloc(sizeof(u32) * (n + 2)), ncut = 0;
    cut[ncut++] = 0;
    for (u32 i = 0; i < n; i++)
        if (start[i + 1] - start[cut[ncut - 1]] > 0xFF00 - 8 && i > cut[ncut - 1]) cut[ncut++] = i;
    cut[ncut] = n;
    u32 next = 0;
    for (u32 c = ncut; c-- > 0;) {
        u32 r = cvt_begin(T, LF_FIELDLIST);
        cb_bytes(&T->b, mb.p + start[cut[c]], start[cut[c + 1]] - start[cut[c]]);
        if (next) { cb_u16(&T->b, LF_INDEX); cb_u16(&T->b, 0); cb_u32(&T->b, next); }
        next = cvt_end(T, r);
    }
    u32 fields = next;
    free(mb.p);
    free(start);
    free(cut);
    u32 r = cvt_begin(T, LF_STRUCTURE);
    cb_u16(&T->b, (u16)(n > 0xFFFF ? 0xFFFF : n));
    cb_u16(&T->b, 0);         // properties
    cb_u32(&T->b, fields);
    cb_u32(&T->b, 0);         // derived
    cb_u32(&T->b, 0);         // vshape
    cvt_numeric(&T->b, size);
    cb_bytes(&T->b, name, strlen(name) + 1);
    return cvt_end(T, r);
}

static u32 cvt_int(u32 bytes, bool sg) {
    if (bytes <= 1) return sg ? T_INT1 : T_UINT1;
    if (bytes <= 2) return sg ? T_INT2 : T_UINT2;
    if (bytes <= 4) return sg ? T_INT4 : T_UINT4;
    return sg ? T_INT8 : T_UINT8;
}

static void cvt_grow(CvTypes *T) {
    u32 need = T->G->t->count + 1;
    if (need <= T->cap) return;
    u32 cap = need + 256;
    u32 *a = arena_array(T->G->arena, u32, cap), *b = arena_array(T->G->arena, u32, cap), *c = arena_array(T->G->arena, u32, cap);
    if (T->cap) { memcpy(a, T->mem, 4 * T->cap); memcpy(b, T->slot_u, 4 * T->cap); memcpy(c, T->slot_v, 4 * T->cap); }
    T->mem = a; T->slot_u = b; T->slot_v = c; T->cap = cap;
}

static const char *const cvt_comp[] = { "x", "y", "z", "w" };

// The memory layout of a Lane type.
static u32 cvt_mem(CvTypes *T, TypeId id) {
    NGen *G = T->G;
    cvt_grow(T);
    if (T->mem[id]) return T->mem[id];
    const Type ty = *type_get(G->t, id);
    char tn[256], name[300];
    u32 r = 0;
    switch ((TypeKind)ty.kind) {
    case TY_BOOL: r = T_BOOL08; break;
    case TY_INT: r = cvt_int((ty.bits + 7) / 8, (ty.flags & TF_SIGNED) != 0); break;
    case TY_FLOAT: r = ty.bits == 64 ? T_REAL64 : ty.bits == 32 ? T_REAL32 : T_REAL16; break;
    case TY_ENUM: case TY_PACKED: {
        const Type *b = type_get(G->t, G->c->syms[ty.decl]->backing);
        r = cvt_int((b->bits + 7) / 8, (b->flags & TF_SIGNED) != 0);
    } break;
    case TY_TEXTURE: case TY_SAMPLER: r = T_UINT4; break;
    case TY_ACCEL: r = T_UINT8; break;
    case TY_PTR: {
        T->mem[id] = T_64PVOID;   // while the pointee is made (a pointer back to its own struct)
        u32 to = cvt_mem(T, ty.elem);
        r = cvt_pointer(T, to ? to : T_64PVOID);
    } break;
    case TY_ARRAY: r = cvt_array(T, cvt_mem(T, ty.elem), type_size(G->c, id)); break;
    case TY_SLICE: {
        T->mem[id] = T_64PVOID;
        CvMember m[2] = { { "ptr", cvt_pointer(T, cvt_mem(T, ty.elem)), 0 }, { "len", T_UINT8, 8 } };
        snprintf(name, sizeof name, "%s", TN(G->c, id, tn));
        r = cvt_struct(T, name, m, 2, 16);
    } break;
    case TY_VECTOR: case TY_MATRIX: {
        if (ty.kind == TY_MATRIX) {   // columns
            TypeId col = type_vector(G->t, ty.elem, ty.bits);
            r = cvt_array(T, cvt_mem(T, col), type_size(G->c, id));
            break;
        }
        CvMember m[16];
        u32 n = (u32)ty.count < 16 ? (u32)ty.count : 16;
        u64 es = type_size(G->c, ty.elem);
        char *names = arena_array(G->arena, char, 16 * 8);
        for (u32 i = 0; i < n; i++) {
            if (n <= 4) m[i].name = cvt_comp[i];
            else { snprintf(names + 8 * i, 8, "[%u]", i); m[i].name = names + 8 * i; }
            m[i].type = cvt_mem(T, ty.elem);
            m[i].offset = es * i;
        }
        snprintf(name, sizeof name, "%s", TN(G->c, id, tn));
        r = cvt_struct(T, name, m, n, type_size(G->c, id));
    } break;
    case TY_STRUCT: case TY_RESOURCES: {
        T->mem[id] = T_64PVOID;
        Symbol *s = G->c->syms[ty.decl];
        type_size(G->c, id);
        CvMember *m = arena_array(G->arena, CvMember, s->field_count + 1);
        for (u32 i = 0; i < s->field_count; i++) {
            char *fn = arena_array(G->arena, char, (u64)s->fields[i].name.len + 1);
            memcpy(fn, s->fields[i].name.ptr, (size_t)s->fields[i].name.len);
            m[i] = (CvMember){ fn, cvt_mem(T, s->fields[i].type), s->fields[i].offset };
        }
        snprintf(name, sizeof name, "%s", TN(G->c, id, tn));
        r = cvt_struct(T, name, m, s->field_count, type_size(G->c, id));
    } break;
    case TY_TUPLE: {
        u32 n = type_tuple_count(G->t, id);
        CvMember *m = arena_array(G->arena, CvMember, n + 1);
        for (u32 i = 0; i < n; i++) {
            char *fn = arena_array(G->arena, char, 12);
            snprintf(fn, 12, "_%u", i);
            m[i] = (CvMember){ fn, cvt_mem(T, type_tuple_elem(G->t, id, i)), tuple_offset(G->c, id, i) };
        }
        snprintf(name, sizeof name, "%s", TN(G->c, id, tn));
        r = cvt_struct(T, name, m, n, type_size(G->c, id));
    } break;
    default: r = T_UINT1; break;
    }
    T->mem[id] = r;
    return r;
}

// The leaves of a type in slot order, with their path names and scalar types.
static void cvt_leaf_paths(NGen *G, TypeId id, const char *prefix, char (*names)[64], TypeId *types, u32 *n, u32 cap) {
    const Type ty = *type_get(G->t, id);
    char p[64];
    switch ((TypeKind)ty.kind) {
    case TY_VECTOR: case TY_MATRIX: case TY_ARRAY: {
        u32 count = ty.kind == TY_MATRIX ? (u32)ty.count * ty.bits : (u32)ty.count;
        for (u32 i = 0; i < count && *n < cap; i++) {
            if (ty.kind == TY_VECTOR && count <= 4) snprintf(p, sizeof p, "%s%s%s", prefix, *prefix ? "." : "", cvt_comp[i]);
            else if (ty.kind == TY_MATRIX) snprintf(p, sizeof p, "%s[%u][%u]", prefix, i / ty.bits, i % ty.bits);
            else snprintf(p, sizeof p, "%s[%u]", prefix, i);
            cvt_leaf_paths(G, ty.elem, p, names, types, n, cap);
        }
        return;
    }
    case TY_SLICE:
        if (*n + 2 > cap) return;
        snprintf(names[*n], 64, "%s%sptr", prefix, *prefix ? "." : "");
        types[(*n)++] = type_ptr(G->t, ty.elem, false);
        snprintf(names[*n], 64, "%s%slen", prefix, *prefix ? "." : "");
        types[(*n)++] = G->t->t_u64;
        return;
    case TY_STRUCT: case TY_RESOURCES: {
        Symbol *s = G->c->syms[ty.decl];
        for (u32 i = 0; i < s->field_count; i++) {
            snprintf(p, sizeof p, "%s%s%.*s", prefix, *prefix ? "." : "", (int)s->fields[i].name.len, s->fields[i].name.ptr);
            cvt_leaf_paths(G, s->fields[i].type, p, names, types, n, cap);
        }
        return;
    }
    case TY_TUPLE:
        for (u32 i = 0; i < type_tuple_count(G->t, id); i++) {
            snprintf(p, sizeof p, "%s%s_%u", prefix, *prefix ? "." : "", i);
            cvt_leaf_paths(G, type_tuple_elem(G->t, id, i), p, names, types, n, cap);
        }
        return;
    default:
        if (*n == cap) return;
        snprintf(names[*n], 64, "%s", *prefix ? prefix : "value");
        types[(*n)++] = id;
        return;
    }
}

// The slot layout of a value: a scalar (or its 8 lanes), or a structure of leaves.
static u32 cvt_slot(CvTypes *T, TypeId id, bool varying) {
    NGen *G = T->G;
    cvt_grow(T);
    u32 *cache = varying ? T->slot_v : T->slot_u;
    if (cache[id]) return cache[id];
    NLeaves *ls = leaves(G, id);
    if (!ls->ok || !ls->n) return T_UINT1;
    char (*names)[64] = (char (*)[64])arena_push(G->arena, (u64)64 * (ls->n + 1), 1);
    TypeId *types = arena_array(G->arena, TypeId, ls->n + 1);
    u32 n = 0;
    cvt_leaf_paths(G, id, "", names, types, &n, ls->n);
    CvMember *m = arena_array(G->arena, CvMember, ls->n + 1);
    for (u32 i = 0; i < ls->n; i++) {
        NLeaf *l = &ls->l[i];
        u32 t;
        if (l->kind == LF_BOOL) t = T_BOOL32;
        else if (l->kind == LF_FLOAT) t = l->bits == 64 ? T_REAL64 : T_REAL32;
        else if (i < n && type_kind(G->t, types[i]) == TY_PTR) t = cvt_mem(T, types[i]);
        else t = cvt_int(l->size, l->sg);
        if (varying) t = cvt_array(T, t, (u64)l->size * NL);
        m[i] = (CvMember){ i < n ? names[i] : "?", t, leaf_offset(G, id, i, varying) };
    }
    u32 r;
    if (ls->n == 1) r = m[0].type;
    else {
        char tn[256], name[320];
        snprintf(name, sizeof name, "%s (%s)", TN(G->c, id, tn), varying ? "lanes" : "leaves");
        r = cvt_struct(T, name, m, ls->n, slot_size(G, id, varying));
    }
    cache[id] = r;
    return r;
}

// A function's type: LF_ARGLIST of its parameters' slot types, LF_PROCEDURE.
static u32 cvt_procedure(CvTypes *T, IrFunc *f) {
    u32 *args = arena_array(T->G->arena, u32, f->param_count + 1);
    for (u32 i = 0; i < f->param_count; i++) {
        bool v = f->kind != FK_FN && f->param_varying[i];
        args[i] = !v && ng_big(T->G, f->param_types[i]) ? cvt_pointer(T, cvt_mem(T, f->param_types[i])) : cvt_slot(T, f->param_types[i], v);
    }
    bool rv = f->kind != FK_FN && f->ret_varying;
    u32 ret = !f->ret || f->ret == T->G->t->t_void ? 0x0003   // T_VOID
            : !rv && ng_big(T->G, f->ret) ? cvt_mem(T, f->ret) : cvt_slot(T, f->ret, rv);
    u32 r = cvt_begin(T, 0x1201);   // LF_ARGLIST
    cb_u32(&T->b, f->param_count);
    for (u32 i = 0; i < f->param_count; i++) cb_u32(&T->b, args[i]);
    u32 list = cvt_end(T, r);
    r = cvt_begin(T, 0x1008);       // LF_PROCEDURE
    cb_u32(&T->b, ret);
    cb_u8(&T->b, 0);                // near C calling convention
    cb_u8(&T->b, 0);
    cb_u16(&T->b, (u16)f->param_count);
    cb_u32(&T->b, list);
    return cvt_end(T, r);
}

// A function's name in debug info: module.function, std modules by their
// name, the program's by its directory.
static void cv_name(NGen *G, IrFunc *f, char *out, u32 cap) {
    const char *mod = G->c->modules[f->module]->display;
    for (const char *q = mod; *q; q++) if (*q == '\\' || *q == '/') mod = q + 1;
    snprintf(out, cap, "%s.%.*s", mod, (int)f->name.len, f->name.ptr);
}

// CodeView register numbers (CV_AMD64_*) of the backend's registers.
static u16 cv_reg(u8 r) {
    static const u16 gpr[16] = { 328, 330, 331, 329, 335, 334, 332, 333, 336, 337, 338, 339, 340, 341, 342, 343 };
    if (r >= 32) return (u16)(154 + (r - 32));             // xmm0 is 154
    return r >= 16 ? (u16)(252 + (r - 16)) : gpr[r];   // ymm0 is 252
}

typedef struct CvRelocs {
    CoffReloc *r;
    u32        n, cap;
    Arena     *arena;
} CvRelocs;

static void cv_reloc(CvRelocs *R, u32 at, u32 sym, u16 type) {
    if (R->n == R->cap) {
        u32 cap = R->cap ? R->cap * 2 : 1024;
        CoffReloc *nr = arena_array(R->arena, CoffReloc, cap);
        if (R->n) memcpy(nr, R->r, sizeof(CoffReloc) * R->n);
        R->r = nr;
        R->cap = cap;
    }
    R->r[R->n++] = (CoffReloc){ at, sym, type };
}

// CV_LVAR_ADDR_RANGE: start (a .text offset, relocated), section, length.
static void cv_addr_range(CoffBuf *b, CvRelocs *R, u32 text_sym, u32 start, u16 len) {
    cv_reloc(R, (u32)b->n, text_sym, REL_SECREL);
    cb_u32(b, start);
    cv_reloc(R, (u32)b->n, text_sym, REL_SECTION);
    cb_u16(b, 0);
    cb_u16(b, len);
}

// S_LOCAL and its S_DEFRANGE_* records for each named local of function i.
static void cv_locals(NGen *G, CvTypes *T, u32 i, CoffBuf *b, CvRelocs *R, u32 text_sym) {
    IrFunc *f = G->m->fns[G->funcs[i].fi];
    Unit *u = &G->c->modules[f->module]->units[f->unit];
    for (u32 vi = 0; vi < G->var_count; vi++) {
        NVar *nv = &G->vars[vi];
        if (nv->func != i || !nv->loc_count) continue;
        u32 type;
        if (nv->memory) {
            type = cvt_mem(T, nv->type);
            if (nv->varying) type = cvt_array(T, type, type_size(G->c, nv->type) * NL);
        } else {
            type = cvt_slot(T, nv->type, nv->varying);
        }
        Str name = tok_str(u, u->ast.token[nv->decl]);
        u32 r = cv_record_begin(b, 0x113E);   // S_LOCAL
        cb_u32(b, type);
        cb_u16(b, nv->is_param ? 1 : 0);      // fIsParam
        cb_bytes(b, name.ptr, (u64)name.len);
        cb_u8(b, 0);
        cv_record_end(b, r);
        for (u32 k = 0; k < nv->loc_count; k++) {
            NLoc *l = &G->locs[nv->loc_first + k];
            for (u32 at = l->start; at < l->end; at += 0xFFFF) {   // a range is at most 64 KB
                u16 len = (u16)(l->end - at < 0xFFFF ? l->end - at : 0xFFFF);
                if (l->kind == NLOC_RSP || l->kind == NLOC_RSP_PIECE) {
                    r = cv_record_begin(b, 0x1145);   // S_DEFRANGE_REGISTER_REL
                    cb_u16(b, 335);                   // rsp
                    // spilledUdtMember (bit 0) and the offset in the variable (bits 4-15)
                    cb_u16(b, l->kind == NLOC_RSP_PIECE ? (u16)(1 | (l->parent & 0xFFF) << 4) : 0);
                    cb_u32(b, (u32)l->off);
                } else if (l->kind == NLOC_REG) {
                    r = cv_record_begin(b, 0x1141);   // S_DEFRANGE_REGISTER
                    cb_u16(b, cv_reg(l->reg));
                    cb_u16(b, 0);
                } else {
                    r = cv_record_begin(b, 0x1143);   // S_DEFRANGE_SUBFIELD_REGISTER
                    cb_u16(b, cv_reg(l->reg));
                    cb_u16(b, 0);
                    cb_u32(b, (u32)l->off & 0xFFF);
                }
                cv_addr_range(b, R, text_sym, at, len);
                cv_record_end(b, r);
            }
        }
    }
}

// Writes the .debug$S section into b and its relocations into rel (against
// symbol `text_sym`, which is .text at offset 0).
static void cv_debug(NGen *G, CvTypes *T, const char *obj_path, u32 text_sym, CoffBuf *b, CoffReloc **rel, u32 *nrel) {
    Checker *c = G->c;
    CvRelocs R = { NULL, 0, 0, c->arena };
    cb_u32(b, 4);   // CV_SIGNATURE_C13
    // Files: the string table and the checksum entries (no checksums).
    CoffBuf strs = { 0 }, files = { 0 };
    cb_u8(&strs, 0);
    u32 *file_of = arena_array(c->arena, u32, G->func_count + 1);
    const char **paths = arena_array(c->arena, const char *, G->func_count + 1);
    u32 *path_entry = arena_array(c->arena, u32, G->func_count + 1), npaths = 0;
    for (u32 i = 0; i < G->func_count; i++) {
        IrFunc *f = G->m->fns[G->funcs[i].fi];
        const char *path = c->modules[f->module]->units[f->unit].path;
        u32 k = 0;
        while (k < npaths && strcmp(paths[k], path) != 0) k++;
        if (k == npaths) {
            paths[npaths] = path;
            path_entry[npaths] = (u32)files.n;
            cb_u32(&files, (u32)strs.n);
            cb_bytes(&strs, path, strlen(path) + 1);
            cb_u8(&files, 0);   // no checksum
            cb_u8(&files, 0);
            cb_pad4(&files);
            npaths++;
        }
        file_of[i] = path_entry[k];
    }

    u32 sub = cv_sub_begin(b, CV_SYMBOLS);
    u32 r = cv_record_begin(b, S_OBJNAME);
    cb_u32(b, 0);
    cb_bytes(b, obj_path, strlen(obj_path) + 1);
    cv_record_end(b, r);
    r = cv_record_begin(b, S_COMPILE3);
    cb_u32(b, 0);            // language C (there is no code for Lane), no flags
    cb_u16(b, 0xD0);         // CV_CFL_AMD64
    for (u32 i = 0; i < 8; i++) cb_u16(b, i == 1 ? 1 : 0);   // front end and back end versions
    const char *ver = "Lane " LANE_VERSION;
    cb_bytes(b, ver, strlen(ver) + 1);
    cv_record_end(b, r);
    for (u32 i = 0; i < G->func_count; i++) {
        NFunc *nf = &G->funcs[i];
        IrFunc *f = G->m->fns[nf->fi];
        char name[512];
        cv_name(G, f, name, sizeof name);
        u32 len = nf->end - nf->start;
        r = cv_record_begin(b, S_GPROC32);
        cb_u32(b, 0); cb_u32(b, 0); cb_u32(b, 0);   // parent, end, next: the linker fills them in
        cb_u32(b, len);
        cb_u32(b, nf->prolog_end - nf->start);        // debug start: after the prologue
        cb_u32(b, len - 1);                           // debug end
        cb_u32(b, cvt_procedure(T, f));
        cv_reloc(&R, (u32)b->n, text_sym, REL_SECREL);
        cb_u32(b, nf->start);                         // the addend: the function's offset in .text
        cv_reloc(&R, (u32)b->n, text_sym, REL_SECTION);
        cb_u16(b, 0);
        cb_u8(b, 0);                                  // flags
        cb_bytes(b, name, strlen(name) + 1);
        cv_record_end(b, r);
        r = cv_record_begin(b, S_FRAMEPROC);
        cb_u32(b, nf->frame);                         // frame size
        cb_u32(b, 0); cb_u32(b, 0);                   // padding
        cb_u32(b, 0);                                 // callee-saved registers (in the frame)
        cb_u32(b, 0); cb_u16(b, 0);                   // no exception handler
        cb_u32(b, 1u << 14 | 1u << 16);               // locals and parameters relative to rsp
        cv_record_end(b, r);
        cv_locals(G, T, i, b, &R, text_sym);
        r = cv_record_begin(b, S_END);
        cv_record_end(b, r);
    }
    cv_sub_end(b, sub);

    // Line tables: one per function, from its code offsets to lines.
    for (u32 i = 0; i < G->func_count; i++) {
        NFunc *nf = &G->funcs[i];
        if (!nf->line_count) continue;
        sub = cv_sub_begin(b, CV_LINES);
        cv_reloc(&R, (u32)b->n, text_sym, REL_SECREL);
        cb_u32(b, nf->start);
        cv_reloc(&R, (u32)b->n, text_sym, REL_SECTION);
        cb_u16(b, 0);
        cb_u16(b, 0);                                 // flags: no columns
        cb_u32(b, nf->end - nf->start);
        cb_u32(b, file_of[i]);
        cb_u32(b, nf->line_count);
        cb_u32(b, 12 + 8 * nf->line_count);
        for (u32 k = 0; k < nf->line_count; k++) {
            NLine *l = &G->lines[nf->line_first + k];
            cb_u32(b, l->offset - nf->start);
            cb_u32(b, (l->line & 0xFFFFFF) | 1u << 31);   // a statement
        }
        cv_sub_end(b, sub);
    }
    sub = cv_sub_begin(b, CV_FILES);
    cb_bytes(b, files.p, files.n);
    cv_sub_end(b, sub);
    sub = cv_sub_begin(b, CV_STRINGS);
    cb_bytes(b, strs.p, strs.n);
    cv_sub_end(b, sub);
    free(strs.p);
    free(files.p);
    *rel = R.r;
    *nrel = R.n;
}

// Every extern "C" function the program calls must come from the CPU runtime or
// name its library with @link (added to the link). Reports the others.
static void native_check_externs(NGen *G) {
    Checker *c = G->c;
    for (u32 i = 0; i < G->extern_count; i++) {
        Symbol *s = c->syms[G->externs[i]];
        if (native_runtime_has(s->name)) continue;
        if (s->link.len) { native_add_lib(s->link); continue; }
        Unit *u = &c->modules[s->module]->units[s->unit];
        u32 tok = u->ast.token[s->node];
        bool gpu = s->name.len > 9 && memcmp(s->name.ptr, "lane_gpu_", 9) == 0;
        if (gpu) {
            if (!G->gpu_host) diag_emit(c->diags, DIAG_WARNING, 705, u->file, u->toks.offset[tok], u->toks.length[tok],
                                        "not built: '%.*s' is part of the std.gpu host API, which executables get with roadmap M3",
                                        (int)s->name.len, s->name.ptr);
            G->gpu_host = true;
        } else {
            diag_emit(c->diags, DIAG_ERROR, 702, u->file, u->toks.offset[tok], u->toks.length[tok],
                      "extern function '%.*s' has no implementation in the CPU runtime (a C function needs "
                      "@link(\"library\"))", (int)s->name.len, s->name.ptr);
        }
        G->failed = true;
    }
}

// ---------------------------------------------------------------------------
// Module variables at build time

// Finds where a pointer value from the interpreter's memory goes in the
// executable: constant data or another module variable. Returns false if
// it points anywhere else.
static bool native_translate_ptr(NGen *G, Interp *I, u64 p, u32 *sym, i64 *addend) {
    u64 data = (u64)(uintptr_t)G->m->data;
    if (p >= data && p < data + G->m->data_size) { *sym = ng_sym(G, NSYM_DATA, NULL); *addend = (i64)(p - data); return true; }
    // A constant evaluated before the data block grew points into an earlier copy: the same offset.
    for (u32 k = 0; k < G->m->old_data_count; k++) {
        u64 old = (u64)(uintptr_t)G->m->old_data[k].bytes;
        if (p >= old && p < old + G->m->old_data[k].size) { *sym = ng_sym(G, NSYM_DATA, NULL); *addend = (i64)(p - old); return true; }
    }
    for (u32 g = 0; g < G->m->global_count && g < I->global_cap; g++) {
        if (!G->global_off[g] || !I->global_mem[g]) continue;
        u64 base = (u64)(uintptr_t)I->global_mem[g], size = type_size(G->c, G->m->globals[g].type);
        if (p >= base && p < base + size) { *sym = ng_sym(G, NSYM_GLOBALS, NULL); *addend = (i64)(G->global_off[g] - 1 + (p - base)); return true; }
    }
    // Into a constant only other data points to (const PART: []const u32 = TABLE[1..3];): it gets
    // its place now (native_data_section asks for every pointer before it lays the data out).
    for (u32 g = 0; g < G->m->global_count; g++) {
        const u8 *bytes = G->c->syms[G->m->globals[g].sym]->const_bytes;
        if (!bytes || G->global_off[g]) continue;
        u64 base = (u64)(uintptr_t)bytes, size = type_size(G->c, G->m->globals[g].type);
        if (p < base || p >= base + size) continue;
        G->global_off[g] = G->globals_size + 1;
        G->globals_size += (u32)((size + 15) & ~15ull);
        *sym = ng_sym(G, NSYM_GLOBALS, NULL);
        *addend = (i64)(G->global_off[g] - 1 + (p - base));
        return true;
    }
    return false;
}

// Rewrites the pointers in a value of type t at bytes[off] into relocations.
static bool native_global_ptrs(NGen *G, Interp *I, TypeId t, u8 *bytes, u32 off, CoffReloc *relocs, u32 *nrel, u32 cap,
                               u32 globals_base) {
    const Type ty = *type_get(G->t, t);
    switch ((TypeKind)ty.kind) {
    case TY_PTR: case TY_SLICE: {
        u64 p;
        memcpy(&p, bytes + off, 8);
        if (!p) return true;
        u32 sym;
        i64 addend;
        bool found = native_translate_ptr(G, I, p, &sym, &addend);
        if (!found && ty.kind == TY_SLICE) {   // empty, at the end of what it is a slice of: it points to nothing
            u64 len;
            memcpy(&len, bytes + off + 8, 8);
            if (!len) { memset(bytes + off, 0, 8); return true; }
        }
        if (!found || *nrel == cap) return false;
        memcpy(bytes + off, &addend, 8);
        relocs[(*nrel)++] = (CoffReloc){ globals_base + off, sym, 0 };
        return true;
    }
    case TY_STRUCT: case TY_RESOURCES: {
        Symbol *s = G->c->syms[ty.decl];
        type_size(G->c, t);
        for (u32 i = 0; i < s->field_count; i++) {
            if (!native_global_ptrs(G, I, s->fields[i].type, bytes, off + (u32)s->fields[i].offset, relocs, nrel, cap, globals_base)) return false;
        }
        return true;
    }
    case TY_ARRAY: {
        u64 es = type_size(G->c, ty.elem);
        for (u64 i = 0; i < ty.count; i++) {
            if (!native_global_ptrs(G, I, ty.elem, bytes, off + (u32)(es * i), relocs, nrel, cap, globals_base)) return false;
        }
        return true;
    }
    case TY_TUPLE:
        for (u32 i = 0; i < type_tuple_count(G->t, t); i++) {
            if (!native_global_ptrs(G, I, type_tuple_elem(G->t, t, i), bytes, off + (u32)tuple_offset(G->c, t, i), relocs, nrel, cap,
                                    globals_base)) return false;
        }
        return true;
    case TY_UNION: {   // the pointers of the variant its tag names
        Symbol *s = G->c->syms[ty.decl];
        type_size(G->c, t);
        u64 tag = (u64)const_from_bytes(G->t, G->c->syms, s->backing, bytes + off);
        if (tag >= s->field_count || s->fields[tag].type == G->t->t_void) return true;
        return native_global_ptrs(G, I, s->fields[tag].type, bytes, off + (u32)s->fields[tag].offset, relocs, nrel, cap,
                                  globals_base);
    }
    default:
        return true;
    }
}

// The .data section of a program: the module's constant data, then its module
// variables (those G->global_off places) with the values their initializers give,
// computed now by the interpreter. Pointers in them become relocations against
// __lane_data and __lane_globals. Returns false (with a diagnostic) when a value
// cannot be computed or holds a pointer that is only known at run time.
static bool native_data_section(NGen *G, u32 main_fi, u8 **data_out, u32 *total_out, u32 *globals_base_out, CoffReloc **rel_out,
                                u32 *nrel_out) {
    Checker *c = G->c;
    IrModule *m = G->m;
    // Module variables: the values their initializers give, computed now. Following their
    // pointers can place more constants, so this goes on until every one is computed.
    CoffReloc *drel = arena_array(c->arena, CoffReloc, 4096);
    u32 ndrel = 0;
    Interp *I = NULL;
    if (G->globals_size) {
        I = calloc(1, sizeof *I);
        interp_init(I, c, m, 8, false);
        u8 *done = calloc(m->global_count + 1, 1);
        for (bool more = true; more && !G->failed;) {
            more = false;
            for (u32 g = 0; g < m->global_count && !G->failed; g++) {
                if (!G->global_off[g] || done[g]) continue;
                done[g] = 1;
                more = true;
                IrGlobal *gl = &m->globals[g];
                Frame fr = { m->fns[main_fi], NULL, NULL };
                IrInst probe = { .op = IR_GLOBAL_ADDR, .imm = g };
                u8 *p = global_address(I, &fr, &probe);
                Symbol *s = c->syms[gl->sym];
                Unit *u = &c->modules[s->module]->units[s->unit];
                u32 tok = u->ast.token[s->node];
                if (I->failed || !p) {
                    diag_emit(c->diags, DIAG_ERROR, 703, u->file, u->toks.offset[tok], u->toks.length[tok],
                              "the initial value of '%.*s' could not be computed at build time: %s", (int)s->name.len, s->name.ptr, I->message);
                    G->failed = true;
                    break;
                }
                if (!type_has_pointers(c, gl->type)) continue;
                u64 size = type_size(c, gl->type);
                u8 *copy = calloc(1, size + 8);
                memcpy(copy, p, size);
                u32 unused = 0;
                native_global_ptrs(G, I, gl->type, copy, 0, drel, &unused, 4096, 0);   // (places what it points to)
                free(copy);
            }
        }
        free(done);
    }
    u32 data_size = (u32)((m->data_size + 15) & ~15ull);
    u32 globals_base = data_size;
    u32 data_total = globals_base + G->globals_size;
    u8 *data = calloc(1, data_total + 16);
    if (m->data_size) memcpy(data, m->data, m->data_size);
    if (G->globals_size) {
        for (u32 g = 0; g < m->global_count && !G->failed; g++) {
            if (!G->global_off[g]) continue;
            memcpy(data + globals_base + G->global_off[g] - 1, I->global_mem[g], type_size(c, m->globals[g].type));
        }
        // Pointers in module variables become relocations.
        for (u32 g = 0; g < m->global_count && !G->failed; g++) {
            if (!G->global_off[g]) continue;
            IrGlobal *gl = &m->globals[g];
            u32 off = globals_base + G->global_off[g] - 1;
            // Translate in a copy laid at offset 0, then put it back.
            u64 size = type_size(c, gl->type);
            u8 *copy = calloc(1, size + 8);
            memcpy(copy, data + off, size);
            u32 before = ndrel;
            bool ok = native_global_ptrs(G, I, gl->type, copy, 0, drel, &ndrel, 4096, off);
            (void)before;
            memcpy(data + off, copy, size);
            free(copy);
            if (!ok) {
                Symbol *s = c->syms[gl->sym];
                Unit *u = &c->modules[s->module]->units[s->unit];
                u32 tok = u->ast.token[s->node];
                diag_emit(c->diags, DIAG_ERROR, 703, u->file, u->toks.offset[tok], u->toks.length[tok],
                          "'%.*s' holds a pointer that is only known at run time; set it in main instead", (int)s->name.len, s->name.ptr);
                G->failed = true;
            }
        }
        // (The interpreter's memory is kept: nothing else uses it.)
    }
    // In the order of their addresses: lld makes the image's base relocations page by page as they
    // come, and one that steps back gets an entry Windows refuses to move the image with.
    for (u32 i = 1; i < ndrel; i++) {
        CoffReloc r = drel[i];
        u32 k = i;
        while (k && drel[k - 1].at > r.at) { drel[k] = drel[k - 1]; k--; }
        drel[k] = r;
    }
    *data_out = data;
    *total_out = data_total;
    *globals_base_out = globals_base;
    *rel_out = drel;
    *nrel_out = ndrel;
    if (G->failed) { free(data); *data_out = NULL; return false; }
    return true;
}

// ---------------------------------------------------------------------------
// Programs

// Compiles main (and everything it calls and dispatches) into an object
// file. Diagnostics go to c->diags; `where` is the node they point at when
// a problem is not in code (a module variable's value).
// LANE_TIME: what lane build spent in x86 code generation and in writing the object (code, debug info).
static u64 g_time_codegen, g_time_obj;

// main_fi: the entry (lane_main); exports: a library's @export functions, each also
// given a symbol lane_export_<name> that the link exports as <name>.
static bool native_build_obj(Checker *c, IrModule *m, u32 main_fi, const u32 *exports, u32 nexports, const char *obj_path,
                             bool debug, bool *skipped, NParQueue *par) {
    u64 t_start = time_now_ns();
    native_lib_count = 0;
    *skipped = false;
    NGen *G = arena_item(c->arena, NGen);
    G->c = c;
    G->m = m;
    G->t = &c->types;
    G->arena = c->arena;
    G->x.arena = c->arena;
    G->obj = true;
    G->entry_fi = main_fi;
    G->debug_locals = debug;
    G->fn_labels = arena_array(c->arena, u32, m->fn_count + 1);
    G->global_table = arena_array(c->arena, u8 *, m->global_count + 1);
    G->global_used = arena_array(c->arena, u8, m->global_count + 1);
    G->global_off = arena_array(c->arena, u32, m->global_count + 1);
    u32 entry = native_fn_label(G, main_fi);
    if (getenv("LANE_TIME")) { u32 built = 0, insts = 0; for (u32 k = 0; k < m->fn_count; k++) if (m->fns[k]->built) { built++; insts += m->fns[k]->inst_count; } fprintf(stderr, "P IR: %u functions (%u built, %u insts)\n", m->fn_count, built, insts); }
    u32 *export_labels = arena_array(c->arena, u32, nexports + 1);
    for (u32 k = 0; k < nexports; k++) {
        export_labels[k] = native_fn_label(G, exports[k]);
        m->fns[exports[k]]->outside = true;
    }
    static int serial = -1;   // LANE_SERIAL=1: one function after another on this thread
    if (serial < 0) serial = getenv("LANE_SERIAL") != NULL;
    if (!n2_opt && !serial) {   // the development backend: functions in parallel (native_par.c)
        u32 *roots = arena_array(c->arena, u32, G->queue_count + 1);
        memcpy(roots, G->queue, sizeof(u32) * G->queue_count);
        npar_generate(G, roots, G->queue_count, par);
    } else {
        for (u32 q = 0; q < G->queue_count && !G->failed; q++) {
            IrFunc *f = m->fns[G->queue[q]];
            SavedCtx saved = ctx_enter(c, f->module, f->unit);
            ng_function(G, G->queue[q]);
            ctx_leave(c, saved);
        }
    }
    u64 t_code = time_now_ns();
    g_time_codegen += t_code - t_start;
    if (G->failed) { *skipped = G->gpu_host; return false; }
    if (!x_finish(&G->x)) { diag_emit(c->diags, DIAG_ERROR, 701, 0, 0, 0, "internal: a native label was never placed"); return false; }

    u64 _pt0;
    PT_BEGIN;
    native_check_externs(G);
    if (G->failed) { *skipped = G->gpu_host && c->diags->error_count == 0; return false; }

    u8 *data;
    u32 data_total, globals_base, ndrel;
    CoffReloc *drel;
    if (!native_data_section(G, main_fi, &data, &data_total, &globals_base, &drel, &ndrel)) return false;
    PT_END("obj:data"); PT_BEGIN;

    // Unwind data: .xdata holds each function's UNWIND_INFO, .pdata its
    // RUNTIME_FUNCTION (start, end, info), relative to the image (ADDR32NB).
    u32 xdata_size = ng_unwind(G, NULL, NULL);
    u8 *xdata = arena_array(c->arena, u8, xdata_size + 4);
    u32 *unwind_at = arena_array(c->arena, u32, G->func_count + 1);
    ng_unwind(G, xdata, unwind_at);
    u32 *pdata = arena_array(c->arena, u32, 3 * G->func_count + 1);
    CoffReloc *prel = arena_array(c->arena, CoffReloc, 3 * G->func_count + 1);
    u32 sym_text = G->sym_count + 1, sym_xdata = G->sym_count + 2;
    for (u32 i = 0; i < G->func_count; i++) {
        pdata[3 * i] = G->funcs[i].start;
        pdata[3 * i + 1] = G->funcs[i].end;
        pdata[3 * i + 2] = unwind_at[i];
        prel[3 * i] = (CoffReloc){ 12 * i, sym_text, 3 };
        prel[3 * i + 1] = (CoffReloc){ 12 * i + 4, sym_text, 3 };
        prel[3 * i + 2] = (CoffReloc){ 12 * i + 8, sym_xdata, 3 };
    }

    PT_END("obj:unwind"); PT_BEGIN;
    // Symbols: the backend's (data blocks and called functions), then
    // lane_main and the section starts the unwind data refers to, then one
    // per function (named module.function, so debuggers and profilers name
    // the code; a name used twice, by generic instances, gets #2, #3, ...).
    u32 nsym = G->sym_count + 3 + G->func_count + nexports;
    CoffSymbol *syms = arena_array(c->arena, CoffSymbol, nsym);
    for (u32 i = 0; i < G->sym_count; i++) {
        const char *n = G->syms[i].name;
        if (n == NSYM_DATA || strcmp(n, NSYM_DATA) == 0) syms[i] = (CoffSymbol){ n, 0, 2, 0, 0 };
        else if (strcmp(n, NSYM_GLOBALS) == 0) syms[i] = (CoffSymbol){ n, globals_base, 2, 0, 0 };
        else if (strcmp(n, NSYM_STRINGS) == 0) syms[i] = (CoffSymbol){ n, 0, 3, 0, 0 };
        else syms[i] = (CoffSymbol){ n, 0, 0, 1, 1 };
    }
    syms[G->sym_count] = (CoffSymbol){ "lane_main", G->x.labels[entry], 1, 1, 1 };
    syms[sym_text] = (CoffSymbol){ "__lane_text", 0, 1, 0, 0 };
    syms[sym_xdata] = (CoffSymbol){ "__lane_xdata", 0, 4, 0, 0 };
    // (Names counted in a hash table: how many functions before this one have its name.)
    u32 name_cap = 64;
    while (name_cap < 2 * G->func_count) name_cap *= 2;
    const char **name_keys = arena_array(c->arena, const char *, name_cap);
    u32 *name_seen = arena_array(c->arena, u32, name_cap);
    for (u32 i = 0; i < G->func_count; i++) {
        char name[512];
        cv_name(G, G->m->fns[G->funcs[i].fi], name, sizeof name);
        size_t len = strlen(name);
        char *copy = arena_array(c->arena, char, len + 1);
        memcpy(copy, name, len + 1);
        u32 h = 2166136261u;
        for (size_t k = 0; k < len; k++) h = (h ^ (u8)name[k]) * 16777619u;
        u32 slot = h & (name_cap - 1);
        while (name_keys[slot] && strcmp(name_keys[slot], copy) != 0) slot = (slot + 1) & (name_cap - 1);
        if (!name_keys[slot]) name_keys[slot] = copy;
        u32 same = name_seen[slot]++;
        if (same) {
            snprintf(name + len, sizeof name - len, "#%u", same + 1);
            copy = arena_array(c->arena, char, strlen(name) + 1);
            memcpy(copy, name, strlen(name) + 1);
        }
        syms[G->sym_count + 3 + i] = (CoffSymbol){ copy, G->funcs[i].start, 1, 1, 1 };
    }
    for (u32 k = 0; k < nexports; k++) {
        Str nm = m->fns[exports[k]]->name;
        char *name = arena_array(c->arena, char, (u64)nm.len + 16);
        snprintf(name, (size_t)nm.len + 16, "lane_export_%.*s", (int)nm.len, nm.ptr);
        syms[G->sym_count + 3 + G->func_count + k] = (CoffSymbol){ name, G->x.labels[export_labels[k]], 1, 1, 1 };
    }

    PT_END("obj:symbols"); PT_BEGIN;
    CoffReloc *trel = arena_array(c->arena, CoffReloc, G->x.reloc_count + 1);
    for (u32 i = 0; i < G->x.reloc_count; i++) trel[i] = (CoffReloc){ G->x.relocs[i].at, G->x.relocs[i].sym, 0 };
    CoffBuf dbg = { 0 };
    CoffReloc *drel_dbg;
    u32 ndrel_dbg;
    CvTypes types = { G, { 0 }, 0x1000, NULL, NULL, NULL, 0 };
    cb_u32(&types.b, 4);   // CV_SIGNATURE_C13
    cv_debug(G, &types, obj_path, sym_text, &dbg, &drel_dbg, &ndrel_dbg);
    PT_END("obj:codeview"); PT_BEGIN;
    CoffSection secs[7] = {
        { ".text", G->x.code, G->x.n, trel, G->x.reloc_count, 0x60700020u, 0, 0 },    // code, execute, read, align 64 (loops are)
        { ".data", data, data_total, drel, ndrel, 0xC0500040u, 0, 0 },                // data, read, write, align 16
        { ".rdata", (const u8 *)G->strings, G->strings_n, NULL, 0, 0x40500040u, 0, 0 },   // data, read, align 16
        { ".xdata", xdata, xdata_size, NULL, 0, 0x40300040u, 0, 0 },                     // data, read, align 4
        { ".pdata", (const u8 *)pdata, 12 * G->func_count, prel, 3 * G->func_count, 0x40300040u, 0, 0 },
        { ".debug$S", dbg.p, (u32)dbg.n, drel_dbg, ndrel_dbg, 0x42100040u, 0, 0 },          // discardable, read, align 1
        { ".debug$T", types.b.p, (u32)types.b.n, NULL, 0, 0x42100040u, 0, 0 },
    };
    bool ok = coff_write(obj_path, secs, 7, syms, nsym);
    PT_END("obj:write");
    g_time_obj += time_now_ns() - t_code;
    free(dbg.p);
    free(types.b.p);
    free(data);
    if (!ok) diag_emit(c->diags, DIAG_ERROR, 704, 0, 0, 0, "cannot write %s", obj_path);
    return ok;
}

// ---------------------------------------------------------------------------
// Linking

// LLVM's tools (lld-link links every native output; clang compiles --release builds),
// looked for in order:
//   1. LANE_LLVM: an LLVM installation (its folder, or its bin folder)
//   2. PATH
//   3. the installation the LLVM installer records (HKLM\SOFTWARE\LLVM\LLVM)
//   4. %ProgramFiles%\LLVM (the installer's default; winget install LLVM.LLVM)
//   5. the LLVM that Visual Studio installs (its "C++ Clang tools" component)
// Every tool comes from the first place that has lld-link, so they match.
#pragma comment(lib, "advapi32.lib")
static bool llvm_bin_has(const char *dir, const char *tool) {
    char p[MAX_PATH + 64];
    snprintf(p, sizeof p, "%s\\%s", dir, tool);
    return GetFileAttributesA(p) != INVALID_FILE_ATTRIBUTES;
}

static bool llvm_try_root(const char *root, char *bin, u32 cap) {
    if (!root || !root[0]) return false;
    char b[MAX_PATH];
    snprintf(b, sizeof b, "%s", root);
    size_t n = strlen(b);
    while (n && (b[n - 1] == '\\' || b[n - 1] == '/')) b[--n] = 0;
    if (llvm_bin_has(b, "lld-link.exe")) { snprintf(bin, cap, "%s", b); return true; }
    char b2[MAX_PATH + 8];
    snprintf(b2, sizeof b2, "%s\\bin", b);
    if (llvm_bin_has(b2, "lld-link.exe")) { snprintf(bin, cap, "%s", b2); return true; }
    return false;
}

static u32 run_capture(char *cmdline, char *out, u32 cap);

// The bin folder of the LLVM to use (looked for once per process).
static bool find_llvm_bin(char *bin, u32 cap) {
    static char found[MAX_PATH];
    static int state;   // 0 not looked, 1 found, 2 not found
    if (state == 1) { snprintf(bin, cap, "%s", found); return true; }
    if (state == 2) return false;
    char buf[MAX_PATH], *file;
    bool ok = false;
    DWORD n = GetEnvironmentVariableA("LANE_LLVM", buf, MAX_PATH);
    if (n && n < MAX_PATH) ok = llvm_try_root(buf, found, sizeof found);
    if (!ok && SearchPathA(NULL, "lld-link.exe", NULL, MAX_PATH, buf, &file) && file) {
        file[-1] = 0;
        ok = llvm_try_root(buf, found, sizeof found);
    }
    for (u32 k = 0; k < 2 && !ok; k++) {
        DWORD size = MAX_PATH;
        if (RegGetValueA(HKEY_LOCAL_MACHINE, k ? "SOFTWARE\\WOW6432Node\\LLVM\\LLVM" : "SOFTWARE\\LLVM\\LLVM", NULL,
                         RRF_RT_REG_SZ, NULL, buf, &size) == ERROR_SUCCESS) ok = llvm_try_root(buf, found, sizeof found);
    }
    const char *pfs[] = { "ProgramFiles", "ProgramW6432" };
    for (u32 k = 0; k < 2 && !ok; k++) {
        char pf[MAX_PATH];
        n = GetEnvironmentVariableA(pfs[k], pf, MAX_PATH);
        if (!n || n >= MAX_PATH) continue;
        snprintf(buf, sizeof buf, "%s\\LLVM", pf);
        ok = llvm_try_root(buf, found, sizeof found);
    }
    if (!ok) {   // Visual Studio: <installation>\VC\Tools\Llvm\x64\bin, from vswhere
        char pf[MAX_PATH];
        n = GetEnvironmentVariableA("ProgramFiles(x86)", pf, MAX_PATH);
        char vswhere[MAX_PATH + 64];
        snprintf(vswhere, sizeof vswhere, "%s\\Microsoft Visual Studio\\Installer\\vswhere.exe", n && n < MAX_PATH ? pf : "C:\\Program Files (x86)");
        if (GetFileAttributesA(vswhere) != INVALID_FILE_ATTRIBUTES) {
            char cmd[MAX_PATH + 128], out[4096];
            snprintf(cmd, sizeof cmd, "\"%s\" -latest -products * -property installationPath", vswhere);
            if (run_capture(cmd, out, sizeof out) == 0) {
                char *e = out + strlen(out);
                while (e > out && (e[-1] == '\n' || e[-1] == '\r' || e[-1] == ' ')) *--e = 0;
                snprintf(buf, sizeof buf, "%s\\VC\\Tools\\Llvm\\x64", out);
                ok = out[0] && llvm_try_root(buf, found, sizeof found);
            }
        }
    }
    state = ok ? 1 : 2;
    if (ok) snprintf(bin, cap, "%s", found);
    return ok;
}

// One of LLVM's tools (lld-link.exe, clang.exe, llvm-pdbutil.exe ...) by its file name.
static bool find_llvm_tool(const char *tool, char *out, u32 cap) {
    char bin[MAX_PATH];
    if (!find_llvm_bin(bin, sizeof bin) || !llvm_bin_has(bin, tool)) return false;
    snprintf(out, cap, "%s\\%s", bin, tool);
    return true;
}

static const char *llvm_missing =
    "LLVM was not found. lane build links with LLVM's lld-link and builds --release code with clang:\n"
    "  install LLVM (https://github.com/llvm/llvm-project/releases, or: winget install LLVM.LLVM),\n"
    "  or set LANE_LLVM to the folder of an LLVM installation";

static bool find_lld_link(char *out, u32 cap) { return find_llvm_tool("lld-link.exe", out, cap); }

// Runs a command line, capturing its output. Returns the exit code, or -1.
// The process's exit code, or RUN_NOT_STARTED. (An exit code like 0xC0000005 is a crash, not
// a negative number: a crashing lld-link was reported as "could not be started".)
enum { RUN_NOT_STARTED = 1 << 30 };
static u32 run_capture(char *cmdline, char *out, u32 cap) {
    SECURITY_ATTRIBUTES sa = { sizeof sa, NULL, TRUE };
    HANDLE rd, wr;
    if (!CreatePipe(&rd, &wr, &sa, 0)) return RUN_NOT_STARTED;
    SetHandleInformation(rd, HANDLE_FLAG_INHERIT, 0);
    STARTUPINFOA si;
    memset(&si, 0, sizeof si);
    si.cb = sizeof si;
    si.dwFlags = STARTF_USESTDHANDLES;
    si.hStdOutput = wr;
    si.hStdError = wr;
    si.hStdInput = GetStdHandle(STD_INPUT_HANDLE);
    PROCESS_INFORMATION pi;
    if (!CreateProcessA(NULL, cmdline, NULL, NULL, TRUE, CREATE_NO_WINDOW, NULL, NULL, &si, &pi)) {
        CloseHandle(rd);
        CloseHandle(wr);
        return RUN_NOT_STARTED;
    }
    CloseHandle(wr);
    u32 n = 0;
    DWORD got;
    char tmp[4096];
    while (ReadFile(rd, tmp, sizeof tmp, &got, NULL) && got) {
        for (DWORD i = 0; i < got && n + 1 < cap; i++) out[n++] = tmp[i];
    }
    if (cap) out[n] = 0;
    CloseHandle(rd);
    WaitForSingleObject(pi.hProcess, INFINITE);
    DWORD code = 0;
    GetExitCodeProcess(pi.hProcess, &code);
    CloseHandle(pi.hProcess);
    CloseHandle(pi.hThread);
    return (u32)code;
}

// The CPU runtime object: next to lane.exe.
static bool find_runtime_obj(char *out, u32 cap) {
    char exe[MAX_PATH];
    DWORD n = GetModuleFileNameA(NULL, exe, MAX_PATH);
    if (!n || n >= MAX_PATH) return false;
    char *slash = strrchr(exe, '\\');
    if (slash) *slash = 0;
    snprintf(out, cap, "%s\\lane_cpu.obj", exe);
    return GetFileAttributesA(out) != INVALID_FILE_ATTRIBUTES;
}

// A library (nexports > 0) is linked with /dll and exports each function by its name.
// extra_obj: more of the program for the linker, as given (the LLVM backend's objects and
// options, quoted), or NULL.
static bool native_link(Checker *c, const char *obj_path, const char *extra_obj, const char *exe_path, IrModule *m, const u32 *exports,
                        u32 nexports) {
    char lld[MAX_PATH], rt[MAX_PATH];
    if (!find_lld_link(lld, sizeof lld)) {
        diag_emit(c->diags, DIAG_ERROR, 704, 0, 0, 0, "%s", llvm_missing);
        return false;
    }
    if (!find_runtime_obj(rt, sizeof rt)) {
        diag_emit(c->diags, DIAG_ERROR, 704, 0, 0, 0, "the CPU runtime (lane_cpu.obj) is missing next to lane.exe: run build.bat");
        return false;
    }
    char cmd[6 * MAX_PATH + 256 + 256 * 160];
    // /DEBUG: a PDB next to the executable, for debuggers and the runtime's crash report.
    char pdb[MAX_PATH];
    snprintf(pdb, sizeof pdb, "%s", exe_path);
    char *dot = strrchr(pdb, '.');
    if (dot) strcpy(dot, ".pdb");
    // The hybrid C runtime: vcruntime and the startup code static, the Universal CRT from Windows
    // (ucrtbase.dll, part of Windows 10 and later), as lane.exe itself links it (build.bat): the
    // interpreter and executables run the same math. libucrt's code and debug info made up a
    // third of the link.
    int len = snprintf(cmd, sizeof cmd, "\"%s\" /nologo %s /debug:full /pdb:\"%s\" /out:\"%s\" \"%s\" \"%s\" /nodefaultlib:libucrt.lib ucrt.lib",
                       lld, nexports ? "/dll" : "/subsystem:console /stack:0x1000000", pdb, exe_path, obj_path, rt);
    if (extra_obj && len > 0 && (size_t)len < sizeof cmd) len += snprintf(cmd + len, sizeof cmd - (size_t)len, " %s", extra_obj);
    for (u32 k = 0; k < nexports && len > 0 && (size_t)len < sizeof cmd; k++) {
        Str nm = m->fns[exports[k]]->name;
        len += snprintf(cmd + len, sizeof cmd - (size_t)len, " /export:%.*s=lane_export_%.*s", (int)nm.len, nm.ptr,
                        (int)nm.len, nm.ptr);
    }
    // @link libraries: import libraries on the linker's path, or the Vulkan SDK's.
    const char *sdk = getenv("VULKAN_SDK");
    if (native_lib_count && sdk && len > 0 && (size_t)len < sizeof cmd) len += snprintf(cmd + len, sizeof cmd - (size_t)len, " /libpath:\"%s\\Lib\"", sdk);
    for (u32 i = 0; i < native_lib_count && len > 0 && (size_t)len < sizeof cmd; i++) {
        len += snprintf(cmd + len, sizeof cmd - (size_t)len, " %s", native_libs[i]);
    }
    char out[8192];
    u32 code = run_capture(cmd, out, sizeof out);
    if (code == RUN_NOT_STARTED) {
        diag_emit(c->diags, DIAG_ERROR, 704, 0, 0, 0, "linking %s failed: lld-link could not be started", exe_path);
        return false;
    }
    if (code >= 0xC0000000u) {   // an exception: lld-link crashed
        diag_emit(c->diags, DIAG_ERROR, 704, 0, 0, 0, "linking %s failed: lld-link crashed (exception 0x%08X)\n%s", exe_path,
                  code, out);
        return false;
    }
    if (code != 0) {
        diag_emit(c->diags, DIAG_ERROR, 704, 0, 0, 0, "linking %s failed:\n%s", exe_path, out);
        return false;
    }
    return true;
}
