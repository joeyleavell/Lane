// types.c: the type table.
//
// Every type is interned: structurally equal types share one TypeId, so type
// equality is integer equality. Nominal types (struct, packed struct, enum,
// resources) are made unique by their declaring symbol in `decl`.

typedef u32 TypeId;

typedef enum TypeKind {
    TY_NONE,
    TY_ERROR,           // poison: suppresses follow-on diagnostics
    TY_VOID,
    TY_BOOL,
    TY_INT,             // bits 1..64, TF_SIGNED
    TY_FLOAT,           // bits 16/32/64, TF_BF16 for bf16
    TY_UNTYPED_INT,     // integer literal not yet given a type
    TY_UNTYPED_FLOAT,
    TY_VECTOR,          // elem, count = length (2..16)
    TY_MATRIX,          // elem, count = columns, bits = rows
    TY_ARRAY,           // elem, count = length
    TY_SLICE,           // elem, TF_CONST
    TY_PTR,             // elem, TF_CONST
    TY_TUPLE,           // count = index of the element list in Types.extra
    TY_STRUCT,
    TY_PACKED,
    TY_ENUM,
    TY_RESOURCES,
    TY_UNION,           // a tagged union: decl = symbol (variants in fields, tag type in backing)
    TY_TEXTURE,         // elem, bits = dimension (TEX_*), TF_RW
    TY_SAMPLER,
    TY_ACCEL,           // a scene to trace rays through: an opaque 64-bit handle of the GPU API's
    TY_RAY_QUERY,       // gpu.ray_query's value: state of a trace, only in the `let` that names it
    TY_TYPE,            // the type of `comptime T: type`
    TY_FN,              // a function used as a value; decl = symbol
    TY_FNPTR,           // fn(A, B) -> R: elem = result (0: none), count = parameter list in extra, TF_CABI
    TY_MODULE,
} TypeKind;

enum { TF_SIGNED = 1, TF_CONST = 2, TF_RW = 4, TF_BF16 = 8, TF_CABI = 16 };
enum { TEX_1D = 1, TEX_2D, TEX_3D, TEX_CUBE };

typedef struct Type {
    u8   kind;
    u8   flags;
    u16  bits;
    u32  elem;
    u64  count;
    u32  decl;
    Str  name;          // nominal types: the declared name
} Type;

typedef struct Types {
    Arena  *arena;      // own: types_add may run on code generation's threads (under types_lock)
    Arena   own;
    Type   *items;
    u32     count, capacity;
    u32    *table;      // open-addressed: TypeId, 0 = empty
    u32     table_cap;
    u32    *extra;      // tuple element lists: [n, e0, e1, ...]
    u32     extra_count, extra_cap;

    TypeId  t_error, t_void, t_bool, t_untyped_int, t_untyped_float, t_type, t_sampler, t_accel, t_ray_query;
    TypeId  t_u1, t_u8, t_u32, t_u64, t_i32, t_f32, t_string, t_u32x3;
} Types;

// Tables index with the low bits, and a product's low bits depend only on its factors' low
// bits: the fold brings the high half (a key's block, a float's exponent) down to them.
static u64 hash_mix(u64 h, u64 v) {
    h ^= v;
    h *= 0x9E3779B97F4A7C15ull;
    return h ^ (h >> 32);
}

static u64 type_hash(const Types *t, const Type *ty) {
    u64 h = 1469598103934665603ull;
    h = hash_mix(h, ty->kind);
    h = hash_mix(h, ty->flags);
    h = hash_mix(h, ty->bits);
    h = hash_mix(h, ty->elem);
    h = hash_mix(h, ty->decl);
    if (ty->kind == TY_TUPLE || ty->kind == TY_FNPTR) {
        u32 n = t->extra[ty->count];
        for (u32 i = 0; i <= n; i++) h = hash_mix(h, t->extra[ty->count + i]);
    } else {
        h = hash_mix(h, ty->count);
    }
    return h;
}

static bool type_equal(const Types *t, const Type *a, const Type *b) {
    if (a->kind != b->kind || a->flags != b->flags || a->bits != b->bits || a->elem != b->elem ||
        a->decl != b->decl) {
        return false;
    }
    if (a->kind != TY_TUPLE && a->kind != TY_FNPTR) return a->count == b->count;
    u32 n = t->extra[a->count];
    if (n != t->extra[b->count]) return false;
    return memcmp(&t->extra[a->count + 1], &t->extra[b->count + 1], sizeof(u32) * n) == 0;
}

static void types_rehash(Types *t, u32 new_cap) {
    t->table = arena_array(t->arena, u32, new_cap);
    t->table_cap = new_cap;
    for (u32 id = 1; id < t->count; id++) {
        u32 i = (u32)type_hash(t, &t->items[id]) & (new_cap - 1);
        while (t->table[i]) i = (i + 1) & (new_cap - 1);
        t->table[i] = id;
    }
}

// One thread at a time: code generation's workers (native_par.c) find types here too (a union's
// storage words) while other threads read the table. Old arrays stay valid for readers (arena).
static SRWLOCK types_lock = SRWLOCK_INIT;
static TypeId types_add_locked(Types *t, Type ty);
static TypeId types_add(Types *t, Type ty) {
    AcquireSRWLockExclusive(&types_lock);
    TypeId id = types_add_locked(t, ty);
    ReleaseSRWLockExclusive(&types_lock);
    return id;
}

static TypeId types_add_locked(Types *t, Type ty) {
    if ((t->count + 1) * 2 > t->table_cap) types_rehash(t, t->table_cap * 2);
    u32 mask = t->table_cap - 1;
    u32 i = (u32)type_hash(t, &ty) & mask;
    while (t->table[i]) {
        TypeId id = t->table[i];
        if (type_equal(t, &t->items[id], &ty)) return id;
        i = (i + 1) & mask;
    }
    if (t->count == t->capacity) {
        u32 cap = t->capacity * 2;
        Type *n = arena_array(t->arena, Type, cap);
        memcpy(n, t->items, sizeof(Type) * t->count);
        t->items = n;
        t->capacity = cap;
    }
    TypeId id = t->count++;
    t->items[id] = ty;
    t->table[i] = id;
    return id;
}

static const Type *type_get(const Types *t, TypeId id) { return &t->items[id]; }
static TypeKind type_kind(const Types *t, TypeId id) { return (TypeKind)t->items[id].kind; }

static TypeId type_int(Types *t, u32 bits, bool is_signed) {
    return types_add(t, (Type){ .kind = TY_INT, .bits = (u16)bits, .flags = is_signed ? TF_SIGNED : 0 });
}
static TypeId type_float(Types *t, u32 bits, bool bf16) {
    return types_add(t, (Type){ .kind = TY_FLOAT, .bits = (u16)bits, .flags = bf16 ? TF_BF16 : 0 });
}
static TypeId type_vector(Types *t, TypeId elem, u32 n) {
    return types_add(t, (Type){ .kind = TY_VECTOR, .elem = elem, .count = n });
}
static TypeId type_matrix(Types *t, TypeId elem, u32 cols, u32 rows) {
    return types_add(t, (Type){ .kind = TY_MATRIX, .elem = elem, .count = cols, .bits = (u16)rows });
}
static TypeId type_array(Types *t, TypeId elem, u64 n) {
    return types_add(t, (Type){ .kind = TY_ARRAY, .elem = elem, .count = n });
}
static TypeId type_slice(Types *t, TypeId elem, bool is_const) {
    return types_add(t, (Type){ .kind = TY_SLICE, .elem = elem, .flags = is_const ? TF_CONST : 0 });
}
static TypeId type_ptr(Types *t, TypeId elem, bool is_const) {
    return types_add(t, (Type){ .kind = TY_PTR, .elem = elem, .flags = is_const ? TF_CONST : 0 });
}
static TypeId type_texture(Types *t, u32 dim, bool rw, TypeId elem) {
    return types_add(t, (Type){ .kind = TY_TEXTURE, .bits = (u16)dim, .elem = elem, .flags = rw ? TF_RW : 0 });
}
static TypeId type_nominal(Types *t, TypeKind kind, u32 decl, Str name) {
    return types_add(t, (Type){ .kind = (u8)kind, .decl = decl, .name = name });
}
static TypeId type_fn(Types *t, u32 sym) { return types_add(t, (Type){ .kind = TY_FN, .decl = sym }); }
static TypeId type_module(Types *t, u32 mod) { return types_add(t, (Type){ .kind = TY_MODULE, .decl = mod }); }

static TypeId type_tuple(Types *t, const TypeId *elems, u32 n) {
    if (t->extra_count + n + 1 > t->extra_cap) {
        u32 cap = (t->extra_cap + n + 1) * 2;
        u32 *e = arena_array(t->arena, u32, cap);
        memcpy(e, t->extra, sizeof(u32) * t->extra_count);
        t->extra = e;
        t->extra_cap = cap;
    }
    u32 at = t->extra_count;
    t->extra[at] = n;
    memcpy(&t->extra[at + 1], elems, sizeof(u32) * n);
    t->extra_count += n + 1;
    TypeId id = types_add(t, (Type){ .kind = TY_TUPLE, .count = at });
    if (t->items[id].count != at) t->extra_count = at;   // already existed: reclaim the list
    return id;
}

// fn(params...) -> ret (ret 0: none); c_abi: extern "C" fn(...).
static TypeId type_fnptr(Types *t, const TypeId *params, u32 n, TypeId ret, bool c_abi) {
    if (t->extra_count + n + 1 > t->extra_cap) {
        u32 cap = (t->extra_cap + n + 1) * 2;
        u32 *e = arena_array(t->arena, u32, cap);
        memcpy(e, t->extra, sizeof(u32) * t->extra_count);
        t->extra = e;
        t->extra_cap = cap;
    }
    u32 at = t->extra_count;
    t->extra[at] = n;
    memcpy(&t->extra[at + 1], params, sizeof(u32) * n);
    t->extra_count += n + 1;
    TypeId id = types_add(t, (Type){ .kind = TY_FNPTR, .count = at, .elem = ret, .flags = c_abi ? TF_CABI : 0 });
    if (t->items[id].count != at) t->extra_count = at;
    return id;
}

static u32 type_tuple_count(const Types *t, TypeId id) { return t->extra[t->items[id].count]; }
static TypeId type_tuple_elem(const Types *t, TypeId id, u32 i) { return t->extra[t->items[id].count + 1 + i]; }

static void types_init(Types *t, Arena *arena) {
    memset(t, 0, sizeof(*t));
    (void)arena;
    t->own = arena_reserve(GB(1));
    t->arena = arena = &t->own;
    t->capacity = 1024;
    t->items = arena_array(arena, Type, t->capacity);
    t->count = 1;   // TypeId 0 = none
    t->table_cap = 2048;
    t->table = arena_array(arena, u32, t->table_cap);
    t->extra_cap = 256;
    t->extra = arena_array(arena, u32, t->extra_cap);

    t->t_error         = types_add(t, (Type){ .kind = TY_ERROR });
    t->t_void          = types_add(t, (Type){ .kind = TY_VOID });
    t->t_bool          = types_add(t, (Type){ .kind = TY_BOOL });
    t->t_untyped_int   = types_add(t, (Type){ .kind = TY_UNTYPED_INT });
    t->t_untyped_float = types_add(t, (Type){ .kind = TY_UNTYPED_FLOAT });
    t->t_type          = types_add(t, (Type){ .kind = TY_TYPE });
    t->t_sampler       = types_add(t, (Type){ .kind = TY_SAMPLER });
    t->t_accel         = types_add(t, (Type){ .kind = TY_ACCEL });
    t->t_ray_query     = types_add(t, (Type){ .kind = TY_RAY_QUERY });
    t->t_u1            = type_int(t, 1, false);
    t->t_u8            = type_int(t, 8, false);
    t->t_u32           = type_int(t, 32, false);
    t->t_u64           = type_int(t, 64, false);
    t->t_i32           = type_int(t, 32, true);
    t->t_f32           = type_float(t, 32, false);
    t->t_string        = type_slice(t, t->t_u8, true);
    t->t_u32x3         = type_vector(t, t->t_u32, 3);
}

// ---------------------------------------------------------------------------
// Predicates

static bool ty_is_error(const Types *t, TypeId id) { return id == t->t_error || id == 0; }
static bool ty_is_int(const Types *t, TypeId id) { return type_kind(t, id) == TY_INT; }
static bool ty_is_float(const Types *t, TypeId id) { return type_kind(t, id) == TY_FLOAT; }
static bool ty_is_untyped(const Types *t, TypeId id) {
    TypeKind k = type_kind(t, id);
    return k == TY_UNTYPED_INT || k == TY_UNTYPED_FLOAT;
}
static bool ty_is_signed(const Types *t, TypeId id) { return (t->items[id].flags & TF_SIGNED) != 0; }
static u32 ty_bits(const Types *t, TypeId id) { return t->items[id].bits; }

// The scalar element of a scalar, vector or matrix type.
static TypeId ty_scalar(const Types *t, TypeId id) {
    TypeKind k = type_kind(t, id);
    return (k == TY_VECTOR || k == TY_MATRIX) ? t->items[id].elem : id;
}
static bool ty_is_numeric_scalar(const Types *t, TypeId id) {
    TypeKind k = type_kind(t, id);
    return k == TY_INT || k == TY_FLOAT || k == TY_UNTYPED_INT || k == TY_UNTYPED_FLOAT;
}
static bool ty_is_numeric(const Types *t, TypeId id) { return ty_is_numeric_scalar(t, ty_scalar(t, id)); }
static bool ty_is_int_like(const Types *t, TypeId id) {
    TypeKind k = type_kind(t, ty_scalar(t, id));
    return k == TY_INT || k == TY_UNTYPED_INT;
}
static bool ty_is_float_like(const Types *t, TypeId id) {
    TypeKind k = type_kind(t, ty_scalar(t, id));
    return k == TY_FLOAT || k == TY_UNTYPED_FLOAT;
}
static bool ty_is_bool_like(const Types *t, TypeId id) { return type_kind(t, ty_scalar(t, id)) == TY_BOOL; }

// Lossless implicit integer conversion (spec §5.3).
static bool int_widens_to(const Types *t, TypeId from, TypeId to) {
    u32 fb = ty_bits(t, from), tb = ty_bits(t, to);
    bool fs = ty_is_signed(t, from), ts = ty_is_signed(t, to);
    if (fs == ts) return tb >= fb;
    if (!fs && ts) return tb > fb;
    return false;
}

// ---------------------------------------------------------------------------
// Names for diagnostics

typedef struct StrBuf {
    char  *p;
    size_t cap, len;
} StrBuf;

static void sb_put(StrBuf *b, const char *s, size_t n) {
    for (size_t i = 0; i < n && b->len + 1 < b->cap; i++) b->p[b->len++] = s[i];
    b->p[b->len] = 0;
}
static void sb_puts(StrBuf *b, const char *s) { sb_put(b, s, strlen(s)); }
static void sb_putf(StrBuf *b, const char *fmt, ...) {
    char tmp[64];
    va_list args;
    va_start(args, fmt);
    int n = vsnprintf(tmp, sizeof tmp, fmt, args);
    va_end(args);
    if (n > 0) sb_put(b, tmp, (size_t)n < sizeof tmp ? (size_t)n : sizeof tmp - 1);
}

static void type_name_into(const Types *t, TypeId id, StrBuf *b) {
    const Type *ty = &t->items[id];
    switch ((TypeKind)ty->kind) {
    case TY_NONE:          sb_puts(b, "<none>"); break;
    case TY_ERROR:         sb_puts(b, "<error>"); break;
    case TY_VOID:          sb_puts(b, "void"); break;
    case TY_BOOL:          sb_puts(b, "bool"); break;
    case TY_INT:           sb_putf(b, "%c%u", (ty->flags & TF_SIGNED) ? 'i' : 'u', ty->bits); break;
    case TY_FLOAT:         if (ty->flags & TF_BF16) sb_puts(b, "bf16"); else sb_putf(b, "f%u", ty->bits); break;
    case TY_UNTYPED_INT:   sb_puts(b, "integer literal"); break;
    case TY_UNTYPED_FLOAT: sb_puts(b, "float literal"); break;
    case TY_VECTOR:        type_name_into(t, ty->elem, b); sb_putf(b, "x%u", (u32)ty->count); break;
    case TY_MATRIX:        type_name_into(t, ty->elem, b); sb_putf(b, "x%ux%u", (u32)ty->count, ty->bits); break;
    case TY_ARRAY:         sb_putf(b, "[%llu]", (unsigned long long)ty->count); type_name_into(t, ty->elem, b); break;
    case TY_SLICE:         sb_puts(b, (ty->flags & TF_CONST) ? "[]const " : "[]"); type_name_into(t, ty->elem, b); break;
    case TY_PTR:           sb_puts(b, (ty->flags & TF_CONST) ? "*const " : "*"); type_name_into(t, ty->elem, b); break;
    case TY_TUPLE: {
        sb_puts(b, "(");
        u32 n = type_tuple_count(t, id);
        for (u32 i = 0; i < n; i++) {
            if (i) sb_puts(b, ", ");
            type_name_into(t, type_tuple_elem(t, id, i), b);
        }
        sb_puts(b, ")");
    } break;
    case TY_STRUCT: case TY_PACKED: case TY_ENUM: case TY_RESOURCES: case TY_UNION:
        sb_put(b, ty->name.ptr, (size_t)ty->name.len);
        break;
    case TY_TEXTURE: {
        static const char *dims[] = { "", "1d", "2d", "3d", "cube" };
        sb_puts(b, (ty->flags & TF_RW) ? "rwtex" : "tex");
        sb_puts(b, dims[ty->bits]);
        sb_puts(b, "<");
        type_name_into(t, ty->elem, b);
        sb_puts(b, ">");
    } break;
    case TY_SAMPLER: sb_puts(b, "sampler"); break;
    case TY_ACCEL:   sb_puts(b, "accel"); break;
    case TY_RAY_QUERY: sb_puts(b, "a ray query"); break;
    case TY_TYPE:    sb_puts(b, "type"); break;
    case TY_FN:      sb_puts(b, "function"); break;
    case TY_FNPTR: {
        if (ty->flags & TF_CABI) sb_puts(b, "extern \"C\" ");
        sb_puts(b, "fn(");
        u32 n = t->extra[ty->count];
        for (u32 i = 0; i < n; i++) {
            if (i) sb_puts(b, ", ");
            type_name_into(t, t->extra[ty->count + 1 + i], b);
        }
        sb_puts(b, ")");
        if (ty->elem) { sb_puts(b, " -> "); type_name_into(t, ty->elem, b); }
    } break;
    case TY_MODULE:  sb_puts(b, "module"); break;
    }
}

static const char *type_name(const Types *t, TypeId id, char *buf, size_t size) {
    StrBuf b = { buf, size, 0 };
    buf[0] = 0;
    type_name_into(t, id, &b);
    return buf;
}

// Parses built-in type names: u1..u64, i2..i64, f16, f32, f64, bf16, bool,
// sampler, accel, and vectors/matrices of those (f32x4, u8x16, f32x4x4).
static TypeId builtin_type_from_name(Types *t, Str s) {
    if (str_eq(s, STR("sampler"))) return t->t_sampler;
    if (str_eq(s, STR("void"))) return t->t_void;   // for *void and *const void (C's void *)
    if (str_eq(s, STR("accel"))) return t->t_accel;

    const char *p = s.ptr, *end = s.ptr + s.len;
    TypeId scalar = 0;
    if (end - p >= 4 && memcmp(p, "bool", 4) == 0) {
        scalar = t->t_bool;
        p += 4;
    } else if (end - p >= 4 && memcmp(p, "bf16", 4) == 0) {
        scalar = type_float(t, 16, true);
        p += 4;
    } else if (p < end && (*p == 'u' || *p == 'i' || *p == 'f')) {
        char kind = *p++;
        u32 bits = 0, digits = 0;
        while (p < end && *p >= '0' && *p <= '9' && digits < 3) { bits = bits * 10 + (u32)(*p++ - '0'); digits++; }
        if (digits == 0 || (digits > 1 && p[-(i64)digits] == '0')) return 0;
        if (kind == 'u') { if (bits < 1 || bits > 64) return 0; scalar = type_int(t, bits, false); }
        else if (kind == 'i') { if (bits < 2 || bits > 64) return 0; scalar = type_int(t, bits, true); }
        else { if (bits != 16 && bits != 32 && bits != 64) return 0; scalar = type_float(t, bits, false); }
    } else {
        return 0;
    }
    if (p == end) return scalar;

    u32 dims[2] = {0, 0}, ndims = 0;
    while (p < end && ndims < 2) {
        if (*p != 'x') return 0;
        p++;
        u32 n = 0, digits = 0;
        while (p < end && *p >= '0' && *p <= '9' && digits < 3) { n = n * 10 + (u32)(*p++ - '0'); digits++; }
        if (digits == 0) return 0;
        dims[ndims++] = n;
    }
    if (p != end) return 0;
    if (ndims == 1) {
        if (dims[0] < 2 || dims[0] > 16) return 0;
        return type_vector(t, scalar, dims[0]);
    }
    if (type_kind(t, scalar) != TY_FLOAT) return 0;
    if (dims[0] < 2 || dims[0] > 4 || dims[1] < 2 || dims[1] > 4) return 0;
    return type_matrix(t, scalar, dims[0], dims[1]);
}
