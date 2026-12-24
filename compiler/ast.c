// ast.c: the syntax tree.
//
// Nodes are stored as structure-of-arrays: kind, flags, main token and three
// child slots (a, b, c). Node 0 is the null node, so 0 in a slot means "none".
// Variable-length children (lists) live in `extra`: a list slot holds an index
// i where extra[i] is the count and extra[i+1 ..] are the node indices. List 0
// is the empty list (extra[0] == 0).
//
// What each slot holds is declared once, in LANE_NODES, and the dumper reads
// that table, so the layout is documented and checked in one place.

typedef enum SlotKind {
    SLOT_NONE,
    SLOT_NODE,   // a child node index (0 = absent)
    SLOT_LIST,   // an extra-list index (0 = empty)
    SLOT_FN,     // an index into extra of a FnExtra record
} SlotKind;

//    name             dump name        a     b     c
#define LANE_NODES(X) \
    X(ERROR,         "error",         NONE, NONE, NONE) \
    /* declarations */ \
    X(FILE,          "file",          LIST, NONE, NONE) /* a: decls */ \
    X(IMPORT,        "import",        NODE, NODE, NONE) /* a: path (ident/field chain), b: alias ident */ \
    X(CONST,         "const",         NODE, NODE, NONE) /* tok: name, a: type, b: value */ \
    X(VAR,           "var",           NODE, NODE, NONE) /* tok: name, a: type, b: init */ \
    X(LET,           "let",           NODE, NODE, NONE) /* tok: name, a: type, b: init */ \
    X(LET_TUPLE,     "let_tuple",     LIST, NODE, NONE) /* a: names, b: init; flag mutable: var (a, b) = ... */ \
    X(FN,            "fn",            FN,   NONE, NONE) /* tok: name, a: FnExtra */ \
    X(PARAM,         "param",         NODE, NONE, NONE) /* tok: name, a: type */ \
    X(STRUCT,        "struct",        LIST, NONE, NONE) /* tok: name, a: fields */ \
    X(PACKED_STRUCT, "packed_struct", LIST, NODE, NONE) /* tok: name, a: fields, b: backing type */ \
    X(RESOURCES,     "resources",     LIST, NONE, NONE) /* tok: name, a: fields */ \
    X(FIELD_DECL,    "field",         NODE, NODE, NONE) /* tok: name, a: type, b: default value */ \
    X(ENUM,          "enum",          NODE, LIST, NONE) /* tok: name, a: backing type, b: values */ \
    X(ENUM_VALUE,    "enum_value",    NODE, NONE, NONE) /* tok: name, a: explicit value */ \
    X(UNION,         "union",         LIST, NODE, NONE) /* tok: name, a: variants (FIELD_DECL, a: payload type or 0), b: tag type */ \
    X(TYPE_ALIAS,    "type_alias",    NODE, NONE, NONE) /* tok: name, a: the aliased type */ \
    X(TEST,          "test",          NODE, NONE, NONE) /* tok: name string, a: block */ \
    X(BENCH,         "bench",         NODE, NONE, NONE) /* tok: name string, a: block */ \
    X(ATTRS,         "attrs",         LIST, NODE, NONE) /* a: attributes, b: the attributed node */ \
    X(ATTR,          "attr",          LIST, NONE, NONE) /* tok: name, a: args (also kernel grid()/group()) */ \
    X(SPIRV_BINDING, "spirv",         LIST, LIST, NONE) /* tok: op name, a: operand args, b: cap/ext */ \
    X(NAMED_ARG,     "named_arg",     NODE, NONE, NONE) /* tok: name, a: value */ \
    /* types */ \
    X(TYPE_GENERIC,  "type_generic",  NODE, LIST, NONE) /* a: base name, b: type args */ \
    X(TYPE_ARRAY,    "type_array",    NODE, NODE, NONE) /* a: length expr, b: element */ \
    X(TYPE_SLICE,    "type_slice",    NODE, NONE, NONE) /* a: element; flag const */ \
    X(TYPE_PTR,      "type_ptr",      NODE, NONE, NONE) /* a: element; flag const */ \
    X(TYPE_TUPLE,    "type_tuple",    LIST, NONE, NONE) /* a: elements */ \
    X(TYPE_QUAL,     "type_qual",     NODE, NONE, NONE) /* a: inner; flag uniform/varying */ \
    X(TYPE_TYPE,     "type_type",     NONE, NONE, NONE) /* the `type` keyword */ \
    X(TYPE_FN,       "type_fn",       LIST, NODE, NONE) /* fn(A, B) -> R: a: parameter types, b: result; flag extern_c */ \
    /* statements */ \
    X(BLOCK,         "block",         LIST, NONE, NONE) /* a: statements; flag fast */ \
    X(IF,            "if",            NODE, NODE, NODE) /* a: cond, b: then, c: else; flag comptime: one side */ \
    X(WHILE,         "while",         NODE, NODE, NONE) /* a: cond, b: body */ \
    X(FOR,           "for",           NODE, NODE, NODE) /* tok: var, a: range, b: body, c: step; flag comptime: unrolled */ \
    X(FOREACH,       "foreach",       LIST, NODE, NONE) /* a: dims, b: body */ \
    X(FOREACH_DIM,   "dim",           NODE, NONE, NONE) /* tok: var, a: range */ \
    X(SWITCH,        "switch",        NODE, LIST, NONE) /* a: value, b: cases */ \
    X(CASE,          "case",          LIST, NODE, NONE) /* a: values (empty = default), b: body */ \
    X(RETURN,        "return",        NODE, NONE, NONE) \
    X(BREAK,         "break",         NONE, NONE, NONE) \
    X(DISCARD,       "discard",       NONE, NONE, NONE) /* fragment stages: the current lanes write nothing */ \
    X(CONTINUE,      "continue",      NONE, NONE, NONE) \
    X(DEFER,         "defer",         NODE, NONE, NONE) \
    X(EXPR_STMT,     "expr_stmt",     NODE, NONE, NONE) \
    X(ASSIGN,        "assign",        NODE, NODE, NONE) /* tok: operator */ \
    /* expressions */ \
    X(IDENT,         "ident",         NONE, NONE, NONE) \
    X(INT,           "int",           NONE, NONE, NONE) \
    X(FLOAT,         "float",         NONE, NONE, NONE) \
    X(STRING,        "string",        NONE, NONE, NONE) \
    X(BOOL,          "bool",          NONE, NONE, NONE) \
    X(UNDEFINED,     "undefined",     NONE, NONE, NONE) \
    X(NULL_LIT,      "null",          NONE, NONE, NONE) \
    X(BINARY,        "binary",        NODE, NODE, NONE) /* tok: operator */ \
    X(UNARY,         "unary",         NODE, NONE, NONE) /* tok: operator */ \
    X(CALL,          "call",          NODE, LIST, NONE) /* a: callee, b: args */ \
    X(INDEX,         "index",         NODE, NODE, NONE) /* a: base, b: index */ \
    X(SLICE,         "slice",         NODE, NODE, NONE) /* a: base, b: range (either end may be absent) */ \
    X(PART_SELECT,   "part_select",   NODE, NODE, NODE) /* a: base, b: offset, c: width (x[o +: w]) */ \
    X(FIELD,         "field_access",  NODE, NONE, NONE) /* tok: field name, a: base */ \
    X(DEREF,         "deref",         NODE, NONE, NONE) /* tok: '*', a: pointer (p.*) */ \
    X(STRUCT_LIT,    "struct_lit",    NODE, LIST, NONE) /* a: type name (0: { ... }, typed by context), b: field inits */ \
    X(ENUM_LIT,      "enum_lit",      NONE, NONE, NONE) /* tok: member name after '.' (.member, typed by context) */ \
    X(FIELD_INIT,    "field_init",    NODE, NONE, NONE) /* tok: name, a: value */ \
    X(ARRAY_LIT,     "array_lit",     LIST, NONE, NONE) /* a: elements */ \
    X(TUPLE_LIT,     "tuple_lit",     LIST, NONE, NONE) /* a: elements, at least two: (q, r) */ \
    X(FSTRING,       "fstring",       LIST, NONE, NONE) /* tok: FSTRING or FSTR_HEAD, a: holes (FSTR_HOLE) */ \
    X(FSTR_HOLE,     "fstr_hole",     NODE, NONE, NONE) /* tok: the FSTR_MID/TAIL after it (spec, text), a: value */ \
    X(RANGE,         "range",         NODE, NODE, NONE) /* a: lo, b: hi */

typedef enum NodeKind {
    N_NONE = 0,
#define X(name, text, a, b, c) N_##name,
    LANE_NODES(X)
#undef X
    N_COUNT
} NodeKind;

static const char *node_kind_names[N_COUNT] = {
    [N_NONE] = "none",
#define X(name, text, a, b, c) [N_##name] = text,
    LANE_NODES(X)
#undef X
};

static const u8 node_slots[N_COUNT][3] = {
#define X(name, text, a, b, c) [N_##name] = { SLOT_##a, SLOT_##b, SLOT_##c },
    LANE_NODES(X)
#undef X
};

typedef enum NodeFlags {
    NF_PUB          = 1 << 0,
    NF_SPMD         = 1 << 1,
    NF_KERNEL       = 1 << 2,
    NF_CONST        = 1 << 3,   // []const T, *const T
    NF_COMPTIME     = 1 << 4,
    NF_UNIFORM      = 1 << 5,
    NF_VARYING      = 1 << 6,
    NF_GROUP_SHARED = 1 << 7,
    NF_FAST         = 1 << 8,
    NF_DEFAULT      = 1 << 9,   // switch default case
    NF_EXTERN_C     = 1 << 10,
    NF_EXTERN_SPIRV = 1 << 11,
    NF_REST         = 1 << 12,  // struct literal ending in '..': the rest take their defaults, or zero
    NF_VERTEX       = 1 << 13,  // a vertex stage
    NF_FRAGMENT     = 1 << 14,  // a fragment stage
    NF_MUTABLE      = 1 << 15,  // var (a, b) = ...: the names are vars
} NodeFlags;

static const char *node_flag_names[] = {
    "pub", "spmd", "kernel", "const", "comptime", "uniform", "varying",
    "group_shared", "fast", "default", "extern_c", "extern_spirv", "rest", "vertex", "fragment", "mutable",
};

// Function records are too wide for three slots, so they live in extra.
typedef struct FnExtra {
    u32 params;    // list of PARAM (or ATTRS wrapping PARAM)
    u32 ret;       // return type node, 0 = none
    u32 body;      // BLOCK, 0 for extern functions
    u32 attrs;     // kernel grid()/group() list
    u32 binding;   // SPIRV_BINDING, or STRING ("C") for extern "C"
} FnExtra;

#define FN_EXTRA_WORDS (sizeof(FnExtra) / sizeof(u32))

typedef struct Ast {
    Arena *arena;
    u8    *kind;
    u16   *flags;
    u32   *token;
    u32   *a, *b, *c;
    u32    count, capacity;
    u32   *extra;
    u32    extra_count, extra_capacity;
    u32    root;
    u32   *decl_start;   // first token of each top-level declaration, then EOF
} Ast;

static void *grow_array(Arena *arena, void *old, u32 count, u32 new_cap, u32 elem_size) {
    void *n = arena_push(arena, (u64)new_cap * elem_size, 8);
    if (count) memcpy(n, old, (size_t)count * elem_size);
    return n;
}

static void ast_init(Ast *ast, Arena *arena, u32 token_count) {
    memset(ast, 0, sizeof(*ast));
    ast->arena          = arena;
    ast->capacity       = token_count + 16;   // roughly one node per token
    ast->kind           = arena_array(arena, u8,  ast->capacity);
    ast->flags          = arena_array(arena, u16, ast->capacity);
    ast->token          = arena_array(arena, u32, ast->capacity);
    ast->a              = arena_array(arena, u32, ast->capacity);
    ast->b              = arena_array(arena, u32, ast->capacity);
    ast->c              = arena_array(arena, u32, ast->capacity);
    ast->count          = 1;                  // node 0 is the null node
    ast->extra_capacity = token_count / 2 + 64;
    ast->extra          = arena_array(arena, u32, ast->extra_capacity);
    ast->extra_count    = 1;                  // list 0 is the empty list
}

static u32 ast_add(Ast *ast, NodeKind kind, u32 token, u32 a, u32 b, u32 c) {
    if (ast->count == ast->capacity) {
        u32 cap = ast->capacity * 2;
        ast->kind  = grow_array(ast->arena, ast->kind,  ast->count, cap, sizeof(u8));
        ast->flags = grow_array(ast->arena, ast->flags, ast->count, cap, sizeof(u16));
        ast->token = grow_array(ast->arena, ast->token, ast->count, cap, sizeof(u32));
        ast->a     = grow_array(ast->arena, ast->a,     ast->count, cap, sizeof(u32));
        ast->b     = grow_array(ast->arena, ast->b,     ast->count, cap, sizeof(u32));
        ast->c     = grow_array(ast->arena, ast->c,     ast->count, cap, sizeof(u32));
        ast->capacity = cap;
    }
    u32 n = ast->count++;
    ast->kind[n]  = (u8)kind;
    ast->flags[n] = 0;
    ast->token[n] = token;
    ast->a[n] = a;
    ast->b[n] = b;
    ast->c[n] = c;
    return n;
}

static u32 ast_extra_push(Ast *ast, u32 value) {
    if (ast->extra_count == ast->extra_capacity) {
        u32 cap = ast->extra_capacity * 2;
        ast->extra = grow_array(ast->arena, ast->extra, ast->extra_count, cap, sizeof(u32));
        ast->extra_capacity = cap;
    }
    ast->extra[ast->extra_count] = value;
    return ast->extra_count++;
}

static u32 ast_list_count(const Ast *ast, u32 list) { return ast->extra[list]; }
static const u32 *ast_list_items(const Ast *ast, u32 list) { return &ast->extra[list + 1]; }

// A list of the given nodes, appended to extra.
static u32 ast_list_make(Ast *ast, const u32 *items, u32 n) {
    u32 at = ast_extra_push(ast, n);
    for (u32 i = 0; i < n; i++) ast_extra_push(ast, items[i]);
    return at;
}

// A deep copy of the subtree at n, appended to the tree: the same tokens, so
// diagnostics point at the original source. `comptime for` checks and lowers
// one copy of its body per iteration.
static u32 ast_clone(Ast *ast, u32 n) {
    if (!n) return 0;
    u8 k = ast->kind[n];
    u16 flags = ast->flags[n];
    u32 tok = ast->token[n];
    u32 slots[3] = { ast->a[n], ast->b[n], ast->c[n] };
    for (u32 i = 0; i < 3; i++) {
        if (node_slots[k][i] == SLOT_NODE) {
            slots[i] = ast_clone(ast, slots[i]);
        } else if (node_slots[k][i] == SLOT_LIST && slots[i]) {
            u32 count = ast_list_count(ast, slots[i]);
            u32 *items = arena_array(ast->arena, u32, count + 1);
            memcpy(items, ast_list_items(ast, slots[i]), sizeof(u32) * count);
            for (u32 j = 0; j < count; j++) items[j] = ast_clone(ast, items[j]);
            slots[i] = ast_list_make(ast, items, count);
        }
    }
    u32 m = ast_add(ast, (NodeKind)k, tok, slots[0], slots[1], slots[2]);
    ast->flags[m] = flags;
    return m;
}

static FnExtra ast_fn(const Ast *ast, u32 node) {
    FnExtra f;
    memcpy(&f, &ast->extra[ast->a[node]], sizeof f);
    return f;
}

// ---------------------------------------------------------------------------
// Dump: an indented S-expression form, used by `lane parse` and parser tests.

static void ast_dump_node(FILE *f, const Ast *ast, const Tokens *toks, Str text, u32 node, u32 indent);

static void ast_dump_indent(FILE *f, u32 indent) {
    for (u32 i = 0; i < indent; i++) fputs("  ", f);
}

static void ast_dump_list(FILE *f, const Ast *ast, const Tokens *toks, Str text, u32 list, u32 indent,
                          const char *label) {
    ast_dump_indent(f, indent);
    fprintf(f, "%s: [", label);
    u32 n = ast_list_count(ast, list);
    if (n == 0) { fputs("]\n", f); return; }
    fputc('\n', f);
    const u32 *items = ast_list_items(ast, list);
    for (u32 i = 0; i < n; i++) ast_dump_node(f, ast, toks, text, items[i], indent + 1);
    ast_dump_indent(f, indent);
    fputs("]\n", f);
}

static void ast_dump_child(FILE *f, const Ast *ast, const Tokens *toks, Str text, u32 node, u32 indent,
                           const char *label) {
    if (!node) return;
    ast_dump_indent(f, indent);
    fprintf(f, "%s:\n", label);
    ast_dump_node(f, ast, toks, text, node, indent + 1);
}

static void ast_dump_node(FILE *f, const Ast *ast, const Tokens *toks, Str text, u32 node, u32 indent) {
    ast_dump_indent(f, indent);
    if (node == 0) { fputs("(none)\n", f); return; }

    NodeKind k = (NodeKind)ast->kind[node];
    u32 t = ast->token[node];
    fprintf(f, "(%s '%.*s'", node_kind_names[k], (int)toks->length[t], text.ptr + toks->offset[t]);
    for (u32 bit = 0; bit < ARRAY_COUNT(node_flag_names); bit++) {
        if (ast->flags[node] & (1u << bit)) fprintf(f, " %s", node_flag_names[bit]);
    }
    fputc('\n', f);

    static const char *labels[3] = { "a", "b", "c" };
    u32 slots[3] = { ast->a[node], ast->b[node], ast->c[node] };
    for (u32 s = 0; s < 3; s++) {
        switch ((SlotKind)node_slots[k][s]) {
        case SLOT_NONE: break;
        case SLOT_NODE: ast_dump_child(f, ast, toks, text, slots[s], indent + 1, labels[s]); break;
        case SLOT_LIST:
            if (slots[s]) ast_dump_list(f, ast, toks, text, slots[s], indent + 1, labels[s]);
            break;
        case SLOT_FN: {
            FnExtra fn = ast_fn(ast, node);
            ast_dump_list(f, ast, toks, text, fn.params, indent + 1, "params");
            ast_dump_child(f, ast, toks, text, fn.ret, indent + 1, "ret");
            if (fn.attrs) ast_dump_list(f, ast, toks, text, fn.attrs, indent + 1, "attrs");
            ast_dump_child(f, ast, toks, text, fn.binding, indent + 1, "binding");
            ast_dump_child(f, ast, toks, text, fn.body, indent + 1, "body");
        } break;
        }
    }
    ast_dump_indent(f, indent);
    fputs(")\n", f);
}
