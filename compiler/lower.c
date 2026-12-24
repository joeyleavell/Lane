// lower.c: from the checked syntax tree to IR.
//
// Lowering runs right after a function body is checked, while the checker's
// per-node results (NodeInfo) still describe this body; for a generic
// function that means once per instance.
//
// SPMD functions keep their execution mask in an SSA variable. A varying
// `if` runs both sides, each under its own mask, with no branch. A loop with
// a varying condition branches on any(mask). A varying `return`, `break` or
// `continue` turns the current lanes off: they rejoin after the loop, or (for
// return) never. Assigning a varying variable under a partial mask selects
// between the new and the old value per lane.

typedef struct LoopCtx {
    u32  latch;          // continue target
    u32  exit;           // break target
    u32  vcf;            // varying control flow depth inside the loop body
    u32  defer_depth;
    u32  first_var;      // variables from here on are declared inside
    bool uniform_write;  // a uniform local from outside is assigned in the body
    bool lanes_left;     // a break or continue under varying control flow
    bool continued;      // a continue under varying control flow
} LoopCtx;

typedef struct LocalSlot {
    u32     node;        // declaring node
    u32     var;         // SSA variable + 1, or 0 when the local lives in memory
    IrValue addr;        // memory-resident locals: their address
    u8      resident;    // address taken or sliced: must live in memory
} LocalSlot;

typedef enum { ST_FIELD, ST_ELEM, ST_SWIZZLE, ST_BITS } StepKind;

typedef struct Step {
    u8      kind;
    u32     index;       // ST_FIELD: member; ST_SWIZZLE: encoded components; ST_BITS: width
    IrValue dyn;         // ST_ELEM: index; ST_BITS: offset
    TypeId  type;        // the type after this step
} Step;

typedef enum { PL_VAR, PL_MEM, PL_VALUE } PlaceKind;

typedef struct Place {
    u8      kind;
    u8      access;      // PL_MEM: ACC_*
    u32     var;         // PL_VAR
    IrValue addr;        // PL_MEM
    IrValue value;       // PL_VALUE
    TypeId  type;        // type of the root (the variable, the memory, or the value)
    Step    steps[16];
    u32     step_count;
} Place;

typedef struct Lower {
    bool      simt;      // a kernel's GPU copy: varying conditions branch (the hardware masks), no selects
    Checker  *c;
    IrModule *m;
    IrFunc   *f;
    Ast      *ast;
    NodeInfo *info;
    Types    *t;
    u32       block;
    u32       node;           // the node being lowered, recorded on instructions
    bool      spmd;
    bool      static_memory;  // initializers: allocations outlive the function
    IrValue   entry_mask;
    u32       v_mask, v_ret_mask, v_ret_val, v_cont;
    IrValue  *decl_mask;      // per variable: the mask it was declared under (0: none recorded)
    u32       decl_mask_cap;
    LocalSlot *slots;
    u32       slot_cap, slot_count;
    u32       vcf;
    u32       leaky;          // loops around here that lanes may leave early (IrInst.partial)
    bool      split_uniform;  // a uniform local lanes would disagree about if they branched (assign_var)
    bool      varying_return;
    LoopCtx   loops[64];
    u32       loop_depth;
    u32       defers[256];
    u32       defer_count;
    bool      failed;
} Lower;

static IrValue lv(Lower *L, u32 n);
static u64 data_reserve(IrModule *m, u64 size, u64 align);
static IrValue lv_to(Lower *L, u32 n, TypeId to);
static IrValue lv_natural(Lower *L, u32 n);
static void lower_stmt(Lower *L, u32 n);
static void lower_block(Lower *L, u32 n);
static u32 ir_fn_for(Checker *c, IrModule *m, u32 sym, u32 instance);
static u32 ir_global_for(Checker *c, IrModule *m, u32 sym);
static void kernel_group(Checker *c, Symbol *ks, u32 group[3]);
static void lower_init(Lower *L, IrFunc *f);

static void lower_fail(Lower *L, const char *what) {
    if (!L->failed && !L->simt) {   // (a GPU copy that fails is dropped: the masked kernel is used)
        u32 tok = L->ast->token[L->node];
        Unit *u = cur_unit(L->c);
        diag_emit(L->c->diags, DIAG_ERROR, 900, u->file, u->toks.offset[tok], u->toks.length[tok],
                  "internal: cannot lower %s yet", what);
    }
    L->failed = true;
}

// ---------------------------------------------------------------------------
// Emitting

static TypeKind tk(Lower *L, TypeId t) { return type_kind(L->t, t); }
static bool vary(Lower *L, IrValue v) { return v && L->f->insts[v].varying; }
// Whether control flow on v runs both ways under masks (not in a GPU copy, where it branches).
static bool cvary(Lower *L, IrValue v) { return L->spmd && !L->simt && vary(L, v); }
static TypeId vtype(Lower *L, IrValue v) { return L->f->insts[v].type; }

static IrValue emit(Lower *L, IrInst in) {
    if (!in.node) in.node = L->node;
    in.masked = L->spmd && (L->vcf > 0 || L->varying_return);
    in.partial = in.masked || (L->spmd && L->leaky > 0);
    return ir_add(L->m, L->f, L->block, in);
}

static void note(Lower *L, u8 kind) {
    if (!L->spmd || L->simt) return;
    IR_GROW(L->m->arena, L->f->notes, L->f->note_count, L->f->note_cap, 1);
    L->f->notes[L->f->note_count++] = (IrNote){ L->node, kind };
}

static IrValue e_op(Lower *L, IrOp op, TypeId type, IrValue a, IrValue b, IrValue c) {
    return emit(L, (IrInst){ .op = (u8)op, .type = type, .a = a, .b = b, .c = c,
                             .varying = vary(L, a) || vary(L, b) || vary(L, c) });
}

static IrValue e_imm(Lower *L, IrOp op, TypeId type, IrValue a, IrValue b, u32 imm) {
    return emit(L, (IrInst){ .op = (u8)op, .type = type, .a = a, .b = b, .imm = imm,
                             .varying = vary(L, a) || vary(L, b) });
}

static IrValue e_list(Lower *L, IrOp op, TypeId type, const IrValue *vals, u32 n, u32 imm) {
    bool varying = false;
    for (u32 i = 0; i < n; i++) varying |= vary(L, vals[i]);
    return emit(L, (IrInst){ .op = (u8)op, .type = type, .list = ir_list(L->m, L->f, vals, n), .imm = imm,
                             .varying = varying });
}

static IrValue e_const_bits(Lower *L, TypeId type, u64 bits) {
    return emit(L, (IrInst){ .op = IR_CONST, .type = type, .imm = ir_const_index(L->m, L->f, bits) });
}

static u64 float_bits(Lower *L, TypeId type, double d) {
    const Type *ty = type_get(L->t, type);
    if (ty->bits == 64) { u64 b; memcpy(&b, &d, 8); return b; }
    float x = (float)d;
    if (ty->bits == 32) { u32 b; memcpy(&b, &x, 4); return b; }
    return (ty->flags & TF_BF16) ? f32_to_bf16(x) : f32_to_f16(x);
}

static IrValue e_splat(Lower *L, IrValue v, TypeId to) {
    if (vtype(L, v) == to) return v;
    return e_op(L, IR_SPLAT, to, v, 0, 0);
}

// A constant of any scalar type, or a scalar constant splatted into a vector.
static IrValue e_const(Lower *L, TypeId type, i64 value, bool from_unsigned) {
    TypeKind k = tk(L, type);
    if (k == TY_VECTOR || k == TY_MATRIX) {
        return e_splat(L, e_const(L, type_get(L->t, type)->elem, value, from_unsigned), type);
    }
    if (k == TY_FLOAT) {
        double d = from_unsigned ? (double)(u64)value : (double)value;
        return e_const_bits(L, type, float_bits(L, type, d));
    }
    if (k == TY_UNTYPED_INT) type = L->t->t_i32;
    if (k == TY_UNTYPED_FLOAT) return e_const_bits(L, L->t->t_f32, float_bits(L, L->t->t_f32, (double)value));
    u32 bits = k == TY_INT ? ty_bits(L->t, type) : 64;
    bool sg = k == TY_INT && ty_is_signed(L->t, type);
    if (k == TY_BOOL) value = value != 0;
    return e_const_bits(L, type, (u64)(bits < 64 ? const_wrap(value, bits, sg) : value));
}

static IrValue e_int(Lower *L, TypeId type, i64 v) { return e_const(L, type, v, false); }
static IrValue e_bool(Lower *L, bool v) { return e_const_bits(L, L->t->t_bool, v); }

static IrValue e_alloca(Lower *L, TypeId type, bool varying) {
    IrInst in = { .op = IR_ALLOCA, .type = type_ptr(L->t, type, false), .varying = varying,
                  .flags = L->static_memory, .node = L->node };
    return ir_add_entry(L->m, L->f, in);
}

static IrValue mask_now(Lower *L) { return L->spmd ? ir_read_var(L->m, L->f, L->v_mask, L->block) : 0; }
// (In a GPU copy the mask stays the entry mask: the lanes that run are the lanes that are on.)
static void mask_set(Lower *L, IrValue m) { if (!L->simt) ir_write_var(L->m, L->f, L->v_mask, L->block, m); }
static IrValue read_var(Lower *L, u32 var) { return ir_read_var(L->m, L->f, var, L->block); }
static void write_var(Lower *L, u32 var, IrValue v) {
    ir_write_var(L->m, L->f, var, L->block, v);
    ir_record_var_write(L->m, L->f, var, L->block, v);
}

// Records the mask a local is declared under (see assign_var).
static void note_decl_mask(Lower *L, u32 var) {
    if (!L->spmd) return;
    if (var >= L->decl_mask_cap) {
        u32 cap = L->decl_mask_cap ? L->decl_mask_cap * 2 : 64;
        while (cap <= var) cap *= 2;
        IrValue *d = arena_array(L->m->arena, IrValue, cap);
        if (L->decl_mask_cap) memcpy(d, L->decl_mask, sizeof(IrValue) * L->decl_mask_cap);
        L->decl_mask = d;
        L->decl_mask_cap = cap;
    }
    L->decl_mask[var] = mask_now(L);
}

// Assigns a variable. A varying variable assigned under a partial mask keeps
// its old value in the inactive lanes, unless the mask is the one it was
// declared under: a local is read only in its scope, where the mask is that
// one or narrower, so its lanes outside it are never seen (a var made and
// updated inside an `if` needs no select at each update).
static void assign_var(Lower *L, u32 var, IrValue v) {
    if (L->spmd && L->f->vars[var].varying) {
        IrValue m = mask_now(L);
        bool own = var < L->decl_mask_cap && L->decl_mask[var] && L->decl_mask[var] == m;
    // (a GPU copy is used only where the lanes on are the entry mask: no foreach, no varying return)
    if (m != L->entry_mask && !own && !L->simt) v = e_op(L, IR_SELECT, L->f->vars[var].type, m, v, read_var(L, var));
    }
    // A uniform local from outside a loop: were lanes to leave the loop (or an iteration) by
    // branching, those that left would miss this. lower_loop decides, once it knows whether any do.
    if (L->spmd && !L->f->vars[var].varying) {
        for (u32 i = 0; i < L->loop_depth; i++) if (var < L->loops[i].first_var) L->loops[i].uniform_write = true;
    }
    write_var(L, var, v);
}

static u32 new_block(Lower *L) { return ir_new_block(L->m, L->f); }

static void jump(Lower *L, u32 target) {
    emit(L, (IrInst){ .op = IR_JUMP, .imm = target });
    ir_add_pred(L->m, L->f, target, L->block);
}

static void branch(Lower *L, IrValue cond, u32 yes, u32 no) {
    emit(L, (IrInst){ .op = IR_BRANCH, .a = cond, .imm = yes, .imm2 = no });
    ir_add_pred(L->m, L->f, yes, L->block);
    ir_add_pred(L->m, L->f, no, L->block);
}

static bool terminated(Lower *L) { return ir_terminated(L->f, L->block); }

// Marks the current block as the header of a structured construct.
static void structured(Lower *L, u8 construct, u32 merge, u32 cont) {
    IrBlock *b = &L->f->blocks[L->block];
    b->construct = construct;
    b->merge = merge + 1;
    b->cont = construct == CONSTRUCT_LOOP ? cont + 1 : 0;
}

// Begins a block. A block nothing jumps to holds dead code: it is marked
// unreachable so the statements after it are skipped.
static void begin(Lower *L, u32 block) {
    L->block = block;
    if (!L->f->blocks[block].pred_count && L->f->blocks[block].sealed) emit(L, (IrInst){ .op = IR_UNREACHABLE });
}

// ---------------------------------------------------------------------------
// Locals

static LocalSlot *slot_find(Lower *L, u32 node, bool create) {
    if ((L->slot_count + 1) * 2 > L->slot_cap) {
        u32 cap = L->slot_cap ? L->slot_cap * 2 : 64;
        LocalSlot *s = arena_array(L->c->arena, LocalSlot, cap);
        for (u32 i = 0; i < L->slot_cap; i++) {
            if (!L->slots[i].node) continue;
            u32 j = (u32)(hash_mix(0, L->slots[i].node) & (cap - 1));
            while (s[j].node) j = (j + 1) & (cap - 1);
            s[j] = L->slots[i];
        }
        L->slots = s;
        L->slot_cap = cap;
    }
    u32 j = (u32)(hash_mix(0, node) & (L->slot_cap - 1));
    while (L->slots[j].node) {
        if (L->slots[j].node == node) return &L->slots[j];
        j = (j + 1) & (L->slot_cap - 1);
    }
    if (!create) return NULL;
    L->slots[j].node = node;
    L->slot_count++;
    return &L->slots[j];
}

// Marks the local at the root of an access path as memory-resident.
static void mark_root_resident(Lower *L, u32 n) {
    for (;;) {
        NodeInfo *ni = &L->info[n];
        switch ((NodeKind)L->ast->kind[n]) {
        case N_IDENT:
            if (ni->kind == NK_LOCAL) slot_find(L, ni->ref2, true)->resident = 1;
            return;
        case N_FIELD:
            if (ni->deref || ni->kind != NK_FIELD) return;
            n = L->ast->a[n];
            continue;
        case N_INDEX:
            if (ni->deref || tk(L, L->info[L->ast->a[n]].type) == TY_SLICE) return;
            n = L->ast->a[n];
            continue;
        default:
            return;
        }
    }
}

// Finds the locals that must live in memory: those whose address is taken or
// that are sliced.
static void scan_resident(Lower *L, u32 n) {
    if (!n) return;
    Ast *ast = L->ast;
    u8 k = ast->kind[n];
    if (k == N_UNARY && cur_unit(L->c)->toks.kind[ast->token[n]] == TOK_AMP) mark_root_resident(L, ast->a[n]);
    if (k == N_SLICE && L->info[n].kind == NK_SLICE) mark_root_resident(L, ast->a[n]);
    if (k == N_CALL && L->info[n].kind == NK_CALL_BUILTIN &&
        (L->info[n].ref == B_GATHER || L->info[n].ref == B_SCATTER) && ast_list_count(ast, ast->b[n])) {
        u32 base = ast_list_items(ast, ast->b[n])[0];
        if (tk(L, L->info[base].type) == TY_ARRAY) mark_root_resident(L, base);   // slices already point at memory
    }
    if (k == N_FOR && (ast->flags[n] & NF_COMPTIME)) {   // the copies that are compiled, not the original body
        NodeInfo *ni = &L->info[n];
        if (ni->ref2) {
            Unrolled *u = &L->c->unrolled[ni->ref2 - 1];
            for (u32 j = 0; j < ni->ref && j < u->count; j++) scan_resident(L, u->bodies[j]);
        }
        scan_resident(L, ast->a[n]);
        return;
    }
    if (k == N_IF && (ast->flags[n] & NF_COMPTIME)) {
        scan_resident(L, ast->a[n]);
        if (L->info[n].ref == 1) scan_resident(L, ast->b[n]);
        if (L->info[n].ref == 2) scan_resident(L, ast->c[n]);
        return;
    }
    u32 slots[3] = { ast->a[n], ast->b[n], ast->c[n] };
    for (u32 i = 0; i < 3; i++) {
        u8 sk = node_slots[k][i];
        if (sk == SLOT_NODE) scan_resident(L, slots[i]);
        else if (sk == SLOT_LIST) {
            u32 cnt = ast_list_count(ast, slots[i]);
            for (u32 j = 0; j < cnt; j++) scan_resident(L, ast_list_items(ast, slots[i])[j]);
        }
    }
}

// Declares a local at its declaring node, with an initial value (0: undefined).
static void declare(Lower *L, u32 node, TypeId type, bool varying, IrValue init) {
    LocalSlot *s = slot_find(L, node, true);
    if (s->resident || tk(L, type) == TY_ARRAY) {
        s->resident = 1;
        s->addr = e_alloca(L, type, varying);
        if (init) e_op(L, IR_STORE, 0, s->addr, init, 0);
        IR_GROW(L->m->arena, L->f->residents, L->f->resident_count, L->f->resident_cap, 1);
        L->f->residents[L->f->resident_count++] = (IrResident){ node, s->addr, 0 };
        return;
    }
    s->var = ir_new_var(L->m, L->f, type, varying) + 1;
    L->f->vars[s->var - 1].decl = node;
    note_decl_mask(L, s->var - 1);
    write_var(L, s->var - 1, init ? init : ir_undef(L->m, L->f, type));
}

// ---------------------------------------------------------------------------
// Conversions

static IrValue convert_implicit(Lower *L, IrValue v, TypeId to) {
    TypeId from = vtype(L, v);
    if (from == to || !to) return v;
    TypeKind fk = tk(L, from), tk_ = tk(L, to);
    if (fk == TY_INT && tk_ == TY_INT) return e_imm(L, IR_CONVERT, to, v, 0, CONV_EXACT);
    if ((tk_ == TY_VECTOR || tk_ == TY_MATRIX) && fk != TY_VECTOR && fk != TY_MATRIX) {
        TypeId elem = type_get(L->t, to)->elem;
        return e_splat(L, convert_implicit(L, v, elem), to);
    }
    return v;   // *T -> *const T and []T -> []const T share a representation
}

static double parse_float_literal(Str s) {
    char buf[128];
    i64 n = 0;
    for (i64 i = 0; i < s.len && n < (i64)sizeof buf - 1; i++) if (s.ptr[i] != '_') buf[n++] = s.ptr[i];
    buf[n] = 0;
    return strtod(buf, NULL);
}

// An untyped expression (a literal, or arithmetic on literals) evaluated at `to`.
static IrValue lv_untyped(Lower *L, u32 n, TypeId to) {
    NodeInfo *ni = &L->info[n];
    TypeKind k = tk(L, to);
    if (k == TY_UNTYPED_INT) to = L->t->t_i32;
    if (k == TY_UNTYPED_FLOAT) to = L->t->t_f32;
    if (k == TY_VECTOR || k == TY_MATRIX) return e_splat(L, lv_untyped(L, n, type_get(L->t, to)->elem), to);
    if (ni->flags & VF_CONST) return e_const(L, to, ni->cv, false);
    Ast *ast = L->ast;
    switch ((NodeKind)ast->kind[n]) {
    case N_FLOAT:
        return e_const_bits(L, to, float_bits(L, to, parse_float_literal(node_str(L->c, n))));
    case N_BINARY: {
        TokenKind op = (TokenKind)cur_unit(L->c)->toks.kind[ast->token[n]];
        IrValue a = lv_untyped(L, ast->a[n], to), b = lv_untyped(L, ast->b[n], to);
        IrOp o = op == TOK_PLUS ? IR_ADD : op == TOK_MINUS ? IR_SUB : op == TOK_STAR ? IR_MUL
               : op == TOK_SLASH ? IR_DIV : op == TOK_PERCENT ? IR_REM : IR_NOP;
        if (o == IR_NOP) { lower_fail(L, "this untyped operator"); return e_int(L, to, 0); }
        return e_op(L, o, to, a, b, 0);
    }
    case N_UNARY:
        return e_op(L, IR_NEG, to, lv_untyped(L, ast->a[n], to), 0, 0);
    default:
        return convert_implicit(L, lv_natural(L, n), to);
    }
}

static IrValue lv_to(Lower *L, u32 n, TypeId to) {
    NodeInfo *ni = &L->info[n];
    u32 saved = L->node;
    L->node = n;
    IrValue v;
    if (ty_is_error(L->t, ni->type)) {
        L->failed = true;   // the error was reported where the type went wrong
        v = ir_undef(L->m, L->f, L->t->t_u32);
    } else if (ni->flags & VF_UNDEF) {
        v = ir_undef(L->m, L->f, to);
    } else if ((ni->flags & VF_CONST) && to && tk(L, to) != TY_UNTYPED_FLOAT) {
        bool uns = tk(L, ni->type) == TY_INT && !ty_is_signed(L->t, ni->type);
        v = e_const(L, to, ni->cv, uns);
    } else if (ty_is_untyped(L->t, ni->type)) {
        v = lv_untyped(L, n, to ? to : ni->final);
    } else {
        v = convert_implicit(L, lv_natural(L, n), to);
    }
    L->node = saved;
    return v;
}

static IrValue lv(Lower *L, u32 n) { return lv_to(L, n, L->info[n].final); }

// ---------------------------------------------------------------------------
// Places: variables, memory and values with a path of field, element,
// swizzle and bit steps.

static TypeId place_type(Place *p) { return p->step_count ? p->steps[p->step_count - 1].type : p->type; }

static void place_step(Lower *L, Place *p, Step s) {
    if (p->step_count == ARRAY_COUNT(p->steps)) { lower_fail(L, "an access path this long"); return; }
    p->steps[p->step_count++] = s;
}

static u8 access_of_index(Lower *L, u32 index_node, IrValue base) {
    NodeInfo *ni = &L->info[index_node];
    if (!ni->varying && !vary(L, base)) return ACC_SCALAR;
    if (!vary(L, base) && ni->pattern == PAT_LINEAR) return ACC_CONTIGUOUS;
    return ACC_GATHER;
}

static Place place_mem(Lower *L, IrValue addr, TypeId type, u8 access) {
    (void)L;
    Place p = { .kind = PL_MEM, .addr = addr, .type = type, .access = access };
    return p;
}

static Place place_value(IrValue v, TypeId type) {
    Place p = { .kind = PL_VALUE, .value = v, .type = type };
    return p;
}

static Place lower_place(Lower *L, u32 n);
static IrValue place_read(Lower *L, Place *p);

static Place place_of_symbol(Lower *L, u32 sym, u32 n) {
    Symbol *s = L->c->syms[sym];
    // A float constant is an immediate, like an integer one (the checker folds
    // integers; floats come from the value computed when the constant was checked).
    if (s->kind == SYM_CONST && tk(L, s->type) == TY_FLOAT && s->const_bytes) {
        u64 bits = 0;
        memcpy(&bits, s->const_bytes, (size_t)type_size(L->c, s->type));
        return place_value(e_const_bits(L, s->type, bits), s->type);
    }
    if (s->kind == SYM_GLOBAL || s->kind == SYM_CONST) {
        u32 g = ir_global_for(L->c, L->m, sym);
        IrValue addr = emit(L, (IrInst){ .op = IR_GLOBAL_ADDR, .type = type_ptr(L->t, s->type, false), .imm = g });
        return place_mem(L, addr, s->type, ACC_SCALAR);
    }
    lower_fail(L, "this name as a value");
    return place_value(e_int(L, L->t->t_u32, 0), L->info[n].type);
}

// flags 1: the index is contiguous across lanes (lane k's is lane 0's + k).
static IrValue bounds_check_at(Lower *L, IrValue index, IrValue len, u32 index_node) {
    bool linear = index_node && L->info[index_node].varying && L->info[index_node].pattern == PAT_LINEAR;
    return emit(L, (IrInst){ .op = IR_BOUNDS, .a = index, .b = len, .c = mask_now(L), .flags = linear ? 1 : 0 });
}

static IrValue bounds_check(Lower *L, IrValue index, IrValue len) { return bounds_check_at(L, index, len, 0); }

// Index into a place: memory arrays become addresses, values become steps.
static void place_index(Lower *L, Place *p, u32 index_node) {
    TypeId bt = place_type(p);
    const Type ty = *type_get(L->t, bt);
    IrValue idx = lv(L, index_node);
    if ((ty.kind == TY_ARRAY || ty.kind == TY_MATRIX) && !(L->info[index_node].flags & VF_CONST)) bounds_check_at(L, idx, e_int(L, L->t->t_u64, (i64)ty.count), index_node);
    TypeId elem = ty.kind == TY_MATRIX ? type_vector(L->t, ty.elem, ty.bits) : ty.elem;
    if (p->kind == PL_MEM && !p->step_count && ty.kind == TY_ARRAY) {
        u8 acc = access_of_index(L, index_node, p->addr);
        p->addr = e_op(L, IR_ELEM_ADDR, type_ptr(L->t, elem, false), p->addr, idx, 0);
        p->type = elem;
        p->access = p->access == ACC_GATHER ? ACC_GATHER : acc;
        return;
    }
    place_step(L, p, (Step){ .kind = ST_ELEM, .dyn = idx, .type = elem });
}

static u32 swizzle_code(Str name) {
    u32 code = (u32)name.len;
    for (i64 i = 0; i < name.len; i++) code |= (u32)swizzle_index(name.ptr[i]) << (4 + 2 * i);
    return code;
}

static Place lower_place(Lower *L, u32 n) {
    Ast *ast = L->ast;
    NodeInfo *ni = &L->info[n];
    u32 saved = L->node;
    L->node = n;
    Place p;
    switch ((NodeKind)ast->kind[n]) {
    case N_IDENT:
        if (ni->kind == NK_LOCAL) {
            LocalSlot *s = slot_find(L, ni->ref2, false);
            if (!s) { lower_fail(L, "a local declared outside this function"); p = place_value(0, ni->type); break; }
            if (s->resident) { p = place_mem(L, s->addr, ni->type, vary(L, s->addr) ? ACC_GATHER : ACC_SCALAR); break; }
            p = (Place){ .kind = PL_VAR, .var = s->var - 1, .type = L->f->vars[s->var - 1].type };
            break;
        }
        if (ni->kind == NK_SYMBOL) { p = place_of_symbol(L, ni->ref, n); break; }
        p = place_value(lv_natural(L, n), ni->type);
        break;
    case N_FIELD: {
        if (ni->kind == NK_SYMBOL) { p = place_of_symbol(L, ni->ref, n); break; }
        u32 base = ast->a[n];
        if (ni->kind == NK_BITS) { p = lower_place(L, base); break; }
        if (ni->kind == NK_SLICE_PTR) {   // s.ptr
            IrValue sv;
            if (ni->deref) {
                IrValue ptr = lv(L, base);
                Place q = place_mem(L, ptr, type_get(L->t, vtype(L, ptr))->elem, vary(L, ptr) ? ACC_GATHER : ACC_SCALAR);
                sv = place_read(L, &q);
            } else {
                sv = lv(L, base);
            }
            p = place_value(e_op(L, IR_SLICE_PTR, ni->type, sv, 0, 0), ni->type);
            break;
        }
        if (ni->deref) {
            IrValue ptr = lv(L, base);
            TypeId pointee = type_get(L->t, vtype(L, ptr))->elem;
            p = place_mem(L, ptr, pointee, vary(L, ptr) ? ACC_GATHER : ACC_SCALAR);
        } else {
            p = lower_place(L, base);
        }
        TypeId bt = place_type(&p);
        if (ni->kind == NK_SWIZZLE) {
            Str name = node_str(L->c, n);
            if (name.len == 1) place_step(L, &p, (Step){ .kind = ST_FIELD, .index = (u32)swizzle_index(name.ptr[0]), .type = ni->type });
            else place_step(L, &p, (Step){ .kind = ST_SWIZZLE, .index = swizzle_code(name), .type = ni->type });
            break;
        }
        if (ni->kind != NK_FIELD) { lower_fail(L, "this field access"); break; }
        type_size(L->c, bt);   // field offsets are computed with the layout
        Symbol *s = L->c->syms[type_get(L->t, bt)->decl];
        Field *fd = &s->fields[ni->ref];
        if (tk(L, bt) == TY_PACKED) {
            place_step(L, &p, (Step){ .kind = ST_BITS, .dyn = e_int(L, L->t->t_u32, fd->bit_offset),
                                      .index = type_bit_width(L->c, fd->type), .type = fd->type });
        } else if (p.kind == PL_MEM && !p.step_count) {
            p.addr = e_imm(L, IR_FIELD_ADDR, type_ptr(L->t, fd->type, false), p.addr, 0, (u32)fd->offset);
            p.type = fd->type;
        } else {
            place_step(L, &p, (Step){ .kind = ST_FIELD, .index = ni->ref, .type = fd->type });
        }
    } break;
    case N_DEREF: {   // p.*
        IrValue ptr = lv(L, ast->a[n]);
        p = place_mem(L, ptr, ni->type, vary(L, ptr) ? ACC_GATHER : ACC_SCALAR);
    } break;
    case N_INDEX: {
        u32 base = ast->a[n], index = ast->b[n];
        if (ni->kind == NK_BITS_INDEX) {
            p = lower_place(L, base);
            place_step(L, &p, (Step){ .kind = ST_BITS, .dyn = lv(L, index), .index = 1, .type = ni->type });
            break;
        }
        TypeId bt = L->info[base].type;
        if (ni->deref) {
            IrValue ptr = lv(L, base);
            p = place_mem(L, ptr, type_get(L->t, vtype(L, ptr))->elem, vary(L, ptr) ? ACC_GATHER : ACC_SCALAR);
            place_index(L, &p, index);
            break;
        }
        if (tk(L, bt) == TY_SLICE) {
            IrValue s = lv(L, base);
            TypeId elem = type_get(L->t, vtype(L, s))->elem;
            IrValue ptr = e_op(L, IR_SLICE_PTR, type_ptr(L->t, elem, false), s, 0, 0);
            IrValue len = e_op(L, IR_SLICE_LEN, L->t->t_u64, s, 0, 0);
            IrValue idx = lv(L, index);
            bounds_check_at(L, idx, len, index);
            u8 acc = access_of_index(L, index, ptr);
            p = place_mem(L, e_op(L, IR_ELEM_ADDR, type_ptr(L->t, elem, false), ptr, idx, 0), elem, acc);
            break;
        }
        p = lower_place(L, base);
        place_index(L, &p, index);
    } break;
    case N_SLICE:
        if (ni->kind == NK_BITS_RANGE) {
            u32 range = ast->b[n];
            i64 lo = L->info[ast->a[range]].cv, hi = L->info[ast->b[range]].cv;
            p = lower_place(L, ast->a[n]);
            place_step(L, &p, (Step){ .kind = ST_BITS, .dyn = e_int(L, L->t->t_u32, lo), .index = (u32)(hi - lo),
                                      .type = ni->type });
            break;
        }
        p = place_value(lv_natural(L, n), ni->type);
        break;
    case N_PART_SELECT:
        p = lower_place(L, ast->a[n]);
        place_step(L, &p, (Step){ .kind = ST_BITS, .dyn = lv(L, ast->b[n]), .index = (u32)L->info[ast->c[n]].cv,
                                  .type = ni->type });
        break;
    default:
        p = place_value(lv_natural(L, n), ni->type);
        break;
    }
    L->node = saved;
    return p;
}

// An element index that is a constant inside the aggregate (a literal, a
// const, a comptime for's variable): the element is a member like a field's,
// so every backend reads it directly, from varying values too.
static bool const_member(Lower *L, IrValue agg, IrValue idx, u32 *out) {
    IrInst *in = &L->f->insts[idx];
    if (in->op != IR_CONST || in->varying) return false;
    const Type *ty = type_get(L->t, vtype(L, agg));
    u64 count = ty->kind == TY_ARRAY || ty->kind == TY_VECTOR || ty->kind == TY_MATRIX ? ty->count : 0;
    u64 k = L->f->consts[in->imm];
    if (ty_is_signed(L->t, in->type) && (i64)k < 0) return false;
    if (k >= count) return false;
    *out = (u32)k;
    return true;
}

// An element of an array value at a run-time index, when the result is varying
// (a varying index, or a varying array): every element, picked with selects.
// x86 and SPIR-V index a value in registers only per gang; small arrays (a
// mesh's LODs, a frustum's planes) are cheap this way on every target.
enum { DYN_SELECT_MAX = 16 };

static bool dyn_by_select(Lower *L, IrValue agg, IrValue idx) {
    const Type *ty = type_get(L->t, vtype(L, agg));
    if (ty->kind == TY_MATRIX) return true;   // at most four columns
    return ty->kind == TY_ARRAY && ty->count <= DYN_SELECT_MAX && (vary(L, agg) || vary(L, idx));
}

static IrValue dyn_select_get(Lower *L, TypeId elem, IrValue agg, IrValue idx) {
    u32 n = (u32)type_get(L->t, vtype(L, agg))->count;
    TypeId it = vtype(L, idx);
    IrValue r = e_imm(L, IR_EXTRACT, elem, agg, 0, 0);
    for (u32 k = 1; k < n; k++) {
        IrValue is_k = e_op(L, IR_EQ, L->t->t_bool, idx, e_int(L, it, (i64)k), 0);
        r = e_op(L, IR_SELECT, elem, is_k, e_imm(L, IR_EXTRACT, elem, agg, 0, k), r);
    }
    return r;
}

static IrValue dyn_select_set(Lower *L, IrValue agg, IrValue idx, IrValue x) {
    TypeId at = vtype(L, agg);
    const Type *ty = type_get(L->t, at);
    u32 n = (u32)ty->count;
    TypeId it = vtype(L, idx);
    TypeId et = ty->kind == TY_MATRIX ? type_vector(L->t, ty->elem, ty->bits) : ty->elem;
    ty = NULL;   // (type_vector may move the types)
    IrValue parts[DYN_SELECT_MAX];
    for (u32 k = 0; k < n; k++) {
        IrValue is_k = e_op(L, IR_EQ, L->t->t_bool, idx, e_int(L, it, (i64)k), 0);
        parts[k] = e_op(L, IR_SELECT, et, is_k, x, e_imm(L, IR_EXTRACT, et, agg, 0, k));
    }
    return e_list(L, IR_MAKE, at, parts, n, 0);
}

static IrValue step_get(Lower *L, IrValue v, Step *s) {
    u32 k;
    switch ((StepKind)s->kind) {
    case ST_FIELD:   return e_imm(L, IR_EXTRACT, s->type, v, 0, s->index);
    case ST_ELEM:
        if (const_member(L, v, s->dyn, &k)) return e_imm(L, IR_EXTRACT, s->type, v, 0, k);
        if (dyn_by_select(L, v, s->dyn)) return dyn_select_get(L, s->type, v, s->dyn);
        return e_op(L, IR_EXTRACT_DYN, s->type, v, s->dyn, 0);
    case ST_SWIZZLE: return e_imm(L, IR_SWIZZLE, s->type, v, 0, s->index);
    case ST_BITS: {
        TypeId u = type_int(L->t, s->index, false);
        IrValue r = e_imm(L, IR_BITS_GET, u, v, s->dyn, s->index);
        return s->type == u ? r : e_op(L, IR_BITCAST, s->type, r, 0, 0);
    }
    }
    return v;
}

static IrValue step_set(Lower *L, IrValue agg, Step *s, IrValue x) {
    TypeId at = vtype(L, agg);
    switch ((StepKind)s->kind) {
    case ST_FIELD: return e_imm(L, IR_INSERT, at, agg, x, s->index);
    case ST_ELEM: {
        u32 k;
        if (const_member(L, agg, s->dyn, &k)) return e_imm(L, IR_INSERT, at, agg, x, k);
        if (dyn_by_select(L, agg, s->dyn) || (vary(L, x) && type_get(L->t, at)->kind == TY_ARRAY &&
                                               type_get(L->t, at)->count <= DYN_SELECT_MAX))
            return dyn_select_set(L, agg, s->dyn, x);
        return e_op(L, IR_INSERT_DYN, at, agg, s->dyn, x);
    }
    case ST_SWIZZLE: {
        u32 count = s->index & 15;
        TypeId elem = type_get(L->t, at)->elem;
        for (u32 i = 0; i < count; i++) {
            u32 comp = (s->index >> (4 + 2 * i)) & 3;
            agg = e_imm(L, IR_INSERT, at, agg, e_imm(L, IR_EXTRACT, elem, x, 0, i), comp);
        }
        return agg;
    }
    case ST_BITS: {
        TypeId u = type_int(L->t, s->index, false);
        if (vtype(L, x) != u) x = tk(L, vtype(L, x)) == TY_INT ? e_imm(L, IR_CONVERT, u, x, 0, CONV_EXACT)
                                                                : e_op(L, IR_BITCAST, u, x, 0, 0);
        IrInst in = { .op = IR_BITS_SET, .type = at, .a = agg, .b = x, .c = s->dyn, .imm = s->index,
                      .varying = vary(L, agg) || vary(L, x) || vary(L, s->dyn) };
        return emit(L, in);
    }
    }
    return agg;
}

static IrValue place_root(Lower *L, Place *p) {
    switch ((PlaceKind)p->kind) {
    case PL_VAR: return read_var(L, p->var);
    case PL_MEM: {
        IrInst in = { .op = IR_LOAD, .type = p->type, .a = p->addr, .c = mask_now(L), .flags = p->access,
                      .varying = vary(L, p->addr) };
        return emit(L, in);
    }
    case PL_VALUE: return p->value;
    }
    return 0;
}

static IrValue place_read(Lower *L, Place *p) {
    IrValue v = place_root(L, p);
    for (u32 i = 0; i < p->step_count; i++) v = step_get(L, v, &p->steps[i]);
    return v;
}

static IrValue place_update(Lower *L, IrValue v, Place *p, u32 i, IrValue x) {
    if (i == p->step_count) return x;
    IrValue inner = step_get(L, v, &p->steps[i]);
    return step_set(L, v, &p->steps[i], place_update(L, inner, p, i + 1, x));
}

static void place_write(Lower *L, Place *p, IrValue x) {
    if (p->step_count) x = place_update(L, place_root(L, p), p, 0, x);
    if (p->kind == PL_VAR) {
        assign_var(L, p->var, x);
    } else if (p->kind == PL_MEM) {
        emit(L, (IrInst){ .op = IR_STORE, .a = p->addr, .b = x, .c = mask_now(L), .flags = p->access });
    } else {
        lower_fail(L, "an assignment to a value");
    }
}

// ---------------------------------------------------------------------------
// Expressions

static IrOp binary_op(TokenKind op) {
    switch (op) {
    case TOK_PLUS: return IR_ADD;     case TOK_MINUS: return IR_SUB;     case TOK_STAR: return IR_MUL;
    case TOK_SLASH: return IR_DIV;    case TOK_PERCENT: return IR_REM;   case TOK_SAT_ADD: return IR_SAT_ADD;
    case TOK_SAT_SUB: return IR_SAT_SUB; case TOK_SAT_MUL: return IR_SAT_MUL;
    case TOK_AMP: return IR_AND;      case TOK_PIPE: return IR_OR;       case TOK_CARET: return IR_XOR;
    case TOK_LSHIFT: return IR_SHL;   case TOK_RSHIFT: return IR_SHR;
    case TOK_EQ_EQ: return IR_EQ;     case TOK_NOT_EQ: return IR_NE;     case TOK_LT: return IR_LT;
    case TOK_LT_EQ: return IR_LE;     case TOK_GT: return IR_GT;         case TOK_GT_EQ: return IR_GE;
    case TOK_PLUS_EQ: return IR_ADD;  case TOK_MINUS_EQ: return IR_SUB;  case TOK_STAR_EQ: return IR_MUL;
    case TOK_SLASH_EQ: return IR_DIV; case TOK_PERCENT_EQ: return IR_REM; case TOK_AMP_EQ: return IR_AND;
    case TOK_PIPE_EQ: return IR_OR;   case TOK_CARET_EQ: return IR_XOR;  case TOK_LSHIFT_EQ: return IR_SHL;
    case TOK_RSHIFT_EQ: return IR_SHR;
    default: return IR_NOP;
    }
}

// The common type of two operands of a comparison.
static TypeId operand_type(Lower *L, u32 a, u32 b) {
    TypeId fa = L->info[a].final, fb = L->info[b].final;
    bool ua = ty_is_untyped(L->t, fa), ub = ty_is_untyped(L->t, fb);
    if (ua && ub) {
        return (tk(L, fa) == TY_UNTYPED_FLOAT || tk(L, fb) == TY_UNTYPED_FLOAT) ? L->t->t_f32 : L->t->t_i32;
    }
    if (ua) return fb;
    if (ub) return fa;
    TypeKind ka = tk(L, fa), kb = tk(L, fb);
    if ((ka == TY_VECTOR || ka == TY_MATRIX) && kb != ka) return fa;
    if ((kb == TY_VECTOR || kb == TY_MATRIX) && ka != kb) return fb;
    if (ka == TY_INT && kb == TY_INT && fa != fb) return int_widens_to(L->t, fa, fb) ? fb : fa;
    return fa;
}

static IrValue lower_logical(Lower *L, u32 n, bool is_and) {
    Ast *ast = L->ast;
    TypeId T = L->info[n].type;
    if (tk(L, T) == TY_VECTOR) {   // element by element: both sides are always evaluated
        IrValue x = lv_to(L, ast->a[n], T), y = lv_to(L, ast->b[n], T);
        return e_op(L, is_and ? IR_AND : IR_OR, T, x, y, 0);
    }
    IrValue a = lv_to(L, ast->a[n], L->t->t_bool);
    if (vary(L, a)) {
        IrValue b = lv_to(L, ast->b[n], L->t->t_bool);
        return e_op(L, is_and ? IR_AND : IR_OR, L->t->t_bool, a, b, 0);
    }
    // A uniform left side short-circuits.
    u32 tmp = ir_new_var(L->m, L->f, L->t->t_bool, L->info[n].varying);
    write_var(L, tmp, a);
    u32 rhs = new_block(L), merge = new_block(L);
    structured(L, CONSTRUCT_SELECTION, merge, 0);
    if (is_and) branch(L, a, rhs, merge);
    else branch(L, a, merge, rhs);
    ir_seal(L->m, L->f, rhs);
    begin(L, rhs);
    write_var(L, tmp, lv_to(L, ast->b[n], L->t->t_bool));
    jump(L, merge);
    ir_seal(L->m, L->f, merge);
    begin(L, merge);
    return read_var(L, tmp);
}

// Floats whose products fuse: f32 and f64, and vectors of them (spec 4.x, "Fused multiply-add").
static bool fusable(Lower *L, TypeId t) {
    const Type *ty = type_get(L->t, t);
    if (ty->kind == TY_VECTOR) ty = type_get(L->t, ty->elem);
    return ty->kind == TY_FLOAT && (ty->bits == 32 || ty->bits == 64);
}

// A product written as an operand: x * y of the result's float type.
static bool is_product(Lower *L, u32 n, TypeId R) {
    Ast *ast = L->ast;
    if (!n || ast->kind[n] != N_BINARY || L->info[n].type != R) return false;
    if (L->info[n].flags & VF_CONST) return false;   // (a constant: folded as it is)
    if (cur_unit(L->c)->toks.kind[ast->token[n]] != TOK_STAR) return false;
    TypeKind fa = tk(L, L->info[ast->a[n]].final), fb = tk(L, L->info[ast->b[n]].final);
    return fa != TY_MATRIX && fb != TY_MATRIX;
}

// fma(x, y, z) of the product node's operands: x * y + z rounded once, on every backend.
// neg: -(x * y) + z, as fma(-x, y, z) (negation is exact).
static IrValue e_fused(Lower *L, u32 prod, IrValue z, bool neg, TypeId R) {
    Ast *ast = L->ast;
    IrValue x = lv_to(L, ast->a[prod], R), y = lv_to(L, ast->b[prod], R);
    if (neg) x = e_op(L, IR_NEG, R, x, 0, 0);
    return emit(L, (IrInst){ .op = IR_MATH, .type = R, .a = x, .b = y, .c = z, .imm = MATH_FMA,
                             .varying = vary(L, x) || vary(L, y) || vary(L, z) });
}

static IrValue lower_binary(Lower *L, u32 n) {
    Ast *ast = L->ast;
    NodeInfo *ni = &L->info[n];
    TokenKind tok = (TokenKind)cur_unit(L->c)->toks.kind[ast->token[n]];
    u32 an = ast->a[n], bn = ast->b[n];
    TypeId R = ni->type;
    if (tok == TOK_AND_AND || tok == TOK_OR_OR) return lower_logical(L, n, tok == TOK_AND_AND);
    IrOp op = binary_op(tok);
    if (op >= IR_EQ && op <= IR_GE) {
        TypeId U = operand_type(L, an, bn);
        IrValue a = lv_to(L, an, U), b = lv_to(L, bn, U);
        if (tk(L, U) == TY_PACKED) {   // every bit: the backing integers
            TypeId B = L->c->syms[type_get(L->t, U)->decl]->backing;
            a = e_op(L, IR_BITCAST, B, a, 0, 0);
            b = e_op(L, IR_BITCAST, B, b, 0, 0);
        }
        return e_op(L, op, R, a, b, 0);
    }
    if (op == IR_SHL || op == IR_SHR) {
        IrValue a = lv_to(L, an, R), b = lv(L, bn);
        return e_op(L, op, R, a, b, 0);
    }
    TypeKind fa = tk(L, L->info[an].final), fb = tk(L, L->info[bn].final);
    if (op == IR_MUL && ((fa == TY_MATRIX && (fb == TY_MATRIX || fb == TY_VECTOR)) || (fa == TY_VECTOR && fb == TY_MATRIX))) {
        return e_op(L, IR_MATMUL, R, lv(L, an), lv(L, bn), 0);
    }
    // a * b + c, c + a * b, a * b - c, c - a * b: one fused multiply-add (the left product
    // when both are), its operands evaluated in source order
    if ((op == IR_ADD || op == IR_SUB) && fusable(L, R) && !(L->info[n].flags & VF_CONST)) {
        if (is_product(L, an, R)) {
            IrValue x = lv_to(L, ast->a[an], R), y = lv_to(L, ast->b[an], R), z = lv_to(L, bn, R);
            if (op == IR_SUB) z = e_op(L, IR_NEG, R, z, 0, 0);
            return emit(L, (IrInst){ .op = IR_MATH, .type = R, .a = x, .b = y, .c = z, .imm = MATH_FMA,
                                     .varying = vary(L, x) || vary(L, y) || vary(L, z) });
        }
        if (is_product(L, bn, R)) {
            IrValue z = lv_to(L, an, R);
            return e_fused(L, bn, z, op == IR_SUB, R);
        }
    }
    IrValue a = lv_to(L, an, R), b = lv_to(L, bn, R);
    return e_op(L, op, R, a, b, 0);
}

static IrValue lower_string(Lower *L, u32 n) {
    Str s = node_str(L->c, n);
    IrModule *m = L->m;
    u64 start = m->data_size;
    for (i64 i = 1; i + 1 < s.len; i++) {
        char ch = s.ptr[i];
        if (ch == '\\' && i + 2 < s.len) {
            char e = s.ptr[++i];
            ch = e == 'n' ? '\n' : e == 't' ? '\t' : e == 'r' ? '\r' : e == '0' ? '\0' : e;
            if (e == 'x' && i + 2 < s.len) {
                char hex[3] = { s.ptr[i + 1], s.ptr[i + 2], 0 };
                ch = (char)strtol(hex, NULL, 16);
                i += 2;
            }
        }
        u64 at = data_reserve(m, 1, 1);   // may move m->data: read it after
        m->data[at] = (u8)ch;
    }
    u64 length = m->data_size - start;
    data_reserve(m, 1, 1);   // a NUL after the text (not counted): s.ptr is a C string
    TypeId t = L->t->t_string;
    IrValue addr = emit(L, (IrInst){ .op = IR_DATA_ADDR, .type = type_ptr(L->t, L->t->t_u8, true), .imm = (u32)start });
    return e_op(L, IR_SLICE_MAKE, t, addr, e_int(L, L->t->t_u64, (i64)length), 0);
}

// A []const u8 of the given bytes, in the module's data with a NUL after them.
static IrValue e_text(Lower *L, const char *p, u64 n) {
    IrModule *m = L->m;
    u64 start = data_reserve(m, n + 1, 1);
    memcpy(m->data + start, p, (size_t)n);
    IrValue addr = emit(L, (IrInst){ .op = IR_DATA_ADDR, .type = type_ptr(L->t, L->t->t_u8, true), .imm = (u32)start });
    return e_op(L, IR_SLICE_MAKE, L->t->t_string, addr, e_int(L, L->t->t_u64, (i64)n), 0);
}

static IrValue lower_builtin_value(Lower *L, u32 n) {
    static const IrOp ops[] = { [BV_LANE_ID] = IR_LANE_ID, [BV_LANE_COUNT] = IR_LANE_COUNT,
        [BV_GLOBAL_ID] = IR_GLOBAL_ID, [BV_LOCAL_ID] = IR_LOCAL_ID, [BV_GROUP_ID] = IR_GROUP_ID,
        [BV_GROUP_COUNT] = IR_GROUP_COUNT, [BV_SUBGROUP_ID] = IR_SUBGROUP_ID };
    NodeInfo *ni = &L->info[n];
    if (ni->ref >= BV_VERTEX_ID) {   // a stage's built-in input, per lane
        return emit(L, (IrInst){ .op = IR_STAGE_IN, .type = ni->type, .imm = ni->ref, .varying = 1 });
    }
    IrOp op = ops[ni->ref];
    bool varying = op == IR_LANE_ID || op == IR_GLOBAL_ID || op == IR_LOCAL_ID;
    return emit(L, (IrInst){ .op = (u8)op, .type = ni->type, .varying = varying });
}

// The zero value of a type: every bit 0.
static IrValue e_zero(Lower *L, TypeId T) {
    const Type ty = *type_get(L->t, T);
    switch ((TypeKind)ty.kind) {
    case TY_INT: case TY_BOOL: case TY_ENUM: case TY_FLOAT: case TY_PTR: case TY_FNPTR:
        return e_const_bits(L, T, 0);
    case TY_VECTOR: case TY_MATRIX:
        return e_const(L, T, 0, false);
    case TY_PACKED:
        return e_op(L, IR_BITCAST, T, e_int(L, L->c->syms[ty.decl]->backing, 0), 0, 0);
    case TY_SLICE:
        return e_op(L, IR_SLICE_MAKE, T, e_const_bits(L, type_ptr(L->t, ty.elem, true), 0), e_int(L, L->t->t_u64, 0), 0);
    case TY_STRUCT: {
        Symbol *s = L->c->syms[ty.decl];
        IrValue members[256];
        if (s->field_count > 256) break;
        for (u32 i = 0; i < s->field_count; i++) members[i] = e_zero(L, s->fields[i].type);
        return e_list(L, IR_MAKE, T, members, s->field_count, 0);
    }
    case TY_ARRAY: {
        if (ty.count > (1u << 20)) break;   // (one list entry an element: the backends take what fits them)
        IrValue z = e_zero(L, ty.elem);
        IrValue *vals = arena_array(L->c->arena, IrValue, ty.count + 1);
        for (u32 i = 0; i < ty.count; i++) vals[i] = z;
        return e_list(L, IR_MAKE, T, vals, (u32)ty.count, 0);
    }
    case TY_TUPLE: {
        u32 count = type_tuple_count(L->t, T);
        IrValue vals[64];
        if (count > 64) break;
        for (u32 i = 0; i < count; i++) vals[i] = e_zero(L, type_tuple_elem(L->t, T, i));
        return e_list(L, IR_MAKE, T, vals, count, 0);
    }
    case TY_UNION:   // its storage words, all zero: tag 0 (the first variant) and a zero payload
        return e_op(L, IR_BITCAST, T, e_zero(L, union_storage(L->c, T)), 0, 0);
    default: break;
    }
    lower_fail(L, "a zero value of this type");
    return e_int(L, L->t->t_u32, 0);
}

// ---------------------------------------------------------------------------
// Tagged unions: built and read through memory (the tag at 0, the payload at
// the variants' offset), so the backends only ever move their storage words.

static TypeId union_tag_type(Lower *L, TypeId ut) {
    return L->c->syms[L->c->syms[type_get(L->t, ut)->decl]->link_sym]->type;
}

// The address of a union value: its own when it is a variable or element in
// memory, else a copy on the stack.
static IrValue union_addr(Lower *L, u32 n) {
    NodeInfo *ni = &L->info[n];
    NodeKind k = (NodeKind)L->ast->kind[n];
    TypeId T = ni->type;
    IrValue v;
    if ((k == N_IDENT || k == N_FIELD || k == N_INDEX || k == N_DEREF) && ni->kind != NK_UNION_MAKE) {
        Place p = lower_place(L, n);
        if (p.kind == PL_MEM && !p.step_count) return p.addr;
        v = place_read(L, &p);
    } else {
        v = lv(L, n);
    }
    IrValue a = e_alloca(L, T, false);
    e_op(L, IR_STORE, 0, a, v, 0);
    return a;
}

static IrValue union_tag_at(Lower *L, IrValue addr, TypeId ut) {
    TypeId tt = union_tag_type(L, ut);
    IrValue p = e_imm(L, IR_FIELD_ADDR, type_ptr(L->t, tt, true), addr, 0, 0);
    return e_op(L, IR_LOAD, tt, p, 0, 0);
}

// U{ v = x }, U.v, .v: zero storage, the tag, the payload.
static IrValue lower_union_make(Lower *L, u32 n) {
    Ast *ast = L->ast;
    NodeInfo *ni = &L->info[n];
    TypeId T = ni->type;
    Symbol *us = L->c->syms[type_get(L->t, T)->decl];
    type_size(L->c, T);   // lays out the variants: their offset
    Field *fd = &us->fields[ni->ref];
    IrValue a = e_alloca(L, T, false);
    e_op(L, IR_STORE, 0, a, e_zero(L, T), 0);
    TypeId tt = union_tag_type(L, T);
    e_op(L, IR_STORE, 0, e_imm(L, IR_FIELD_ADDR, type_ptr(L->t, tt, false), a, 0, 0),
         e_const(L, tt, (i64)ni->ref, false), 0);
    if (ast->kind[n] == N_STRUCT_LIT) {
        u32 fi = ast_list_items(ast, ast->b[n])[0];
        IrValue x = lv_to(L, ast->a[fi], fd->type);
        e_op(L, IR_STORE, 0, e_imm(L, IR_FIELD_ADDR, type_ptr(L->t, fd->type, false), a, 0, (u32)fd->offset), x, 0);
    }
    return e_op(L, IR_LOAD, T, a, 0, 0);
}

// A function as a value (fn_value in check_expr.c): a Lane fn's code; an
// imported C function's address; or, for a Lane callback, a C entry the
// runtime makes for it (lane_c_callback), told how its arguments convert:
// [count, result, each argument] as bits | 0x80 when signed.
static IrValue lower_fn_value(Lower *L, u32 sym, TypeId T) {
    Types *t = L->t;
    Symbol *s = L->c->syms[sym];
    if (s->is_extern) return emit(L, (IrInst){ .op = IR_EXTERN_ADDR, .type = T, .imm = sym });
    IrValue fa = emit(L, (IrInst){ .op = IR_FN_ADDR, .type = T, .imm = ir_fn_for(L->c, L->m, sym, 0) });
    L->m->fns[L->f->insts[fa].imm]->outside = true;
    if (!(type_get(t, T)->flags & TF_CABI)) return fa;
    u8 desc[24] = { (u8)s->sig.param_count };
    for (u32 i = 0; i <= s->sig.param_count && i < 22; i++) {
        TypeId pt = i < s->sig.param_count ? s->sig.params[i].type : s->sig.ret;
        u8 code = 0;
        if (pt && pt != t->t_void) {
            if (tk(L, pt) == TY_ENUM) pt = L->c->syms[type_get(t, pt)->decl]->backing;
            code = tk(L, pt) == TY_INT ? (u8)(ty_bits(t, pt) | (ty_is_signed(t, pt) ? 0x80 : 0)) : 64;
        }
        desc[i < s->sig.param_count ? 2 + i : 1] = code;
    }
    u64 at = data_reserve(L->m, sizeof desc, 1);
    memcpy(L->m->data + at, desc, sizeof desc);
    IrValue d = emit(L, (IrInst){ .op = IR_DATA_ADDR, .type = type_ptr(t, t->t_u8, true), .imm = (u32)at });
    IrValue args[2] = { fa, d };
    return emit(L, (IrInst){ .op = IR_CALL_EXTERN, .type = T, .imm = L->c->sym_c_callback - 1,
                             .list = ir_list(L->m, L->f, args, 2) });
}

// A field the literal does not give: its default, or zero.
static IrValue field_fill(Lower *L, Field *fd) {
    if (!fd->has_def) return e_zero(L, fd->type);
    TypeKind k = tk(L, fd->type);
    if (k == TY_FLOAT || k == TY_PTR) return e_const_bits(L, fd->type, fd->def_bits);
    if (k == TY_SLICE) return e_text(L, (const char *)fd->def_bytes, fd->def_bits);
    if (k == TY_VECTOR || k == TY_MATRIX) {
        const Type ty = *type_get(L->t, fd->type);
        u64 es = type_size(L->c, ty.elem);
        u32 rows = k == TY_MATRIX ? ty.bits : (u32)ty.count, cols = k == TY_MATRIX ? (u32)ty.count : 1;
        TypeId col = k == TY_MATRIX ? type_vector(L->t, ty.elem, ty.bits) : fd->type;
        IrValue cv[4], comps[16];
        for (u32 i = 0; i < cols; i++) {
            for (u32 r = 0; r < rows; r++) {
                const u8 *e = fd->def_bytes + (i * rows + r) * es;
                u64 bits = 0;
                if (tk(L, ty.elem) == TY_FLOAT) memcpy(&bits, e, (size_t)es);
                else bits = (u64)const_from_bytes(L->t, L->c->syms, ty.elem, e);   // signed ones sign-extended
                comps[r] = e_const_bits(L, ty.elem, bits);
            }
            cv[i] = e_list(L, IR_MAKE, col, comps, rows, 0);
        }
        return k == TY_MATRIX ? e_list(L, IR_MAKE, fd->type, cv, cols, 0) : cv[0];
    }
    return e_const(L, fd->type, (i64)fd->def_bits, false);
}

static IrValue lower_struct_lit(Lower *L, u32 n) {
    Ast *ast = L->ast;
    TypeId T = L->info[n].type;
    Symbol *s = L->c->syms[type_get(L->t, T)->decl];
    u32 inits = ast->b[n];
    u32 count = ast_list_count(ast, inits);
    if (tk(L, T) == TY_PACKED) {
        IrValue v = e_int(L, s->backing, 0);
        v = e_op(L, IR_BITCAST, T, v, 0, 0);
        for (u32 i = 0; i < count; i++) {
            u32 fi = ast_list_items(ast, inits)[i];
            Field *fd = &s->fields[L->info[fi].ref];
            Step st = { .kind = ST_BITS, .dyn = e_int(L, L->t->t_u32, fd->bit_offset),
                        .index = type_bit_width(L->c, fd->type), .type = fd->type };
            v = step_set(L, v, &st, lv_to(L, ast->a[fi], fd->type));
        }
        return v;
    }
    IrValue members[256] = {0};
    if (s->field_count > 256) { lower_fail(L, "a struct this large"); return 0; }
    for (u32 i = 0; i < count; i++) {
        u32 fi = ast_list_items(ast, inits)[i];
        u32 f = L->info[fi].ref;
        members[f] = lv_to(L, ast->a[fi], s->fields[f].type);
    }
    for (u32 f = 0; f < s->field_count; f++) if (!members[f]) members[f] = field_fill(L, &s->fields[f]);
    return e_list(L, IR_MAKE, T, members, s->field_count, 0);
}

static u64 data_reserve(IrModule *m, u64 size, u64 align) {
    u64 start = (m->data_size + align - 1) & ~(align - 1);
    if (start + size > m->data_cap) {
        u64 cap = m->data_cap ? m->data_cap * 2 : 4096;
        while (cap < start + size) cap *= 2;
        u8 *d = arena_array(m->arena, u8, cap);
        if (m->data_size) {
            memcpy(d, m->data, m->data_size);
            // Constants evaluated so far may point into the old block (Symbol.const_bytes).
            m->old_data[m->old_data_count++] = (IrOldData){ m->data, m->data_size };
        }
        m->data = d;
        m->data_cap = cap;
    }
    memset(m->data + m->data_size, 0, start + size - m->data_size);
    m->data_size = start + size;
    return start;
}

// An array literal of constants is static data, like a string literal, so a
// slice of it stays valid after the function returns. Returns false when an
// element is computed.
static bool array_lit_data(Lower *L, u32 items, u32 count, TypeId elem, u64 *offset) {
    TypeKind k = tk(L, elem);
    if (k != TY_INT && k != TY_BOOL && k != TY_ENUM && k != TY_FLOAT) return false;
    for (u32 i = 0; i < count; i++) {
        NodeInfo *ni = &L->info[ast_list_items(L->ast, items)[i]];
        bool is_float_lit = L->ast->kind[ast_list_items(L->ast, items)[i]] == N_FLOAT;
        if (!(ni->flags & VF_CONST) && !is_float_lit) return false;
    }
    u64 es, ea;
    type_layout(L->c, elem, &es, &ea);
    u64 at = data_reserve(L->m, es * count, ea ? ea : 1);
    for (u32 i = 0; i < count; i++) {
        u32 e = ast_list_items(L->ast, items)[i];
        NodeInfo *ni = &L->info[e];
        u64 bits;
        if (k == TY_FLOAT) {
            double d = L->ast->kind[e] == N_FLOAT ? parse_float_literal(node_str(L->c, e))
                     : (tk(L, ni->type) == TY_INT && !ty_is_signed(L->t, ni->type)) ? (double)(u64)ni->cv : (double)ni->cv;
            bits = float_bits(L, elem, d);
        } else {
            bits = (u64)ni->cv;
        }
        memcpy(L->m->data + at + es * i, &bits, es);
    }
    *offset = at;
    return true;
}

static IrValue lower_array_lit(Lower *L, u32 n) {
    Ast *ast = L->ast;
    TypeId F = L->info[n].final;
    u32 items = ast->a[n];
    u32 count = ast_list_count(ast, items);
    TypeId elem = type_get(L->t, F)->elem;
    u64 data_at;
    if (tk(L, F) == TY_SLICE && array_lit_data(L, items, count, elem, &data_at)) {
        IrValue ptr = emit(L, (IrInst){ .op = IR_DATA_ADDR, .type = type_ptr(L->t, elem, true), .imm = (u32)data_at });
        return e_op(L, IR_SLICE_MAKE, F, ptr, e_int(L, L->t->t_u64, count), 0);
    }
    IrValue vals[1024];
    if (count > 1024) { lower_fail(L, "an array literal this long"); return 0; }
    for (u32 i = 0; i < count; i++) vals[i] = lv_to(L, ast_list_items(ast, items)[i], elem);
    TypeId at = type_array(L->t, elem, count);
    IrValue arr = e_list(L, IR_MAKE, at, vals, count, 0);
    if (tk(L, F) != TY_SLICE) return arr;
    IrValue addr = e_alloca(L, at, vary(L, arr));
    e_op(L, IR_STORE, 0, addr, arr, 0);
    IrValue ptr = e_op(L, IR_BITCAST, type_ptr(L->t, elem, true), addr, 0, 0);
    return e_op(L, IR_SLICE_MAKE, F, ptr, e_int(L, L->t->t_u64, count), 0);
}

static IrValue lower_tuple_lit(Lower *L, u32 n) {
    Ast *ast = L->ast;
    TypeId F = L->info[n].final;
    u32 items = ast->a[n];
    u32 count = ast_list_count(ast, items);
    IrValue vals[32];
    for (u32 i = 0; i < count && i < 32; i++) vals[i] = lv_to(L, ast_list_items(ast, items)[i], type_tuple_elem(L->t, F, i));
    return e_list(L, IR_MAKE, F, vals, count < 32 ? count : 32, 0);
}

static IrValue lower_conversion(Lower *L, u32 n) {
    Ast *ast = L->ast;
    TypeId T = L->info[n].type;
    u32 args = ast->b[n];
    u32 count = ast_list_count(ast, args);
    const u32 *a = ast_list_items(ast, args);
    TypeKind k = tk(L, T);
    if (k == TY_INT || k == TY_FLOAT || k == TY_BOOL) {
        IrValue x = lv(L, a[0]);
        if (vtype(L, x) == T) return x;
        return e_imm(L, IR_CONVERT, T, x, 0, CONV_EXACT);
    }
    const Type vt = *type_get(L->t, T);
    if (k == TY_VECTOR && count == 1 && tk(L, L->info[a[0]].final) == TY_VECTOR) {
        IrValue x = lv(L, a[0]);
        return vtype(L, x) == T ? x : e_imm(L, IR_CONVERT, T, x, 0, CONV_EXACT);
    }
    if (count == 1 && tk(L, L->info[a[0]].final) != TY_VECTOR) {
        IrValue x = lv_to(L, a[0], vt.elem);
        if (k == TY_VECTOR) return e_splat(L, x, T);
        // A matrix from one scalar is that scalar on the diagonal.
        TypeId col = type_vector(L->t, vt.elem, vt.bits);
        IrValue zero = e_int(L, vt.elem, 0);
        IrValue cols[4];
        for (u32 cidx = 0; cidx < vt.count; cidx++) {
            IrValue comps[4];
            for (u32 r = 0; r < vt.bits; r++) comps[r] = r == cidx ? x : zero;
            cols[cidx] = e_list(L, IR_MAKE, col, comps, vt.bits, 0);
        }
        return e_list(L, IR_MAKE, T, cols, (u32)vt.count, 0);
    }
    IrValue comps[16];
    u32 nc = 0;
    TypeId col = k == TY_MATRIX ? type_vector(L->t, vt.elem, vt.bits) : 0;
    IrValue cols[4];
    u32 ncols = 0;
    for (u32 i = 0; i < count; i++) {
        TypeId ft = L->info[a[i]].final;
        if (k == TY_MATRIX && ft == col) { cols[ncols++] = lv(L, a[i]); continue; }
        if (tk(L, ft) == TY_VECTOR) {
            IrValue v = lv(L, a[i]);
            for (u32 e = 0; e < type_get(L->t, ft)->count && nc < 16; e++) {
                comps[nc++] = e_imm(L, IR_EXTRACT, vt.elem, v, 0, e);
            }
        } else if (nc < 16) {
            comps[nc++] = lv_to(L, a[i], vt.elem);
        }
    }
    if (k == TY_VECTOR) return e_list(L, IR_MAKE, T, comps, nc, 0);
    for (u32 i = 0; i + vt.bits <= nc && ncols < 4; i += vt.bits) cols[ncols++] = e_list(L, IR_MAKE, col, &comps[i], vt.bits, 0);
    return e_list(L, IR_MAKE, T, cols, ncols, 0);
}

// ---------------------------------------------------------------------------
// f-strings (fstring.c): a call to a sink runs once per piece.

// One piece of an f-string's text: the escapes of a string, and '{{' / '}}' for braces.
static IrValue fstr_text(Lower *L, Str s) {
    IrModule *m = L->m;
    u64 start = m->data_size;
    for (i64 i = 0; i < s.len; i++) {
        char ch = s.ptr[i];
        if ((ch == '{' || ch == '}') && i + 1 < s.len && s.ptr[i + 1] == ch) {
            i++;
        } else if (ch == '\\' && i + 1 < s.len) {
            char e = s.ptr[++i];
            ch = e == 'n' ? '\n' : e == 't' ? '\t' : e == 'r' ? '\r' : e == '0' ? '\0' : e;
            if (e == 'x' && i + 2 < s.len) {
                char hex[3] = { s.ptr[i + 1], s.ptr[i + 2], 0 };
                ch = (char)strtol(hex, NULL, 16);
                i += 2;
            }
        }
        u64 at = data_reserve(m, 1, 1);
        m->data[at] = (u8)ch;
    }
    u64 length = m->data_size - start;
    data_reserve(m, 1, 1);
    IrValue addr = emit(L, (IrInst){ .op = IR_DATA_ADDR, .type = type_ptr(L->t, L->t->t_u8, true), .imm = (u32)start });
    return e_op(L, IR_SLICE_MAKE, L->t->t_string, addr, e_int(L, L->t->t_u64, (i64)length), 0);
}

typedef struct FstrCall {
    u32      sym, fn;          // the sink, and its IR function
    TypeId   ret;
    IrValue  vals[64];         // the arguments, evaluated once; vals[slot] is the piece
    u32      nv, slot;
    bool     slice;            // a slice sink: out is vals[0], written after `total` bytes
    IrValue  out_ptr, out_len, total;
} FstrCall;

static void fstr_emit(Lower *L, FstrCall *fc, IrValue piece) {
    Types *t = L->t;
    if (fc->slice) {
        IrValue at = e_op(L, IR_ELEM_ADDR, type_ptr(t, t->t_u8, false), fc->out_ptr, fc->total, 0);
        IrValue left = e_op(L, IR_SUB, t->t_u64, fc->out_len, fc->total, 0);
        fc->vals[0] = e_op(L, IR_SLICE_MAKE, type_slice(t, t->t_u8, false), at, left, 0);
    }
    fc->vals[fc->slot] = piece;
    IrValue r = emit(L, (IrInst){ .op = IR_CALL, .type = fc->ret, .imm = fc->fn,
                                  .list = ir_list(L->m, L->f, fc->vals, fc->nv) });
    if (fc->slice) fc->total = e_op(L, IR_ADD, t->t_u64, fc->total, e_op(L, IR_SLICE_LEN, t->t_u64, r, 0, 0), 0);
}

// A std.fmt formatter writing a hole into a buffer on the stack: the piece is buf[0..n].
static IrValue fstr_format(Lower *L, u32 hole, IrValue value, IrValue extra[4], u32 nextra) {
    Types *t = L->t;
    NodeInfo *hi = &L->info[hole];
    IrValue buf = e_alloca(L, type_array(t, t->t_u8, hi->ref2), false);
    IrValue p = e_op(L, IR_BITCAST, type_ptr(t, t->t_u8, false), buf, 0, 0);
    IrValue args[8];
    u32 na = 0;
    args[na++] = e_op(L, IR_SLICE_MAKE, type_slice(t, t->t_u8, false), p, e_int(L, t->t_u64, hi->ref2), 0);
    if (value) args[na++] = value;
    for (u32 i = 0; i < nextra; i++) args[na++] = extra[i];
    args[na++] = e_const_bits(L, t->t_u64, (u64)hi->cv);
    u32 fn = ir_fn_for(L->c, L->m, hi->ref, 0);
    IrValue len = emit(L, (IrInst){ .op = IR_CALL, .type = t->t_u64, .imm = fn, .list = ir_list(L->m, L->f, args, na) });
    IrValue cp = e_op(L, IR_BITCAST, type_ptr(t, t->t_u8, true), p, 0, 0);
    return e_op(L, IR_SLICE_MAKE, t->t_string, cp, len, 0);
}

// An enum's names and values as constant data, for std.fmt.enum_name.
static void fstr_enum_tables(Lower *L, TypeId et, IrValue out[3]) {
    Types *t = L->t;
    Symbol *es = L->c->syms[type_get(t, et)->decl];
    IrModule *m = L->m;
    u32 k = es->value_count;
    u64 names = m->data_size;
    for (u32 i = 0; i < k; i++) {
        u64 at = data_reserve(m, (u64)es->values[i].name.len, 1);
        memcpy(m->data + at, es->values[i].name.ptr, (size_t)es->values[i].name.len);
    }
    u64 names_len = m->data_size - names;
    u64 ends = data_reserve(m, 4ull * k + 4, 4);
    u32 end = 0;
    for (u32 i = 0; i < k; i++) {
        end += (u32)es->values[i].name.len;
        memcpy(m->data + ends + 4ull * i, &end, 4);
    }
    u64 values = data_reserve(m, 8ull * k + 8, 8);
    for (u32 i = 0; i < k; i++) memcpy(m->data + values + 8ull * i, &es->values[i].value, 8);
    IrValue a0 = emit(L, (IrInst){ .op = IR_DATA_ADDR, .type = type_ptr(t, t->t_u8, true), .imm = (u32)names });
    IrValue a1 = emit(L, (IrInst){ .op = IR_DATA_ADDR, .type = type_ptr(t, t->t_u32, true), .imm = (u32)ends });
    IrValue a2 = emit(L, (IrInst){ .op = IR_DATA_ADDR, .type = type_ptr(t, type_int(t, 64, true), true), .imm = (u32)values });
    out[0] = e_op(L, IR_SLICE_MAKE, t->t_string, a0, e_int(L, t->t_u64, (i64)names_len), 0);
    out[1] = e_op(L, IR_SLICE_MAKE, type_slice(t, t->t_u32, true), a1, e_int(L, t->t_u64, k), 0);
    out[2] = e_op(L, IR_SLICE_MAKE, type_slice(t, type_int(t, 64, true), true), a2, e_int(L, t->t_u64, k), 0);
}

static IrValue lower_fstring_call(Lower *L, u32 n, u32 fstr, FstrCall *fc) {
    Ast *ast = L->ast;
    Types *t = L->t;
    Unit *u = cur_unit(L->c);
    if (fc->slice) {
        fc->out_ptr = e_op(L, IR_SLICE_PTR, type_ptr(t, t->t_u8, false), fc->vals[0], 0, 0);
        fc->out_len = e_op(L, IR_SLICE_LEN, t->t_u64, fc->vals[0], 0, 0);
        fc->total = e_int(L, t->t_u64, 0);
    }
    // The text before the first hole: after f" up to '{' (or the closing '"').
    Str head = tok_str(u, ast->token[fstr]);
    u32 holes = ast->a[fstr];
    u32 count = ast_list_count(ast, holes);
    Str text = { head.ptr + 2, head.len - 3 };
    for (u32 i = 0;; i++) {
        if (text.len > 0) fstr_emit(L, fc, fstr_text(L, text));
        if (i == count) break;
        u32 h = ast_list_items(ast, holes)[i];
        u32 e = ast->a[h];
        NodeInfo *hi = &L->info[h];
        IrValue v = lv(L, e);
        IrValue extra[4];
        u32 nextra = 0;
        switch (hi->deref) {
        case FMTK_INT:
            v = convert_implicit(L, v, type_int(t, 64, true));
            fstr_emit(L, fc, fstr_format(L, h, v, extra, 0));
            break;
        case FMTK_UINT: {
            TypeId vt = vtype(L, v);
            if (ty_is_signed(t, vt)) v = e_op(L, IR_BITCAST, type_int(t, ty_bits(t, vt), false), v, 0, 0);   // hex: the bits
            v = convert_implicit(L, v, t->t_u64);
            fstr_emit(L, fc, fstr_format(L, h, v, extra, 0));
        } break;
        case FMTK_FLOAT: {
            TypeId f64 = type_float(t, 64, false);
            if (vtype(L, v) != f64) v = e_imm(L, IR_CONVERT, f64, v, 0, CONV_EXACT);
            fstr_emit(L, fc, fstr_format(L, h, v, extra, 0));
        } break;
        case FMTK_BOOL:
            fstr_emit(L, fc, fstr_format(L, h, v, extra, 0));
            break;
        case FMTK_ENUM: {
            TypeId et = vtype(L, v);
            Symbol *es = L->c->syms[type_get(t, et)->decl];
            IrValue bits = e_op(L, IR_BITCAST, es->backing, v, 0, 0);
            if (ty_is_signed(t, es->backing)) bits = convert_implicit(L, bits, type_int(t, 64, true));
            else bits = e_op(L, IR_BITCAST, type_int(t, 64, true), convert_implicit(L, bits, t->t_u64), 0, 0);
            fstr_enum_tables(L, et, extra);
            nextra = 3;
            fstr_emit(L, fc, fstr_format(L, h, bits, extra, nextra));
        } break;
        case FMTK_STR: {
            v = convert_implicit(L, v, t->t_string);
            if (!hi->ref) { fstr_emit(L, fc, v); break; }
            // Padding around the text: fill before (right, centre), the text, fill after.
            IrValue len = e_op(L, IR_SLICE_LEN, t->t_u64, v, 0, 0);
            extra[0] = len;
            extra[1] = e_bool(L, false);
            fstr_emit(L, fc, fstr_format(L, h, 0, extra, 2));
            fstr_emit(L, fc, v);
            extra[1] = e_bool(L, true);
            fstr_emit(L, fc, fstr_format(L, h, 0, extra, 2));
        } break;
        default:
            lower_fail(L, "this f-string hole");
            return 0;
        }
        Str spec;
        fstr_token_parts(u, ast->token[h], &spec, &text);
        text.len -= 1;   // the '{' of the next hole, or the closing '"'
    }
    (void)n;
    if (!fc->slice) return 0;
    IrValue cp = e_op(L, IR_BITCAST, type_ptr(t, t->t_u8, true), fc->out_ptr, 0, 0);
    return e_op(L, IR_SLICE_MAKE, t->t_string, cp, fc->total, 0);
}

static IrValue lower_user_call(Lower *L, u32 n) {
    Ast *ast = L->ast;
    NodeInfo *ni = &L->info[n];
    u32 sym = ni->ref;
    Symbol *s = L->c->syms[sym];
    FnSig sig = ni->ref2 ? L->c->instances[ni->ref2 - 1]->sig : s->sig;
    u32 args = ast->b[n];
    IrValue vals[64];
    u32 nv = 0;
    u32 fstr = 0, slot = 0;
    for (u32 i = 0; i < sig.param_count && nv < 64; i++) {
        if (sig.params[i].comptime) continue;
        u32 arg = ast_list_items(ast, args)[i];
        if (sig.params[i].fmt && ast->kind[arg] == N_FSTRING) {
            fstr = arg;
            slot = nv;
            vals[nv++] = 0;
            continue;
        }
        vals[nv++] = lv_to(L, arg, sig.params[i].type);
    }
    if (fstr) {
        FstrCall fc = { .sym = sym, .fn = ir_fn_for(L->c, L->m, sym, 0), .ret = sig.ret ? sig.ret : L->t->t_void,
                        .nv = nv, .slot = slot, .slice = sig.ret == L->t->t_string };
        memcpy(fc.vals, vals, sizeof(IrValue) * nv);
        return lower_fstring_call(L, n, fstr, &fc);
    }
    TypeId ret = sig.ret ? sig.ret : L->t->t_void;
    if (s->is_extern) {
        IrInst in = { .op = IR_CALL_EXTERN, .type = ret, .imm = sym, .list = ir_list(L->m, L->f, vals, nv) };
        return emit(L, in);
    }
    u32 fn = ir_fn_for(L->c, L->m, sym, ni->ref2);
    IrValue mask = 0;
    if (s->fn_kind == FK_SPMD) mask = L->spmd ? mask_now(L) : e_bool(L, true);
    IrInst in = { .op = IR_CALL, .type = ret, .imm = fn, .list = ir_list(L->m, L->f, vals, nv), .c = mask,
                  .varying = s->fn_kind == FK_SPMD && sig.ret_varying };
    return emit(L, in);
}

// gather(a, i) and scatter(a, i, v): an address per lane.
static IrValue element_address(Lower *L, u32 base_node, u32 index_node, TypeId *elem_out, IrValue *value_out) {
    TypeId bt = L->info[base_node].final;
    IrValue idx = lv(L, index_node);
    if (tk(L, bt) == TY_SLICE) {
        IrValue s = lv(L, base_node);
        TypeId elem = type_get(L->t, bt)->elem;
        IrValue ptr = e_op(L, IR_SLICE_PTR, type_ptr(L->t, elem, false), s, 0, 0);
        bounds_check(L, idx, e_op(L, IR_SLICE_LEN, L->t->t_u64, s, 0, 0));
        *elem_out = elem;
        return e_op(L, IR_ELEM_ADDR, type_ptr(L->t, elem, false), ptr, idx, 0);
    }
    Place p = lower_place(L, base_node);
    TypeId elem = type_get(L->t, place_type(&p))->elem;
    *elem_out = elem;
    bounds_check(L, idx, e_int(L, L->t->t_u64, (i64)type_get(L->t, place_type(&p))->count));
    if (p.kind == PL_MEM && !p.step_count) return e_op(L, IR_ELEM_ADDR, type_ptr(L->t, elem, false), p.addr, idx, 0);
    IrValue whole = place_read(L, &p);
    *value_out = dyn_by_select(L, whole, idx) ? dyn_select_get(L, elem, whole, idx) : e_op(L, IR_EXTRACT_DYN, elem, whole, idx, 0);
    return 0;
}

// A thread's entry for cpu.spawn: fn spawn.f(args: *(params...)) { f(args...) }.
// The runtime calls it with the block of arguments cpu.spawn copied.
static u32 spawn_wrapper(Lower *L, u32 fsym, TypeId tuple) {
    Checker *c = L->c;
    IrModule *m = L->m;
    Symbol *fs = c->syms[fsym];
    u32 target = ir_fn_for(c, m, fsym, 0);
    char name[160];
    snprintf(name, sizeof name, "spawn.%.*s", (int)fs->name.len, fs->name.ptr);
    IrFunc *g = ir_new_func(m, (Str){ arena_strdup(c->arena, name), (i64)strlen(name) });
    u32 id = m->fn_count - 1;
    g->sym = UINT32_MAX;   // no symbol: ir_fn_for never finds it
    g->module = L->f->module;
    g->unit = L->f->unit;
    g->kind = FK_FN;
    g->ret = c->types.t_void;
    g->param_types = arena_array(c->arena, TypeId, 2);
    g->param_varying = arena_array(c->arena, u8, 2);
    g->param_types[0] = type_ptr(&c->types, tuple, true);
    g->param_count = 1;
    g->built = true;
    g->outside = true;
    Lower W = { .c = c, .m = m, .node = 0 };
    lower_init(&W, g);
    IrValue p = ir_add(m, g, W.block, (IrInst){ .op = IR_PARAM, .type = g->param_types[0], .imm = 0 });
    IrValue v = e_op(&W, IR_LOAD, tuple, p, 0, 0);
    u32 n = type_tuple_count(&c->types, tuple);
    IrValue vals[64];
    u32 nv = 0;
    for (u32 i = 0; i < fs->sig.param_count && i < n && nv < 64; i++) {
        vals[nv++] = e_imm(&W, IR_EXTRACT, type_tuple_elem(&c->types, tuple, i), v, 0, i);
    }
    TypeId ret = fs->sig.ret ? fs->sig.ret : c->types.t_void;
    emit(&W, (IrInst){ .op = IR_CALL, .type = ret, .imm = target, .list = ir_list(m, g, vals, nv) });
    emit(&W, (IrInst){ .op = IR_RETURN });
    ir_finish(m, g);
    return id;
}

// cpu.spawn(&arena, f, args...): the arguments as a tuple in the arena, and
// the runtime starts spawn.f on a new thread with it.
static IrValue lower_spawn(Lower *L, u32 n, const u32 *a, u32 count) {
    Types *t = L->t;
    NodeInfo *ni = &L->info[n];
    u32 fsym = L->info[a[1]].ref;
    Symbol *fs = L->c->syms[fsym];
    TypeId elems[64];
    u32 ne = 0;
    for (u32 i = 0; i < fs->sig.param_count && ne < 63; i++) elems[ne++] = fs->sig.params[i].type;
    if (!ne) elems[ne++] = t->t_u64;   // a block of its own all the same
    TypeId tuple = type_tuple(t, elems, ne);
    u64 size, align;
    type_layout(L->c, tuple, &size, &align);
    // The block, from the arena: std.mem's lane_arena_push.
    TypeId arena_ptr = L->info[a[0]].type;
    Symbol *as = L->c->syms[type_get(t, type_get(t, arena_ptr)->elem)->decl];
    u32 push = module_lookup(L->c, L->c->modules[as->module], STR("lane_arena_push")) - 1;
    IrValue pargs[3] = { lv(L, a[0]), e_int(L, t->t_u64, (i64)size), e_int(L, t->t_u64, (i64)align) };
    IrValue blk = emit(L, (IrInst){ .op = IR_CALL_EXTERN, .type = type_ptr(t, t->t_u8, false), .imm = push,
                                    .list = ir_list(L->m, L->f, pargs, 3) });
    IrValue vals[64];
    for (u32 i = 0; i < ne; i++) vals[i] = i + 2 < count ? lv_to(L, a[i + 2], elems[i]) : e_int(L, t->t_u64, 0);
    IrValue tv = e_list(L, IR_MAKE, tuple, vals, ne, 0);
    e_op(L, IR_STORE, 0, e_op(L, IR_BITCAST, type_ptr(t, tuple, false), blk, 0, 0), tv, 0);
    u32 w = spawn_wrapper(L, fsym, tuple);
    IrValue fa = emit(L, (IrInst){ .op = IR_FN_ADDR, .type = type_ptr(t, t->t_void, true), .imm = w });
    Symbol *decl = L->c->syms[ni->ref2];
    u32 sp = module_lookup(L->c, L->c->modules[decl->module], STR("lane_thread_spawn")) - 1;
    IrValue sargs[2] = { fa, blk };
    IrValue h = emit(L, (IrInst){ .op = IR_CALL_EXTERN, .type = t->t_u64, .imm = sp, .list = ir_list(L->m, L->f, sargs, 2) });
    return e_list(L, IR_MAKE, ni->type, &h, 1, 0);
}

static IrValue lower_builtin(Lower *L, u32 n) {
    Ast *ast = L->ast;
    NodeInfo *ni = &L->info[n];
    u16 b = (u16)ni->ref;
    u32 args = ast->b[n];
    u32 count = ast_list_count(ast, args);
    const u32 *a = ast_list_items(ast, args);
    TypeId T = ni->type;
    Types *t = L->t;
    IrValue mask = mask_now(L);

    switch (b) {
    case B_LEN: {
        IrValue s = lv(L, a[0]);
        return e_op(L, IR_SLICE_LEN, t->t_u64, s, 0, 0);
    }
    case B_SELECT: {
        IrValue m = lv(L, a[0]);
        IrValue x = lv_to(L, a[1], T), y = lv_to(L, a[2], T);
        return e_op(L, IR_SELECT, T, m, x, y);
    }
    case B_ANY: case B_ALL: case B_NONE: case B_BALLOT: {
        IrOp op = b == B_ANY ? IR_ANY : b == B_ALL ? IR_ALL : b == B_NONE ? IR_NONE : IR_BALLOT;
        IrValue v = lv_to(L, a[0], t->t_bool);
        return emit(L, (IrInst){ .op = (u8)op, .type = T, .a = v, .c = mask });
    }
    case B_REDUCE_ADD: case B_REDUCE_MIN: case B_REDUCE_MAX: case B_REDUCE_AND: case B_REDUCE_OR: {
        u32 kind = b == B_REDUCE_ADD ? RED_ADD : b == B_REDUCE_MIN ? RED_MIN : b == B_REDUCE_MAX ? RED_MAX
                 : b == B_REDUCE_AND ? RED_AND : RED_OR;
        IrValue v = lv_to(L, a[0], T);
        return emit(L, (IrInst){ .op = IR_REDUCE, .type = T, .a = v, .c = mask, .imm = kind });
    }
    case B_PREFIX_ADD:
        return emit(L, (IrInst){ .op = IR_PREFIX_ADD, .type = T, .a = lv_to(L, a[0], T), .c = mask, .varying = 1 });
    case B_BROADCAST_FIRST:
        return emit(L, (IrInst){ .op = IR_BROADCAST_FIRST, .type = T, .a = lv_to(L, a[0], T), .c = mask });
    case B_EXTRACT:
        return emit(L, (IrInst){ .op = IR_EXTRACT_LANE, .type = T, .a = lv_to(L, a[0], T), .b = lv_to(L, a[1], t->t_u32) });
    case B_SHUFFLE: case B_ROTATE:
        return emit(L, (IrInst){ .op = (u8)(b == B_SHUFFLE ? IR_SHUFFLE : IR_ROTATE), .type = T,
                                 .a = lv_to(L, a[0], T), .b = lv_to(L, a[1], t->t_u32), .varying = 1 });
    case B_ACTIVE_COUNT: case B_FIRST_ACTIVE:
        return emit(L, (IrInst){ .op = (u8)(b == B_ACTIVE_COUNT ? IR_ACTIVE_COUNT : IR_FIRST_ACTIVE), .type = T, .c = mask });
    case B_GATHER: {
        TypeId elem;
        IrValue value = 0;
        IrValue addr = element_address(L, a[0], a[1], &elem, &value);
        if (!addr) return value;
        // At an address every lane shares it is one scalar load, as rows[i] is.
        bool va = vary(L, addr);
        return emit(L, (IrInst){ .op = IR_LOAD, .type = elem, .a = addr, .c = mask, .flags = va ? ACC_GATHER : ACC_SCALAR,
                                 .varying = va });
    }
    case B_SCATTER: {
        TypeId elem;
        IrValue value = 0;
        IrValue addr = element_address(L, a[0], a[1], &elem, &value);
        if (!addr) { lower_fail(L, "scatter into an array value"); return 0; }
        IrValue v = lv_to(L, a[2], elem);
        return emit(L, (IrInst){ .op = IR_STORE, .a = addr, .b = v, .c = mask, .flags = ACC_GATHER });
    }
    case B_POPCOUNT: case B_CLZ: case B_CTZ: case B_BIT_REVERSE: case B_BYTE_SWAP: {
        u32 kind = b == B_POPCOUNT ? MATH_POPCOUNT : b == B_CLZ ? MATH_CLZ : b == B_CTZ ? MATH_CTZ
                 : b == B_BIT_REVERSE ? MATH_BIT_REVERSE : MATH_BYTE_SWAP;
        return e_imm(L, IR_MATH, T, lv(L, a[0]), 0, kind);
    }
    case B_ROTL: case B_ROTR:
        return e_imm(L, IR_MATH, T, lv_to(L, a[0], T), lv_to(L, a[1], t->t_u32), b == B_ROTL ? MATH_ROTL : MATH_ROTR);
    case B_FMA: case B_MIN: case B_MAX: case B_CLAMP: case B_POW: case B_ATAN2: case B_CROSS: {
        u32 kind = b == B_FMA ? MATH_FMA : b == B_MIN ? MATH_MIN : b == B_MAX ? MATH_MAX : b == B_CLAMP ? MATH_CLAMP
                 : b == B_POW ? MATH_POW : b == B_ATAN2 ? MATH_ATAN2 : MATH_CROSS;
        IrValue x = lv_to(L, a[0], T), y = lv_to(L, a[1], T), z = count > 2 ? lv_to(L, a[2], T) : 0;
        IrInst in = { .op = IR_MATH, .type = T, .a = x, .b = y, .c = z, .imm = kind,
                      .varying = vary(L, x) || vary(L, y) || vary(L, z) };
        return emit(L, in);
    }
    case B_DOT: {
        TypeId V = operand_type(L, a[0], a[1]);
        IrValue x = lv_to(L, a[0], V), y = lv_to(L, a[1], V);
        return e_imm(L, IR_MATH, T, x, y, MATH_DOT);
    }
    case B_ABS: case B_SQRT: case B_FLOOR: case B_CEIL: case B_ROUND: case B_SIN: case B_COS: case B_TAN: case B_EXP:
    case B_LOG: case B_NORMALIZE: {
        u32 kind = b == B_ABS ? MATH_ABS : b == B_SQRT ? MATH_SQRT : b == B_FLOOR ? MATH_FLOOR : b == B_CEIL ? MATH_CEIL
                 : b == B_ROUND ? MATH_ROUND : b == B_SIN ? MATH_SIN : b == B_COS ? MATH_COS : b == B_TAN ? MATH_TAN : b == B_EXP ? MATH_EXP
                 : b == B_LOG ? MATH_LOG : MATH_NORMALIZE;
        return e_imm(L, IR_MATH, T, lv_to(L, a[0], T), 0, kind);
    }
    case B_FRACT: {   // x - floor(x): exact on every target
        IrValue x = lv_to(L, a[0], T);
        return e_op(L, IR_SUB, T, x, e_imm(L, IR_MATH, T, x, 0, MATH_FLOOR), 0);
    }
    case B_LENGTH:
        return e_imm(L, IR_MATH, T, lv(L, a[0]), 0, MATH_LENGTH);
    case B_TRUNC: case B_SAT:
        return e_imm(L, IR_CONVERT, T, lv(L, a[1]), 0, b == B_TRUNC ? CONV_TRUNC : CONV_SAT);
    case B_BITCAST: case B_PTR_CAST:
        return e_op(L, IR_BITCAST, T, lv(L, a[1]), 0, 0);
    case B_CONCAT: {
        IrValue vals[64];
        for (u32 i = 0; i < count && i < 64; i++) vals[i] = lv(L, a[i]);
        return e_list(L, IR_CONCAT, T, vals, count < 64 ? count : 64, 0);
    }
    case B_SLICE:
        return e_op(L, IR_SLICE_MAKE, T, lv(L, a[0]), lv_to(L, a[1], t->t_u64), 0);
    case B_META_TYPE_NAME: {
        char tn[256];
        type_name(t, L->info[a[0]].type, tn, sizeof tn);
        return e_text(L, tn, strlen(tn));
    }
    case B_META_FIELD_NAME: case B_META_VARIANT_NAME: {
        TypeId ty = L->info[a[0]].type;
        u32 i = (u32)L->info[a[1]].cv;
        if (b == B_META_VARIANT_NAME && tk(L, ty) == TY_UNION) ty = union_tag_type(L, ty);
        Symbol *s = L->c->syms[type_get(t, ty)->decl];
        Str nm = b == B_META_FIELD_NAME ? s->fields[i].name : s->values[i].name;
        return e_text(L, nm.ptr, (u64)nm.len);
    }
    case B_META_FIELD: {
        TypeId pt = L->info[a[0]].type;
        Symbol *s = L->c->syms[type_get(t, type_get(t, pt)->elem)->decl];
        type_size(L->c, type_get(t, pt)->elem);
        Field *f = &s->fields[(u32)L->info[a[1]].cv];
        return e_imm(L, IR_FIELD_ADDR, T, lv(L, a[0]), 0, (u32)f->offset);
    }
    case B_META_ATTR: {   // not a constant: a float's bits, or a string literal in the struct's file
        u64 val = L->c->attr_values[ni->ref2];
        if (ni->deref == 1) return e_const_bits(L, T, val);
        if (ni->deref == 2) {
            Unit *u = &L->c->modules[(u32)(val >> 44)]->units[(u32)(val >> 24) & 0xFFFFF];
            Str lit = tok_str(u, u->ast.token[(u32)val & 0xFFFFFF]);
            return fstr_text(L, (Str){ lit.ptr + 1, lit.len - 2 });
        }
        lower_fail(L, "this attribute value");
        return 0;
    }
    case B_META_NAME_OF: case B_META_FROM_NAME: {
        // A lookup in tables of the enum's names (std.meta.name_in / value_in).
        Symbol *decl = L->c->syms[ni->ref2];
        Str helper = b == B_META_NAME_OF ? STR("name_in") : STR("value_in");
        u32 hs = module_lookup(L->c, L->c->modules[decl->module], helper) - 1;
        TypeId et = b == B_META_NAME_OF ? L->info[a[0]].type : L->info[a[0]].type;
        Symbol *es = L->c->syms[type_get(t, et)->decl];
        IrValue tables[3];
        fstr_enum_tables(L, et, tables);
        TypeId i64t = type_int(t, 64, true);
        IrValue args[4];
        if (b == B_META_NAME_OF) {
            IrValue bits = e_op(L, IR_BITCAST, es->backing, lv(L, a[0]), 0, 0);
            if (ty_is_signed(t, es->backing)) bits = convert_implicit(L, bits, i64t);
            else bits = e_op(L, IR_BITCAST, i64t, convert_implicit(L, bits, t->t_u64), 0, 0);
            args[0] = bits;
        } else {
            args[0] = lv_to(L, a[1], t->t_string);
        }
        for (u32 k = 0; k < 3; k++) args[1 + k] = tables[k];
        TypeId rt = b == B_META_NAME_OF ? t->t_string : type_tuple(t, (TypeId[]){ i64t, t->t_bool }, 2);
        IrValue r = emit(L, (IrInst){ .op = IR_CALL, .type = rt, .imm = ir_fn_for(L->c, L->m, hs, 0),
                                      .list = ir_list(L->m, L->f, args, 4) });
        if (b == B_META_NAME_OF) return r;
        IrValue v = e_imm(L, IR_EXTRACT, i64t, r, 0, 0);
        IrValue found = e_imm(L, IR_EXTRACT, t->t_bool, r, 0, 1);
        IrValue e = e_op(L, IR_BITCAST, et, e_imm(L, IR_CONVERT, es->backing, v, 0, CONV_TRUNC), 0, 0);
        IrValue parts[2] = { e, found };
        return e_list(L, IR_MAKE, T, parts, 2, 0);
    }
    case B_CPU_ATOMIC_LOAD: case B_CPU_ATOMIC_STORE: case B_CPU_ATOMIC_ADD: case B_CPU_ATOMIC_EXCHANGE:
    case B_CPU_ATOMIC_CAS: {
        // A call into the runtime on the value's bits: lane_atomic_<op>_<32|64>(p, values..., order).
        TypeId pt = L->info[a[0]].type;
        TypeId T = type_get(t, pt)->elem;
        u32 bits = ty_bits(t, T);
        TypeId U = type_int(t, bits, false);
        static const char *ops[] = { "load", "store", "add", "exchange", "cas" };
        char ext[48];
        snprintf(ext, sizeof ext, "lane_atomic_%s_%u", ops[b - B_CPU_ATOMIC_LOAD], bits);
        Symbol *decl = L->c->syms[ni->ref2];
        u32 es = module_lookup(L->c, L->c->modules[decl->module], (Str){ ext, (i64)strlen(ext) }) - 1;
        u32 nvals = b == B_CPU_ATOMIC_LOAD ? 0 : b == B_CPU_ATOMIC_CAS ? 2 : 1;
        IrValue args[4];
        args[0] = e_op(L, IR_BITCAST, type_ptr(t, U, false), lv(L, a[0]), 0, 0);
        for (u32 k = 0; k < nvals; k++) {
            IrValue x = lv_to(L, a[1 + k], T);
            args[1 + k] = T == U ? x : e_op(L, IR_BITCAST, U, x, 0, 0);
        }
        TypeId OT = L->info[a[nvals + 1]].final;
        IrValue o = lv_to(L, a[nvals + 1], OT);
        Symbol *os = L->c->syms[type_get(t, OT)->decl];
        o = convert_implicit(L, e_op(L, IR_BITCAST, os->backing, o, 0, 0), t->t_u32);
        args[nvals + 1] = o;
        TypeId rt = b == B_CPU_ATOMIC_STORE ? t->t_void : U;
        IrValue r = emit(L, (IrInst){ .op = IR_CALL_EXTERN, .type = rt, .imm = es,
                                      .list = ir_list(L->m, L->f, args, nvals + 2) });
        if (b == B_CPU_ATOMIC_STORE) return 0;
        IrValue old = T == U ? r : e_op(L, IR_BITCAST, T, r, 0, 0);
        if (b != B_CPU_ATOMIC_CAS) return old;
        IrValue parts[2] = { old, e_op(L, IR_EQ, t->t_bool, r, args[1], 0) };
        return e_list(L, IR_MAKE, T == U ? ni->type : ni->type, parts, 2, 0);
    }
    case B_CPU_SPAWN:
        return lower_spawn(L, n, a, count);
    case B_ATOMIC_ADD: case B_ATOMIC_MIN: case B_ATOMIC_MAX: case B_ATOMIC_AND: case B_ATOMIC_OR:
    case B_ATOMIC_XOR: case B_ATOMIC_EXCHANGE: case B_ATOMIC_CAS: {
        // One read-modify-write per lane that is on: IR_ATOMIC (threads.c).
        TypeId V = type_get(t, L->info[a[0]].type)->elem;
        u32 nvals = b == B_ATOMIC_CAS ? 2 : 1;
        IrValue vals[2];
        IrValue p = lv(L, a[0]);
        for (u32 k = 0; k < nvals; k++) vals[k] = lv_to(L, a[1 + k], V);
        IrValue r = emit(L, (IrInst){ .op = IR_ATOMIC, .type = V, .a = p, .c = mask, .varying = 1,
                                      .imm = (u32)(b - B_ATOMIC_ADD), .imm2 = ni->ref2,
                                      .list = ir_list(L->m, L->f, vals, nvals) });
        if (b != B_ATOMIC_CAS) return r;
        IrValue parts[2] = { r, e_op(L, IR_EQ, t->t_bool, r, vals[0], 0) };
        return e_list(L, IR_MAKE, T, parts, 2, 0);
    }
    case B_TAG_OF: {
        TypeId at = L->info[a[0]].type;
        bool by_ptr = tk(L, at) == TY_PTR;
        TypeId ut = by_ptr ? type_get(t, at)->elem : at;
        return union_tag_at(L, by_ptr ? lv(L, a[0]) : union_addr(L, a[0]), ut);
    }
    case B_EXPECT:
        return emit(L, (IrInst){ .op = IR_EXPECT, .a = lv_to(L, a[0], t->t_bool), .c = mask, .node = n });
    case B_STATIC_ASSERT:
    case B_GPU_CHECK_PIPELINE:   // checked; nothing runs
        return 0;
    case B_GPU_STAGE_INFO: {
        NodeInfo *si = &L->info[a[0]];
        if (si->kind != NK_SYMBOL) { lower_fail(L, "gpu.stage_info of a stage value"); return 0; }
        Symbol *ss = L->c->syms[si->ref];
        Symbol *info = L->c->syms[type_get(L->t, T)->decl];
        u32 pushed = ss->sig.param_count - (ss->fn_kind == FK_FRAGMENT && ss->sig.param_count ? 1 : 0);
        u64 push = 0;
        for (u32 i = 0; i < pushed; i++) {
            u64 size, align;
            type_layout(L->c, ss->sig.params[i].type, &size, &align);
            push = ((push + align - 1) & ~(align - 1)) + size;
        }
        push = (push + 3) & ~3ull;
        IrValue members[8];
        if (info->field_count > 8) { lower_fail(L, "this gpu.StageInfo"); return 0; }
        for (u32 i = 0; i < info->field_count; i++) {
            Field *fd = &info->fields[i];
            if (str_eq(fd->name, STR("name"))) members[i] = e_text(L, ss->name.ptr, (u64)ss->name.len);
            else if (str_eq(fd->name, STR("push_size"))) members[i] = e_int(L, fd->type, (i64)push);
            else members[i] = e_zero(L, fd->type);
        }
        return e_list(L, IR_MAKE, T, members, info->field_count, 0);
    }
    case B_GROUP_BARRIER:
        return emit(L, (IrInst){ .op = IR_BARRIER });
    case B_GPU_SPIRV: {
        NodeInfo *ki = &L->info[a[0]];
        if (ki->kind != NK_SYMBOL) { lower_fail(L, "gpu.spirv of a kernel value"); return 0; }
        return emit(L, (IrInst){ .op = IR_GPU_SPIRV, .type = T, .imm = ir_fn_for(L->c, L->m, ki->ref, 0) });
    }
    case B_GPU_KERNEL_INFO: {
        // Everything known now: the entry point's name, the group size, the
        // push-constant size, the lane count.
        NodeInfo *ki = &L->info[a[0]];
        if (ki->kind != NK_SYMBOL) { lower_fail(L, "gpu.kernel_info of a kernel value"); return 0; }
        Symbol *ks = L->c->syms[ki->ref];
        Symbol *info = L->c->syms[type_get(L->t, T)->decl];
        u32 group[3];
        kernel_group(L->c, ks, group);
        u64 push = 0;
        for (u32 i = 0; i < ks->sig.param_count; i++) {
            u64 size, align;
            type_layout(L->c, ks->sig.params[i].type, &size, &align);
            push = ((push + align - 1) & ~(align - 1)) + size;
        }
        push = (push + 3) & ~3ull;   // Vulkan pushes multiples of 4 bytes
        IrValue members[8];
        if (info->field_count > 8) { lower_fail(L, "this gpu.KernelInfo"); return 0; }
        for (u32 i = 0; i < info->field_count; i++) {
            Field *fd = &info->fields[i];
            if (str_eq(fd->name, STR("name"))) members[i] = e_text(L, ks->name.ptr, (u64)ks->name.len);
            else if (str_eq(fd->name, STR("group"))) {
                IrValue g[3] = { e_int(L, t->t_u32, group[0]), e_int(L, t->t_u32, group[1]), e_int(L, t->t_u32, group[2]) };
                members[i] = e_list(L, IR_MAKE, fd->type, g, 3, 0);
            } else if (str_eq(fd->name, STR("push_size"))) members[i] = e_int(L, fd->type, (i64)push);
            else if (str_eq(fd->name, STR("lanes"))) members[i] = e_int(L, fd->type, module_gpu_lanes(L->c, L->f->module));
            else members[i] = e_zero(L, fd->type);
        }
        return e_list(L, IR_MAKE, T, members, info->field_count, 0);
    }
    case B_GPU_PUSH_CONSTANTS: {
        // The kernel's parameters as one push-constant block (the CPU layout,
        // which is the GPU's scalar block layout): a gpu.Buffer gives a slice
        // parameter its device address and length, a pointer its address.
        NodeInfo *ki = &L->info[a[0]];
        if (ki->kind != NK_SYMBOL) { lower_fail(L, "gpu.push_constants of a kernel value"); return 0; }
        Symbol *ks = L->c->syms[ki->ref];
        IrValue mem = e_alloca(L, T, false);
        e_op(L, IR_STORE, 0, mem, e_zero(L, T), 0);
        TypeId u8p = type_ptr(t, t->t_u8, false), u64p = type_ptr(t, t->t_u64, false);
        u64 off = 0;
        for (u32 i = 0; i < ks->sig.param_count && i + 1 < count; i++) {
            TypeId P = ks->sig.params[i].type;
            u64 size, align;
            type_layout(L->c, P, &size, &align);
            off = (off + align - 1) & ~(align - 1);
            IrValue at = e_op(L, IR_ELEM_ADDR, u8p, mem, e_int(L, t->t_u64, (i64)off), 0);
            TypeKind pk = tk(L, P);
            if (pk == TY_SLICE || pk == TY_PTR) {
                TypeId BT = L->info[a[i + 1]].final;
                IrValue buf = lv_to(L, a[i + 1], BT);
                Symbol *bs = L->c->syms[type_get(t, BT)->decl];
                u32 fa = (u32)find_field(bs, STR("address")), fs = (u32)find_field(bs, STR("size"));
                IrValue address = e_imm(L, IR_EXTRACT, t->t_u64, buf, 0, fa);
                e_op(L, IR_STORE, 0, e_op(L, IR_BITCAST, u64p, at, 0, 0), address, 0);
                if (pk == TY_SLICE) {
                    u64 es, ea;
                    type_layout(L->c, type_get(t, P)->elem, &es, &ea);
                    IrValue bytes = e_imm(L, IR_EXTRACT, t->t_u64, buf, 0, fs);
                    IrValue n = e_op(L, IR_DIV, t->t_u64, bytes, e_int(L, t->t_u64, (i64)(es ? es : 1)), 0);
                    IrValue at8 = e_op(L, IR_ELEM_ADDR, u8p, mem, e_int(L, t->t_u64, (i64)(off + 8)), 0);
                    e_op(L, IR_STORE, 0, e_op(L, IR_BITCAST, u64p, at8, 0, 0), n, 0);
                }
            } else {
                IrValue v = lv_to(L, a[i + 1], P);
                e_op(L, IR_STORE, 0, e_op(L, IR_BITCAST, type_ptr(t, P, false), at, 0, 0), v, 0);
            }
            off += size;
        }
        return e_op(L, IR_LOAD, T, mem, 0, 0);
    }
    case B_CPU_DISPATCH: {
        NodeInfo *ki = &L->info[a[1]];
        if (ki->kind != NK_SYMBOL) { lower_fail(L, "a dispatch of a kernel value"); return 0; }
        Symbol *ks = L->c->syms[ki->ref];
        IrValue vals[64];
        u32 nv = 0;
        IrValue pool = lv(L, a[0]);
        vals[nv++] = lv_to(L, a[2], t->t_u32);
        for (u32 i = 3; i < count && nv < 64; i++) vals[nv++] = lv_to(L, a[i], ks->sig.params[i - 3].type);
        return emit(L, (IrInst){ .op = IR_DISPATCH, .type = t->t_void, .imm = ir_fn_for(L->c, L->m, ki->ref, 0),
                                 .a = pool, .list = ir_list(L->m, L->f, vals, nv) });
    }
    default: {
        // Builtins the interpreter cannot run yet (textures, the GPU frame graph):
        // recorded with their value arguments.
        IrValue vals[64];
        u32 nv = 0;
        for (u32 i = 0; i < count && nv < 64; i++) {
            u16 fl = L->info[a[i]].flags;
            if (fl & (VF_FN | VF_TYPE | VF_MODULE | VF_BUILTIN)) continue;
            vals[nv++] = lv(L, a[i]);
        }
        return emit(L, (IrInst){ .op = IR_INTRINSIC, .type = T ? T : t->t_void, .imm = b,
                                 .list = ir_list(L->m, L->f, vals, nv), .c = mask, .varying = ni->varying });
    }
    }
}

static IrValue lv_natural(Lower *L, u32 n) {
    Ast *ast = L->ast;
    NodeInfo *ni = &L->info[n];
    u32 saved = L->node;
    L->node = n;
    IrValue v = 0;
    if (ni->kind == NK_UNION_MAKE) {
        v = lower_union_make(L, n);
        L->node = saved;
        return v;
    }
    if (ni->kind == NK_SYMBOL && L->c->syms[ni->ref]->kind == SYM_FN && tk(L, ni->final) == TY_FNPTR) {
        v = lower_fn_value(L, ni->ref, ni->final);
        L->node = saved;
        return v;
    }
    switch ((NodeKind)ast->kind[n]) {
    case N_IDENT:
        if (ni->kind == NK_BUILTIN_VALUE) { v = lower_builtin_value(L, n); break; }
        {
            Place p = lower_place(L, n);
            v = place_read(L, &p);
        }
        break;
    case N_FIELD: case N_INDEX: case N_PART_SELECT: case N_DEREF: {
        Place p = lower_place(L, n);
        v = place_read(L, &p);
    } break;
    case N_SLICE: {
        if (ni->kind != NK_SLICE) {
            Place p = lower_place(L, n);
            v = place_read(L, &p);
            break;
        }
        u32 base = ast->a[n], range = ast->b[n];
        TypeId bt = L->info[base].type;
        TypeId elem = type_get(L->t, bt)->elem;
        IrValue ptr, len;
        if (tk(L, bt) == TY_SLICE) {
            IrValue s = lv(L, base);
            ptr = e_op(L, IR_SLICE_PTR, type_ptr(L->t, elem, false), s, 0, 0);
            len = e_op(L, IR_SLICE_LEN, L->t->t_u64, s, 0, 0);
        } else {
            Place p = lower_place(L, base);
            if (p.kind != PL_MEM || p.step_count) { lower_fail(L, "slicing an array that is not in memory"); break; }
            ptr = e_op(L, IR_BITCAST, type_ptr(L->t, elem, false), p.addr, 0, 0);
            len = e_int(L, L->t->t_u64, (i64)type_get(L->t, bt)->count);
        }
        IrValue lo = ast->a[range] ? lv_to(L, ast->a[range], L->t->t_u64) : 0;
        IrValue hi = ast->b[range] ? lv_to(L, ast->b[range], L->t->t_u64) : len;
        if (ast->b[range]) bounds_check(L, hi, e_op(L, IR_ADD, L->t->t_u64, len, e_int(L, L->t->t_u64, 1), 0));
        if (lo) {
            bounds_check(L, lo, e_op(L, IR_ADD, L->t->t_u64, hi, e_int(L, L->t->t_u64, 1), 0));
            ptr = e_op(L, IR_ELEM_ADDR, vtype(L, ptr), ptr, lo, 0);
            len = e_op(L, IR_SUB, L->t->t_u64, hi, lo, 0);
        } else {
            len = hi;
        }
        v = e_op(L, IR_SLICE_MAKE, ni->type, ptr, len, 0);
    } break;
    case N_STRING: v = lower_string(L, n); break;
    case N_NULL_LIT: v = e_const_bits(L, L->info[n].type, 0); break;
    case N_BINARY: v = lower_binary(L, n); break;
    case N_UNARY: {
        TokenKind op = (TokenKind)cur_unit(L->c)->toks.kind[ast->token[n]];
        if (op == TOK_AMP) {
            Place p = lower_place(L, ast->a[n]);
            if (p.kind != PL_MEM || p.step_count) { lower_fail(L, "taking this address"); break; }
            v = p.addr;
            if (vtype(L, v) != ni->type) v = e_op(L, IR_BITCAST, ni->type, v, 0, 0);
            break;
        }
        IrValue x = lv_to(L, ast->a[n], ni->type);
        v = e_op(L, op == TOK_MINUS ? IR_NEG : IR_NOT, ni->type, x, 0, 0);
    } break;
    case N_CALL:
        switch (ni->kind) {
        case NK_CALL_FN:      v = lower_user_call(L, n); break;
        case NK_CALL_PTR: {   // through a function value: Lane's convention, or C's
            TypeId ft = L->info[ast->a[n]].type;
            const Type fty = *type_get(L->t, ft);
            u32 np = L->t->extra[fty.count];
            IrValue target = lv(L, ast->a[n]);
            IrValue vals[64];
            for (u32 i = 0; i < np && i < 64; i++) vals[i] = lv_to(L, ast_list_items(ast, ast->b[n])[i], L->t->extra[fty.count + 1 + i]);
            v = emit(L, (IrInst){ .op = (fty.flags & TF_CABI) ? IR_CALL_C : IR_CALL_PTR, .type = fty.elem ? fty.elem : L->t->t_void,
                                  .a = target, .list = ir_list(L->m, L->f, vals, np < 64 ? np : 64) });
        } break;
        case NK_CALL_CONVERT: v = lower_conversion(L, n); break;
        case NK_CALL_BUILTIN: v = lower_builtin(L, n); break;
        default: lower_fail(L, "this call"); break;
        }
        break;
    case N_STRUCT_LIT: v = lower_struct_lit(L, n); break;
    case N_ARRAY_LIT:  v = lower_array_lit(L, n); break;
    case N_TUPLE_LIT:  v = lower_tuple_lit(L, n); break;
    default:
        lower_fail(L, "this expression");
        break;
    }
    if (!v) v = ir_undef(L->m, L->f, ni->type ? ni->type : L->t->t_void);
    L->node = saved;
    return v;
}

// ---------------------------------------------------------------------------
// Statements

static void emit_defers(Lower *L, u32 down_to) {
    for (u32 i = L->defer_count; i > down_to; i--) lower_stmt(L, L->defers[i - 1]);
}

static void lower_block(Lower *L, u32 n) {
    Ast *ast = L->ast;
    if (ast->kind[n] != N_BLOCK) { lower_stmt(L, n); return; }
    u32 mark = L->defer_count;
    u32 list = ast->a[n];
    u32 count = ast_list_count(ast, list);
    for (u32 i = 0; i < count; i++) {
        if (terminated(L)) break;
        lower_stmt(L, ast_list_items(ast, list)[i]);
    }
    if (!terminated(L)) emit_defers(L, mark);
    L->defer_count = mark;
}

static void lower_decl(Lower *L, u32 n) {
    Ast *ast = L->ast;
    NodeInfo *ni = &L->info[n];
    if (ast->flags[n] & NF_GROUP_SHARED) {
        u64 size, align;
        type_layout(L->c, ni->type, &size, &align);
        L->f->shared_size = (L->f->shared_size + align - 1) & ~(align - 1);
        LocalSlot *s = slot_find(L, n, true);
        s->resident = 1;
        s->addr = emit(L, (IrInst){ .op = IR_SHARED_ADDR, .type = type_ptr(L->t, ni->type, false),
                                    .imm = (u32)L->f->shared_size });
        L->f->shared_size += size;
        return;
    }
    IrValue init = 0;
    if (ast->b[n] && !(L->info[ast->b[n]].flags & VF_UNDEF)) init = lv_to(L, ast->b[n], ni->type);
    declare(L, n, ni->type, L->spmd && ni->varying, init);
}

static void lower_assign(Lower *L, u32 n) {
    Ast *ast = L->ast;
    TokenKind op = (TokenKind)cur_unit(L->c)->toks.kind[ast->token[n]];
    Place p = lower_place(L, ast->a[n]);
    TypeId lt = L->info[ast->a[n]].type;
    if (op == TOK_EQ) {
        place_write(L, &p, lv_to(L, ast->b[n], lt));
        return;
    }
    IrOp bop = binary_op(op);
    IrValue old = place_read(L, &p);
    if ((bop == IR_ADD || bop == IR_SUB) && fusable(L, lt) && is_product(L, ast->b[n], lt)) {   // acc += a * b
        place_write(L, &p, e_fused(L, ast->b[n], old, bop == IR_SUB, lt));
        return;
    }
    IrValue rhs = (bop == IR_SHL || bop == IR_SHR) ? lv(L, ast->b[n]) : lv_to(L, ast->b[n], lt);
    place_write(L, &p, e_op(L, bop, lt, old, rhs, 0));
}

// Notes a loop, or a jump of all lanes, where some have continued (IrFunc.continue_lost).
static void note_continue_lost(Lower *L) {
    for (u32 i = 0; i < L->loop_depth; i++) if (L->loops[i].continued) L->f->continue_lost = true;
}

static void loop_push(Lower *L, u32 latch, u32 exit) {
    note_continue_lost(L);
    if (L->loop_depth == ARRAY_COUNT(L->loops)) { lower_fail(L, "loops nested this deep"); return; }
    L->loops[L->loop_depth++] = (LoopCtx){ .latch = latch, .exit = exit, .vcf = L->vcf,
                                             .defer_depth = L->defer_count, .first_var = L->f->var_count };
}

// The lanes active after a loop: those active before it that have not returned.
static void restore_mask_after(Lower *L, IrValue before) {
    if (!L->spmd || L->simt) return;
    IrValue ret = read_var(L, L->v_ret_mask);
    mask_set(L, e_op(L, IR_AND, L->t->t_bool, before, e_op(L, IR_NOT, L->t->t_bool, ret, 0, 0), 0));
}

// Whether a statement may leave a loop early: a break, continue or return in
// it (one inside a nested loop counts too: it is conservative).
static bool may_exit(Lower *L, u32 n) {
    Ast *ast = L->ast;
    if (!n) return false;
    switch (ast->kind[n]) {
    case N_BREAK: case N_CONTINUE: case N_RETURN: return true;
    case N_BLOCK: case N_IF: case N_WHILE: case N_FOR: case N_FOREACH: case N_SWITCH: case N_CASE: case N_ATTRS: break;
    default: return false;   // expressions and declarations: no control flow
    }
    u32 slots[3] = { ast->a[n], ast->b[n], ast->c[n] };
    for (u32 k = 0; k < 3; k++) {
        if (node_slots[ast->kind[n]][k] == SLOT_NODE && may_exit(L, slots[k])) return true;
        if (node_slots[ast->kind[n]][k] == SLOT_LIST && slots[k]) {
            u32 c = ast_list_count(ast, slots[k]);
            for (u32 i = 0; i < c; i++)
                if (may_exit(L, ast_list_items(ast, slots[k])[i])) return true;
        }
    }
    return false;
}

// Shared by while and for: the header evaluates `cond` (a callback through
// the node), then branches on it, or on any(mask & cond) when it is varying.
// range_addr: where a for's variable also lives, when its address is taken (else 0).
static void lower_loop(Lower *L, u32 cond_node, u32 range_var, IrValue hi, u32 body, IrValue range_addr, IrValue step) {
    IrValue before = mask_now(L);
    u32 header = new_block(L), body_b = new_block(L), latch = new_block(L), exit = new_block(L);
    jump(L, header);
    begin(L, header);
    // The header holds only phis: the condition may need blocks of its own
    // (a short-circuit &&), and a loop header must end with the loop's branch.
    structured(L, CONSTRUCT_LOOP, exit, latch);
    u32 cond_b = new_block(L);
    jump(L, cond_b);
    ir_seal(L->m, L->f, cond_b);
    begin(L, cond_b);
    bool exits = L->spmd && may_exit(L, body);
    if (exits) L->leaky++;
    u32 cond_first = L->f->inst_count;
    IrValue cond;
    if (cond_node) cond = lv_to(L, cond_node, L->t->t_bool);
    else cond = e_op(L, IR_LT, L->t->t_bool, read_var(L, range_var), hi, 0);
    bool varying = cvary(L, cond);
    IrValue inside = 0;
    if (varying) note(L, NOTE_VARYING_LOOP);
    if (varying) {
        L->f->lanes_leave = true;
        // (from the second time around, some lanes are done)
        for (u32 v = cond_first; v < L->f->inst_count; v++) L->f->insts[v].partial = 1;
        inside = e_op(L, IR_AND, L->t->t_bool, mask_now(L), cond, 0);
        branch(L, emit(L, (IrInst){ .op = IR_ANY, .type = L->t->t_bool, .a = inside }), body_b, exit);
    } else {
        branch(L, cond, body_b, exit);
    }
    ir_seal(L->m, L->f, body_b);
    begin(L, body_b);
    // a uniform loop no lane leaves early: its lanes are those it was entered with, as one
    // value (not a phi): what is declared outside and updated inside keeps its mask (no select)
    bool same = L->spmd && !varying && !exits;
    if (same) mask_set(L, before);
    if (varying) { mask_set(L, inside); L->vcf++; }
    if (L->spmd) write_var(L, L->v_cont, e_bool(L, false));
    loop_push(L, latch, exit);
    if (range_addr) e_op(L, IR_STORE, 0, range_addr, read_var(L, range_var), 0);
    lower_block(L, body);
    LoopCtx *lp = &L->loops[--L->loop_depth];
    if (lp->lanes_left && lp->uniform_write) L->split_uniform = true;
    if (!terminated(L)) jump(L, latch);
    ir_seal(L->m, L->f, latch);
    begin(L, latch);
    if (L->spmd && !L->simt && !same) mask_set(L, e_op(L, IR_OR, L->t->t_bool, mask_now(L), read_var(L, L->v_cont), 0));
    if (range_var != UINT32_MAX) {
        IrValue i = read_var(L, range_var);
        write_var(L, range_var, e_op(L, IR_ADD, vtype(L, i), i, step, 0));
    }
    jump(L, header);
    ir_seal(L->m, L->f, header);
    if (varying) L->vcf--;
    if (exits) L->leaky--;
    ir_seal(L->m, L->f, exit);
    begin(L, exit);
    if (same) mask_set(L, before);
    else restore_mask_after(L, before);
}

static void lower_for(Lower *L, u32 n) {
    Ast *ast = L->ast;
    NodeInfo *ni = &L->info[n];
    u32 range = ast->a[n];
    TypeId T = ni->type;
    IrValue lo = lv_to(L, ast->a[range], T), hi = lv_to(L, ast->b[range], T);
    IrValue step = ast->c[n] ? lv_to(L, ast->c[n], T) : e_int(L, T, 1);
    bool varying = L->spmd && (vary(L, lo) || vary(L, hi) || vary(L, step));
    LocalSlot *s = slot_find(L, n, true);
    s->var = ir_new_var(L->m, L->f, T, varying) + 1;
    L->f->vars[s->var - 1].decl = n;
    u32 var = s->var - 1;
    write_var(L, var, lo);
    if (s->resident) s->addr = e_alloca(L, T, varying);
    lower_loop(L, 0, var, hi, ast->b[n], s->resident ? s->addr : 0, step);
}

static void lower_foreach(Lower *L, u32 n) {
    Ast *ast = L->ast;
    Types *t = L->t;
    u32 dims = ast->a[n];
    u32 nd = ast_list_count(ast, dims);
    IrValue lo[8], count[8];
    if (nd > 8) { lower_fail(L, "foreach with this many dimensions"); return; }
    IrValue total = 0;
    for (u32 i = 0; i < nd; i++) {
        u32 d = ast_list_items(ast, dims)[i];
        u32 range = ast->a[d];
        TypeId T = L->info[d].type;
        lo[i] = lv_to(L, ast->a[range], T);
        IrValue hi = lv_to(L, ast->b[range], T);
        IrValue diff = e_op(L, IR_SUB, T, hi, lo[i], 0);
        IrValue neg = e_op(L, IR_LT, t->t_bool, hi, lo[i], 0);   // an empty range has no iterations
        diff = e_op(L, IR_SELECT, T, neg, e_int(L, T, 0), diff);
        count[i] = e_imm(L, IR_CONVERT, t->t_u64, diff, 0, CONV_EXACT);
        total = total ? e_op(L, IR_MUL, t->t_u64, total, count[i], 0) : count[i];
    }
    note(L, NOTE_FOREACH);
    IrValue before = mask_now(L);
    u32 base = ir_new_var(L->m, L->f, t->t_u64, false);
    write_var(L, base, e_int(L, t->t_u64, 0));
    IrValue lanes = e_imm(L, IR_CONVERT, t->t_u64, emit(L, (IrInst){ .op = IR_LANE_COUNT, .type = t->t_u32 }), 0, CONV_EXACT);

    u32 header = new_block(L), body_b = new_block(L), latch = new_block(L), exit = new_block(L);
    jump(L, header);
    begin(L, header);
    structured(L, CONSTRUCT_LOOP, exit, latch);
    branch(L, e_op(L, IR_LT, t->t_bool, read_var(L, base), total, 0), body_b, exit);
    ir_seal(L->m, L->f, body_b);
    begin(L, body_b);
    IrValue lane = e_imm(L, IR_CONVERT, t->t_u64, emit(L, (IrInst){ .op = IR_LANE_ID, .type = t->t_u32, .varying = 1 }),
                         0, CONV_EXACT);
    IrValue idx = e_op(L, IR_ADD, t->t_u64, read_var(L, base), lane, 0);
    IrValue live = e_op(L, IR_AND, t->t_bool, before,
                        e_op(L, IR_NOT, t->t_bool, read_var(L, L->v_ret_mask), 0, 0), 0);
    mask_set(L, e_op(L, IR_AND, t->t_bool, live, e_op(L, IR_LT, t->t_bool, idx, total, 0), 0));
    IrValue rest = idx;
    for (u32 i = 0; i < nd; i++) {
        u32 d = ast_list_items(ast, dims)[i];
        TypeId T = L->info[d].type;
        IrValue coord = rest;
        if (i + 1 < nd) {
            coord = e_op(L, IR_REM, t->t_u64, rest, count[i], 0);
            rest = e_op(L, IR_DIV, t->t_u64, rest, count[i], 0);
        }
        IrValue v = e_op(L, IR_ADD, T, lo[i], e_imm(L, IR_CONVERT, T, coord, 0, CONV_TRUNC), 0);
        declare(L, d, T, true, v);
    }
    write_var(L, L->v_cont, e_bool(L, false));
    loop_push(L, latch, exit);
    lower_block(L, ast->b[n]);
    L->loop_depth--;
    if (!terminated(L)) jump(L, latch);
    ir_seal(L->m, L->f, latch);
    begin(L, latch);
    write_var(L, base, e_op(L, IR_ADD, t->t_u64, read_var(L, base), lanes, 0));
    jump(L, header);
    ir_seal(L->m, L->f, header);
    ir_seal(L->m, L->f, exit);
    begin(L, exit);
    restore_mask_after(L, before);
}

static void lower_if(Lower *L, u32 n) {
    Ast *ast = L->ast;
    IrValue cond = lv_to(L, ast->a[n], L->t->t_bool);
    if (!cvary(L, cond)) {
        u8 op = L->f->insts[cond].op;
        note(L, (op == IR_ANY || op == IR_ALL || op == IR_NONE) ? NOTE_BRANCH_ANY : NOTE_BRANCH);
        u32 then_b = new_block(L), else_b = ast->c[n] ? new_block(L) : 0, merge = new_block(L);
        structured(L, CONSTRUCT_SELECTION, merge, 0);
        branch(L, cond, then_b, else_b ? else_b : merge);
        ir_seal(L->m, L->f, then_b);
        begin(L, then_b);
        lower_block(L, ast->b[n]);
        if (!terminated(L)) jump(L, merge);
        if (else_b) {
            ir_seal(L->m, L->f, else_b);
            begin(L, else_b);
            lower_block(L, ast->c[n]);
            if (!terminated(L)) jump(L, merge);
        }
        ir_seal(L->m, L->f, merge);
        begin(L, merge);
        return;
    }
    // Varying: both sides run, each under its own mask.
    note(L, NOTE_VARYING_IF);
    Types *t = L->t;
    IrValue m0 = mask_now(L);
    IrValue not_cond = e_op(L, IR_NOT, t->t_bool, cond, 0, 0);
    L->vcf++;
    mask_set(L, e_op(L, IR_AND, t->t_bool, m0, cond, 0));
    lower_block(L, ast->b[n]);
    IrValue then_end = mask_now(L);
    IrValue else_end;
    if (ast->c[n]) {
        mask_set(L, e_op(L, IR_AND, t->t_bool, m0, not_cond, 0));
        lower_block(L, ast->c[n]);
        else_end = mask_now(L);
    } else {
        else_end = e_op(L, IR_AND, t->t_bool, m0, not_cond, 0);
    }
    L->vcf--;
    mask_set(L, e_op(L, IR_OR, t->t_bool, then_end, else_end, 0));
}

// A switch on a tagged union (or a pointer to one): the tag picks the case,
// and a capture is the payload, or a pointer to it.
static void lower_union_switch(Lower *L, u32 n) {
    Ast *ast = L->ast;
    Types *t = L->t;
    u32 operand = ast->a[n];
    TypeId ot = L->info[operand].type;
    bool by_ptr = tk(L, ot) == TY_PTR;
    TypeId ut = by_ptr ? type_get(t, ot)->elem : ot;
    Symbol *us = L->c->syms[type_get(t, ut)->decl];
    type_size(L->c, ut);   // lays out the variants: their offset
    IrValue addr = by_ptr ? lv(L, operand) : union_addr(L, operand);
    IrValue tag = union_tag_at(L, addr, ut);
    TypeId tt = vtype(L, tag);
    u32 cases = ast->b[n];
    u32 count = ast_list_count(ast, cases);
    u32 default_case = 0;
    u32 merges[256];
    u32 nm = 0;
    for (u32 i = 0; i < count; i++) {
        u32 cs = ast_list_items(ast, cases)[i];
        u32 vals = ast->a[cs];
        u32 nv = ast_list_count(ast, vals);
        if (!nv) { default_case = cs; continue; }
        if (nm == ARRAY_COUNT(merges)) { lower_fail(L, "a switch with this many cases"); return; }
        IrValue match = 0;
        u32 cap = 0, variant = 0;
        for (u32 j = 0; j < nv; j++) {
            u32 e = ast_list_items(ast, vals)[j];
            IrValue eq = e_op(L, IR_EQ, t->t_bool, tag, e_const(L, tt, (i64)L->info[e].ref, false), 0);
            match = match ? e_op(L, IR_OR, t->t_bool, match, eq, 0) : eq;
            if (L->info[e].ref2) { cap = L->info[e].ref2; variant = L->info[e].ref; }
        }
        u32 body = new_block(L), next = new_block(L), merge = new_block(L);
        structured(L, CONSTRUCT_SELECTION, merge, 0);
        branch(L, match, body, next);
        ir_seal(L->m, L->f, body);
        begin(L, body);
        if (cap) {
            Field *fd = &us->fields[variant];
            bool cst = by_ptr && (type_get(t, ot)->flags & TF_CONST);
            IrValue at = e_imm(L, IR_FIELD_ADDR, type_ptr(t, fd->type, cst), addr, 0, (u32)fd->offset);
            TypeId ct = L->info[cap].type;
            declare(L, cap, ct, false, by_ptr ? at : e_op(L, IR_LOAD, fd->type, at, 0, 0));
        }
        lower_block(L, ast->b[cs]);
        if (!terminated(L)) jump(L, merge);
        ir_seal(L->m, L->f, next);
        begin(L, next);
        merges[nm++] = merge;
    }
    if (default_case) lower_block(L, ast->b[default_case]);
    for (u32 i = nm; i > 0; i--) {
        if (!terminated(L)) jump(L, merges[i - 1]);
        ir_seal(L->m, L->f, merges[i - 1]);
        begin(L, merges[i - 1]);
    }
}

static void lower_switch(Lower *L, u32 n) {
    Ast *ast = L->ast;
    Types *t = L->t;
    {
        TypeId ot = L->info[ast->a[n]].type;
        if (tk(L, ot) == TY_PTR) ot = type_get(t, ot)->elem;
        if (tk(L, ot) == TY_UNION) { lower_union_switch(L, n); return; }
    }
    IrValue v = lv(L, ast->a[n]);
    TypeId vt = vtype(L, v);
    u32 cases = ast->b[n];
    u32 count = ast_list_count(ast, cases);
    bool varying = cvary(L, v);
    u32 default_case = 0;
    if (!varying) {
        // Nested selections: if (case 0) {...} else { if (case 1) {...} else {...} },
        // so every branch has a merge block of its own, as structured control flow needs.
        u32 merges[256];
        u32 nm = 0;
        for (u32 i = 0; i < count; i++) {
            u32 cs = ast_list_items(ast, cases)[i];
            u32 vals = ast->a[cs];
            u32 nv = ast_list_count(ast, vals);
            if (!nv) { default_case = cs; continue; }
            if (nm == ARRAY_COUNT(merges)) { lower_fail(L, "a switch with this many cases"); return; }
            IrValue match = 0;
            for (u32 j = 0; j < nv; j++) {
                IrValue eq = e_op(L, IR_EQ, t->t_bool, v, lv_to(L, ast_list_items(ast, vals)[j], vt), 0);
                match = match ? e_op(L, IR_OR, t->t_bool, match, eq, 0) : eq;
            }
            u32 body = new_block(L), next = new_block(L), merge = new_block(L);
            structured(L, CONSTRUCT_SELECTION, merge, 0);
            branch(L, match, body, next);
            ir_seal(L->m, L->f, body);
            begin(L, body);
            lower_block(L, ast->b[cs]);
            if (!terminated(L)) jump(L, merge);
            ir_seal(L->m, L->f, next);
            begin(L, next);
            merges[nm++] = merge;
        }
        if (default_case) lower_block(L, ast->b[default_case]);
        for (u32 i = nm; i > 0; i--) {
            if (!terminated(L)) jump(L, merges[i - 1]);
            ir_seal(L->m, L->f, merges[i - 1]);
            begin(L, merges[i - 1]);
        }
        return;
    }
    note(L, NOTE_VARYING_SWITCH);
    IrValue m0 = mask_now(L);
    IrValue matched = e_bool(L, false);
    IrValue ends = 0;
    L->vcf++;
    for (u32 i = 0; i < count; i++) {
        u32 cs = ast_list_items(ast, cases)[i];
        u32 vals = ast->a[cs];
        u32 nv = ast_list_count(ast, vals);
        if (!nv) { default_case = cs; continue; }
        IrValue match = 0;
        for (u32 j = 0; j < nv; j++) {
            IrValue eq = e_op(L, IR_EQ, t->t_bool, v, lv_to(L, ast_list_items(ast, vals)[j], vt), 0);
            match = match ? e_op(L, IR_OR, t->t_bool, match, eq, 0) : eq;
        }
        IrValue here = e_op(L, IR_AND, t->t_bool, e_op(L, IR_AND, t->t_bool, m0, match, 0),
                            e_op(L, IR_NOT, t->t_bool, matched, 0, 0), 0);
        matched = e_op(L, IR_OR, t->t_bool, matched, match, 0);
        mask_set(L, here);
        lower_block(L, ast->b[cs]);
        ends = ends ? e_op(L, IR_OR, t->t_bool, ends, mask_now(L), 0) : mask_now(L);
    }
    IrValue rest = e_op(L, IR_AND, t->t_bool, m0, e_op(L, IR_NOT, t->t_bool, matched, 0, 0), 0);
    if (default_case) {
        mask_set(L, rest);
        lower_block(L, ast->b[default_case]);
        rest = mask_now(L);
    }
    L->vcf--;
    mask_set(L, ends ? e_op(L, IR_OR, t->t_bool, ends, rest, 0) : rest);
}

static void lower_return(Lower *L, u32 n) {
    Ast *ast = L->ast;
    IrFunc *f = L->f;
    IrValue v = ast->a[n] ? lv_to(L, ast->a[n], f->ret) : 0;
    if (L->spmd && L->vcf > 0) {
        // Under varying control flow, the current lanes return; the others go on.
        note(L, NOTE_VARYING_RETURN);
        if (L->loop_depth) L->f->lanes_leave = true;
        IrValue m = mask_now(L);
        if (v) write_var(L, L->v_ret_val, e_op(L, IR_SELECT, f->ret, m, v, read_var(L, L->v_ret_val)));
        write_var(L, L->v_ret_mask, e_op(L, IR_OR, L->t->t_bool, read_var(L, L->v_ret_mask), m, 0));
        mask_set(L, e_bool(L, false));
        L->varying_return = true;
        return;
    }
    note_continue_lost(L);
    if (L->spmd && v && L->varying_return && f->ret_varying) {
        v = e_op(L, IR_SELECT, f->ret, mask_now(L), v, read_var(L, L->v_ret_val));
    }
    emit_defers(L, 0);
    emit(L, (IrInst){ .op = IR_RETURN, .a = v });
}

// discard: the current lanes become helpers (they still run, so their
// neighbors' derivatives stay defined, but write nothing), and are off from
// here on, as after a return.
static void lower_discard(Lower *L) {
    IrValue m = mask_now(L);
    emit(L, (IrInst){ .op = IR_DEMOTE, .type = L->t->t_void, .a = m });
    if (L->simt) {   // a GPU copy: it returns. (Not used when a derivative comes after: simt.c)
        emit_defers(L, 0);
        IrFunc *f = L->f;
        IrValue v = f->kind == FK_SPMD && f->ret != L->t->t_void ? emit(L, (IrInst){ .op = IR_UNDEF, .type = f->ret }) : 0;
        emit(L, (IrInst){ .op = IR_RETURN, .a = v });
        return;
    }
    write_var(L, L->v_ret_mask, e_op(L, IR_OR, L->t->t_bool, read_var(L, L->v_ret_mask), m, 0));
    mask_set(L, e_bool(L, false));
    L->varying_return = true;
}

static void lower_break_continue(Lower *L, u32 n, bool is_break) {
    if (!L->loop_depth) { lower_fail(L, "break outside a loop"); return; }
    LoopCtx *lp = &L->loops[L->loop_depth - 1];
    if (!L->spmd || L->vcf == lp->vcf) {
        if (is_break) note_continue_lost(L);
        emit_defers(L, lp->defer_depth);
        jump(L, is_break ? lp->exit : lp->latch);
        return;
    }
    (void)n;
    lp->lanes_left = true;
    if (is_break) L->f->lanes_leave = true;
    else lp->continued = true;
    note(L, is_break ? NOTE_VARYING_BREAK : NOTE_VARYING_CONTINUE);
    // Under varying control flow, the current lanes leave the loop (break) or
    // this iteration (continue); they rejoin after the loop or at the latch.
    if (!is_break) write_var(L, L->v_cont, e_op(L, IR_OR, L->t->t_bool, read_var(L, L->v_cont), mask_now(L), 0));
    mask_set(L, e_bool(L, false));
}

static void lower_stmt(Lower *L, u32 n) {
    Ast *ast = L->ast;
    u32 saved = L->node;
    L->node = n;
    switch ((NodeKind)ast->kind[n]) {
    case N_ATTRS:     lower_stmt(L, ast->b[n]); break;
    case N_BLOCK:     lower_block(L, n); break;
    case N_LET: case N_VAR: lower_decl(L, n); break;
    case N_CONST:
        // Numbers are folded at every use; other constants are computed like a let.
        if (!(L->info[ast->b[n]].flags & VF_CONST)) {
            NodeInfo *ni = &L->info[n];
            declare(L, n, ni->type, false, lv_to(L, ast->b[n], ni->type));
        }
        break;
    case N_LET_TUPLE: {
        IrValue v = lv(L, ast->b[n]);
        u32 names = ast->a[n];
        u32 cnt = ast_list_count(ast, names);
        for (u32 i = 0; i < cnt; i++) {
            u32 nn = ast_list_items(ast, names)[i];
            NodeInfo *ni = &L->info[nn];
            declare(L, nn, ni->type, L->spmd && ni->varying, e_imm(L, IR_EXTRACT, ni->type, v, 0, i));
        }
    } break;
    case N_ASSIGN:    lower_assign(L, n); break;
    case N_EXPR_STMT: lv_natural(L, ast->a[n]); break;
    case N_IF:
        if (ast->flags[n] & NF_COMPTIME) {   // only the side the checker picked
            u32 side = L->info[n].ref;
            if (side == 1) lower_block(L, ast->b[n]);
            else if (side == 2) lower_stmt(L, ast->c[n]);
            break;
        }
        lower_if(L, n);
        break;
    case N_WHILE:     lower_loop(L, ast->a[n], UINT32_MAX, 0, ast->b[n], 0, 0); break;
    case N_FOR:
        if (ast->flags[n] & NF_COMPTIME) {   // one copy of the body per iteration (check_comptime_for)
            NodeInfo *ni = &L->info[n];
            if (!ni->ref2) break;
            Unrolled *u = &L->c->unrolled[ni->ref2 - 1];
            for (u32 k = 0; k < ni->ref && !terminated(L); k++) lower_block(L, u->bodies[k]);
            break;
        }
        lower_for(L, n);
        break;
    case N_FOREACH:   lower_foreach(L, n); break;
    case N_SWITCH:    lower_switch(L, n); break;
    case N_RETURN:    lower_return(L, n); break;
    case N_BREAK:     lower_break_continue(L, n, true); break;
    case N_DISCARD:   lower_discard(L); break;
    case N_CONTINUE:  lower_break_continue(L, n, false); break;
    case N_DEFER:
        if (L->defer_count == ARRAY_COUNT(L->defers)) lower_fail(L, "this many defers");
        else L->defers[L->defer_count++] = ast->a[n];
        break;
    default:
        lower_fail(L, "this statement");
        break;
    }
    L->node = saved;
}

// ---------------------------------------------------------------------------
// Functions

static Str instance_name(Checker *c, Symbol *s, u32 instance) {
    if (!instance) return s->name;
    Instance *in = c->instances[instance - 1];
    char buf[256];
    StrBuf b = { buf, sizeof buf, 0 };
    buf[0] = 0;
    sb_put(&b, s->name.ptr, (size_t)s->name.len);
    sb_puts(&b, "<");
    for (u32 i = 0; i < in->binding_count; i++) {
        if (i) sb_puts(&b, ", ");
        char tn[96];
        if (in->bindings[i].is_type) sb_puts(&b, TN(c, in->bindings[i].type, tn));
        else sb_putf(&b, "%lld", (long long)in->bindings[i].value.i);
    }
    sb_puts(&b, ">");
    char *copy = arena_array(c->arena, char, b.len + 1);
    memcpy(copy, buf, b.len);
    return (Str){ copy, (i64)b.len };
}

// The IR function for a declaration (and generic instance), created on first use.
static u32 ir_fn_hash(u32 sym, u32 instance) { return (u32)(((u64)sym * 0x9E3779B97F4A7C15ull ^ (u64)instance * 0xC2B2AE3D27D4EB4Full) >> 32); }

// The function of (sym, instance): found in the module's table, else made and entered in it.
static u32 ir_fn_for(Checker *c, IrModule *m, u32 sym, u32 instance) {
    if (m->fn_map_cap) {
        u32 h = ir_fn_hash(sym, instance) & (m->fn_map_cap - 1);
        while (m->fn_map[h]) {
            IrFunc *g = m->fns[m->fn_map[h] - 1];
            if (g->sym == sym && g->instance == instance) return m->fn_map[h] - 1;
            h = (h + 1) & (m->fn_map_cap - 1);
        }
    }
    if (2 * (m->fn_map_count + 1) > m->fn_map_cap) {   // grow, re-entering every function with a symbol
        u32 cap = m->fn_map_cap ? 2 * m->fn_map_cap : 1024;
        while (cap < 2 * (m->fn_count + 1)) cap *= 2;
        m->fn_map = arena_array(m->arena, u32, cap);
        m->fn_map_cap = cap;
        m->fn_map_count = 0;
        for (u32 i = 0; i < m->fn_count; i++) {
            IrFunc *g = m->fns[i];
            if (g->sym == UINT32_MAX || g->is_init) continue;
            u32 h = ir_fn_hash(g->sym, g->instance) & (cap - 1);
            bool dup = false;
            while (m->fn_map[h]) { IrFunc *o = m->fns[m->fn_map[h] - 1]; if (o->sym == g->sym && o->instance == g->instance) { dup = true; break; } h = (h + 1) & (cap - 1); }
            if (!dup) { m->fn_map[h] = i + 1; m->fn_map_count++; }   // (the first, as the search found)
        }
        u32 h = ir_fn_hash(sym, instance) & (cap - 1);
        while (m->fn_map[h]) {
            IrFunc *g = m->fns[m->fn_map[h] - 1];
            if (g->sym == sym && g->instance == instance) return m->fn_map[h] - 1;
            h = (h + 1) & (cap - 1);
        }
    }
    Symbol *s = c->syms[sym];
    IrFunc *f = ir_new_func(m, s->kind == SYM_TEST ? s->name : instance_name(c, s, instance));
    f->sym = sym;
    f->instance = instance;
    f->module = s->module;
    f->unit = s->unit;
    f->kind = s->kind == SYM_TEST ? FK_FN : s->fn_kind;
    f->is_test = s->kind == SYM_TEST;
    if (s->kind == SYM_FN) {
        FnSig sig = instance ? c->instances[instance - 1]->sig : s->sig;
        f->ret = sig.ret ? sig.ret : c->types.t_void;
        f->ret_varying = sig.ret_varying;
        f->param_types = arena_array(c->arena, TypeId, sig.param_count + 1);
        f->param_varying = arena_array(c->arena, u8, sig.param_count + 1);
        for (u32 i = 0; i < sig.param_count; i++) {
            if (sig.params[i].comptime) continue;
            f->param_types[f->param_count] = sig.params[i].type;
            f->param_varying[f->param_count] = sig.params[i].varying;
            f->param_count++;
        }
        f->grid_dims = s->grid_dims;
    } else {
        f->ret = c->types.t_void;
    }
    u32 h = ir_fn_hash(sym, instance) & (m->fn_map_cap - 1);
    while (m->fn_map[h]) h = (h + 1) & (m->fn_map_cap - 1);
    m->fn_map[h] = m->fn_count;
    m->fn_map_count++;
    return m->fn_count - 1;
}

static u32 ir_global_for(Checker *c, IrModule *m, u32 sym) {
    for (u32 i = 0; i < m->global_count; i++) if (m->globals[i].sym == sym) return i;
    IR_GROW(m->arena, m->globals, m->global_count, m->global_cap, 1);
    m->globals[m->global_count] = (IrGlobal){ .sym = sym, .type = c->syms[sym]->type };
    return m->global_count++;
}

static void lower_init(Lower *L, IrFunc *f) {
    L->f = f;
    L->ast = cur_ast(L->c);
    L->info = cur_unit(L->c)->info;
    L->t = &L->c->types;
    L->block = ir_new_block(L->m, f);
    ir_seal(L->m, f, L->block);
    if (L->spmd) {
        Types *t = L->t;
        L->entry_mask = ir_add(L->m, f, L->block, (IrInst){ .op = IR_ENTRY_MASK, .type = t->t_bool, .varying = 1 });
        L->v_mask = ir_new_var(L->m, f, t->t_bool, true);
        L->v_ret_mask = ir_new_var(L->m, f, t->t_bool, true);
        L->v_cont = ir_new_var(L->m, f, t->t_bool, true);
        write_var(L, L->v_mask, L->entry_mask);
        write_var(L, L->v_ret_mask, e_bool(L, false));
        if (f->ret && f->ret != t->t_void) {
            L->v_ret_val = ir_new_var(L->m, f, f->ret, f->ret_varying);
            write_var(L, L->v_ret_val, ir_undef(L->m, f, f->ret));
        }
    }
}

// A kernel's group(...) sizes (1 where not given), read in the kernel's unit.
static void kernel_group(Checker *c, Symbol *ks, u32 group[3]) {
    group[0] = group[1] = group[2] = 0;
    SavedCtx saved = ctx_enter(c, ks->module, ks->unit);
    Ast *ast = cur_ast(c);
    NodeInfo *info = cur_unit(c)->info;
    u32 attrs = ast_fn(ast, ks->node).attrs;
    for (u32 i = 0; i < ast_list_count(ast, attrs); i++) {
        u32 at = ast_list_items(ast, attrs)[i];
        if (!str_eq(node_str(c, at), STR("group"))) continue;
        u32 args = ast->a[at];
        for (u32 j = 0; j < ast_list_count(ast, args) && j < 3; j++) group[j] = (u32)info[ast_list_items(ast, args)[j]].cv;
    }
    ctx_leave(c, saved);
    for (u32 j = 0; j < 3; j++) if (!group[j]) group[j] = 1;
}

// Lowers one checked function body (or test). Called in the body's unit.
// Returns whether its lanes would disagree about a uniform local if they branched.
static bool lower_body(Checker *c, IrModule *m, IrFunc *f, u32 sym, FnSig *sig, u32 body, bool simt) {
    Symbol *s = c->syms[sym];
    Lower L = { .c = c, .m = m, .spmd = f->kind != FK_FN, .node = s->node, .simt = simt };
    lower_init(&L, f);
    if (f->kind == FK_KERNEL) kernel_group(c, s, f->group);
    scan_resident(&L, body);
    if (sig) {
        u32 pi = 0;
        for (u32 i = 0; i < sig->param_count; i++) {
            Param *p = &sig->params[i];
            if (p->comptime) continue;
            L.node = p->node;
            IrValue v = ir_add(m, f, L.block, (IrInst){ .op = IR_PARAM, .type = p->type, .imm = pi,
                                                        .varying = L.spmd && p->varying, .node = p->node });
            declare(&L, p->node, p->type, L.spmd && p->varying, v);
            LocalSlot *ps = slot_find(&L, p->node, false);
            if (ps && ps->var) f->vars[ps->var - 1].is_param = 1;
            if (ps && ps->resident && f->resident_count) f->residents[f->resident_count - 1].is_param = 1;
            pi++;
        }
    }
    lower_block(&L, body);
    L.node = 0;   // the implicit return belongs to no source line
    if (!terminated(&L)) {
        if (L.varying_return && f->ret != c->types.t_void) emit(&L, (IrInst){ .op = IR_RETURN, .a = read_var(&L, L.v_ret_val) });
        else if (f->ret == c->types.t_void) emit(&L, (IrInst){ .op = IR_RETURN });
        else emit(&L, (IrInst){ .op = IR_UNREACHABLE });
    }
    ir_finish(m, f);
    f->broken = L.failed;
    return L.split_uniform;
}

static void lower_function(Checker *c, IrModule *m, u32 sym, u32 instance, FnSig *sig, u32 body) {
    u32 id = ir_fn_for(c, m, sym, instance);
    IrFunc *f = m->fns[id];
    if (f->built) return;
    f->built = true;
    bool split = lower_body(c, m, f, sym, sig, body, false);
    // A kernel's or stage's GPU copy, and an spmd function's (a kernel's GPU copy calls them),
    // lowered now while the node info describes this body: its varying control flow
    // branches. Not one of the module's functions (only SPIR-V reads it, through f->simt,
    // when nothing in the kernel needs lanes a branch would leave out; simt.c).
    if (f->kind != FK_FN && !f->broken && !split) {
        IrFunc *g = ir_new_func(m, f->name);
        m->fn_count--;
        g->sym = f->sym; g->instance = f->instance; g->module = f->module; g->unit = f->unit; g->kind = f->kind;
        g->ret = f->ret; g->ret_varying = f->ret_varying; g->param_types = f->param_types;
        g->param_varying = f->param_varying; g->param_count = f->param_count; g->grid_dims = f->grid_dims;
        g->built = true;
        g->is_simt = true;
        lower_body(c, m, g, sym, sig, body, true);
        if (!g->broken) f->simt = g;
    }
}

// A module-level variable, or a constant that is not a number, gets an
// initializer function the interpreter runs on first use.
static void lower_global_init(Checker *c, IrModule *m, u32 sym) {
    Symbol *s = c->syms[sym];
    u32 g = ir_global_for(c, m, sym);
    if (m->globals[g].init) return;
    SavedCtx saved = ctx_enter(c, s->module, s->unit);
    char name[160];
    snprintf(name, sizeof name, "init.%.*s", (int)s->name.len, s->name.ptr);
    IrFunc *f = ir_new_func(m, (Str){ arena_strdup(c->arena, name), (i64)strlen(name) });
    f->is_init = true;
    f->built = true;
    f->module = s->module;
    f->unit = s->unit;
    f->ret = s->type;
    m->globals[g].init = m->fn_count;
    Lower L = { .c = c, .m = m, .static_memory = true, .node = s->node };
    lower_init(&L, f);
    IrValue v = lv_to(&L, L.ast->b[s->node], s->type);
    emit(&L, (IrInst){ .op = IR_RETURN, .a = v });
    ir_finish(m, f);
    f->broken = L.failed;
    ctx_leave(c, saved);
}
