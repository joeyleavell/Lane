// comptime.c: evaluating checked code at compile time.
//
// Constants, array lengths, bit-range bounds, comptime arguments, enum and
// case values, and static_assert conditions may call functions. The checker
// asks for their value here: the expression is lowered on its own, run in the
// interpreter, and its result returned in memory layout. Functions it calls
// are checked and lowered on demand, even before their turn in the checker.
//
// Every evaluation has a fuel limit, so a runaway loop is an error and not a
// hang. A result that used SPMD code is computed at two lane counts and must
// come out the same, because a constant cannot depend on the target.

static IrModule *checker_ir(Checker *c) {
    if (!c->ir) {
        c->ir = arena_item(c->arena, IrModule);
        c->ir->arena = c->arena;
    }
    return c->ir;
}

static bool ir_fn_built(Checker *c, u32 sym, u32 instance) {
    if (!c->ir) return false;
    for (u32 i = 0; i < c->ir->fn_count; i++) {
        IrFunc *f = c->ir->fns[i];
        if (f->sym == sym && f->instance == instance && !f->is_init) return f->built;
    }
    return false;
}

// Checks and lowers a function the interpreter is about to call.
static bool ensure_lowered(Checker *c, IrModule *m, u32 fi) {
    IrFunc *f = m->fns[fi];
    if (f->built) return !f->broken;
    if (f->is_init || f->sym == UINT32_MAX) return false;
    Symbol *s = c->syms[f->sym];
    if (c->modules[s->module]->broken || s->is_extern || s->builtin) return false;
    bool other_active = s->active_bodies > 0;
    check_fn_body(c, f->sym, f->instance, true);
    // Another instance of this function is being checked further up: this
    // check overwrote its node info, so it must run again.
    if (other_active) s->clobbered = true;
    return f->built && !f->broken;
}

// The first thing in an expression that only exists at run time: a local
// variable or parameter, a module variable, or a lane or kernel built-in.
static u32 comptime_blocker(Checker *c, u32 n) {
    if (!n) return 0;
    Ast *ast = cur_ast(c);
    NodeInfo *ni = ninfo(c, n);
    u8 k = ast->kind[n];
    if (k == N_IDENT || k == N_FIELD) {
        if (ni->kind == NK_LOCAL) {
            bool known = (ni->ref == LK_CONST && (ni->flags & VF_CONST)) || ni->ref == LK_TYPE;
            if (!known) return n;
        }
        if (ni->kind == NK_BUILTIN_VALUE) return n;
        if (ni->kind == NK_SYMBOL && c->syms[ni->ref]->kind == SYM_GLOBAL) return n;
        if (ni->kind == NK_SYMBOL) return 0;   // a module member: no need to look at the module
    }
    u32 slots[3] = { ast->a[n], ast->b[n], ast->c[n] };
    for (u32 i = 0; i < 3; i++) {
        u8 sk = node_slots[k][i];
        u32 found = 0;
        if (sk == SLOT_NODE) {
            found = comptime_blocker(c, slots[i]);
        } else if (sk == SLOT_LIST) {
            u32 cnt = ast_list_count(ast, slots[i]);
            for (u32 j = 0; j < cnt && !found; j++) found = comptime_blocker(c, ast_list_items(ast, slots[i])[j]);
        }
        if (found) return found;
    }
    return 0;
}

// Lowers one checked expression into a function that returns it.
static u32 lower_comptime(Checker *c, u32 node, TypeId type) {
    IrModule *m = checker_ir(c);
    IrFunc *f = ir_new_func(m, STR("comptime"));
    u32 id = m->fn_count - 1;   // lowering adds the functions it calls after this one
    f->is_init = true;
    f->is_comptime = true;
    f->built = true;
    f->module = c->mod;
    f->unit = c->unit;
    f->ret = type;
    FnCtx *saved_fn = c->fn;
    Lower L = { .c = c, .m = m, .static_memory = true, .node = node };
    lower_init(&L, f);
    IrValue v = lv_to(&L, node, type);
    emit(&L, (IrInst){ .op = IR_RETURN, .a = v });
    ir_finish(m, f);
    f->broken = L.failed;
    c->fn = saved_fn;
    return id;
}

static bool type_has_pointers(Checker *c, TypeId id) {
    const Type ty = *type_get(&c->types, id);
    switch ((TypeKind)ty.kind) {
    case TY_PTR: case TY_SLICE: return true;
    case TY_ARRAY: return type_has_pointers(c, ty.elem);
    case TY_TUPLE:
        for (u32 i = 0; i < type_tuple_count(&c->types, id); i++) {
            if (type_has_pointers(c, type_tuple_elem(&c->types, id, i))) return true;
        }
        return false;
    case TY_STRUCT: case TY_RESOURCES: case TY_UNION: {
        Symbol *s = c->syms[ty.decl];
        for (u32 i = 0; i < s->field_count; i++) if (type_has_pointers(c, s->fields[i].type)) return true;
        return false;
    }
    default: return false;
    }
}

static bool comptime_eval(Checker *c, u32 node, TypeId type, u8 *out) {
    cur_module(c)->evaluated = true;
    u32 blocker = comptime_blocker(c, node);
    if (blocker) {
        Str name = node_str(c, blocker);
        error_at(c, blocker, DIAG_NOT_CONST, "'%.*s' is not known at compile time", (int)name.len, name.ptr);
        return false;
    }
    if (c->comptime_depth >= 64) {
        error_at(c, node, DIAG_COMPTIME_FAILED, "compile-time evaluation nested more than 64 deep");
        return false;
    }
    u32 fi = lower_comptime(c, node, type);
    if (c->ir->fns[fi]->broken) return false;   // lowering reported why
    u64 size = type_size(c, type);
    c->comptime_depth++;
    Interp I;
    interp_init(&I, c, c->ir, 4, true);
    bool ok = interp_run(&I, fi, out);
    bool used_spmd = I.used_spmd;
    if (!ok && !I.callee_errors) {
        error_at(c, node, I.out_of_fuel ? DIAG_COMPTIME_FUEL : DIAG_COMPTIME_FAILED,
                 "compile-time evaluation failed: %s", I.message);
    }
    interp_free(&I, true);
    if (ok && used_spmd && !type_has_pointers(c, type)) {
        u8 *again = arena_array(c->arena, u8, size + 1);
        Interp J;
        interp_init(&J, c, c->ir, 16, true);
        bool ok2 = interp_run(&J, fi, again);
        interp_free(&J, true);
        if (ok2 && memcmp(out, again, size) != 0) {
            error_at(c, node, DIAG_COMPTIME_FAILED,
                     "this value depends on lane_count (it differs between 4 and 16 lanes), so it cannot be a "
                     "compile-time constant");
            ok = false;
        }
    }
    c->comptime_depth--;
    return ok;
}

// ---------------------------------------------------------------------------
// Printing values (lane eval, lane build)

static void print_string_literal(FILE *out, const u8 *p, u64 n) {
    fputc('"', out);
    for (u64 i = 0; i < n; i++) {
        u8 ch = p[i];
        if (ch == '"' || ch == '\\') fprintf(out, "\\%c", ch);
        else if (ch == '\n') fputs("\\n", out);
        else if (ch == '\t') fputs("\\t", out);
        else if (ch < 0x20 || ch >= 0x7f) fprintf(out, "\\x%02x", ch);
        else fputc(ch, out);
    }
    fputc('"', out);
}

static void print_indent(FILE *out, u32 depth) {
    for (u32 i = 0; i < depth; i++) fputs("    ", out);
}

// Prints a value in Lane syntax, so the output reads like the source.
static void print_value(FILE *out, Checker *c, TypeId type, const u8 *p, u32 depth) {
    Types *t = &c->types;
    const Type ty = *type_get(t, type);
    char tn[128];
    if (depth > 16) { fputs("...", out); return; }
    switch ((TypeKind)ty.kind) {
    case TY_BOOL: fputs(*p ? "true" : "false", out); return;
    case TY_INT: {
        i64 v = const_from_bytes(t, c->syms, type, p);
        if (ty.flags & TF_SIGNED) fprintf(out, "%lld", (long long)v);
        else fprintf(out, "%llu", (unsigned long long)v);
        return;
    }
    case TY_FLOAT: {
        Sc s = { SC_FLOAT, 1, (ty.flags & TF_BF16) != 0, (u8)(ty.bits / 8), ty.bits };
        double d = rd_float(p, s);
        fprintf(out, ty.bits == 64 ? "%.17g" : "%.9g", d);
        if (d == (double)(i64)d && fabs(d) < 1e15) fputs(".0", out);
        return;
    }
    case TY_ENUM: {
        Symbol *s = c->syms[ty.decl];
        i64 v = const_from_bytes(t, c->syms, type, p);
        for (u32 i = 0; i < s->value_count; i++) {
            if (s->values[i].value == v) {
                fprintf(out, "%.*s.%.*s", (int)s->name.len, s->name.ptr, (int)s->values[i].name.len, s->values[i].name.ptr);
                return;
            }
        }
        fprintf(out, "bitcast(%.*s, %lld)", (int)s->name.len, s->name.ptr, (long long)v);
        return;
    }
    case TY_PACKED: {
        Symbol *s = c->syms[ty.decl];
        u64 raw = (u64)const_from_bytes(t, c->syms, s->backing, p);
        fprintf(out, "%.*s{ ", (int)s->name.len, s->name.ptr);
        for (u32 i = 0; i < s->field_count; i++) {
            Field *f = &s->fields[i];
            if (f->name.len == 1 && f->name.ptr[0] == '_') continue;
            u32 w = type_bit_width(c, f->type);
            u64 bits = (raw >> f->bit_offset) & (w >= 64 ? ~0ull : (1ull << w) - 1);
            u8 buf[8];
            memcpy(buf, &bits, 8);
            fprintf(out, "%.*s = ", (int)f->name.len, f->name.ptr);
            print_value(out, c, f->type, buf, depth + 1);
            fputs(i + 1 < s->field_count ? ", " : " ", out);
        }
        fputc('}', out);
        return;
    }
    case TY_VECTOR: case TY_MATRIX: {
        u64 es = type_size(c, ty.elem);
        u32 n = ty.kind == TY_VECTOR ? (u32)ty.count : (u32)ty.count * ty.bits;
        fprintf(out, "%s(", TN(c, type, tn));
        for (u32 i = 0; i < n; i++) {
            if (i) fputs(", ", out);
            print_value(out, c, ty.elem, p + es * i, depth + 1);
        }
        fputc(')', out);
        return;
    }
    case TY_ARRAY: case TY_SLICE: {
        u64 es = type_size(c, ty.elem);
        const u8 *base = p;
        u64 n = ty.count;
        if (ty.kind == TY_SLICE) {
            u64 ptr;
            memcpy(&ptr, p, 8);
            memcpy(&n, p + 8, 8);
            base = (const u8 *)(uintptr_t)ptr;
            if (type_kind(t, ty.elem) == TY_INT && type_get(t, ty.elem)->bits == 8 && !(type_get(t, ty.elem)->flags & TF_SIGNED)) {
                print_string_literal(out, base, n);
                return;
            }
        }
        if (!n) { fputs("[]", out); return; }
        bool simple = type_kind(t, ty.elem) != TY_STRUCT;
        fputc('[', out);
        for (u64 i = 0; i < n && i < 256; i++) {
            if (simple) fputs(i ? ", " : "", out);
            else { fputc('\n', out); print_indent(out, depth + 1); }
            print_value(out, c, ty.elem, base + es * i, depth + 1);
            if (!simple) fputc(',', out);
        }
        if (n > 256) fputs(", ...", out);
        if (!simple) { fputc('\n', out); print_indent(out, depth); }
        fputc(']', out);
        return;
    }
    case TY_TUPLE: {
        fputc('(', out);
        for (u32 i = 0; i < type_tuple_count(t, type); i++) {
            if (i) fputs(", ", out);
            print_value(out, c, type_tuple_elem(t, type, i), p + tuple_offset(c, type, i), depth + 1);
        }
        fputc(')', out);
        return;
    }
    case TY_STRUCT: case TY_RESOURCES: {
        Symbol *s = c->syms[ty.decl];
        type_size(c, type);
        fprintf(out, "%.*s{\n", (int)s->name.len, s->name.ptr);
        for (u32 i = 0; i < s->field_count; i++) {
            Field *f = &s->fields[i];
            print_indent(out, depth + 1);
            fprintf(out, "%.*s = ", (int)f->name.len, f->name.ptr);
            print_value(out, c, f->type, p + f->offset, depth + 1);
            fputs(",\n", out);
        }
        print_indent(out, depth);
        fputc('}', out);
        return;
    }
    case TY_UNION: {   // Name.variant, or Name{ variant = payload }
        Symbol *s = c->syms[ty.decl];
        type_size(c, type);
        u64 tag = (u64)const_from_bytes(t, c->syms, s->backing, p);
        if (tag >= s->field_count) { fprintf(out, "<%s with tag %llu>", TN(c, type, tn), (unsigned long long)tag); return; }
        Field *f = &s->fields[tag];
        if (f->type == t->t_void) { fprintf(out, "%.*s.%.*s", (int)s->name.len, s->name.ptr, (int)f->name.len, f->name.ptr); return; }
        fprintf(out, "%.*s{ %.*s = ", (int)s->name.len, s->name.ptr, (int)f->name.len, f->name.ptr);
        print_value(out, c, f->type, p + f->offset, depth + 1);
        fputs(" }", out);
        return;
    }
    case TY_PTR: {
        u64 ptr;
        memcpy(&ptr, p, 8);
        fprintf(out, "(%s)0x%llx", TN(c, type, tn), (unsigned long long)ptr);
        return;
    }
    default:
        fprintf(out, "<%s>", TN(c, type, tn));
        return;
    }
}

// A constant's value as bytes: computed at compile time, or (for numbers)
// written out from the folded value.
static const u8 *const_value_bytes(Checker *c, Symbol *s) {
    if (s->const_bytes) return s->const_bytes;
    if (s->value.kind == CV_NONE) return NULL;
    u64 size = type_size(c, s->type);
    u8 *b = arena_array(c->arena, u8, size + 8);
    memcpy(b, &s->value.i, size < 8 ? size : 8);
    return b;
}

static const u8 *field_bytes(Checker *c, TypeId type, const u8 *p, const char *name, TypeId *ftype);

// The GPU lane count of the program a module is in: its project's
// gpu_lane_count (the `project` constant beside it), else 32.
static u32 module_gpu_lanes(Checker *c, u32 mod) {
    Module *m = c->modules[mod];
    u32 s = module_lookup(c, m, STR("project"));
    if (!s || c->syms[s - 1]->kind != SYM_CONST) return 32;
    Symbol *ps = c->syms[s - 1];
    resolve_symbol(c, s - 1);
    const u8 *pb = const_value_bytes(c, ps);
    TypeId ft;
    const u8 *f = pb ? field_bytes(c, ps->type, pb, "gpu_lane_count", &ft) : NULL;
    u32 lanes = 32;
    if (f && type_size(c, ft) == 4) memcpy(&lanes, f, 4);
    return lanes >= 4 && lanes <= 64 && !(lanes & (lanes - 1)) ? lanes : 32;
}

// Finds a field of a struct value by name. Returns NULL when there is none.
static const u8 *field_bytes(Checker *c, TypeId type, const u8 *p, const char *name, TypeId *ftype) {
    const Type *ty = type_get(&c->types, type);
    if (ty->kind != TY_STRUCT) return NULL;
    type_size(c, type);
    Symbol *s = c->syms[ty->decl];
    for (u32 i = 0; i < s->field_count; i++) {
        if (str_eq(s->fields[i].name, (Str){ name, (i64)strlen(name) })) {
            *ftype = s->fields[i].type;
            return p + s->fields[i].offset;
        }
    }
    return NULL;
}

static Str slice_string(const u8 *p) {
    u64 ptr, n;
    memcpy(&ptr, p, 8);
    memcpy(&n, p + 8, 8);
    return (Str){ (const char *)(uintptr_t)ptr, (i64)n };
}
