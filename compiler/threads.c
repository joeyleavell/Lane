// threads.c: std.cpu's threads and atomics (spec 10.1), the checker's side.
//
//     let t = cpu.spawn(&arena, mix_loop, &audio, device);   // f(args...) on a new thread
//     cpu.atomic_store(&ring.head, head + 1, .release);
//     cpu.join(t);
//
// Atomics are calls into the runtime (runtime/cpu/lane_os.h, shared with the
// interpreter): lane_atomic_<op>_<32|64>. cpu.spawn copies its arguments into
// the arena as a tuple and starts a small wrapper function on the new thread,
// which reads them back and calls f (lower.c).

// The std.cpu declaration `name` (the module the builtin was declared in).
static u32 cpu_decl(Checker *c, u32 decl_sym, const char *name) {
    if (!decl_sym) return 0;
    u32 s = module_lookup(c, c->modules[c->syms[decl_sym]->module], (Str){ name, (i64)strlen(name) });
    if (!s) return 0;
    resolve_symbol(c, s - 1);
    return s - 1;
}

static Val check_cpu(Checker *c, u16 b, u32 n, u32 args, u32 decl_sym) {
    Types *t = &c->types;
    Ast *ast = cur_ast(c);
    char x[96];
    u32 count = ast_list_count(ast, args);
    const u32 *a = ast_list_items(ast, args);
    const char *name = builtin_info[b].name;
    if (b == B_CPU_SPAWN) {
        // cpu.spawn(&arena, f, args...): f a fn, the arguments checked against it.
        if (count < 2) { arg_count(c, n, count, 2, 64, name); return v_error(c); }
        if (c->fn && c->fn->kind != FK_FN) {
            error_at(c, n, DIAG_VARYING_OUTSIDE, "cpu.spawn starts a thread from fn code, not from SPMD code");
            return v_error(c);
        }
        u32 arena_sym = 0;
        {
            Module *dm = decl_sym ? c->modules[c->syms[decl_sym]->module] : NULL;
            (void)dm;
        }
        Val av = check_value(c, a[0], 0);
        if (v_err(c, av)) return av;
        TypeKind ak = type_kind(t, av.type);
        if (ak != TY_PTR || type_kind(t, type_get(t, av.type)->elem) != TY_STRUCT ||
            !str_eq(c->syms[type_get(t, type_get(t, av.type)->elem)->decl]->name, STR("Arena"))) {
            error_at(c, a[0], DIAG_TYPE_MISMATCH, "cpu.spawn takes the arena its arguments are copied into first: "
                     "cpu.spawn(&arena, f, args...), found %s", TN(c, av.type, x));
            return v_error(c);
        }
        (void)arena_sym;
        Val fv = check_expr(c, a[1], 0);
        if (v_err(c, fv)) return fv;
        Symbol *fs = (fv.flags & VF_FN) ? c->syms[fv.ref] : NULL;
        if (!fs || fs->fn_kind != FK_FN || fs->is_extern || fs->builtin || fs->is_generic) {
            error_at(c, a[1], DIAG_TYPE_MISMATCH, "cpu.spawn runs a fn (not an spmd fn, kernel, extern or generic "
                     "function) on its thread");
            return v_error(c);
        }
        resolve_symbol(c, fv.ref);
        FnSig sig = fs->sig;
        if (count - 2 != sig.param_count) {
            error_at(c, n, DIAG_ARG_COUNT, "'%.*s' takes %u argument%s, found %u", (int)fs->name.len, fs->name.ptr,
                     sig.param_count, sig.param_count == 1 ? "" : "s", count - 2);
            for (u32 i = 2; i < count; i++) check_recover(c, a[i]);
            return v_error(c);
        }
        for (u32 i = 0; i < sig.param_count; i++) {
            Val v = check_value(c, a[i + 2], sig.params[i].type);
            coerce(c, v, sig.params[i].type, a[i + 2]);
        }
        record_call(c, fv.ref);
        if (!cpu_decl(c, decl_sym, "lane_thread_spawn") && !cpu_decl(c, decl_sym, "Thread")) {
            error_at(c, n, DIAG_UNKNOWN_NAME, "std.cpu has no Thread");
            return v_error(c);
        }
        u32 ts = cpu_decl(c, decl_sym, "Thread");
        return v_rvalue(c->syms[ts]->type, false);
    }

    // Atomics: p, the values, the order.
    u32 nvals = b == B_CPU_ATOMIC_LOAD ? 0 : b == B_CPU_ATOMIC_CAS ? 2 : 1;
    if (!arg_count(c, n, count, nvals + 2, nvals + 2, name)) return v_error(c);
    Val p = check_value(c, a[0], 0);
    if (v_err(c, p)) return p;
    TypeId T = type_kind(t, p.type) == TY_PTR ? type_get(t, p.type)->elem : 0;
    if (!T || !ty_is_int(t, T) || (ty_bits(t, T) != 32 && ty_bits(t, T) != 64)) {
        error_at(c, a[0], DIAG_TYPE_MISMATCH, "%s takes a pointer to a u32, i32, u64 or i64, found %s", name,
                 TN(c, p.type, x));
        return v_error(c);
    }
    if (b != B_CPU_ATOMIC_LOAD && (type_get(t, p.type)->flags & TF_CONST)) {
        error_at(c, a[0], DIAG_CONST_MEMORY, "%s writes through the pointer, so it cannot be *const", name);
        return v_error(c);
    }
    bool varying = p.varying;
    for (u32 i = 0; i < nvals; i++) {
        Val v = check_value(c, a[1 + i], T);
        v = coerce(c, v, T, a[1 + i]);
        if (v_err(c, v)) return v_error(c);
        varying |= v.varying;
    }
    u32 os = cpu_decl(c, decl_sym, "Order");
    if (!os) { error_at(c, n, DIAG_UNKNOWN_NAME, "std.cpu has no Order"); return v_error(c); }
    TypeId order = c->syms[os]->type;
    Val o = check_value(c, a[nvals + 1], order);
    o = coerce(c, o, order, a[nvals + 1]);
    if (v_err(c, o)) return v_error(c);
    if (varying || o.varying) {
        error_at(c, n, DIAG_VARYING_TO_UNIFORM, "%s takes uniform values: one atomic for the gang", name);
        return v_error(c);
    }
    static const char *ops[] = { "load", "store", "add", "exchange", "cas" };
    char ext[48];
    snprintf(ext, sizeof ext, "lane_atomic_%s_%u", ops[b - B_CPU_ATOMIC_LOAD], ty_bits(t, T));
    if (!cpu_decl(c, decl_sym, ext)) { error_at(c, n, DIAG_UNKNOWN_NAME, "std.cpu has no %s", ext); return v_error(c); }
    if (b == B_CPU_ATOMIC_STORE) return v_rvalue(t->t_void, false);
    if (b == B_CPU_ATOMIC_CAS) {
        TypeId elems[2] = { T, t->t_bool };
        return v_rvalue(type_tuple(t, elems, 2), false);
    }
    return v_rvalue(T, false);
}

// ---------------------------------------------------------------------------
// Atomics in SPMD code (spec 10.1): one read-modify-write per lane that is on,
// on every target. Addresses and values may be varying.
//
//     let slot = atomic_add(&count[0], 1);                 // each lane its own slot
//     atomic_add(&bins[v >> 4], 1, .device, .relaxed);
//     let (seen, swapped) = atomic_cas(&owner[cell], NONE, id);
//
// IR_ATOMIC: imm is ATOM_*, imm2 is scope << 4 | order (stored in the call's
// NodeInfo.ref2 for lowering). The interpreter and x86 run the lanes in lane
// order (lock xadd, lock cmpxchg); SPIR-V's OpAtomic* run them in an order
// the GPU picks.

enum { ATOM_ADD, ATOM_MIN, ATOM_MAX, ATOM_AND, ATOM_OR, ATOM_XOR, ATOM_EXCHANGE, ATOM_CAS, ATOM_COUNT };
static const char *atomic_op_names[ATOM_COUNT] = { "add", "min", "max", "and", "or", "xor", "exchange", "cas" };
enum { ASCOPE_SUBGROUP, ASCOPE_GROUP, ASCOPE_DEVICE, ASCOPE_COUNT };
static const char *atomic_scope_names[ASCOPE_COUNT] = { "subgroup", "group", "device" };
enum { AORDER_RELAXED, AORDER_ACQUIRE, AORDER_RELEASE, AORDER_ACQ_REL, AORDER_COUNT };
static const char *atomic_order_names[AORDER_COUNT] = { "relaxed", "acquire", "release", "acq_rel" };

// `.name` from `names`, or an error (UINT32_MAX).
static u32 atomic_word(Checker *c, u32 n, const char *what, const char **names, u32 count, const char *list) {
    Ast *ast = cur_ast(c);
    if (ast->kind[n] != N_ENUM_LIT) {
        error_at(c, n, DIAG_NOT_CONST, "an atomic's %s is written as one of %s", what, list);
        return UINT32_MAX;
    }
    Str name = node_str(c, n);
    for (u32 i = 0; i < count; i++) if (str_eq(name, (Str){ names[i], (i64)strlen(names[i]) })) return i;
    if (str_eq(name, STR("seq_cst"))) {
        error_at(c, n, DIAG_NO_ENUM_MEMBER, "GPU memory models have no sequentially consistent atomics: use .acq_rel");
    } else {
        error_at(c, n, DIAG_NO_ENUM_MEMBER, "'.%.*s' is not an atomic %s: one of %s", (int)name.len, name.ptr, what, list);
    }
    return UINT32_MAX;
}

static Val check_atomic(Checker *c, u16 b, u32 n, u32 args) {
    Types *t = &c->types;
    Ast *ast = cur_ast(c);
    char x[96];
    u32 count = ast_list_count(ast, args);
    const u32 *a = ast_list_items(ast, args);
    const char *name = builtin_info[b].name;
    u32 nvals = b == B_ATOMIC_CAS ? 2 : 1;
    if (!arg_count(c, n, count, nvals + 1, nvals + 3, name)) {
        for (u32 i = 0; i < count; i++) check_recover(c, a[i]);
        return v_error(c);
    }
    if (count == nvals + 2) {
        error_at(c, a[count - 1], DIAG_ARG_COUNT, "%s takes a scope and an order together (%s(p, %s, .device, .relaxed)), "
                 "or neither", name, name, b == B_ATOMIC_CAS ? "expected, desired" : "v");
        for (u32 i = 0; i < count; i++) check_recover(c, a[i]);
        return v_error(c);
    }
    // `&a[i]`, `&a[i].field[j]`: one address per lane, whatever i is (not a gather: the atomic
    // runs per lane). Only the indexing along the address's own path; its indices read as usual.
    c->atomic_index_count = 0;
    if (ast->kind[a[0]] == N_UNARY && cur_unit(c)->toks.kind[ast->token[a[0]]] == TOK_AMP) {
        for (u32 e = ast->a[a[0]]; e && c->atomic_index_count < ARRAY_COUNT(c->atomic_index);) {
            if (ast->kind[e] == N_INDEX) c->atomic_index[c->atomic_index_count++] = e;
            else if (ast->kind[e] != N_FIELD) break;
            e = ast->a[e];
        }
    }
    Val p = check_value(c, a[0], 0);
    c->atomic_index_count = 0;
    if (v_err(c, p)) { for (u32 i = 1; i < count; i++) check_recover(c, a[i]); return p; }
    TypeId T = type_kind(t, p.type) == TY_PTR ? type_get(t, p.type)->elem : 0;
    if (!T || !ty_is_int(t, T) || (ty_bits(t, T) != 32 && ty_bits(t, T) != 64)) {
        error_at(c, a[0], DIAG_TYPE_MISMATCH, "%s takes a pointer to a u32, i32, u64 or i64, found %s", name,
                 TN(c, p.type, x));
        for (u32 i = 1; i < count; i++) check_recover(c, a[i]);
        return v_error(c);
    }
    if (type_get(t, p.type)->flags & TF_CONST) {
        error_at(c, a[0], DIAG_CONST_MEMORY, "%s writes through the pointer, so it cannot be *const", name);
        for (u32 i = 1; i < count; i++) check_recover(c, a[i]);
        return v_error(c);
    }
    bool bad = false;
    for (u32 i = 0; i < nvals; i++) {
        Val v = check_value(c, a[1 + i], T);
        v = coerce(c, v, T, a[1 + i]);
        bad |= v_err(c, v);
    }
    u32 scope = ASCOPE_DEVICE, order = AORDER_RELAXED;
    if (count == nvals + 3) {
        scope = atomic_word(c, a[nvals + 1], "scope", atomic_scope_names, ASCOPE_COUNT, ".subgroup, .group or .device");
        order = atomic_word(c, a[nvals + 2], "order", atomic_order_names, AORDER_COUNT,
                            ".relaxed, .acquire, .release or .acq_rel");
        if (scope == UINT32_MAX || order == UINT32_MAX) bad = true;
    }
    if (bad) return v_error(c);
    ninfo(c, n)->ref2 = scope << 4 | order;
    if (b == B_ATOMIC_CAS) {
        TypeId elems[2] = { T, t->t_bool };
        return v_rvalue(type_tuple(t, elems, 2), true);
    }
    return v_rvalue(T, true);
}
