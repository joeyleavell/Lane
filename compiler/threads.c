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
