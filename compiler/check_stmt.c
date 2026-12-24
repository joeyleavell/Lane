// check_stmt.c: declaration resolution, statements, function bodies, and the
// program-level driver (check_program).

static void check_stmt(Checker *c, u32 n);
static void check_block(Checker *c, u32 n);
static void lower_function(Checker *c, struct IrModule *m, u32 sym, u32 instance, FnSig *sig, u32 body);
static u64 g_time_lower;   // LANE_TIME: lowering (inside checking)
static u32 ir_fn_for(Checker *c, struct IrModule *m, u32 sym, u32 instance);   // lower.c
static bool ir_fn_built(Checker *c, u32 sym, u32 instance);   // comptime.c
static void lower_global_init(Checker *c, struct IrModule *m, u32 sym);

static u8 *unit_varying(Checker *c) {
    Unit *u = cur_unit(c);
    if (!u->node_varying || u->ast.count >= u->varying_committed) {   // grows with comptime for's copies (check.c)
        u->node_varying = node_table(u->node_varying, 1, &u->varying_committed, u->ast.count);
    }
    return u->node_varying;
}

// ---------------------------------------------------------------------------
// Signatures and generics

static void push_bindings(Checker *c, const Binding *b, u32 nb) {
    for (u32 i = 0; i < nb; i++) {
        Local l = { .name = b[i].name, .type = b[i].type, .kind = b[i].is_type ? LK_TYPE : LK_CONST,
                    .value = b[i].value };
        GROW(c, c->locals, c->local_count, c->local_cap);
        c->locals[c->local_count++] = l;
    }
}

static u32 unwrap_attrs(Ast *ast, u32 n) { return ast->kind[n] == N_ATTRS ? ast->b[n] : n; }

static void check_varyings(Checker *c, TypeId ty, u32 at, const char *what, bool fields);
static void check_targets(Checker *c, TypeId ty, u32 at);

// Resolves a function's parameters and return type. With bindings, this is
// the signature of one generic instance.
static void resolve_fn_sig(Checker *c, u32 sym, const Binding *b, u32 nb, FnSig *out) {
    Symbol *s = c->syms[sym];
    SavedCtx saved = ctx_enter(c, s->module, s->unit);
    Ast *ast = cur_ast(c);
    push_bindings(c, b, nb);
    FnExtra fe = ast_fn(ast, s->node);
    u32 count = ast_list_count(ast, fe.params);
    out->params = arena_array(c->arena, Param, count + 1);
    out->param_count = count;
    for (u32 i = 0; i < count; i++) {
        u32 pn = unwrap_attrs(ast, ast_list_items(ast, fe.params)[i]);
        Param *p = &out->params[i];
        p->name = node_str(c, pn);
        p->node = pn;
        p->comptime = (ast->flags[pn] & NF_COMPTIME) != 0;
        if (p->comptime) {
            p->is_type = ast->kind[ast->a[pn]] == N_TYPE_TYPE;
            p->type = p->is_type ? c->types.t_type : resolve_type(c, ast->a[pn]);
            continue;
        }
        u8 q;
        p->type = resolve_type_q(c, ast->a[pn], &q);
        if (s->fn_kind == FK_SPMD) {
            if (!q) {
                error_at(c, pn, DIAG_MISSING_QUALIFIER,
                         "parameter '%.*s' of an spmd fn must say 'uniform' or 'varying'", (int)p->name.len, p->name.ptr);
            }
            p->varying = q == 2;
        } else if (q == 2) {
            error_at(c, pn, DIAG_VARYING_OUTSIDE, "%s parameters are always uniform; 'varying' needs an 'spmd fn'",
                     s->fn_kind == FK_KERNEL ? "kernel" : s->fn_kind == FK_VERTEX ? "vertex stage"
                     : s->fn_kind == FK_FRAGMENT ? "fragment stage" : "fn");
        }
        if (fk_entry(s->fn_kind) && type_kind(&c->types, p->type) == TY_TYPE) {
            error_at(c, pn, DIAG_BAD_KERNEL_ATTR, "kernels and stages cannot take type parameters");
        }
        // A fragment stage's last parameter is its inputs: the vertex stage's outputs, per lane.
        if (s->fn_kind == FK_FRAGMENT && i + 1 == count) p->varying = true;
    }
    out->ret = 0;
    if (fe.ret) {
        u8 q;
        out->ret = resolve_type_q(c, fe.ret, &q);
        if (s->fn_kind == FK_SPMD && !q) {
            error_at(c, fe.ret, DIAG_MISSING_QUALIFIER, "the return type of an spmd fn must say 'uniform' or 'varying'");
        } else if (fk_stage(s->fn_kind)) {
            if (q) error_at(c, fe.ret, DIAG_NESTED_QUALIFIER, "a stage's outputs are per lane already; drop the qualifier");
            q = 2;
        } else if (s->fn_kind != FK_SPMD && q == 2) {
            error_at(c, fe.ret, DIAG_VARYING_OUTSIDE, "a fn returns a uniform value; 'varying' needs an 'spmd fn'");
        }
        if (s->fn_kind == FK_KERNEL) error_at(c, fe.ret, DIAG_BAD_KERNEL_ATTR, "kernels return nothing; write results to a buffer");
        out->ret_varying = q == 2;
    }
    check_fmt_params(c, s, out);
    if (s->c_abi) {   // C calls it: integers, pointers and enums (Windows x64 integer registers)
        for (u32 i = 0; i <= count; i++) {
            TypeId pt = i < count ? out->params[i].type : out->ret;
            u32 at = i < count ? out->params[i].node : fe.ret;
            if (!pt || pt == c->types.t_void || ty_is_error(&c->types, pt)) continue;
            TypeKind k = type_kind(&c->types, pt);
            bool ok = (k == TY_INT && ty_bits(&c->types, pt) <= 64) || k == TY_PTR || k == TY_FNPTR || k == TY_ENUM;
            if (!ok) {
                char x[96];
                error_at(c, at, DIAG_TYPE_MISMATCH, "a function C calls takes and returns integers, enums and "
                         "pointers, found %s", TN(c, pt, x));
            }
        }
        if (count > 10) error_at(c, s->node, DIAG_TYPE_MISMATCH, "a function C calls takes at most 10 parameters");
    }
    if (s->fn_kind == FK_VERTEX) {
        if (!out->ret) error_at(c, s->node, DIAG_STAGE_INTERFACE, "a vertex stage returns its outputs: a struct with a @position field");
        else check_varyings(c, out->ret, fe.ret, "a vertex stage's output", true);
    } else if (s->fn_kind == FK_FRAGMENT) {
        if (!count) {
            error_at(c, s->node, DIAG_STAGE_INTERFACE, "a fragment stage's last parameter is its inputs, the vertex stage's outputs");
        } else {
            check_varyings(c, out->params[count - 1].type, out->params[count - 1].node, "a fragment stage's input", false);
        }
        if (!out->ret) error_at(c, s->node, DIAG_STAGE_INTERFACE, "a fragment stage returns its outputs: a struct of @target(n) fields");
        else check_targets(c, out->ret, fe.ret);
    }
    ctx_leave(c, saved);
}

static void push_job(Checker *c, u32 sym, u32 instance) {
    GROW(c, c->jobs, c->job_count, c->job_cap);
    c->jobs[c->job_count++] = (Job){ sym, instance };
}

static bool bindings_equal(const Binding *a, const Binding *b, u32 n) {
    for (u32 i = 0; i < n; i++) {
        if (a[i].is_type != b[i].is_type) return false;
        if (a[i].is_type ? a[i].type != b[i].type : a[i].value.i != b[i].value.i) return false;
    }
    return true;
}

// Evaluates a call's comptime arguments and returns the matching instance
// (index + 1), creating it and queueing its body the first time.
static u32 instantiate(Checker *c, u32 sym, u32 call, u32 args) {
    Symbol *s = c->syms[sym];
    Ast *ast = cur_ast(c);
    const u32 *items = ast_list_items(ast, args);
    Binding b[16];
    u32 nb = 0;
    (void)call;
    for (u32 i = 0; i < s->sig.param_count && nb < 16; i++) {
        Param *p = &s->sig.params[i];
        if (!p->comptime) continue;
        if (p->is_type) {
            Val v = type_arg(c, items[i]);
            if (v_err(c, v)) return 0;
            b[nb++] = (Binding){ .name = p->name, .is_type = true, .type = v.type };
        } else {
            Val v = check_value(c, items[i], p->type);
            if (!v_err(c, v)) v = comptime_value(c, coerce(c, v, p->type, items[i]));
            if (v_err(c, v)) return 0;
            if (!(v.flags & VF_CONST)) {
                error_at(c, items[i], DIAG_NOT_CONST, "argument for comptime parameter '%.*s' must be a compile-time constant",
                         (int)p->name.len, p->name.ptr);
                return 0;
            }
            v = coerce(c, v, p->type, items[i]);
            b[nb++] = (Binding){ .name = p->name, .type = v.type, .value = v.cv };
        }
    }
    for (u32 i = 0; i < c->instance_count; i++) {
        Instance *in = c->instances[i];
        if (in->sym == sym && in->binding_count == nb && bindings_equal(in->bindings, b, nb)) return i + 1;
    }
    Instance *in = arena_item(c->arena, Instance);
    in->sym = sym;
    in->binding_count = nb;
    in->bindings = arena_array(c->arena, Binding, nb + 1);
    memcpy(in->bindings, b, sizeof(Binding) * nb);
    resolve_fn_sig(c, sym, b, nb, &in->sig);
    GROW(c, c->instances, c->instance_count, c->instance_cap);
    c->instances[c->instance_count] = in;
    u32 id = ++c->instance_count;
    push_job(c, sym, id);
    return id;
}

static void record_call(Checker *c, u32 callee) {
    if (!c->fn) return;
    if (c->edge_count + 2 > c->edge_cap) {
        u32 cap = c->edge_cap ? c->edge_cap * 2 : 256;
        u32 *e = arena_array(c->arena, u32, cap);
        if (c->edge_count) memcpy(e, c->edges, sizeof(u32) * c->edge_count);
        c->edges = e;
        c->edge_cap = cap;
    }
    c->edges[c->edge_count++] = c->fn->sym;
    c->edges[c->edge_count++] = callee;
}

// ---------------------------------------------------------------------------
// Declaration resolution

static void resolve_kernel_attrs(Checker *c, Symbol *s) {
    Ast *ast = cur_ast(c);
    FnExtra fe = ast_fn(ast, s->node);
    u32 count = ast_list_count(ast, fe.attrs);
    u32 grid = 0, group_node = 0, grid_node = 0;
    for (u32 i = 0; i < count; i++) {
        u32 a = ast_list_items(ast, fe.attrs)[i];
        Str name = node_str(c, a);
        u32 args = ast->a[a];
        u32 nargs = ast_list_count(ast, args);
        if (str_eq(name, STR("grid"))) {
            grid_node = a;
            if (nargs != 1) { error_at(c, a, DIAG_BAD_KERNEL_ATTR, "grid takes one number: grid(1), grid(2) or grid(3)"); continue; }
            Val v = comptime_value(c, check_value(c, ast_list_items(ast, args)[0], 0));
            if (!(v.flags & VF_CONST) || v.cv.kind != CV_INT || v.cv.i < 1 || v.cv.i > 3) {
                error_at(c, a, DIAG_BAD_KERNEL_ATTR, "grid takes a constant 1, 2 or 3");
                continue;
            }
            grid = (u32)v.cv.i;
        } else if (str_eq(name, STR("group"))) {
            group_node = a;
            for (u32 j = 0; j < nargs; j++) {
                u32 e = ast_list_items(ast, args)[j];
                Val v = comptime_value(c, check_value(c, e, 0));
                if (!v_err(c, v) && (!(v.flags & VF_CONST) || v.cv.kind != CV_INT || v.cv.i < 1)) {
                    error_at(c, e, DIAG_BAD_KERNEL_ATTR, "workgroup sizes must be positive constants");
                }
            }
        } else {
            error_at(c, a, DIAG_BAD_KERNEL_ATTR, "unknown kernel attribute '%.*s'; kernels take grid(n) and group(...)",
                     (int)name.len, name.ptr);
        }
    }
    if (!grid_node || !group_node) {
        error_at(c, s->node, DIAG_BAD_KERNEL_ATTR, "kernel '%.*s' needs grid(n) and group(...) after its parameters",
                 (int)s->name.len, s->name.ptr);
    } else if (grid && ast_list_count(ast, ast->a[group_node]) != grid) {
        error_at(c, group_node, DIAG_BAD_KERNEL_ATTR, "grid(%u) needs %u workgroup size%s, found %u", grid, grid,
                 grid == 1 ? "" : "s", ast_list_count(ast, ast->a[group_node]));
    }
    s->grid_dims = grid ? grid : 1;
}

// name: T = value: a scalar (number, bool, enum), a vector or matrix, a string or null,
// known at compile time.
static Str slice_string(const u8 *p);   // comptime.c
static void field_default(Checker *c, Symbol *s, Field *f, u32 def, bool resources) {
    Types *t = &c->types;
    Ast *ast = cur_ast(c);
    if (resources || ast->kind[s->node] != N_STRUCT) {
        error_at(c, def, DIAG_TYPE_MISMATCH, "only struct fields can have defaults");
        return;
    }
    if (ty_is_error(t, f->type)) return;
    TypeKind k = type_kind(t, f->type);
    Val v = check_value(c, def, f->type);
    v = coerce(c, v, f->type, def);
    if (v_err(c, v)) return;
    if (ast->kind[def] == N_NULL_LIT) { f->has_def = true; return; }
    if (v.flags & VF_UNDEF) {
        error_at(c, def, DIAG_TYPE_MISMATCH, "a field's default is a value, not 'undefined'");
        return;
    }
    if (k == TY_FLOAT) {
        u8 b[8] = { 0 };
        if (comptime_eval(c, def, f->type, b)) { memcpy(&f->def_bits, b, 8); f->has_def = true; }
        return;
    }
    if (k == TY_VECTOR || k == TY_MATRIX || f->type == t->t_string) {
        u8 *b = arena_array(c->arena, u8, type_size(c, f->type));
        if (!comptime_eval(c, def, f->type, b)) return;
        if (f->type == t->t_string) {   // the text itself: each literal that takes it writes it as its own
            Str s = slice_string(b);
            b = arena_array(c->arena, u8, s.len + 1);
            memcpy(b, s.ptr, (size_t)s.len);
            f->def_bits = (u64)s.len;
        }
        f->def_bytes = b;
        f->has_def = true;
        return;
    }
    if (k != TY_INT && k != TY_BOOL && k != TY_ENUM) {
        error_at(c, def, DIAG_TYPE_MISMATCH, "a field's default must be a number, bool, enum value, vector, "
                 "matrix, string or null");
        return;
    }
    v = comptime_value(c, v);
    if (!(v.flags & VF_CONST)) {
        error_at(c, def, DIAG_NOT_CONST, "a field's default must be known at compile time");
        return;
    }
    f->def_bits = (u64)v.cv.i;
    f->has_def = true;
}

// A field's stage-interface attributes: @position, @depth, @target(n), @clip_distance, @flat,
// @noperspective.
static void field_attrs(Checker *c, Field *f, u32 attrs) {
    Ast *ast = cur_ast(c);
    f->attrs = attrs;
    for (u32 i = 0; i < ast_list_count(ast, attrs); i++) {
        u32 a = ast_list_items(ast, attrs)[i];
        Str name = node_str(c, a);
        u32 args = ast->a[a];
        u32 nargs = ast_list_count(ast, args);
        u8 io = FIO_NONE;
        if (str_eq(name, STR("position"))) io = FIO_POSITION;
        else if (str_eq(name, STR("depth"))) io = FIO_DEPTH;
        else if (str_eq(name, STR("clip_distance"))) io = FIO_CLIP;
        else if (str_eq(name, STR("target"))) {
            io = FIO_TARGET;
            Val v = nargs == 1 ? comptime_value(c, check_value(c, ast_list_items(ast, args)[0], 0)) : v_error(c);
            if (!(v.flags & VF_CONST) || v.cv.kind != CV_INT || v.cv.i < 0 || v.cv.i > 7) {
                error_at(c, a, DIAG_STAGE_INTERFACE, "@target takes a constant from 0 to 7: @target(0)");
            } else {
                f->target = (u8)v.cv.i;
            }
        } else if (str_eq(name, STR("flat")) || str_eq(name, STR("noperspective"))) {
            if (f->interp) error_at(c, a, DIAG_STAGE_INTERFACE, "a field is @flat or @noperspective, not both");
            f->interp = str_eq(name, STR("flat")) ? FINTERP_FLAT : FINTERP_NOPERSPECTIVE;
        } else {
            f->meta = 1;   // metadata for reflection: meta.has_attr, meta.attr (spec 11.1)
            continue;
        }
        if (io != FIO_TARGET && nargs) error_at(c, a, DIAG_STAGE_INTERFACE, "@%.*s takes no arguments", (int)name.len, name.ptr);
        if (io) {
            if (f->io) error_at(c, a, DIAG_STAGE_INTERFACE, "a field has one of @position, @depth, @target(n) and @clip_distance");
            f->io = io;
        }
    }
}

// What may cross between stages: 32-bit floats and integers, alone or in vectors of 2 to 4.
static bool stage_value_type(Checker *c, TypeId ty) {
    Types *t = &c->types;
    TypeKind k = type_kind(t, ty);
    if (k == TY_VECTOR && (type_get(t, ty)->count < 2 || type_get(t, ty)->count > 4)) return false;
    if (k != TY_VECTOR && k != TY_FLOAT && k != TY_INT) return false;
    TypeId sc = ty_scalar(t, ty);
    return (ty_is_float(t, sc) || ty_is_int(t, sc)) && ty_bits(t, sc) == 32;
}

// A vertex stage's outputs, which are also its fragment stage's inputs.
// A stage's inputs and outputs take only the stage attributes: anything else
// there is most likely a misspelled one.
static void stage_meta_attr(Checker *c, Field *f) {
    Ast *ast = cur_ast(c);
    for (u32 i = 0; i < ast_list_count(ast, f->attrs); i++) {
        u32 a = ast_list_items(ast, f->attrs)[i];
        Str name = node_str(c, a);
        static const char *stage[] = { "position", "depth", "target", "clip_distance", "flat", "noperspective" };
        bool known = false;
        for (u32 k = 0; k < ARRAY_COUNT(stage); k++) known |= str_eq(name, (Str){ stage[k], (i64)strlen(stage[k]) });
        if (!known) {
            error_at(c, a, DIAG_STAGE_INTERFACE, "unknown attribute '@%.*s' on a stage's field; they take @position, "
                     "@clip_distance, @flat, @noperspective, @target(n) and @depth", (int)name.len, name.ptr);
        }
    }
}

static void check_varyings(Checker *c, TypeId ty, u32 at, const char *what, bool fields) {
    Types *t = &c->types;
    char x[96], y[96];
    if (type_kind(t, ty) != TY_STRUCT) {
        error_at(c, at, DIAG_STAGE_INTERFACE, "%s is a struct with one @position f32x4 field, found %s", what, TN(c, ty, x));
        return;
    }
    Symbol *s = c->syms[type_get(t, ty)->decl];
    resolve_symbol(c, type_get(t, ty)->decl);
    u32 positions = 0, clips = 0;
    SavedCtx sv = ctx_enter(c, s->module, s->unit);   // field errors point into the struct's own file
    for (u32 i = 0; i < s->field_count; i++) {
        Field *f = &s->fields[i];
        if (f->io == FIO_POSITION) positions++;
        if (f->io == FIO_CLIP && ++clips == 2) {
            error_at(c, f->node, DIAG_STAGE_INTERFACE, "a stage's outputs have at most one @clip_distance field");
        }
        if (f->meta) stage_meta_attr(c, f);
        if (!fields) continue;
        if (f->io == FIO_POSITION) {
            if (f->type != type_vector(t, t->t_f32, 4)) {
                error_at(c, f->node, DIAG_STAGE_INTERFACE, "the @position field is f32x4, found %s", TN(c, f->type, x));
            }
            continue;
        }
        if (f->io == FIO_CLIP) {
            // ClipDistance: one f32 per plane, at most 4 (Vulkan guarantees 8), never interpolated otherwise
            TypeId sc = ty_scalar(t, f->type);
            bool vec_ok = type_kind(t, f->type) == TY_FLOAT
                || (type_kind(t, f->type) == TY_VECTOR && type_get(t, f->type)->count <= 4);
            if (!vec_ok || sc != t->t_f32) {
                error_at(c, f->node, DIAG_STAGE_INTERFACE, "the @clip_distance field is f32 or a vector of up to 4 f32, "
                         "found %s", TN(c, f->type, x));
            }
            if (f->interp) error_at(c, f->node, DIAG_STAGE_INTERFACE, "a @clip_distance field takes no @flat or @noperspective");
            continue;
        }
        if (f->io != FIO_NONE) {
            error_at(c, f->node, DIAG_STAGE_INTERFACE, "@target and @depth belong on a fragment stage's outputs, not on %s",
                     TN(c, ty, y));
            continue;
        }
        if (!stage_value_type(c, f->type)) {
            error_at(c, f->node, DIAG_STAGE_INTERFACE, "'%.*s' cannot pass between stages: fields are 32-bit floats or "
                     "integers, alone or in vectors of 2 to 4, found %s", (int)f->name.len, f->name.ptr, TN(c, f->type, x));
        } else if (ty_is_int(t, ty_scalar(t, f->type)) && f->interp != FINTERP_FLAT) {
            error_at(c, f->node, DIAG_STAGE_INTERFACE, "'%.*s' is an integer, so it is not interpolated: mark it @flat",
                     (int)f->name.len, f->name.ptr);
        }
    }
    ctx_leave(c, sv);
    if (positions != 1) {
        error_at(c, at, DIAG_STAGE_INTERFACE, "%s needs exactly one @position f32x4 field, found %u", what, positions);
    }
}

// A fragment stage's outputs: @target(n) colors and at most one @depth.
static void check_targets(Checker *c, TypeId ty, u32 at) {
    Types *t = &c->types;
    char x[96];
    if (type_kind(t, ty) != TY_STRUCT) {
        error_at(c, at, DIAG_STAGE_INTERFACE, "a fragment stage returns a struct of @target(n) fields (and @depth), found %s",
                 TN(c, ty, x));
        return;
    }
    Symbol *s = c->syms[type_get(t, ty)->decl];
    resolve_symbol(c, type_get(t, ty)->decl);
    u32 seen = 0, depths = 0;
    SavedCtx sv = ctx_enter(c, s->module, s->unit);
    for (u32 i = 0; i < s->field_count; i++) {
        Field *f = &s->fields[i];
        if (f->meta) stage_meta_attr(c, f);
        if (f->io == FIO_DEPTH) {
            depths++;
            if (f->type != t->t_f32) error_at(c, f->node, DIAG_STAGE_INTERFACE, "the @depth field is f32, found %s", TN(c, f->type, x));
        } else if (f->io == FIO_TARGET) {
            if (seen & (1u << f->target)) error_at(c, f->node, DIAG_STAGE_INTERFACE, "@target(%u) is written twice", f->target);
            seen |= 1u << f->target;
            if (!stage_value_type(c, f->type)) {
                error_at(c, f->node, DIAG_STAGE_INTERFACE, "a color target is f32, u32 or i32, alone or in a vector of 2 "
                         "to 4, found %s", TN(c, f->type, x));
            }
        } else {
            error_at(c, f->node, DIAG_STAGE_INTERFACE, "'%.*s' needs @target(n) or @depth: a fragment stage's outputs go to "
                     "its pipeline's targets", (int)f->name.len, f->name.ptr);
        }
    }
    ctx_leave(c, sv);
    if (depths > 1) error_at(c, at, DIAG_STAGE_INTERFACE, "a fragment stage writes at most one @depth");
}

static void resolve_fields(Checker *c, Symbol *s, u32 list, bool resources) {
    Types *t = &c->types;
    Ast *ast = cur_ast(c);
    char x[96];
    u32 count = ast_list_count(ast, list);
    s->fields = arena_array(c->arena, Field, count + 1);
    s->field_count = 0;
    for (u32 i = 0; i < count; i++) {
        u32 item = ast_list_items(ast, list)[i];
        u32 fn = unwrap_attrs(ast, item);
        Field *f = &s->fields[s->field_count];
        f->name = node_str(c, fn);
        if (ast->kind[item] == N_ATTRS) field_attrs(c, f, ast->a[item]);
        f->node = fn;
        f->type = resolve_type(c, ast->a[fn]);
        // A struct held by value must be complete first (this finds A { b: B } B { a: A }).
        TypeId held = f->type;
        while (type_kind(t, held) == TY_ARRAY) held = type_get(t, held)->elem;
        TypeKind hk = type_kind(t, held);
        if (hk == TY_STRUCT || hk == TY_RESOURCES || hk == TY_PACKED) resolve_symbol(c, type_get(t, held)->decl);
        if (ast->b[fn]) field_default(c, s, f, ast->b[fn], resources);
        bool underscore = f->name.len == 1 && f->name.ptr[0] == '_';
        if (!underscore) {
            for (u32 j = 0; j < s->field_count; j++) {
                if (str_eq(s->fields[j].name, f->name)) {
                    error_at(c, fn, DIAG_DUPLICATE_DECL, "field '%.*s' is declared twice", (int)f->name.len, f->name.ptr);
                }
            }
        }
        if (resources && !ty_is_error(t, f->type)) {
            TypeKind k = type_kind(t, f->type);
            if (k != TY_SLICE && k != TY_PTR && k != TY_TEXTURE && k != TY_SAMPLER && k != TY_ACCEL) {
                error_at(c, fn, DIAG_TYPE_MISMATCH,
                         "resources fields must be buffers ([]T, *T), textures, samplers or accel, found %s",
                         TN(c, f->type, x));
            }
        }
        s->field_count++;
    }
}

static void resolve_type_decl(Checker *c, Symbol *s) {
    Types *t = &c->types;
    Ast *ast = cur_ast(c);
    char x[96];
    u32 n = s->node;
    switch ((NodeKind)ast->kind[n]) {
    case N_TYPE_ALIAS: s->type = resolve_type(c, ast->a[n]); break;
    case N_STRUCT:    resolve_fields(c, s, ast->a[n], false); break;
    case N_RESOURCES: resolve_fields(c, s, ast->a[n], true); break;
    case N_PACKED_STRUCT: {
        s->backing = resolve_type(c, ast->b[n]);
        resolve_fields(c, s, ast->a[n], false);
        if (ty_is_error(t, s->backing)) break;
        if (!ty_is_int(t, s->backing) || ty_is_signed(t, s->backing)) {
            error_at(c, ast->b[n], DIAG_PACKED_WIDTH, "a packed struct's backing type must be unsigned, found %s",
                     TN(c, s->backing, x));
            break;
        }
        u32 offset = 0;
        bool ok = true;
        for (u32 i = 0; i < s->field_count; i++) {
            Field *f = &s->fields[i];
            if (ty_is_error(t, f->type)) { ok = false; continue; }
            u32 w = type_bit_width(c, f->type);
            TypeKind k = type_kind(t, f->type);
            if (!w || (k != TY_INT && k != TY_BOOL && k != TY_ENUM && k != TY_PACKED)) {
                error_at(c, f->node, DIAG_PACKED_WIDTH,
                         "packed struct fields must be integers, bools, enums or packed structs, found %s",
                         TN(c, f->type, x));
                ok = false;
                continue;
            }
            f->bit_offset = offset;
            offset += w;
        }
        u32 want = ty_bits(t, s->backing);
        if (ok && offset != want) {
            error_at(c, n, DIAG_PACKED_WIDTH,
                     "packed struct field widths add up to %u bits, but the backing type %s has %u; "
                     "fix a width or add a padding field '_: u%u'",
                     offset, TN(c, s->backing, x), want, offset < want ? want - offset : 0);
        }
    } break;
    case N_UNION: {
        if (type_kind(t, s->type) == TY_ENUM) {   // the union's tag enum: what the union says
            resolve_symbol(c, s->link_sym);
            Symbol *us = c->syms[s->link_sym];
            s->backing = us->backing;
            s->values = us->values;
            s->value_count = us->value_count;
            break;
        }
        u32 list = ast->a[n];
        u32 count = ast_list_count(ast, list);
        if (ast->b[n]) {
            s->backing = resolve_type(c, ast->b[n]);
            if (!ty_is_error(t, s->backing) && (!ty_is_int(t, s->backing) || ty_is_signed(t, s->backing))) {
                error_at(c, ast->b[n], DIAG_ENUM_VALUE, "a union's tag type is an unsigned integer, found %s",
                         TN(c, s->backing, x));
                s->backing = t->t_u8;
            }
        } else {
            s->backing = count > 256 ? type_int(t, 16, false) : t->t_u8;
        }
        u32 tag_bits = ty_is_error(t, s->backing) ? 64 : ty_bits(t, s->backing);
        if (count && tag_bits < 32 && (count - 1) >= (1u << tag_bits)) {
            error_at(c, n, DIAG_ENUM_VALUE, "%u variants do not fit in the tag type %s", count, TN(c, s->backing, x));
        }
        s->fields = arena_array(c->arena, Field, count + 1);
        s->values = arena_array(c->arena, EnumValue, count + 1);
        s->field_count = s->value_count = 0;
        for (u32 i = 0; i < count; i++) {
            u32 item = ast_list_items(ast, list)[i];
            u32 fn = unwrap_attrs(ast, item);
            Field *f = &s->fields[s->field_count];
            f->name = node_str(c, fn);
            f->node = fn;
            f->type = ast->a[fn] ? resolve_type(c, ast->a[fn]) : t->t_void;
            if (ast->kind[item] == N_ATTRS) field_attrs(c, f, ast->a[item]);
            TypeKind pk = type_kind(t, f->type);
            if (pk == TY_STRUCT || pk == TY_UNION || pk == TY_PACKED) resolve_symbol(c, type_get(t, f->type)->decl);
            for (u32 j = 0; j < s->field_count; j++) {
                if (str_eq(s->fields[j].name, f->name)) {
                    error_at(c, fn, DIAG_DUPLICATE_DECL, "variant '%.*s' is declared twice", (int)f->name.len, f->name.ptr);
                }
            }
            s->values[s->value_count++] = (EnumValue){ .name = f->name, .value = i };
            s->field_count++;
        }
    } break;
    case N_ENUM: {
        s->backing = resolve_type(c, ast->a[n]);
        if (ty_is_error(t, s->backing)) break;
        if (!ty_is_int(t, s->backing)) {
            error_at(c, ast->a[n], DIAG_ENUM_VALUE, "an enum's backing type must be an integer, found %s",
                     TN(c, s->backing, x));
            break;
        }
        u32 list = ast->b[n];
        u32 count = ast_list_count(ast, list);
        s->values = arena_array(c->arena, EnumValue, count + 1);
        s->value_count = 0;
        i64 next = 0;
        for (u32 i = 0; i < count; i++) {
            u32 vn = ast_list_items(ast, list)[i];
            EnumValue *ev = &s->values[s->value_count];
            ev->name = node_str(c, vn);
            if (ast->a[vn]) {
                Val v = comptime_value(c, coerce(c, check_value(c, ast->a[vn], s->backing), s->backing, ast->a[vn]));
                if (!(v.flags & VF_CONST) || v.cv.kind != CV_INT) {
                    if (!v_err(c, v)) error_at(c, ast->a[vn], DIAG_NOT_CONST, "enum values must be compile-time constants");
                } else {
                    next = v.cv.i;
                }
            }
            ConstVal cv = { .kind = CV_INT, .i = next };
            if (!const_fits(cv, ty_bits(t, s->backing), ty_is_signed(t, s->backing))) {
                error_at(c, vn, DIAG_ENUM_VALUE, "value %lld of '%.*s' does not fit in the backing type %s",
                         (long long)next, (int)ev->name.len, ev->name.ptr, TN(c, s->backing, x));
            }
            for (u32 j = 0; j < s->value_count; j++) {
                if (str_eq(s->values[j].name, ev->name)) {
                    error_at(c, vn, DIAG_DUPLICATE_DECL, "enum value '%.*s' is declared twice", (int)ev->name.len, ev->name.ptr);
                }
            }
            ev->value = next++;
            s->value_count++;
        }
    } break;
    default:
        break;
    }
}

static void resolve_symbol(Checker *c, u32 sym) {
    Symbol *s = c->syms[sym];
    if (s->state == RES_DONE) return;
    if (s->state == RES_ACTIVE) {
        SavedCtx saved = ctx_enter(c, s->module, s->unit);
        error_at(c, s->node, DIAG_RECURSIVE_DEF, "'%.*s' is defined in terms of itself", (int)s->name.len, s->name.ptr);
        ctx_leave(c, saved);
        if (s->kind == SYM_CONST || s->kind == SYM_GLOBAL || !s->type) s->type = c->types.t_error;
        return;
    }
    s->state = RES_ACTIVE;
    SavedCtx saved = ctx_enter(c, s->module, s->unit);
    Types *t = &c->types;
    Ast *ast = cur_ast(c);
    u32 n = s->node;
    switch ((SymKind)s->kind) {
    case SYM_CONST: {
        TypeId declared = ast->a[n] ? resolve_type(c, ast->a[n]) : 0;
        Val v = check_value(c, ast->b[n], declared);
        v = declared ? coerce(c, v, declared, ast->b[n]) : default_type(c, v, ast->b[n]);
        s->type = v.type;
        v = comptime_value(c, v);
        TypeKind vk = type_kind(t, v.type);
        if (v.flags & VF_CONST) {
            s->value = v.cv;
        } else if (v_err(c, v) || ty_is_error(t, v.type)) {
            // already reported
        } else if (vk == TY_INT || vk == TY_BOOL || vk == TY_ENUM) {
            error_at(c, ast->b[n], DIAG_NOT_CONST, "the value of a const must be known at compile time");
        } else {
            // Not a number: computed now all the same, and kept as bytes.
            u64 size = type_size(c, v.type);
            u8 *bytes = arena_push(c->arena, size + 1, 16);   // (every interpreter reads it in place)
            if (comptime_eval(c, ast->b[n], v.type, bytes)) s->const_bytes = bytes;
        }
    } break;
    case SYM_GLOBAL: {
        TypeId declared = ast->a[n] ? resolve_type(c, ast->a[n]) : 0;
        if (!ast->b[n]) {
            error_at(c, n, DIAG_UNINITIALIZED, "a module variable must be initialized");
            s->type = declared ? declared : t->t_error;
            break;
        }
        Val v = check_value(c, ast->b[n], declared);
        v = declared ? coerce(c, v, declared, ast->b[n]) : default_type(c, v, ast->b[n]);
        s->type = v.type;
    } break;
    case SYM_FN: {
        FnExtra fe = ast_fn(ast, n);
        u32 count = ast_list_count(ast, fe.params);
        bool generic = false;
        for (u32 i = 0; i < count; i++) {
            if (ast->flags[unwrap_attrs(ast, ast_list_items(ast, fe.params)[i])] & NF_COMPTIME) generic = true;
        }
        if (s->fn_kind == FK_KERNEL) resolve_kernel_attrs(c, s);
        if (s->builtin) break;
        if (generic) {
            // The header: names and comptime flags only; types are resolved per instance.
            s->is_generic = true;
            s->sig.params = arena_array(c->arena, Param, count + 1);
            s->sig.param_count = count;
            for (u32 i = 0; i < count; i++) {
                u32 pn = unwrap_attrs(ast, ast_list_items(ast, fe.params)[i]);
                Param *p = &s->sig.params[i];
                p->name = node_str(c, pn);
                p->node = pn;
                p->comptime = (ast->flags[pn] & NF_COMPTIME) != 0;
                p->is_type = p->comptime && ast->kind[ast->a[pn]] == N_TYPE_TYPE;
                p->type = p->is_type ? t->t_type : (p->comptime ? resolve_type(c, ast->a[pn]) : 0);
            }
        } else {
            ctx_leave(c, saved);
            resolve_fn_sig(c, sym, NULL, 0, &s->sig);
            s->state = RES_DONE;
            return;
        }
    } break;
    case SYM_TYPE:
        resolve_type_decl(c, s);
        break;
    default:
        break;
    }
    ctx_leave(c, saved);
    s->state = RES_DONE;
}

// ---------------------------------------------------------------------------
// Statements

static void loop_enter(Checker *c, bool is_foreach) {
    FnCtx *f = c->fn;
    if (f->loop_depth < ARRAY_COUNT(f->loop_lanes_off)) {
        f->loop_lanes_off[f->loop_depth] = false;
        f->loop_is_foreach[f->loop_depth] = is_foreach;
    }
    f->loop_depth++;
}

static void loop_leave(Checker *c) { c->fn->loop_depth--; }

static void declare_local(Checker *c, u32 node, Str name, u8 kind, TypeId type, Val init, u8 qual, bool mutable_) {
    Local l = { .name = name, .type = type, .node = node, .kind = kind, .mutable_ = mutable_ };
    if (qual && !in_spmd(c)) {
        if (qual == 2) {
            error_at(c, node, DIAG_VARYING_OUTSIDE, "'varying' locals need SPMD code (an spmd fn or kernel)");
        }
        qual = 0;
    }
    if (qual) {
        l.explicit_q = 1;
        l.varying = qual == 2;
        if (qual == 1 && init.varying) {
            error_at(c, node, DIAG_VARYING_TO_UNIFORM, "'%.*s' is declared uniform, but its initial value is varying",
                     (int)name.len, name.ptr);
        }
    } else if (in_spmd(c)) {
        l.varying = init.varying || unit_varying(c)[node];
    }
    if (!mutable_ && kind == LK_LET) {
        if (init.varying == l.varying) l.pattern = init.pattern;
        if (init.flags & VF_CONST) l.value = init.cv;
    }
    push_local(c, l, node);
}

static void assign_to(Checker *c, Val lhs, Val rhs, u32 lhs_node) {
    if (v_err(c, lhs) || v_err(c, rhs)) return;
    if (!(lhs.flags & VF_LVALUE)) {
        error_at(c, lhs_node, DIAG_NOT_ASSIGNABLE, "%s", lhs.flags & VF_CONST_DATA ? "a constant cannot be changed"
                 : "cannot assign to this expression");
        return;
    }
    if (lhs.flags & VF_CONST_MEM) {
        error_at(c, lhs_node, DIAG_CONST_MEMORY, "cannot write through a read-only ([]const or *const) slice or pointer");
        return;
    }
    if (!(lhs.flags & VF_MUTABLE)) {
        if (lhs.local) {
            Local *l = &c->locals[lhs.local - 1];
            error_at(c, lhs_node, DIAG_IMMUTABLE, "'%.*s' is %s; declare it with 'var' to change it", (int)l->name.len,
                     l->name.ptr, l->kind == LK_PARAM ? "a parameter" : l->kind == LK_LOOP ? "a loop variable" : "a 'let'");
        } else {
            error_at(c, lhs_node, DIAG_IMMUTABLE, "this value cannot be assigned");
        }
        return;
    }
    if (!in_spmd(c)) return;
    if (lhs.local) {
        Local *l = &c->locals[lhs.local - 1];
        bool needs_varying = rhs.varying || in_vcf(c) || (lhs.varying && !l->varying);
        if (needs_varying && !l->varying) {
            if (l->explicit_q) {
                if (rhs.varying) {
                    error_at(c, lhs_node, DIAG_VARYING_TO_UNIFORM, "'%.*s' is declared uniform, but this value is varying",
                             (int)l->name.len, l->name.ptr);
                } else {
                    error_at(c, lhs_node, DIAG_UNIFORM_UNDER_VCF,
                             "'%.*s' is declared uniform, but it is assigned under varying control flow, where lanes may "
                             "disagree; make it varying or test with if (any(...))", (int)l->name.len, l->name.ptr);
                }
            } else {
                unit_varying(c)[l->node] = 1;
                ninfo(c, l->node)->varying = 1;
                l->varying = 1;
                c->fn->changed = true;
            }
        }
    } else if ((lhs.flags & VF_MEMORY) && !lhs.varying && rhs.varying) {
        error_at(c, lhs_node, DIAG_VARYING_TO_UNIFORM,
                 "storing a varying value to a single address: every lane would write the same location; "
                 "index it per lane, or reduce the value first");
    }
}

static TypeId check_range(Checker *c, u32 range, bool *varying) {
    Types *t = &c->types;
    Ast *ast = cur_ast(c);
    char x[96];
    Val lo = check_value(c, ast->a[range], 0);
    Val hi = check_value(c, ast->b[range], 0);
    *varying = lo.varying || hi.varying;
    TypeId ty = unify(c, &lo, &hi, range, false);
    if (ty_is_error(t, ty)) return ty;
    if (ty_is_untyped(t, ty)) ty = default_type(c, v_rvalue(ty, false), range).type;
    if (!ty_is_int(t, ty)) {
        error_at(c, range, DIAG_TYPE_MISMATCH, "range bounds must be integers, found %s", TN(c, ty, x));
        return t->t_error;
    }
    return ty;
}

static void check_condition(Checker *c, u32 n, Val *out) {
    char x[96];
    Val v = check_value(c, n, c->types.t_bool);
    if (!v_err(c, v) && v.type != c->types.t_bool) {
        error_at(c, n, DIAG_CONDITION_NOT_BOOL, "a condition must be a bool, found %s%s", TN(c, v.type, x),
                 type_kind(&c->types, v.type) == TY_VECTOR ? " (combine its elements: v.x && v.y; or choose per element with select)" : "");
    }
    *out = v;
}

enum { SWITCH_EXHAUSTIVE = 1 };   // NodeInfo.ref2 of a switch: it has a case for every enum value

static bool always_returns(Checker *c, u32 n) {
    Ast *ast = cur_ast(c);
    if (!n) return false;
    switch ((NodeKind)ast->kind[n]) {
    case N_RETURN: return true;
    case N_ATTRS:  return always_returns(c, ast->b[n]);
    case N_BLOCK: {
        u32 count = ast_list_count(ast, ast->a[n]);
        for (u32 i = 0; i < count; i++) if (always_returns(c, ast_list_items(ast, ast->a[n])[i])) return true;
        return false;
    }
    case N_IF:
        if (ast->flags[n] & NF_COMPTIME) {   // the side that was compiled
            u32 side = ninfo(c, n)->ref;
            return side == 1 ? always_returns(c, ast->b[n]) : side == 2 && always_returns(c, ast->c[n]);
        }
        return ast->c[n] && always_returns(c, ast->b[n]) && always_returns(c, ast->c[n]);
    case N_FOR: {
        if (!(ast->flags[n] & NF_COMPTIME) || !ninfo(c, n)->ref2) return false;
        Unrolled *u = &c->unrolled[ninfo(c, n)->ref2 - 1];
        for (u32 k = 0; k < ninfo(c, n)->ref && k < u->count; k++) if (always_returns(c, u->bodies[k])) return true;
        return false;
    }
    case N_SWITCH: {
        u32 cases = ast->b[n];
        u32 count = ast_list_count(ast, cases);
        bool has_default = false;
        for (u32 i = 0; i < count; i++) {
            u32 cs = ast_list_items(ast, cases)[i];
            if (ast->flags[cs] & NF_DEFAULT) has_default = true;
            if (!always_returns(c, ast->b[cs])) return false;
        }
        // An enum switch with a case for every value needs no default (check_switch).
        return (has_default || ninfo(c, n)->ref2 == SWITCH_EXHAUSTIVE) && count > 0;
    }
    default: return false;
    }
}

// A case value of a union switch: .v, U.v, or either with a capture, .v(x).
// Returns the variant index (-1: reported), and the capture's name node in *cap.
static i64 union_case(Checker *c, u32 e, TypeId ut, Symbol *us, u32 *cap) {
    Ast *ast = cur_ast(c);
    char x[96];
    *cap = 0;
    u32 vn = e;
    if (ast->kind[e] == N_CALL) {
        vn = ast->a[e];
        u32 args = ast->b[e];
        u32 an = ast_list_count(ast, args);
        u32 arg = an ? ast_list_items(ast, args)[0] : 0;
        if (an != 1 || ast->kind[arg] != N_IDENT) {
            error_at(c, e, DIAG_TYPE_MISMATCH, "a case takes the variant's payload as one name: case .variant(name):");
            return -1;
        }
        *cap = arg;
    }
    if (ast->kind[vn] == N_FIELD) {
        Val b = check_expr(c, ast->a[vn], 0);
        if (v_err(c, b)) return -1;
        if (!(b.flags & VF_TYPE) || b.type != ut) {
            error_at(c, vn, DIAG_TYPE_MISMATCH, "a case of a switch on %s is one of its variants: .variant or %s.variant",
                     TN(c, ut, x), TN(c, ut, x));
            return -1;
        }
    } else if (ast->kind[vn] != N_ENUM_LIT) {
        error_at(c, vn, DIAG_TYPE_MISMATCH, "a case of a switch on %s is one of its variants: .variant or %s.variant",
                 TN(c, ut, x), TN(c, ut, x));
        return -1;
    }
    Str name = node_str(c, vn);
    i64 f = find_field(us, name);
    if (f < 0) error_at(c, vn, DIAG_NO_ENUM_MEMBER, "%s has no variant '%.*s'", TN(c, ut, x), (int)name.len, name.ptr);
    return f;
}

// switch on a tagged union, or on a pointer to one: each case names
// variants, and a case of one variant may capture its payload, by value, or
// as a pointer into the union when the switch is on a pointer.
static void check_union_switch(Checker *c, u32 n, Val v) {
    Types *t = &c->types;
    Ast *ast = cur_ast(c);
    char x[96];
    bool by_ptr = type_kind(t, v.type) == TY_PTR;
    bool const_ptr = by_ptr && (type_get(t, v.type)->flags & TF_CONST);
    TypeId ut = by_ptr ? type_get(t, v.type)->elem : v.type;
    u32 decl = type_get(t, ut)->decl;
    resolve_symbol(c, decl);
    Symbol *us = c->syms[decl];
    if (v.varying) error_at(c, ast->a[n], DIAG_VARYING_TO_UNIFORM, "a tagged union cannot be varying yet");
    bool seen[1024] = {0};
    bool has_default = false;
    u32 cases = ast->b[n];
    u32 count = ast_list_count(ast, cases);
    for (u32 i = 0; i < count; i++) {
        u32 cs = ast_list_items(ast, cases)[i];
        if (ast->flags[cs] & NF_DEFAULT) has_default = true;
        u32 vals = ast->a[cs];
        u32 nv = ast_list_count(ast, vals);
        u32 capture = 0;
        i64 captured = -1;
        for (u32 j = 0; j < nv; j++) {
            u32 e = ast_list_items(ast, vals)[j];
            u32 cap;
            i64 f = union_case(c, e, ut, us, &cap);
            ninfo(c, e)->ref = f < 0 ? UINT32_MAX : (u32)f;
            ninfo(c, e)->ref2 = cap;
            if (f < 0) continue;
            if (f < 1024 && seen[f]) error_at(c, e, DIAG_SWITCH_DUPLICATE, "this variant appears twice");
            if (f < 1024) seen[f] = true;
            if (!cap) continue;
            if (nv > 1) {
                error_at(c, cap, DIAG_TYPE_MISMATCH, "a case that takes a payload names one variant");
            } else if (us->fields[f].type == t->t_void) {
                error_at(c, cap, DIAG_TYPE_MISMATCH, "variant '%.*s' carries nothing to take",
                         (int)us->fields[f].name.len, us->fields[f].name.ptr);
            } else {
                capture = cap;
                captured = f;
            }
        }
        u32 mark = c->local_count;
        if (capture) {
            TypeId pt = us->fields[captured].type;
            if (by_ptr) pt = type_ptr(t, pt, const_ptr);
            declare_local(c, capture, node_str(c, capture), LK_LET, pt, v_rvalue(pt, false), 0, false);
        }
        check_block(c, ast->b[cs]);
        c->local_count = mark;
    }
    ninfo(c, n)->ref2 = 0;
    if (has_default) return;
    for (u32 f = 0; f < us->field_count; f++) {
        if (f < 1024 && !seen[f]) {
            error_at(c, n, DIAG_SWITCH_EXHAUSTIVE, "switch does not handle %s.%.*s; add the case or a default",
                     TN(c, ut, x), (int)us->fields[f].name.len, us->fields[f].name.ptr);
            return;
        }
    }
    ninfo(c, n)->ref2 = SWITCH_EXHAUSTIVE;
}

static void check_switch(Checker *c, u32 n) {
    Types *t = &c->types;
    Ast *ast = cur_ast(c);
    char x[96];
    Val v = check_value(c, ast->a[n], 0);
    v = default_type(c, v, ast->a[n]);
    {
        TypeId ut = v.type;
        if (!v_err(c, v) && type_kind(t, ut) == TY_PTR) ut = type_get(t, ut)->elem;
        if (!v_err(c, v) && type_kind(t, ut) == TY_UNION) {
            check_union_switch(c, n, v);
            return;
        }
    }
    bool ok_type = !v_err(c, v) && (ty_is_int(t, v.type) || type_kind(t, v.type) == TY_ENUM);
    if (!v_err(c, v) && !ok_type) {
        error_at(c, ast->a[n], DIAG_TYPE_MISMATCH, "switch needs an integer or enum, found %s", TN(c, v.type, x));
    }
    if (v.varying) c->fn->vcf++;
    i64 seen[512];
    u32 nseen = 0;
    bool has_default = false;
    u32 cases = ast->b[n];
    u32 count = ast_list_count(ast, cases);
    for (u32 i = 0; i < count; i++) {
        u32 cs = ast_list_items(ast, cases)[i];
        if (ast->flags[cs] & NF_DEFAULT) has_default = true;
        u32 vals = ast->a[cs];
        u32 nv = ast_list_count(ast, vals);
        for (u32 j = 0; j < nv; j++) {
            u32 e = ast_list_items(ast, vals)[j];
            Val cv = check_value(c, e, ok_type ? v.type : 0);
            if (v_err(c, cv) || !ok_type) continue;
            cv = comptime_value(c, coerce(c, cv, v.type, e));
            if (v_err(c, cv)) continue;
            if (!(cv.flags & VF_CONST)) {
                error_at(c, e, DIAG_NOT_CONST, "case values must be compile-time constants");
                continue;
            }
            for (u32 k = 0; k < nseen; k++) {
                if (seen[k] == cv.cv.i) error_at(c, e, DIAG_SWITCH_DUPLICATE, "this case value appears twice");
            }
            if (nseen < ARRAY_COUNT(seen)) seen[nseen++] = cv.cv.i;
        }
        check_block(c, ast->b[cs]);
    }
    ninfo(c, n)->ref2 = 0;
    if (ok_type && !has_default && type_kind(t, v.type) == TY_ENUM) {
        Symbol *es = c->syms[type_get(t, v.type)->decl];
        resolve_symbol(c, type_get(t, v.type)->decl);
        bool all = true;
        for (u32 i = 0; i < es->value_count; i++) {
            bool found = false;
            for (u32 k = 0; k < nseen; k++) if (seen[k] == es->values[i].value) found = true;
            if (!found) {
                error_at(c, n, DIAG_SWITCH_EXHAUSTIVE, "switch does not handle %s.%.*s; add the case or a default",
                         TN(c, v.type, x), (int)es->values[i].name.len, es->values[i].name.ptr);
                all = false;
                break;
            }
        }
        // Every value has a case: when they all return, so does the switch (always_returns).
        if (all) ninfo(c, n)->ref2 = SWITCH_EXHAUSTIVE;
    }
    if (v.varying) c->fn->vcf--;
}

static void check_var_decl(Checker *c, u32 n, bool is_let) {
    Types *t = &c->types;
    Ast *ast = cur_ast(c);
    Str name = node_str(c, n);
    bool shared = (ast->flags[n] & NF_GROUP_SHARED) != 0;
    u8 qual = 0;
    TypeId declared = ast->a[n] ? resolve_type_q(c, ast->a[n], &qual) : 0;
    if (shared) {
        if (!in_kernel(c)) error_at(c, n, DIAG_KERNEL_ONLY, "group_shared variables are only allowed inside kernels");
        if (ast->b[n]) error_at(c, ast->b[n], DIAG_UNINITIALIZED, "group_shared variables cannot have an initializer");
        if (!declared) { error_at(c, n, DIAG_UNINITIALIZED, "a group_shared variable needs a type"); declared = t->t_error; }
        Local l = { .name = name, .type = declared, .node = n, .kind = LK_SHARED, .mutable_ = 1, .explicit_q = 1 };
        push_local(c, l, n);
        return;
    }
    Val init = v_rvalue(declared ? declared : t->t_error, false);
    if (!ast->b[n]) {
        error_at(c, n, DIAG_UNINITIALIZED, "'%.*s' must be initialized; write '= undefined' to leave it uninitialized",
                 (int)name.len, name.ptr);
    } else {
        if (is_let && ast->kind[ast->b[n]] == N_CALL) c->query_init = ast->b[n];   // (check_value refuses ray queries elsewhere)
        init = check_value(c, ast->b[n], declared);
        c->query_init = 0;
        init = declared ? coerce(c, init, declared, ast->b[n]) : default_type(c, init, ast->b[n]);
    }
    declare_local(c, n, name, is_let ? LK_LET : LK_VAR, declared ? declared : init.type, init, qual, !is_let);
}

// The copies of a comptime for's body (an index into c->unrolled).
static u32 unrolled_index(Checker *c, u32 n) {
    for (u32 i = 0; i < c->unrolled_count; i++) {
        Unrolled *u = &c->unrolled[i];
        if (u->mod == c->mod && u->unit == c->unit && u->node == n) return i;
    }
    GROW(c, c->unrolled, c->unrolled_count, c->unrolled_cap);
    c->unrolled[c->unrolled_count] = (Unrolled){ .mod = c->mod, .unit = c->unit, .node = n };
    return c->unrolled_count++;
}

static u32 unrolled_body(Checker *c, u32 index, u32 k, u32 body) {
    while (c->unrolled[index].count <= k) {
        u32 copy = ast_clone(cur_ast(c), body);
        Unrolled *u = &c->unrolled[index];
        GROW(c, u->bodies, u->count, u->cap);
        u->bodies[u->count++] = copy;
    }
    return c->unrolled[index].bodies[k];
}

enum { UNROLL_MAX = 4096 };

// comptime for (i in lo..hi): the body once per value of i, each a copy of its
// own checked with i a constant, so types may differ between iterations
// (meta.field_type(T, i)).
static void check_comptime_for(Checker *c, u32 n) {
    Types *t = &c->types;
    Ast *ast = cur_ast(c);
    FnCtx *f = c->fn;
    ninfo(c, n)->ref = ninfo(c, n)->ref2 = 0;
    u32 range = ast->a[n];
    Val lo = check_value(c, ast->a[range], 0);
    Val hi = check_value(c, ast->b[range], 0);
    TypeId ty = unify(c, &lo, &hi, range, false);
    if (ty_is_error(t, ty)) return;
    if (ty_is_untyped(t, ty)) ty = default_type(c, v_rvalue(ty, false), range).type;
    if (!ty_is_int(t, ty)) { error_at(c, range, DIAG_TYPE_MISMATCH, "range bounds must be integers"); return; }
    lo = comptime_value(c, coerce(c, lo, ty, ast->a[range]));
    hi = comptime_value(c, coerce(c, hi, ty, ast->b[range]));
    i64 step = 1;
    if (ast->c[n]) {
        Val sv = comptime_value(c, coerce(c, check_value(c, ast->c[n], ty), ty, ast->c[n]));
        if (!v_err(c, sv) && (!(sv.flags & VF_CONST) || sv.cv.i <= 0)) {
            error_at(c, ast->c[n], DIAG_NOT_CONST, "a comptime for's step is a positive compile-time constant");
            return;
        }
        step = sv.cv.i;
    }
    if (v_err(c, lo) || v_err(c, hi)) return;
    if (!(lo.flags & VF_CONST) || !(hi.flags & VF_CONST)) {
        error_at(c, range, DIAG_NOT_CONST, "a comptime for's bounds must be compile-time constants, like "
                 "0..meta.field_count(T)");
        return;
    }
    i64 iters = hi.cv.i > lo.cv.i ? (hi.cv.i - lo.cv.i + step - 1) / step : 0;
    if (iters > UNROLL_MAX) {
        error_at(c, range, DIAG_OUT_OF_RANGE, "a comptime for unrolls at most %u iterations, this one %lld",
                 UNROLL_MAX, (long long)iters);
        return;
    }
    u32 index = unrolled_index(c, n);
    u32 floor = f->unroll_floor;
    f->unroll_floor = f->loop_depth;
    u32 diags_from = c->diags->count;
    for (i64 k = 0; k < iters; k++) {
        u32 body = unrolled_body(c, index, (u32)k, ast->b[n]);
        u32 mark = c->local_count;
        Local l = { .name = node_str(c, n), .type = ty, .kind = LK_CONST,
                    .value = (ConstVal){ .kind = CV_INT, .i = lo.cv.i + k * step } };
        push_local(c, l, 0);
        u32 diags_mid = c->diags->count;
        check_block(c, body);
        c->local_count = mark;
        if (k) drop_repeated_diags(c, diags_from, diags_mid);   // a mistake that is the same in every copy: once
    }
    f->unroll_floor = floor;
    ninfo(c, n)->ref = (u32)iters;
    ninfo(c, n)->ref2 = index + 1;
}

// comptime if (cond): cond is a compile-time constant, and only the side it
// picks is checked and compiled, so it may use what only that side's types
// have. NodeInfo.ref: 1 then, 2 else, 0 neither.
static void check_comptime_if(Checker *c, u32 n) {
    Ast *ast = cur_ast(c);
    Val cond = check_value(c, ast->a[n], c->types.t_bool);
    cond = comptime_value(c, coerce(c, cond, c->types.t_bool, ast->a[n]));
    ninfo(c, n)->ref = 0;
    if (v_err(c, cond)) return;
    if (!(cond.flags & VF_CONST)) {
        error_at(c, ast->a[n], DIAG_NOT_CONST, "a comptime if's condition must be known at compile time");
        return;
    }
    if (cond.cv.i) {
        ninfo(c, n)->ref = 1;
        check_block(c, ast->b[n]);
    } else if (ast->c[n]) {
        ninfo(c, n)->ref = 2;
        check_stmt(c, ast->c[n]);
    }
}

static void check_stmt(Checker *c, u32 n) {
    Types *t = &c->types;
    Ast *ast = cur_ast(c);
    char x[96];
    FnCtx *f = c->fn;
    switch ((NodeKind)ast->kind[n]) {
    case N_ERROR:
        break;
    case N_ATTRS:
        check_stmt(c, ast->b[n]);
        break;
    case N_BLOCK:
        check_block(c, n);
        break;
    case N_LET:
        check_var_decl(c, n, true);
        break;
    case N_VAR:
        check_var_decl(c, n, false);
        break;
    case N_CONST: {
        Str name = node_str(c, n);
        TypeId declared = ast->a[n] ? resolve_type(c, ast->a[n]) : 0;
        Val v = check_value(c, ast->b[n], declared);
        v = declared ? coerce(c, v, declared, ast->b[n]) : default_type(c, v, ast->b[n]);
        v = comptime_value(c, v);
        TypeKind vk = type_kind(&c->types, v.type);
        if (!v_err(c, v) && !(v.flags & VF_CONST) && (vk == TY_INT || vk == TY_BOOL || vk == TY_ENUM)) {
            error_at(c, ast->b[n], DIAG_NOT_CONST, "the value of a const must be known at compile time");
        } else if (!v_err(c, v) && !(v.flags & VF_CONST)) {
            // Not a number: checked by evaluating it; uses compute it like a let.
            u64 size = type_size(c, v.type);
            u8 *bytes = arena_array(c->arena, u8, size + 1);
            comptime_eval(c, ast->b[n], v.type, bytes);
        }
        Local l = { .name = name, .type = v.type, .node = n, .kind = LK_CONST, .value = v.cv };
        push_local(c, l, n);
    } break;
    case N_LET_TUPLE: {
        Val v = check_value(c, ast->b[n], 0);
        u32 names = ast->a[n];
        u32 count = ast_list_count(ast, names);
        if (!v_err(c, v) && (type_kind(t, v.type) != TY_TUPLE || type_tuple_count(t, v.type) != count)) {
            error_at(c, ast->b[n], DIAG_TYPE_MISMATCH, "cannot destructure %s into %u names", TN(c, v.type, x), count);
            v = v_error(c);
        }
        for (u32 i = 0; i < count; i++) {
            u32 nn = ast_list_items(ast, names)[i];
            TypeId et = v_err(c, v) ? t->t_error : type_tuple_elem(t, v.type, i);
            bool mut = (ast->flags[n] & NF_MUTABLE) != 0;
            declare_local(c, nn, node_str(c, nn), mut ? LK_VAR : LK_LET, et, v_rvalue(et, v.varying), 0, mut);
        }
    } break;
    case N_ASSIGN: {
        Val lhs = check_expr(c, ast->a[n], 0);
        TokenKind op = (TokenKind)cur_unit(c)->toks.kind[ast->token[n]];
        Val rhs;
        if (op == TOK_EQ) {
            rhs = check_value(c, ast->b[n], v_err(c, lhs) ? 0 : lhs.type);
            if (!v_err(c, lhs)) rhs = coerce(c, rhs, lhs.type, ast->b[n]);
        } else {
            static const struct { TokenKind assign, op; } map[] = {
                { TOK_PLUS_EQ, TOK_PLUS }, { TOK_MINUS_EQ, TOK_MINUS }, { TOK_STAR_EQ, TOK_STAR },
                { TOK_SLASH_EQ, TOK_SLASH }, { TOK_PERCENT_EQ, TOK_PERCENT }, { TOK_AMP_EQ, TOK_AMP },
                { TOK_PIPE_EQ, TOK_PIPE }, { TOK_CARET_EQ, TOK_CARET }, { TOK_LSHIFT_EQ, TOK_LSHIFT },
                { TOK_RSHIFT_EQ, TOK_RSHIFT },
            };
            TokenKind bin = TOK_PLUS;
            for (u32 i = 0; i < ARRAY_COUNT(map); i++) if (map[i].assign == op) bin = map[i].op;
            Val r = check_value(c, ast->b[n], v_err(c, lhs) ? 0 : lhs.type);
            Val l = lhs;
            l.node = 0;   // the left side keeps its type: recording a widening on it would be wrong
            l.flags &= (u16)~(VF_LVALUE | VF_MUTABLE | VF_MEMORY | VF_BITS | VF_BITFIELD | VF_CONST_MEM);
            rhs = check_binary_vals(c, bin, l, r, n, lhs.type);
            if (!v_err(c, lhs) && !v_err(c, rhs)) rhs = coerce(c, rhs, lhs.type, ast->b[n]);
            rhs.varying = r.varying;
        }
        assign_to(c, lhs, rhs, ast->a[n]);
    } break;
    case N_EXPR_STMT: {
        u32 e = ast->a[n];
        Val v = check_expr(c, e, 0);
        if (!v_err(c, v) && ast->kind[e] != N_CALL) {
            error_at(c, e, DIAG_UNUSED_RESULT, "this expression's value is unused");
        }
    } break;
    case N_IF: {
        if (ast->flags[n] & NF_COMPTIME) { check_comptime_if(c, n); break; }
        Val cond;
        check_condition(c, ast->a[n], &cond);
        if (cond.varying) f->vcf++;
        check_block(c, ast->b[n]);
        if (ast->c[n]) check_stmt(c, ast->c[n]);
        if (cond.varying) f->vcf--;
    } break;
    case N_WHILE: {
        Val cond;
        check_condition(c, ast->a[n], &cond);
        if (cond.varying) f->vcf++;
        loop_enter(c, false);
        check_block(c, ast->b[n]);
        loop_leave(c);
        if (cond.varying) f->vcf--;
    } break;
    case N_FOR: {
        if (ast->flags[n] & NF_COMPTIME) { check_comptime_for(c, n); break; }
        bool varying;
        TypeId ty = check_range(c, ast->a[n], &varying);
        if (ast->c[n]) {
            Val step = check_value(c, ast->c[n], ty);
            step = coerce(c, step, ty, ast->c[n]);
            varying |= step.varying;
        }
        u32 mark = c->local_count;
        declare_local(c, n, node_str(c, n), LK_LOOP, ty, v_rvalue(ty, varying), 0, false);
        if (varying) f->vcf++;
        loop_enter(c, false);
        check_block(c, ast->b[n]);
        loop_leave(c);
        if (varying) f->vcf--;
        c->local_count = mark;
    } break;
    case N_FOREACH: {
        if (!in_spmd(c)) {
            error_at(c, n, DIAG_VARYING_OUTSIDE, "foreach is only available in SPMD code; use for in a fn");
        } else if (in_stage(c)) {
            error_at(c, n, DIAG_NOT_IN_STAGE, "foreach splits work across a gang, and a stage's gang size is not fixed; "
                     "use for");
        }
        u32 mark = c->local_count;
        u32 dims = ast->a[n];
        u32 count = ast_list_count(ast, dims);
        for (u32 i = 0; i < count; i++) {
            u32 d = ast_list_items(ast, dims)[i];
            bool varying;
            TypeId ty = check_range(c, ast->a[d], &varying);
            if (varying) {
                error_at(c, ast->a[d], DIAG_VARYING_TO_UNIFORM, "foreach bounds must be uniform");
            }
            Local l = { .name = node_str(c, d), .type = ty, .node = d, .kind = LK_LOOP, .varying = in_spmd(c),
                        .explicit_q = 1, .pattern = (u8)(i == 0 ? PAT_LINEAR : PAT_NONE) };
            push_local(c, l, d);
        }
        loop_enter(c, true);
        check_block(c, ast->b[n]);
        loop_leave(c);
        c->local_count = mark;
    } break;
    case N_SWITCH:
        check_switch(c, n);
        break;
    case N_RETURN: {
        u32 e = ast->a[n];
        if (!f->ret || f->ret == t->t_void) {
            if (e) {
                check_expr(c, e, 0);
                error_at(c, e, DIAG_TYPE_MISMATCH, "this function returns nothing, so 'return' takes no value");
            }
        } else if (!e) {
            error_at(c, n, DIAG_TYPE_MISMATCH, "this function returns %s; 'return' needs a value", TN(c, f->ret, x));
        } else {
            Val v = check_value(c, e, f->ret);
            v = coerce(c, v, f->ret, e);
            if (in_spmd(c) && !f->ret_varying && !v_err(c, v)) {
                if (v.varying) {
                    error_at(c, e, DIAG_VARYING_TO_UNIFORM, "the return type is uniform, but this value is varying");
                } else if (in_vcf(c) && f->kind == FK_SPMD) {
                    error_at(c, n, DIAG_UNIFORM_UNDER_VCF,
                             "returning a uniform value under varying control flow: lanes could return at different "
                             "times; make the return type varying or branch with if (any(...))");
                }
            }
        }
        if (in_vcf(c)) f->lanes_off = true;
    } break;
    case N_DISCARD:
        if (!c->fn || c->fn->kind != FK_FRAGMENT) {
            error_at(c, n, DIAG_STAGE_ONLY, "discard is only available in a fragment stage");
        }
        if (in_vcf(c)) f->lanes_off = true;
        break;
    case N_BREAK: case N_CONTINUE: {
        bool is_break = ast->kind[n] == N_BREAK;
        if (!f->loop_depth) {
            error_at(c, n, DIAG_NOT_IN_LOOP, "'%s' is only allowed inside a loop", is_break ? "break" : "continue");
            break;
        }
        if (f->loop_depth <= f->unroll_floor) {
            error_at(c, n, DIAG_NOT_IN_LOOP, "'%s' cannot leave a comptime for: it is unrolled at compile time, so "
                     "skip an iteration with comptime if", is_break ? "break" : "continue");
            break;
        }
        u32 d = f->loop_depth - 1;
        if (is_break && d < ARRAY_COUNT(f->loop_is_foreach) && f->loop_is_foreach[d]) {
            error_at(c, n, DIAG_BREAK_IN_FOREACH, "'break' is not allowed in foreach (every lane runs every "
                     "iteration); use continue, or a for loop with a uniform condition");
            break;
        }
        if (in_vcf(c) && d < ARRAY_COUNT(f->loop_lanes_off)) f->loop_lanes_off[d] = true;
    } break;
    case N_DEFER:
        check_stmt(c, ast->a[n]);
        break;
    default:
        error_at(c, n, DIAG_TYPE_MISMATCH, "expected a statement");
        break;
    }
}

static void check_block(Checker *c, u32 n) {
    Ast *ast = cur_ast(c);
    if (!n || ast->kind[n] != N_BLOCK) {
        if (n) check_stmt(c, n);
        return;
    }
    u32 mark = c->local_count;
    u32 list = ast->a[n];
    u32 count = ast_list_count(ast, list);
    for (u32 i = 0; i < count; i++) check_stmt(c, ast_list_items(ast, list)[i]);
    c->local_count = mark;
}

// ---------------------------------------------------------------------------
// Function bodies

// Checks a function body once. `lower` asks for IR as well, which
// compile-time evaluation needs before the body's turn comes; a body that was
// already checked without lowering is checked again for it (its diagnostics
// were already reported, so the repeat ones are dropped).
static void check_fn_body(Checker *c, u32 sym, u32 instance, bool lower) {
    Symbol *s = c->syms[sym];
    Instance *inst = instance ? c->instances[instance - 1] : NULL;
    FnSig sig = inst ? inst->sig : s->sig;
    u8 *state = inst ? &inst->body_state : &s->body_state;
    lower = (lower || c->lower_all) && c->ir;
    if (*state == BODY_ACTIVE) return;
    bool again = *state == BODY_DONE;
    if (again && (!lower || ir_fn_built(c, sym, instance))) return;

    SavedCtx saved = ctx_enter(c, s->module, s->unit);
    Ast *ast = cur_ast(c);
    u32 body = s->kind == SYM_TEST ? ast->a[s->node] : ast_fn(ast, s->node).body;
    if (!body) { ctx_leave(c, saved); return; }

    *state = BODY_ACTIVE;
    s->active_bodies++;
    u32 errors_before = c->diags->error_count;
    FnCtx fc;
    c->fn = &fc;
    u32 own_errors = 0;
    for (u32 iter = 0; iter < 64; iter++) {
        u32 diag_mark = c->diags->count;
        memset(&fc, 0, sizeof fc);
        fc.id = ++c->next_body_id;
        fc.sym = sym;
        fc.instance = instance;
        fc.kind = s->kind == SYM_TEST ? FK_FN : s->fn_kind;
        fc.is_test = s->kind == SYM_TEST;
        fc.grid_dims = s->grid_dims;
        fc.ret = sig.ret;
        fc.ret_varying = sig.ret_varying;
        c->local_count = c->scope_base;

        if (inst) push_bindings(c, inst->bindings, inst->binding_count);
        for (u32 i = 0; i < sig.param_count; i++) {
            Param *p = &sig.params[i];
            if (p->comptime) continue;
            Local l = { .name = p->name, .type = p->type, .node = p->node, .kind = LK_PARAM,
                        .varying = p->varying, .explicit_q = 1 };
            push_local(c, l, p->node);
        }
        check_block(c, body);

        if (sig.ret && sig.ret != c->types.t_void && !always_returns(c, body)) {
            error_at(c, s->node, DIAG_MISSING_RETURN, "'%.*s' can reach its end without returning a value",
                     (int)s->name.len, s->name.ptr);
        }
        own_errors = count_errors_of(c, diag_mark, fc.id);
        // Run the body again when uniformity inference made a local varying
        // (diagnostics from this pass may be wrong), or when checking another
        // instance of this function for compile-time evaluation overwrote
        // this body's node info.
        bool redo = fc.changed || s->clobbered;
        s->clobbered = false;
        if (!redo) {
            if (again) drop_diags_of(c, diag_mark, fc.id);   // already reported the first time
            break;
        }
        drop_diags_of(c, diag_mark, fc.id);
    }
    s->active_bodies--;
    *state = BODY_DONE;
    // Lower now, while the per-node results describe this body (and, for a
    // generic function, this instance).
    bool clean = c->lower_all ? c->diags->error_count == errors_before && !own_errors : !own_errors;
    if (lower && clean) {
        c->fn = NULL;
        u64 _tl0 = time_now_ns();
        lower_function(c, c->ir, sym, instance, s->kind == SYM_TEST ? NULL : &sig, body);
        g_time_lower += time_now_ns() - _tl0;
        if (c->lowered) c->lowered(c->lowered_ctx, c, ir_fn_for(c, c->ir, sym, instance));
    }
    ctx_leave(c, saved);
}

// ---------------------------------------------------------------------------
// Program

// SPMD code cannot recurse: its stack size must be known statically. Finds
// every cycle in the call graph with Tarjan's strongly connected components,
// in time linear in the number of functions and calls.
static void check_recursion(Checker *c) {
    u32 n = c->sym_count, ne = c->edge_count / 2;
    if (!ne) return;
    u32 *start = arena_array(c->arena, u32, n + 2);       // CSR adjacency
    u32 *adj = arena_array(c->arena, u32, ne + 1);
    for (u32 e = 0; e < ne; e++) start[c->edges[2 * e] + 1]++;
    for (u32 v = 0; v < n; v++) start[v + 1] += start[v];
    u32 *fill = arena_array(c->arena, u32, n + 1);
    memcpy(fill, start, sizeof(u32) * n);
    bool *self_loop = arena_array(c->arena, bool, n + 1);
    for (u32 e = 0; e < ne; e++) {
        u32 from = c->edges[2 * e], to = c->edges[2 * e + 1];
        adj[fill[from]++] = to;
        if (from == to) self_loop[from] = true;
    }

    u32 *index = arena_array(c->arena, u32, n + 1);       // 0 = unvisited, else dfs index + 1
    u32 *low = arena_array(c->arena, u32, n + 1);
    bool *on_stack = arena_array(c->arena, bool, n + 1);
    u32 *stack = arena_array(c->arena, u32, n + 1);
    u32 *call_v = arena_array(c->arena, u32, n + 1);      // explicit DFS: vertex and next edge
    u32 *call_e = arena_array(c->arena, u32, n + 1);
    u32 next_index = 1, sp = 0;

    for (u32 root = 0; root < n; root++) {
        if (index[root] || start[root] == start[root + 1]) continue;
        u32 depth = 0;
        call_v[0] = root;
        call_e[0] = start[root];
        index[root] = low[root] = next_index++;
        stack[sp++] = root;
        on_stack[root] = true;
        while (depth != UINT32_MAX) {
            u32 v = call_v[depth];
            if (call_e[depth] < start[v + 1]) {
                u32 w = adj[call_e[depth]++];
                if (!index[w]) {
                    index[w] = low[w] = next_index++;
                    stack[sp++] = w;
                    on_stack[w] = true;
                    depth++;
                    call_v[depth] = w;
                    call_e[depth] = start[w];
                } else if (on_stack[w] && index[w] < low[v]) {
                    low[v] = index[w];
                }
                continue;
            }
            if (low[v] == index[v]) {
                u32 first = sp;
                do { first--; } while (stack[first] != v);
                bool cyclic = sp - first > 1 || self_loop[v];
                for (u32 i = first; i < sp; i++) {
                    u32 m = stack[i];
                    on_stack[m] = false;
                    Symbol *sym = c->syms[m];
                    if (!cyclic || sym->kind != SYM_FN || sym->fn_kind == FK_FN) continue;
                    SavedCtx saved = ctx_enter(c, sym->module, sym->unit);
                    error_at(c, sym->node, DIAG_SPMD_RECURSION,
                             "'%.*s' is recursive; SPMD code cannot recurse (its stack size must be static); use a "
                             "loop with an explicit stack array", (int)sym->name.len, sym->name.ptr);
                    ctx_leave(c, saved);
                }
                sp = first;
            }
            depth = depth ? depth - 1 : UINT32_MAX;
            if (depth != UINT32_MAX && low[v] < low[call_v[depth]]) low[call_v[depth]] = low[v];
        }
    }
}

static void resolve_module(Checker *c, Module *mod) {
    for (u32 i = 0; i < mod->sym_count; i++) resolve_symbol(c, mod->syms[i]);
}

static void check_program(Checker *c) {
    for (u32 m = 0; m < c->module_count; m++) {
        Module *mod = c->modules[m];
        if (!mod->broken && !mod->checked_cached) resolve_module(c, mod);
    }
    u32 module_count = c->module_count;
    for (u32 m = 0; m < module_count; m++) {
        Module *mod = c->modules[m];
        if (mod->broken || mod->checked_cached) continue;
        for (u32 i = 0; i < mod->sym_count; i++) {
            Symbol *s = c->syms[mod->syms[i]];
            if (s->kind == SYM_TEST) check_fn_body(c, mod->syms[i], 0, false);
            else if (s->kind == SYM_FN && !s->is_generic && !s->builtin && !s->is_extern) check_fn_body(c, mod->syms[i], 0, false);
        }
    }
    for (u32 j = 0; j < c->job_count; j++) check_fn_body(c, c->jobs[j].sym, c->jobs[j].instance, false);
    check_recursion(c);
    if (c->lower_all && c->ir && !c->diags->error_count) {
        for (u32 m = 0; m < module_count; m++) {
            Module *mod = c->modules[m];
            if (mod->broken) continue;
            for (u32 i = 0; i < mod->sym_count; i++) {
                Symbol *s = c->syms[mod->syms[i]];
                bool needs = s->kind == SYM_GLOBAL || (s->kind == SYM_CONST && s->value.kind == CV_NONE);
                if (needs) lower_global_init(c, c->ir, mod->syms[i]);
            }
        }
    }
}

static void checker_init(Checker *c, Arena *arena, Diags *diags) {
    memset(c, 0, sizeof(*c));
    c->arena = arena;
    c->diags = diags;
    types_init(&c->types, arena);

    const char *env = getenv("LANE_STD");
    if (env && *env) {
        snprintf(c->std_root, sizeof c->std_root, "%s", env);
        return;
    }
    // <root>\bin\lane.exe -> <root>\std
    char exe[1024];
    DWORD len = GetModuleFileNameA(NULL, exe, sizeof exe);
    if (len == 0 || len >= sizeof exe) { snprintf(c->std_root, sizeof c->std_root, "std"); return; }
    char *slash = strrchr(exe, '\\');
    if (slash) *slash = 0;
    slash = strrchr(exe, '\\');
    if (slash) *slash = 0;
    snprintf(c->std_root, sizeof c->std_root, "%s\\std", exe);
}

// Loads a root module (a directory, or one file) and everything it imports.
static bool checker_add_root(Checker *c, const char *path) {
    u32 m = load_module(c, path, path);
    if (m == UINT32_MAX) return false;
    c->modules[m]->root = true;
    if (c->modules[m]->state == MOD_NEW) collect_module(c, m);
    return true;
}
