// meta.c: compile-time reflection, std.meta (spec 11.1).
//
// Generic code reads a type's shape at compile time and unrolls over it with
// `comptime for`:
//
//     fn inspect(comptime T: type, gui: *ui.Context, v: *T) {
//         comptime for (i in 0..meta.field_count(T)) {
//             comptime if (meta.kind(meta.field_type(T, i)) == .float && !meta.has_attr(T, i, "hidden")) {
//                 ui.slider(gui, meta.field_name(T, i), meta.field(v, i),
//                           meta.attr(T, i, "range", 0, f32), meta.attr(T, i, "range", 1, f32));
//             }
//         }
//     }
//
// Fields and variants are reached by a compile-time index, so every query is
// a constant, a type or a string the compiler already knows; nothing about
// types exists at run time except the names a program asks for. The only
// run-time helpers are meta.name_of and meta.from_name, which look a value up
// in tables of an enum's names written into the program's constant data.

// The order of std.meta.Kind's members (std/meta/meta.lane).
enum { MK_INT, MK_FLOAT, MK_BOOL, MK_VECTOR, MK_MATRIX, MK_ARRAY, MK_SLICE, MK_POINTER, MK_STRUCT, MK_PACKED,
       MK_ENUM, MK_UNION, MK_TUPLE, MK_OTHER };

static u32 meta_kind_of(Checker *c, TypeId ty) {
    switch (type_kind(&c->types, ty)) {
    case TY_INT: case TY_UNTYPED_INT: return MK_INT;
    case TY_FLOAT: case TY_UNTYPED_FLOAT: return MK_FLOAT;
    case TY_BOOL: return MK_BOOL;
    case TY_VECTOR: return MK_VECTOR;
    case TY_MATRIX: return MK_MATRIX;
    case TY_ARRAY: return MK_ARRAY;
    case TY_SLICE: return MK_SLICE;
    case TY_PTR: return MK_POINTER;
    case TY_STRUCT: case TY_RESOURCES: return MK_STRUCT;
    case TY_PACKED: return MK_PACKED;
    case TY_ENUM: return MK_ENUM;
    case TY_UNION: return MK_UNION;
    case TY_TUPLE: return MK_TUPLE;
    default: return MK_OTHER;
    }
}

static Val meta_const(Checker *c, TypeId type, i64 value) {
    Val r = v_rvalue(type, false);
    r.flags |= VF_CONST;
    r.cv = (ConstVal){ .kind = type == c->types.t_bool ? CV_BOOL : CV_INT, .i = value };
    return r;
}

// A compile-time index below `count`.
static bool meta_index(Checker *c, u32 node, u32 count, const char *what, u32 *out) {
    Val v = check_value(c, node, c->types.t_u32);
    if (v_err(c, v)) return false;
    v = comptime_value(c, coerce(c, v, c->types.t_u32, node));
    if (v_err(c, v)) return false;
    if (!(v.flags & VF_CONST)) {
        error_at(c, node, DIAG_NOT_CONST, "the %s index must be a compile-time constant (a comptime for's variable, "
                 "or a comptime parameter)", what);
        return false;
    }
    if (v.cv.i < 0 || (u64)v.cv.i >= count) {
        error_at(c, node, DIAG_OUT_OF_RANGE, "%s %lld is out of range: there are %u", what, (long long)v.cv.i, count);
        return false;
    }
    *out = (u32)v.cv.i;
    return true;
}

// The symbol of a struct, union, packed struct or resources type: their fields
// or variants. Reports and returns NULL for anything else.
static Symbol *meta_fields_of(Checker *c, TypeId ty, u32 at, const char *name) {
    char x[96];
    TypeKind k = type_kind(&c->types, ty);
    if (k != TY_STRUCT && k != TY_UNION && k != TY_PACKED && k != TY_RESOURCES) {
        error_at(c, at, DIAG_TYPE_MISMATCH, "%s takes a struct or union type, found %s", name, TN(c, ty, x));
        return NULL;
    }
    resolve_symbol(c, type_get(&c->types, ty)->decl);
    type_size(c, ty);   // the fields' offsets
    return c->syms[type_get(&c->types, ty)->decl];
}

// The enum of an enum value's or a union's members: an enum, or a union's tag enum.
static Symbol *meta_variants_of(Checker *c, TypeId ty, u32 at, const char *name) {
    char x[96];
    TypeKind k = type_kind(&c->types, ty);
    if (k == TY_UNION) {
        resolve_symbol(c, type_get(&c->types, ty)->decl);
        ty = c->syms[c->syms[type_get(&c->types, ty)->decl]->link_sym]->type;
        k = TY_ENUM;
    }
    if (k != TY_ENUM) {
        error_at(c, at, DIAG_TYPE_MISMATCH, "%s takes an enum or union type, found %s", name, TN(c, ty, x));
        return NULL;
    }
    resolve_symbol(c, type_get(&c->types, ty)->decl);
    return c->syms[type_get(&c->types, ty)->decl];
}

// A declaration of std.meta, by name (the module the builtin was declared in).
static u32 meta_helper(Checker *c, u32 decl_sym, const char *name) {
    if (!decl_sym) return 0;
    Module *m = c->modules[c->syms[decl_sym]->module];
    u32 s = module_lookup(c, m, (Str){ name, (i64)strlen(name) });
    if (!s) return 0;
    resolve_symbol(c, s - 1);
    record_call(c, s - 1);
    return s - 1;
}

// The attribute `name` of field `f` (an ATTR node in the struct's unit), or 0.
static u32 meta_find_attr(Checker *c, Symbol *s, Field *f, Str name) {
    if (!f->attrs) return 0;
    Ast *ast = &c->modules[s->module]->units[s->unit].ast;
    Unit *u = &c->modules[s->module]->units[s->unit];
    for (u32 i = 0; i < ast_list_count(ast, f->attrs); i++) {
        u32 a = ast_list_items(ast, f->attrs)[i];
        if (str_eq(tok_str(u, ast->token[a]), name)) return a;
    }
    return 0;
}

// A string literal argument's text, without its quotes (escapes are not decoded: names have none).
static bool meta_name_arg(Checker *c, u32 node, Str *out) {
    Ast *ast = cur_ast(c);
    if (ast->kind[node] != N_STRING) {
        error_at(c, node, DIAG_TYPE_MISMATCH, "the attribute's name is a string literal: \"range\"");
        return false;
    }
    Str s = node_str(c, node);
    *out = (Str){ s.ptr + 1, s.len - 2 };
    return true;
}

// A meta.attr value lowering cannot fold: deref = 1 (a float's bits) or 2 (a
// string literal's module, unit and node), ref2 = its entry in attr_values.
static void meta_attr_value(Checker *c, NodeInfo *ni, u8 kind, u64 value) {
    GROW(c, c->attr_values, c->attr_value_count, c->attr_value_cap);
    c->attr_values[c->attr_value_count] = value;
    ni->deref = kind;
    ni->ref2 = c->attr_value_count++;
}

static Val check_meta(Checker *c, u16 b, u32 n, u32 args, u32 decl_sym) {
    Types *t = &c->types;
    Ast *ast = cur_ast(c);
    char x[96];
    u32 count = ast_list_count(ast, args);
    const u32 *a = ast_list_items(ast, args);
    const char *name = builtin_info[b].name;
    NodeInfo *ni = ninfo(c, n);
    switch (b) {
    case B_META_KIND: {
        if (!arg_count(c, n, count, 1, 1, name)) return v_error(c);
        Val tv = type_arg(c, a[0]);
        if (v_err(c, tv)) return tv;
        u32 kind_sym = decl_sym ? module_lookup(c, c->modules[c->syms[decl_sym]->module], STR("Kind")) : 0;
        if (!kind_sym) { error_at(c, n, DIAG_UNKNOWN_NAME, "std.meta has no Kind"); return v_error(c); }
        resolve_symbol(c, kind_sym - 1);
        return meta_const(c, c->syms[kind_sym - 1]->type, meta_kind_of(c, tv.type));
    }
    case B_META_TYPE_NAME: {
        if (!arg_count(c, n, count, 1, 1, name)) return v_error(c);
        Val tv = type_arg(c, a[0]);
        if (v_err(c, tv)) return tv;
        return v_rvalue(t->t_string, false);
    }
    case B_META_ELEM_TYPE: case B_META_COUNT: {
        if (!arg_count(c, n, count, 1, 1, name)) return v_error(c);
        Val tv = type_arg(c, a[0]);
        if (v_err(c, tv)) return tv;
        const Type ty = *type_get(t, tv.type);
        bool has_elem = ty.kind == TY_VECTOR || ty.kind == TY_ARRAY || ty.kind == TY_SLICE || ty.kind == TY_PTR ||
                        ty.kind == TY_MATRIX;
        bool has_count = ty.kind == TY_VECTOR || ty.kind == TY_ARRAY || ty.kind == TY_MATRIX;
        if (b == B_META_ELEM_TYPE ? !has_elem : !has_count) {
            error_at(c, a[0], DIAG_TYPE_MISMATCH, "%s takes %s, found %s", name,
                     b == B_META_ELEM_TYPE ? "a vector, matrix, array, slice or pointer type" : "a vector, matrix or array type",
                     TN(c, tv.type, x));
            return v_error(c);
        }
        if (b == B_META_COUNT) return meta_const(c, t->t_u64, (i64)ty.count);
        Val r = v_rvalue(ty.kind == TY_MATRIX ? type_vector(t, ty.elem, ty.bits) : ty.elem, false);
        r.flags |= VF_TYPE;
        return r;
    }
    case B_META_FIELD_COUNT: {
        if (!arg_count(c, n, count, 1, 1, name)) return v_error(c);
        Val tv = type_arg(c, a[0]);
        if (v_err(c, tv)) return tv;
        Symbol *s = meta_fields_of(c, tv.type, a[0], name);
        return s ? meta_const(c, t->t_u32, s->field_count) : v_error(c);
    }
    case B_META_FIELD_NAME: case B_META_FIELD_TYPE: case B_META_FIELD_OFFSET: {
        if (!arg_count(c, n, count, 2, 2, name)) return v_error(c);
        Val tv = type_arg(c, a[0]);
        if (v_err(c, tv)) return tv;
        Symbol *s = meta_fields_of(c, tv.type, a[0], name);
        u32 i;
        if (!s || !meta_index(c, a[1], s->field_count, "field", &i)) return v_error(c);
        Field *f = &s->fields[i];
        if (b == B_META_FIELD_NAME) return v_rvalue(t->t_string, false);
        if (b == B_META_FIELD_TYPE) {
            Val r = v_rvalue(f->type, false);
            r.flags |= VF_TYPE;
            return r;
        }
        if (type_kind(t, tv.type) == TY_PACKED) {
            error_at(c, a[0], DIAG_TYPE_MISMATCH, "a packed struct's fields are bits, not bytes: they have no offset");
            return v_error(c);
        }
        return meta_const(c, t->t_u64, (i64)f->offset);
    }
    case B_META_FIELD: {
        // meta.field(p, i): a pointer to field i of *p (*const when p is).
        if (!arg_count(c, n, count, 2, 2, name)) return v_error(c);
        Val p = check_value(c, a[0], 0);
        if (v_err(c, p)) return p;
        TypeId pt = p.type;
        TypeKind sk = type_kind(t, pt) == TY_PTR ? type_kind(t, type_get(t, pt)->elem) : TY_NONE;
        if (sk != TY_STRUCT && sk != TY_RESOURCES) {
            error_at(c, a[0], DIAG_TYPE_MISMATCH, "meta.field takes a pointer to a struct, found %s", TN(c, pt, x));
            return v_error(c);
        }
        Symbol *s = meta_fields_of(c, type_get(t, pt)->elem, a[0], name);
        u32 i;
        if (!s || !meta_index(c, a[1], s->field_count, "field", &i)) return v_error(c);
        return v_rvalue(type_ptr(t, s->fields[i].type, (type_get(t, pt)->flags & TF_CONST) != 0), p.varying);
    }
    case B_META_HAS_ATTR: case B_META_ATTR: {
        // meta.has_attr(T, i, "name"), meta.attr(T, i, "name", k, R): field i's attribute @name, its argument k as an R.
        if (!arg_count(c, n, count, b == B_META_HAS_ATTR ? 3 : 5, b == B_META_HAS_ATTR ? 3 : 5, name)) return v_error(c);
        Val tv = type_arg(c, a[0]);
        if (v_err(c, tv)) return tv;
        Symbol *s = meta_fields_of(c, tv.type, a[0], name);
        u32 i;
        Str an;
        if (!s || !meta_index(c, a[1], s->field_count, "field", &i) || !meta_name_arg(c, a[2], &an)) return v_error(c);
        Field *f = &s->fields[i];
        u32 attr = meta_find_attr(c, s, f, an);
        if (b == B_META_HAS_ATTR) return meta_const(c, t->t_bool, attr != 0);
        Val rt = type_arg(c, a[4]);
        if (v_err(c, rt)) return rt;
        if (!attr) {
            error_at(c, a[2], DIAG_COMPTIME_FAILED, "field '%.*s' of %s has no @%.*s (test with meta.has_attr first)",
                     (int)f->name.len, f->name.ptr, TN(c, tv.type, x), (int)an.len, an.ptr);
            return v_error(c);
        }
        Ast *sa = &c->modules[s->module]->units[s->unit].ast;
        u32 nargs = ast_list_count(sa, sa->a[attr]);
        u32 k;
        if (!meta_index(c, a[3], nargs, "attribute argument", &k)) return v_error(c);
        u32 arg = ast_list_items(sa, sa->a[attr])[k];
        TypeId R = rt.type;
        TypeKind rk = type_kind(t, R);
        // The argument is checked and computed where it is written, in the struct's file.
        SavedCtx sv = ctx_enter(c, s->module, s->unit);
        Val v;
        if (R == t->t_string) {
            v = check_value(c, arg, R);
            if (!v_err(c, v) && cur_ast(c)->kind[arg] != N_STRING) {
                error_at(c, arg, DIAG_NOT_CONST, "a []const u8 attribute argument is a string literal");
                v = v_error(c);
            }
            meta_attr_value(c, ni, 2, (u64)s->module << 44 | (u64)s->unit << 24 | arg);   // the literal, in its file
        } else if (rk == TY_INT || rk == TY_BOOL || rk == TY_ENUM) {
            v = comptime_value(c, coerce(c, check_value(c, arg, R), R, arg));
            if (!v_err(c, v) && !(v.flags & VF_CONST)) {
                error_at(c, arg, DIAG_NOT_CONST, "an attribute's argument must be known at compile time");
                v = v_error(c);
            }
        } else if (rk == TY_FLOAT) {
            v = coerce(c, check_value(c, arg, R), R, arg);
            u8 bytes[8] = {0};
            if (!v_err(c, v) && !comptime_eval(c, arg, R, bytes)) v = v_error(c);
            u64 bits = 0;
            memcpy(&bits, bytes, type_size(c, R));
            meta_attr_value(c, ni, 1, bits);
        } else {
            error_at(c, a[4], DIAG_TYPE_MISMATCH, "meta.attr reads integers, floats, bool, enums and []const u8, not %s",
                     TN(c, R, x));
            v = v_error(c);
        }
        ctx_leave(c, sv);
        if (v_err(c, v)) return v_error(c);
        Val r = v_rvalue(R, false);
        if (v.flags & VF_CONST) { r.flags |= VF_CONST; r.cv = v.cv; }
        return r;
    }
    case B_META_VARIANT_COUNT: {
        if (!arg_count(c, n, count, 1, 1, name)) return v_error(c);
        Val tv = type_arg(c, a[0]);
        if (v_err(c, tv)) return tv;
        Symbol *s = meta_variants_of(c, tv.type, a[0], name);
        return s ? meta_const(c, t->t_u32, s->value_count) : v_error(c);
    }
    case B_META_VARIANT_NAME: case B_META_VARIANT: {
        if (!arg_count(c, n, count, 2, 2, name)) return v_error(c);
        Val tv = type_arg(c, a[0]);
        if (v_err(c, tv)) return tv;
        Symbol *s = meta_variants_of(c, tv.type, a[0], name);
        u32 i;
        if (!s || !meta_index(c, a[1], s->value_count, "member", &i)) return v_error(c);
        if (b == B_META_VARIANT_NAME) return v_rvalue(t->t_string, false);
        if (type_kind(t, tv.type) != TY_ENUM) {
            error_at(c, a[0], DIAG_TYPE_MISMATCH, "meta.variant gives an enum's member; for a union use %s.Tag",
                     TN(c, tv.type, x));
            return v_error(c);
        }
        return meta_const(c, tv.type, s->values[i].value);
    }
    case B_META_NAME_OF: {
        // meta.name_of(e): an enum value's name at run time ("" for a value with none).
        if (!arg_count(c, n, count, 1, 1, name)) return v_error(c);
        Val v = check_value(c, a[0], 0);
        if (v_err(c, v)) return v;
        if (type_kind(t, v.type) != TY_ENUM) {
            error_at(c, a[0], DIAG_TYPE_MISMATCH, "meta.name_of takes an enum value (for a union: tag_of(u)), found %s",
                     TN(c, v.type, x));
            return v_error(c);
        }
        if (v.varying) { error_at(c, a[0], DIAG_VARYING_TO_UNIFORM, "meta.name_of needs a uniform value"); return v_error(c); }
        if (!meta_helper(c, decl_sym, "name_in")) { error_at(c, n, DIAG_UNKNOWN_NAME, "std.meta has no name_in"); return v_error(c); }
        return v_rvalue(t->t_string, false);
    }
    case B_META_FROM_NAME: {
        // meta.from_name(E, s): the member named s, and whether there is one.
        if (!arg_count(c, n, count, 2, 2, name)) return v_error(c);
        Val tv = type_arg(c, a[0]);
        if (v_err(c, tv)) return tv;
        if (type_kind(t, tv.type) != TY_ENUM) {
            error_at(c, a[0], DIAG_TYPE_MISMATCH, "meta.from_name takes an enum type, found %s", TN(c, tv.type, x));
            return v_error(c);
        }
        Val s = check_value(c, a[1], t->t_string);
        s = coerce(c, s, t->t_string, a[1]);
        if (v_err(c, s)) return s;
        if (s.varying) { error_at(c, a[1], DIAG_VARYING_TO_UNIFORM, "meta.from_name needs a uniform value"); return v_error(c); }
        if (!meta_helper(c, decl_sym, "value_in")) { error_at(c, n, DIAG_UNKNOWN_NAME, "std.meta has no value_in"); return v_error(c); }
        TypeId elems[2] = { tv.type, t->t_bool };
        return v_rvalue(type_tuple(t, elems, 2), false);
    }
    default:
        break;
    }
    error_at(c, n, DIAG_BAD_BUILTIN, "internal: unknown meta builtin");
    return v_error(c);
}
