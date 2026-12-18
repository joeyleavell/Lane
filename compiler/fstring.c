// fstring.c: f-strings, f"x = {x:.2}" (spec ยง5.5).
//
// An f-string is not a value. It can only be the argument of a parameter
// marked @fmt (a "sink"), and the call runs the sink once per piece: the text
// between the holes, and each hole formatted into a buffer on the caller's
// stack by std.fmt's Lane functions. So an f-string is type-checked like the
// calls it stands for, allocates nothing, and needs no varargs.
//
// Two shapes of sink:
//   append  fn(dst..., @fmt s: []const u8)                  returns nothing: called once per piece
//   slice   fn(out: []u8, @fmt s: []const u8) -> []const u8  writes s at the front of out and returns
//           what it wrote: the pieces go one after another, and the call's value is all of them
//
// Lexing (lex.c): f"a {x:spec} b" is FSTR_HEAD `f"a {`, x's tokens, FSTR_TAIL `:spec} b"` (a MID
// when another hole follows). Parsing: N_FSTRING with one N_FSTR_HOLE per hole, whose token is
// the MID or TAIL after it.

enum { FMTK_INT = 1, FMTK_UINT, FMTK_FLOAT, FMTK_BOOL, FMTK_STR, FMTK_ENUM };

// A hole's spec, as std.fmt.Spec packs it (std/fmt/fmt.lane): width 16 bits, precision 16
// (0xFFFF: none), fill 8, align 2 (0 the type's own, 1 '<', 2 '>', 3 '^'), zero 1, hex 2.
typedef struct FmtSpec {
    u32 width, precision;
    u8  fill, align, zero, hex;
    bool has_precision;
} FmtSpec;

static u64 fmt_spec_bits(FmtSpec s) {
    u64 prec = s.has_precision ? s.precision : 0xFFFF;
    return (u64)s.width | prec << 16 | (u64)s.fill << 32 | (u64)s.align << 40 | (u64)s.zero << 42 | (u64)s.hex << 43;
}

// The std.fmt symbol a hole calls, by name (0 when std.fmt did not load).
static u32 fmt_symbol(Checker *c, const char *name) {
    if (!c->fmt_module) return 0;
    Module *m = c->modules[c->fmt_module - 1];
    if (m->broken) return 0;
    u32 s = module_lookup(c, m, (Str){ name, (i64)strlen(name) });
    if (!s) return 0;
    resolve_symbol(c, s - 1);
    return s - 1;
}

// Loads std.fmt (once): any module that declares a sink needs it, for the holes.
static void fmt_load(Checker *c) {
    if (c->fmt_module) return;
    char path[1024];
    snprintf(path, sizeof path, "%s\\fmt", c->std_root);
    u32 m = load_module(c, path, "std.fmt");
    if (m == UINT32_MAX) return;
    c->fmt_module = m + 1;
    if (c->modules[m]->state == MOD_NEW) collect_module(c, m);
}

// The text of a MID or TAIL token: `:spec}` (the spec may be empty), then the text.
static void fstr_token_parts(Unit *u, u32 tok, Str *spec, Str *text) {
    Str s = tok_str(u, tok);
    i64 i = 0;
    *spec = (Str){ s.ptr, 0 };
    if (s.len && s.ptr[0] == ':') {
        while (i < s.len && s.ptr[i] != '}') i++;
        *spec = (Str){ s.ptr + 1, i > 0 ? i - 1 : 0 };
    }
    if (i < s.len && s.ptr[i] == '}') i++;
    *text = (Str){ s.ptr + i, s.len - i };
}

// Parses a spec: [[fill]<|>|^][0][width][.precision][x|X]. Returns false with
// a message for a malformed one.
static bool fmt_parse_spec(Str s, FmtSpec *out, char *why, size_t why_size) {
    memset(out, 0, sizeof *out);
    out->fill = ' ';
    i64 i = 0;
    #define IS_ALIGN(ch) ((ch) == '<' || (ch) == '>' || (ch) == '^')
    #define ALIGN_OF(ch) ((ch) == '<' ? 1 : (ch) == '>' ? 2 : 3)
    if (s.len >= 2 && IS_ALIGN(s.ptr[1]) && s.ptr[0] != '}' && s.ptr[0] != '{') {
        out->fill = (u8)s.ptr[0];
        out->align = (u8)ALIGN_OF(s.ptr[1]);
        i = 2;
    } else if (s.len >= 1 && IS_ALIGN(s.ptr[0])) {
        out->align = (u8)ALIGN_OF(s.ptr[0]);
        i = 1;
    }
    #undef IS_ALIGN
    #undef ALIGN_OF
    if (i < s.len && s.ptr[i] == '0') { out->zero = 1; i++; }
    while (i < s.len && s.ptr[i] >= '0' && s.ptr[i] <= '9') {
        out->width = out->width * 10 + (u32)(s.ptr[i] - '0');
        if (out->width > 1024) { snprintf(why, why_size, "the width is at most 1024"); return false; }
        i++;
    }
    if (i < s.len && s.ptr[i] == '.') {
        i++;
        if (i >= s.len || s.ptr[i] < '0' || s.ptr[i] > '9') {
            snprintf(why, why_size, "'.' is followed by the number of digits after the point, like {x:.2}");
            return false;
        }
        out->has_precision = true;
        while (i < s.len && s.ptr[i] >= '0' && s.ptr[i] <= '9') {
            out->precision = out->precision * 10 + (u32)(s.ptr[i] - '0');
            if (out->precision > 100) { snprintf(why, why_size, "the precision is at most 100"); return false; }
            i++;
        }
    }
    if (i < s.len && (s.ptr[i] == 'x' || s.ptr[i] == 'X')) { out->hex = s.ptr[i] == 'x' ? 1 : 2; i++; }
    if (i != s.len) {
        snprintf(why, why_size, "'%.*s' is not a spec; write [[fill]<|>|^][0][width][.precision][x|X], like {x:>8.2}",
                 (int)s.len, s.ptr);
        return false;
    }
    return true;
}

// Checks an f-string passed to a sink: each hole's value and spec. Records,
// on each hole node, what lowering needs: deref = FMTK_*, ref = the std.fmt
// function (0: none), ref2 = the stack buffer's size, cv = the packed spec.
static void check_fstring(Checker *c, u32 n) {
    Types *t = &c->types;
    Ast *ast = cur_ast(c);
    Unit *u = cur_unit(c);
    char x[96];
    NodeInfo *fi = ninfo(c, n);
    fi->type = fi->final = t->t_string;
    if (c->fn && fk_entry(c->fn->kind)) {
        error_at(c, n, DIAG_FSTRING_PLACE, "f-strings format text on the CPU: not in kernels or stages");
        return;
    }
    u32 holes = ast->a[n];
    u32 count = ast_list_count(ast, holes);
    for (u32 i = 0; i < count; i++) {
        u32 h = ast_list_items(ast, holes)[i];
        u32 e = ast->a[h];
        NodeInfo *hi = ninfo(c, h);
        hi->deref = 0;
        hi->ref = hi->ref2 = 0;
        Val v = check_value(c, e, 0);
        if (v_err(c, v)) continue;
        v = default_type(c, v, e);
        if (v.varying) {
            error_at(c, e, DIAG_VARYING_TO_UNIFORM, "an f-string's hole needs a uniform value: format one lane's "
                     "value (extract, broadcast_first) or a reduction");
            continue;
        }
        Str spec_text, text;
        fstr_token_parts(u, ast->token[h], &spec_text, &text);
        FmtSpec spec;
        char why[200];
        if (!fmt_parse_spec(spec_text, &spec, why, sizeof why)) {
            error_at(c, h, DIAG_FSTRING_SPEC, "%s", why);
            continue;
        }
        const Type ty = *type_get(t, v.type);
        u8 kind = 0;
        const char *fn = NULL;
        u32 size = 0;
        switch ((TypeKind)ty.kind) {
        case TY_INT:
            kind = (ty.flags & TF_SIGNED) && !spec.hex ? FMTK_INT : FMTK_UINT;
            fn = kind == FMTK_INT ? "int" : "uint";
            size = 24;
            break;
        case TY_FLOAT:
            kind = FMTK_FLOAT; fn = "float";
            size = spec.has_precision ? 330 + spec.precision : 40;
            break;
        case TY_BOOL: kind = FMTK_BOOL; fn = "boolean"; size = 8; break;
        case TY_ENUM: {
            kind = FMTK_ENUM; fn = "enum_name";
            Symbol *es = c->syms[ty.decl];
            resolve_symbol(c, ty.decl);
            size = 24;
            for (u32 k = 0; k < es->value_count; k++) if (es->values[k].name.len > size) size = (u32)es->values[k].name.len;
        } break;
        case TY_SLICE:
            if (ty.elem == t->t_u8) { kind = FMTK_STR; fn = spec.width ? "pad" : NULL; size = 0; }
            break;
        default: break;
        }
        if (!kind) {
            error_at(c, e, DIAG_FSTRING_TYPE, "an f-string cannot format %s: its holes take integers, floats, bool, "
                     "enums and []const u8", TN(c, v.type, x));
            continue;
        }
        if (spec.has_precision && kind != FMTK_FLOAT) {
            error_at(c, h, DIAG_FSTRING_SPEC, "a precision (.N) is for floats; %s has none", TN(c, v.type, x));
            continue;
        }
        if (spec.hex && kind != FMTK_UINT) {
            error_at(c, h, DIAG_FSTRING_SPEC, "x and X are for integers, not %s", TN(c, v.type, x));
            continue;
        }
        if (spec.zero && kind != FMTK_INT && kind != FMTK_UINT && kind != FMTK_FLOAT) {
            error_at(c, h, DIAG_FSTRING_SPEC, "'0' pads numbers with zeros; %s is not a number", TN(c, v.type, x));
            continue;
        }
        if (size < spec.width) size = spec.width;
        u32 sym = 0;
        if (fn) {
            sym = fmt_symbol(c, fn);
            if (!sym) {
                error_at(c, h, DIAG_FSTRING_PLACE, "std.fmt (the f-string formatters) did not load");
                continue;
            }
            record_call(c, sym);
        }
        hi->deref = kind;
        hi->ref = sym;
        hi->ref2 = size;
        hi->cv = (i64)fmt_spec_bits(spec);
        hi->type = v.type;
    }
}

// Checks the @fmt parameters of a signature (spec ง5.5): at most one, a
// []const u8, on a fn whose shape is a sink's.
static void check_fmt_params(Checker *c, Symbol *s, FnSig *sig) {
    Ast *ast = cur_ast(c);
    Types *t = &c->types;
    FnExtra fe = ast_fn(ast, s->node);
    u32 found = 0;
    for (u32 i = 0; i < sig->param_count; i++) {
        u32 item = ast_list_items(ast, fe.params)[i];
        if (ast->kind[item] != N_ATTRS) continue;
        u32 a = attr_list_find(c, ast->a[item], "fmt");
        if (!a) continue;
        Param *p = &sig->params[i];
        if (ast_list_count(ast, ast->a[a])) error_at(c, a, DIAG_FMT_SINK, "@fmt takes no arguments");
        if (found++) {
            error_at(c, a, DIAG_FMT_SINK, "a function has at most one @fmt parameter");
            continue;
        }
        if (p->comptime || ty_is_error(t, p->type)) continue;
        if (p->type != t->t_string) {
            error_at(c, p->node, DIAG_FMT_SINK, "an @fmt parameter is a []const u8: it gets the f-string's pieces");
            continue;
        }
        if (s->is_extern || s->fn_kind != FK_FN || s->is_generic) {
            error_at(c, a, DIAG_FMT_SINK, "@fmt parameters are for fn functions with a body, not generic ones");
            continue;
        }
        bool append = !sig->ret || sig->ret == t->t_void;
        bool slice = sig->param_count == 2 && i == 1 && sig->ret == t->t_string &&
                     sig->params[0].type == type_slice(t, t->t_u8, false);
        if (!append && !slice) {
            error_at(c, a, DIAG_FMT_SINK, "a function with an @fmt parameter returns nothing (it runs once per piece), "
                     "or is fn(out: []u8, @fmt s: []const u8) -> []const u8 (it writes each piece after the last)");
            continue;
        }
        p->fmt = 1;
    }
}
