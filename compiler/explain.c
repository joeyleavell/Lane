// explain.c: lane explain. What each source line costs, read from the IR.
//
// For every line of a function: whether it computes uniform or varying
// values, how many IR operations it lowered to, whether it runs under a
// partial mask, its memory accesses by pattern (scalar, contiguous, gather),
// cross-lane operations, calls, and what lowering did with its control flow.
// The counts are static IR operations, not machine instructions: they show
// where the work is and what kind it is, not cycles.

enum {
    XL_ANY, XL_ALL, XL_NONE, XL_BALLOT, XL_REDUCE_ADD, XL_REDUCE_MIN, XL_REDUCE_MAX, XL_REDUCE_AND,
    XL_REDUCE_OR, XL_PREFIX_ADD, XL_BROADCAST_FIRST, XL_EXTRACT, XL_SHUFFLE, XL_ROTATE,
    XL_ACTIVE_COUNT, XL_FIRST_ACTIVE, XL_COUNT
};
static const char *xl_names[XL_COUNT] = {
    "any", "all", "none", "ballot", "reduce_add", "reduce_min", "reduce_max", "reduce_and", "reduce_or",
    "prefix_add", "broadcast_first", "extract", "shuffle", "rotate", "active_count", "first_active",
};

static const char *note_text[] = {
    [NOTE_VARYING_IF]       = "varying if: no branch; both sides run, each under its own mask",
    [NOTE_BRANCH]           = "uniform condition: a real branch",
    [NOTE_BRANCH_ANY]       = "branch on any/all/none: skips the block when no lane needs it",
    [NOTE_VARYING_LOOP]     = "varying loop: runs until every lane has finished, so it costs the slowest lane",
    [NOTE_FOREACH]          = "foreach: lane k takes base + k; only the last iteration is masked",
    [NOTE_VARYING_RETURN]   = "varying return: these lanes stop, the others go on",
    [NOTE_VARYING_BREAK]    = "varying break: these lanes leave the loop and rejoin after it",
    [NOTE_VARYING_CONTINUE] = "varying continue: these lanes skip to the next iteration",
    [NOTE_VARYING_SWITCH]   = "varying switch: every case runs, each under its own mask",
};
static const char *note_keys[] = {
    [NOTE_VARYING_IF] = "varying_if", [NOTE_BRANCH] = "branch", [NOTE_BRANCH_ANY] = "branch_any",
    [NOTE_VARYING_LOOP] = "varying_loop", [NOTE_FOREACH] = "foreach", [NOTE_VARYING_RETURN] = "varying_return",
    [NOTE_VARYING_BREAK] = "varying_break", [NOTE_VARYING_CONTINUE] = "varying_continue",
    [NOTE_VARYING_SWITCH] = "varying_switch",
};

typedef struct LineStat {
    u32 ops;
    u8  varying, uniform, masked;
    u16 load[3], store[3];   // by ACC_*
    u16 bounds;
    u32 notes;               // bit per NOTE_*
    u32 xlane;               // bit per XL_*
    u32 callees[4];          // function + 1
} LineStat;

static bool counts_as_op(u8 op) {
    switch (op) {
    case IR_CONST: case IR_UNDEF: case IR_PARAM: case IR_PHI: case IR_NOP: case IR_ENTRY_MASK:
    case IR_JUMP: case IR_LANE_COUNT: case IR_ALLOCA: case IR_UNREACHABLE: return false;
    default: return true;
    }
}

static i32 xlane_of(IrInst *in) {
    switch (in->op) {
    case IR_ANY: return XL_ANY;
    case IR_ALL: return XL_ALL;
    case IR_NONE: return XL_NONE;
    case IR_BALLOT: return XL_BALLOT;
    case IR_REDUCE: return XL_REDUCE_ADD + (i32)in->imm;
    case IR_PREFIX_ADD: return XL_PREFIX_ADD;
    case IR_BROADCAST_FIRST: return XL_BROADCAST_FIRST;
    case IR_EXTRACT_LANE: return XL_EXTRACT;
    case IR_SHUFFLE: return XL_SHUFFLE;
    case IR_ROTATE: return XL_ROTATE;
    case IR_ACTIVE_COUNT: return XL_ACTIVE_COUNT;
    case IR_FIRST_ACTIVE: return XL_FIRST_ACTIVE;
    default: return -1;
    }
}

typedef struct LineMap {
    u32 *starts;   // byte offset where each line starts; line n is starts[n - 1]
    u32  count;
} LineMap;

static LineMap line_map(Arena *arena, Str text) {
    u32 n = 1;
    for (i64 i = 0; i < text.len; i++) n += text.ptr[i] == '\n';
    LineMap m = { arena_array(arena, u32, n + 1), 0 };
    m.starts[m.count++] = 0;
    for (i64 i = 0; i < text.len; i++) if (text.ptr[i] == '\n') m.starts[m.count++] = (u32)i + 1;
    return m;
}

static u32 line_at(LineMap *m, u32 offset) {
    u32 lo = 0, hi = m->count;
    while (hi - lo > 1) {
        u32 mid = (lo + hi) / 2;
        if (m->starts[mid] <= offset) lo = mid; else hi = mid;
    }
    return lo + 1;
}

static Str line_text(Str text, LineMap *m, u32 line) {
    u32 start = m->starts[line - 1];
    u32 end = line < m->count ? m->starts[line] : (u32)text.len;
    while (end > start && (text.ptr[end - 1] == '\n' || text.ptr[end - 1] == '\r')) end--;
    return (Str){ text.ptr + start, end - start };
}

static void json_str(FILE *out, const char *s, i64 len) {
    fputc('"', out);
    for (i64 i = 0; len < 0 ? s[i] != 0 : i < len; i++) {
        unsigned char ch = (unsigned char)s[i];
        if (ch == '"' || ch == '\\') fprintf(out, "\\%c", ch);
        else if (ch < 0x20) fprintf(out, "\\u%04x", ch);
        else fputc(ch, out);
    }
    fputc('"', out);
}

// The memory accesses of a line in words: "2 contiguous loads, 1 gather".
static void memory_text(LineStat *ls, char *buf, size_t size) {
    StrBuf b = { buf, size, 0 };
    buf[0] = 0;
    struct { u16 n; const char *one, *many; } parts[] = {
        { ls->load[ACC_CONTIGUOUS], "contiguous load", "contiguous loads" },
        { ls->load[ACC_SCALAR], "scalar load", "scalar loads" },
        { ls->load[ACC_GATHER], "gather", "gathers" },
        { ls->store[ACC_CONTIGUOUS], "contiguous store", "contiguous stores" },
        { ls->store[ACC_SCALAR], "scalar store", "scalar stores" },
        { ls->store[ACC_GATHER], "scatter", "scatters" },
        { ls->bounds, "bounds check", "bounds checks" },
    };
    for (u32 i = 0; i < ARRAY_COUNT(parts); i++) {
        if (!parts[i].n) continue;
        if (b.len) sb_puts(&b, ", ");
        sb_putf(&b, "%u %s", parts[i].n, parts[i].n == 1 ? parts[i].one : parts[i].many);
    }
}

typedef struct FnStats {
    LineMap   lm;
    LineStat *lines;
    u32       first_line, nlines;
    u32       total_ops, gathers, scatters, masked_ops, varying_loops;
} FnStats;

// Charges every IR instruction and lowering note of a function to its source line.
static FnStats explain_stats(Checker *c, IrModule *m, u32 fi) {
    IrFunc *f = m->fns[fi];
    Symbol *s = c->syms[f->sym];
    Unit *u = &c->modules[f->module]->units[f->unit];
    Ast *ast = &u->ast;
    LineMap lm = line_map(c->arena, u->text);

    // The function's lines: from its declaration to the brace closing its body.
    u32 body = s->kind == SYM_TEST ? ast->a[s->node] : ast_fn(ast, s->node).body;
    u32 first_line = line_at(&lm, u->toks.offset[ast->token[s->node]]);
    u32 tok = ast->token[body], depth = 0;
    for (; tok < u->toks.count; tok++) {
        if (u->toks.kind[tok] == TOK_LBRACE) depth++;
        if (u->toks.kind[tok] == TOK_RBRACE && --depth == 0) break;
    }
    u32 last_line = line_at(&lm, u->toks.offset[tok < u->toks.count ? tok : ast->token[body]]);
    if (last_line < first_line) last_line = first_line;
    u32 nlines = last_line - first_line + 1;
    LineStat *ls = arena_array(c->arena, LineStat, nlines);

    u32 total_ops = 0, gathers = 0, scatters = 0, masked_ops = 0;
    for (u32 bi = 0; bi < f->block_count; bi++) {
        IrBlock *b = &f->blocks[bi];
        if (bi && !b->pred_count) continue;
        for (u32 i = 0; i < b->count; i++) {
            IrInst *in = &f->insts[b->insts[i]];
            if (!in->node || !counts_as_op(in->op)) continue;
            u32 line = line_at(&lm, u->toks.offset[ast->token[in->node]]);
            if (line < first_line || line > last_line) continue;
            LineStat *l = &ls[line - first_line];
            l->ops++;
            total_ops++;
            bool defines = in->type && in->type != c->types.t_void;
            if (defines && in->varying) l->varying = 1;
            else if (defines) l->uniform = 1;
            if (in->masked) { l->masked = 1; masked_ops++; }
            if (in->op == IR_LOAD) { l->load[in->flags]++; gathers += in->flags == ACC_GATHER; }
            if (in->op == IR_STORE) { l->store[in->flags]++; scatters += in->flags == ACC_GATHER; }
            if (in->op == IR_BOUNDS) l->bounds++;
            i32 x = xlane_of(in);
            if (x >= 0) l->xlane |= 1u << x;
            if (in->op == IR_CALL || in->op == IR_DISPATCH) {
                for (u32 k = 0; k < 4; k++) {
                    if (l->callees[k] == in->imm + 1) break;
                    if (!l->callees[k]) { l->callees[k] = in->imm + 1; break; }
                }
            }
        }
    }
    u32 varying_loops = 0;
    for (u32 i = 0; i < f->note_count; i++) {
        u32 line = line_at(&lm, u->toks.offset[ast->token[f->notes[i].node]]);
        if (line < first_line || line > last_line) continue;
        ls[line - first_line].notes |= 1u << f->notes[i].kind;
        varying_loops += f->notes[i].kind == NOTE_VARYING_LOOP;
    }
    // The any() a varying loop tests each iteration is part of the loop note.
    for (u32 i = 0; i < nlines; i++) if (ls[i].notes & (1u << NOTE_VARYING_LOOP)) ls[i].xlane &= ~(1u << XL_ANY);

    (void)m;
    return (FnStats){ lm, ls, first_line, nlines, total_ops, gathers, scatters, masked_ops, varying_loops };
}

static void explain_function(FILE *out, Checker *c, IrModule *m, u32 fi, bool json, bool first_json) {
    IrFunc *f = m->fns[fi];
    Unit *u = &c->modules[f->module]->units[f->unit];
    FnStats st = explain_stats(c, m, fi);
    LineMap lm = st.lm;
    LineStat *ls = st.lines;
    u32 first_line = st.first_line, nlines = st.nlines, total_ops = st.total_ops, gathers = st.gathers;
    u32 scatters = st.scatters, masked_ops = st.masked_ops, varying_loops = st.varying_loops;
    static const char *kinds[] = { "fn", "spmd fn", "kernel" };
    const char *kind = f->is_test ? "test" : kinds[f->kind];
    if (json) {
        fprintf(out, "%s\n  {\"name\": ", first_json ? "" : ",");
        json_str(out, f->name.ptr, f->name.len);
        fprintf(out, ", \"kind\": \"%s\", \"file\": ", kind);
        json_str(out, u->path, -1);
        fprintf(out, ", \"line\": %u, \"ops\": %u, \"masked_ops\": %u, \"gathers\": %u, \"scatters\": %u, "
                     "\"varying_loops\": %u,\n   \"lines\": [", first_line, total_ops, masked_ops, gathers, scatters,
                varying_loops);
        bool first = true;
        for (u32 i = 0; i < nlines; i++) {
            LineStat *l = &ls[i];
            if (!l->ops && !l->notes) continue;
            fprintf(out, "%s\n    {\"line\": %u, \"uniformity\": \"%s\", \"ops\": %u, \"masked\": %s", first ? "" : ",",
                    first_line + i, l->varying ? "varying" : l->uniform ? "uniform" : "none", l->ops,
                    l->masked ? "true" : "false");
            fprintf(out, ", \"loads\": {\"scalar\": %u, \"contiguous\": %u, \"gather\": %u}", l->load[0], l->load[1], l->load[2]);
            fprintf(out, ", \"stores\": {\"scalar\": %u, \"contiguous\": %u, \"scatter\": %u}, \"bounds_checks\": %u",
                    l->store[0], l->store[1], l->store[2], l->bounds);
            fputs(", \"notes\": [", out);
            bool fn_ = true;
            for (u32 k = 1; k < ARRAY_COUNT(note_keys); k++) {
                if (!(l->notes & (1u << k))) continue;
                fprintf(out, "%s\"%s\"", fn_ ? "" : ", ", note_keys[k]);
                fn_ = false;
            }
            fputs("], \"cross_lane\": [", out);
            fn_ = true;
            for (u32 k = 0; k < XL_COUNT; k++) {
                if (!(l->xlane & (1u << k))) continue;
                fprintf(out, "%s\"%s\"", fn_ ? "" : ", ", xl_names[k]);
                fn_ = false;
            }
            fputs("], \"calls\": [", out);
            for (u32 k = 0; k < 4 && l->callees[k]; k++) {
                if (k) fputs(", ", out);
                IrFunc *g = m->fns[l->callees[k] - 1];
                json_str(out, g->name.ptr, g->name.len);
            }
            fputs("]}", out);
            first = false;
        }
        fputs("]}", out);
        return;
    }

    fprintf(out, "%s %.*s   %s:%u\n", kind, (int)f->name.len, f->name.ptr, u->path, first_line);
    fprintf(out, "  %u IR ops", total_ops);
    if (f->kind != FK_FN) {
        fprintf(out, ", %u under a partial mask", masked_ops);
        if (varying_loops) fprintf(out, "; %u varying loop%s", varying_loops, varying_loops == 1 ? "" : "s");
        if (gathers || scatters) fprintf(out, "; %u gather%s, %u scatter%s", gathers, gathers == 1 ? "" : "s",
                                         scatters, scatters == 1 ? "" : "s");
        else fputs("; no gathers or scatters", out);
    }
    if (f->kind == FK_KERNEL) fprintf(out, "; workgroup %u x %u x %u", f->group[0], f->group[1], f->group[2]);
    fputs("\n\n", out);
    for (u32 i = 0; i < nlines; i++) {
        LineStat *l = &ls[i];
        u32 line = first_line + i;
        Str src = line_text(u->text, &lm, line);
        char ops[16] = "";
        if (l->ops) snprintf(ops, sizeof ops, "%u", l->ops);
        char uv = l->varying ? 'V' : l->uniform ? 'U' : ' ';
        fprintf(out, "%5u  %c %c %4s  | %.*s\n", line, uv, l->masked ? 'm' : ' ', ops, (int)src.len, src.ptr);
        // Annotations go under the line, after its indentation.
        i64 indent = 0;
        while (indent < src.len && (src.ptr[indent] == ' ' || src.ptr[indent] == '\t')) indent++;
        char mem[256];
        memory_text(l, mem, sizeof mem);
        const char *pad = "                 ";   // as wide as the columns before '|' 
        for (u32 k = 1; k < ARRAY_COUNT(note_text); k++) {
            if (l->notes & (1u << k)) fprintf(out, "%s| %*s^ %s\n", pad, (int)indent, "", note_text[k]);
        }
        if (mem[0] && f->kind != FK_FN) fprintf(out, "%s| %*s^ memory: %s\n", pad, (int)indent, "", mem);
        if (l->xlane) {
            fprintf(out, "%s| %*s^ cross-lane:", pad, (int)indent, "");
            for (u32 k = 0; k < XL_COUNT; k++) if (l->xlane & (1u << k)) fprintf(out, " %s", xl_names[k]);
            fputc('\n', out);
        }
        for (u32 k = 0; k < 4 && l->callees[k]; k++) {
            IrFunc *g = m->fns[l->callees[k] - 1];
            if (g->kind == FK_FN || f->kind == FK_FN) continue;
            fprintf(out, "%s| %*s^ calls %s %.*s with the current mask\n", pad, (int)indent, "",
                    g->kind == FK_KERNEL ? "kernel" : "spmd fn", (int)g->name.len, g->name.ptr);
        }
    }
    fputc('\n', out);
}

// ---------------------------------------------------------------------------
// lane explain --expect: a "// explain: V contiguous-load !gather" comment on a
// line states what explain must find there. Tokens: U, V, none (uniformity);
// m (runs under a partial mask); scalar-load, contiguous-load, gather,
// scalar-store, contiguous-store, scatter, bounds; varying-if, branch,
// branch-any, varying-loop, foreach, varying-return, varying-break,
// varying-continue, varying-switch; any cross-lane operation (reduce_add, ...).
// A leading ! negates a token.

static bool explain_token(LineStat *l, Str tok, bool *known) {
    *known = true;
    #define T(s) str_eq(tok, STR(s))
    if (T("U")) return l->uniform && !l->varying;
    if (T("V")) return l->varying;
    if (T("none")) return !l->uniform && !l->varying;
    if (T("m")) return l->masked;
    if (T("scalar-load")) return l->load[ACC_SCALAR] > 0;
    if (T("contiguous-load")) return l->load[ACC_CONTIGUOUS] > 0;
    if (T("gather")) return l->load[ACC_GATHER] > 0;
    if (T("scalar-store")) return l->store[ACC_SCALAR] > 0;
    if (T("contiguous-store")) return l->store[ACC_CONTIGUOUS] > 0;
    if (T("scatter")) return l->store[ACC_GATHER] > 0;
    if (T("bounds")) return l->bounds > 0;
    #undef T
    for (u32 k = 1; k < ARRAY_COUNT(note_keys); k++) {
        char key[32];
        snprintf(key, sizeof key, "%s", note_keys[k]);
        for (char *p = key; *p; p++) if (*p == '_') *p = '-';
        if (str_eq(tok, (Str){ key, (i64)strlen(key) })) return (l->notes & (1u << k)) != 0;
    }
    for (u32 k = 0; k < XL_COUNT; k++) {
        if (str_eq(tok, (Str){ xl_names[k], (i64)strlen(xl_names[k]) })) return (l->xlane & (1u << k)) != 0;
    }
    *known = false;
    return false;
}

// Checks the explain comments in one function. Returns the number of failures.
static u32 explain_expect(Checker *c, IrModule *m, u32 fi) {
    IrFunc *f = m->fns[fi];
    Unit *u = &c->modules[f->module]->units[f->unit];
    FnStats st = explain_stats(c, m, fi);
    u32 failures = 0;
    for (u32 i = 0; i < st.nlines; i++) {
        u32 line = st.first_line + i;
        Str src = line_text(u->text, &st.lm, line);
        const char *tag = "// explain:";
        i64 at = -1;
        for (i64 j = 0; j + 11 <= src.len; j++) if (memcmp(src.ptr + j, tag, 11) == 0) { at = j + 11; break; }
        if (at < 0) continue;
        i64 p = at;
        while (p < src.len) {
            while (p < src.len && src.ptr[p] == ' ') p++;
            i64 q = p;
            while (q < src.len && src.ptr[q] != ' ') q++;
            if (q == p) break;
            Str tok = { src.ptr + p, q - p };
            bool negate = tok.ptr[0] == '!';
            Str name = negate ? (Str){ tok.ptr + 1, tok.len - 1 } : tok;
            bool known;
            bool holds = explain_token(&st.lines[i], name, &known);
            if (!known) {
                printf("    %s:%u: unknown explain token '%.*s'\n", u->path, line, (int)tok.len, tok.ptr);
                failures++;
            } else if (holds == negate) {
                printf("    %s:%u: expected '%.*s' in %.*s\n", u->path, line, (int)tok.len, tok.ptr,
                       (int)f->name.len, f->name.ptr);
                failures++;
            }
            p = q;
        }
    }
    return failures;
}
