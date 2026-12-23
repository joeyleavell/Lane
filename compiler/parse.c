// parse.c: recursive-descent parser, one token of lookahead (LL(1)).
//
// Error handling uses panic mode: the first error in a statement or
// declaration is reported, later ones are suppressed until the parser
// resynchronizes at a ';', a closing '}' or a keyword that starts a
// statement or declaration. That keeps one mistake from producing a cascade.

enum {
    DIAG_PARSE_EXPECTED        = 10,   // expected <token>
    DIAG_PARSE_EXPECTED_DECL   = 11,
    DIAG_PARSE_EXPECTED_EXPR   = 12,
    DIAG_PARSE_EXPECTED_TYPE   = 13,
    DIAG_PARSE_CHAINED_COMPARE = 14,
    DIAG_PARSE_TOO_DEEP        = 15,
    DIAG_PARSE_BAD_EXTERN      = 16,
    DIAG_PARSE_SPMD_KERNEL     = 17,
    DIAG_PARSE_EXPECTED_NAME   = 18,
};

#define PARSE_MAX_DEPTH 256

typedef struct Parser {
    Ast        *ast;
    Tokens     *toks;
    Str         text;
    Diags      *diags;
    u32         file;
    u32         pos;
    u32         brace_depth;   // '{' minus '}' consumed so far
    u32         depth;         // recursion depth guard
    bool        panic;
    u32        *stack;         // scratch for building lists
    u32         sp, stack_cap;
} Parser;

// ---------------------------------------------------------------------------
// Token access

static TokenKind peek(Parser *p) { return (TokenKind)p->toks->kind[p->pos]; }

static TokenKind peek_n(Parser *p, u32 n) {
    u32 i = p->pos + n;
    if (i >= p->toks->count) i = p->toks->count - 1;
    return (TokenKind)p->toks->kind[i];
}

static u32 advance(Parser *p) {
    u32 t = p->pos;
    TokenKind k = (TokenKind)p->toks->kind[t];
    if (k == TOK_EOF) return t;
    if (k == TOK_LBRACE) p->brace_depth++;
    else if (k == TOK_RBRACE && p->brace_depth) p->brace_depth--;
    p->pos++;
    return t;
}

static bool accept(Parser *p, TokenKind k) {
    if (peek(p) != k) return false;
    advance(p);
    return true;
}

static bool token_is_word(Parser *p, u32 t, const char *word) {
    size_t n = strlen(word);
    return p->toks->kind[t] == TOK_IDENT && p->toks->length[t] == n &&
           memcmp(p->text.ptr + p->toks->offset[t], word, n) == 0;
}

// `vertex name(` or `fragment name(`: a stage. The words are keywords only
// there, so they stay usable as names everywhere else.
static bool is_stage_start(Parser *p) {
    return peek(p) == TOK_IDENT && (token_is_word(p, p->pos, "vertex") || token_is_word(p, p->pos, "fragment")) &&
           peek_n(p, 1) == TOK_IDENT && peek_n(p, 2) == TOK_LPAREN;
}

// `union Name {` or `union Name : u16 {`: a tagged union. `union` is a
// keyword only there.
static bool is_union_start(Parser *p) {
    return peek(p) == TOK_IDENT && token_is_word(p, p->pos, "union") && peek_n(p, 1) == TOK_IDENT &&
           (peek_n(p, 2) == TOK_LBRACE || peek_n(p, 2) == TOK_COLON);
}

// ---------------------------------------------------------------------------
// Errors

static void parse_error_at(Parser *p, u32 offset, u32 length, u16 code, const char *fmt, ...) {
    if (p->panic) return;
    p->panic = true;
    va_list args;
    va_start(args, fmt);
    diag_emitv(p->diags, DIAG_ERROR, code, p->file, offset, length, fmt, args);
    va_end(args);
}

#define parse_error(p, code, ...) \
    parse_error_at((p), (p)->toks->offset[(p)->pos], (p)->toks->length[(p)->pos], (code), __VA_ARGS__)

// Describes the current token for messages: 'text' or "end of file".
static const char *describe_current(Parser *p, char *buf, size_t size) {
    u32 t = p->pos;
    if (p->toks->kind[t] == TOK_EOF) return "end of file";
    u32 len = p->toks->length[t];
    if (len > 40) len = 40;
    snprintf(buf, size, "'%.*s'", (int)len, p->text.ptr + p->toks->offset[t]);
    return buf;
}

static u32 expect(Parser *p, TokenKind k, const char *context) {
    if (peek(p) == k) return advance(p);
    char buf[64];
    const char *found = describe_current(p, buf, sizeof buf);
    if (k == TOK_SEMI && p->pos > 0) {
        // Point just past the previous token: that is where the ';' belongs.
        u32 prev = p->pos - 1;
        parse_error_at(p, p->toks->offset[prev] + p->toks->length[prev], 1, DIAG_PARSE_EXPECTED,
                       "expected ';' %s, found %s", context, found);
    } else {
        parse_error(p, DIAG_PARSE_EXPECTED, "expected '%s' %s, found %s", token_kind_names[k], context, found);
    }
    return p->pos;
}

static u32 expect_ident(Parser *p, const char *context) {
    if (peek(p) == TOK_IDENT) return advance(p);
    char buf[64];
    const char *found = describe_current(p, buf, sizeof buf);
    if (peek(p) >= TOK_KW_FN && peek(p) <= TOK_KW_BENCH) {
        parse_error(p, DIAG_PARSE_EXPECTED_NAME, "expected a name %s, found the keyword %s", context, found);
    } else {
        parse_error(p, DIAG_PARSE_EXPECTED_NAME, "expected a name %s, found %s", context, found);
    }
    return p->pos;
}

// Consumes one '>' that closes a type-argument list, splitting '>>' and '>='.
static void expect_close_angle(Parser *p) {
    TokenKind k = peek(p);
    if (k == TOK_GT) { advance(p); return; }
    if (k == TOK_RSHIFT || k == TOK_GT_EQ || k == TOK_RSHIFT_EQ) {
        u32 t = p->pos;
        p->toks->kind[t]    = (u8)(k == TOK_RSHIFT ? TOK_GT : k == TOK_GT_EQ ? TOK_EQ : TOK_GT_EQ);
        p->toks->offset[t] += 1;
        p->toks->length[t] -= 1;
        return;
    }
    expect(p, TOK_GT, "to close the type arguments");
}

// ---------------------------------------------------------------------------
// Recovery

static bool is_stmt_keyword(TokenKind k) {
    switch (k) {
    case TOK_KW_LET: case TOK_KW_VAR: case TOK_KW_CONST: case TOK_KW_IF: case TOK_KW_FOR:
    case TOK_KW_FOREACH: case TOK_KW_WHILE: case TOK_KW_SWITCH: case TOK_KW_RETURN:
    case TOK_KW_BREAK: case TOK_KW_CONTINUE: case TOK_KW_DEFER: case TOK_KW_GROUP_SHARED:
    case TOK_KW_FAST: case TOK_KW_COMPTIME:
        return true;
    default:
        return false;
    }
}

static bool is_decl_start(TokenKind k) {
    switch (k) {
    case TOK_KW_FN: case TOK_KW_SPMD: case TOK_KW_KERNEL: case TOK_KW_STRUCT: case TOK_KW_PACKED:
    case TOK_KW_ENUM: case TOK_KW_RESOURCES: case TOK_KW_CONST: case TOK_KW_VAR: case TOK_KW_IMPORT: case TOK_KW_TYPE:
    case TOK_KW_PUB: case TOK_KW_EXTERN: case TOK_KW_TEST: case TOK_KW_BENCH: case TOK_AT:
        return true;
    default:
        return false;
    }
}

// Skips to the end of the current statement inside a block whose contents
// are at brace depth `depth`.
static void sync_stmt(Parser *p, u32 depth) {
    while (peek(p) != TOK_EOF) {
        if (p->brace_depth == depth) {
            TokenKind k = peek(p);
            if (k == TOK_SEMI) { advance(p); break; }
            if (k == TOK_RBRACE || is_stmt_keyword(k)) break;
        }
        if (p->brace_depth < depth) break;
        advance(p);
    }
    p->panic = false;
}

static void sync_decl(Parser *p) {
    while (peek(p) != TOK_EOF) {
        if (p->brace_depth == 0) {
            TokenKind k = peek(p);
            if (k == TOK_SEMI) { advance(p); break; }
            if (is_decl_start(k)) break;
        }
        advance(p);
    }
    p->panic = false;
}

// Inside a brace-delimited list (fields, enum values, struct literal): skip
// to the next ',' or the closing '}' at the list's own depth.
static void sync_list_item(Parser *p, u32 depth) {
    while (peek(p) != TOK_EOF && p->brace_depth >= depth) {
        if (p->brace_depth == depth && (peek(p) == TOK_COMMA || peek(p) == TOK_RBRACE)) break;
        advance(p);
    }
    p->panic = false;
}

// A repeated mistake inside one brace list (the same wrong separator on every
// field, say) is reported once: after the first error the list stays quiet
// until its closing '}', then the caller's panic state is restored.
typedef struct ListRecovery {
    u32  depth;
    bool outer_panic;
    bool errored;
} ListRecovery;

static ListRecovery list_recovery_begin(Parser *p) {
    return (ListRecovery){ p->brace_depth, p->panic, false };
}

static void list_recovery_item_start(Parser *p, ListRecovery *r) {
    p->panic = r->outer_panic || r->errored;
}

static void list_recovery_item_end(Parser *p, ListRecovery *r) {
    if (p->panic && !r->outer_panic) {
        if (!r->errored) r->errored = true;
        sync_list_item(p, r->depth);
    }
}

static void list_recovery_end(Parser *p, ListRecovery *r) {
    p->panic = r->outer_panic;
}

// ---------------------------------------------------------------------------
// Node and list helpers

static u32 node(Parser *p, NodeKind k, u32 tok, u32 a, u32 b, u32 c) {
    return ast_add(p->ast, k, tok, a, b, c);
}

static u32 error_node(Parser *p) { return node(p, N_ERROR, p->pos, 0, 0, 0); }

static u32 list_begin(Parser *p) { return p->sp; }

static void list_push(Parser *p, u32 n) {
    if (p->sp < p->stack_cap) p->stack[p->sp++] = n;
}

static u32 list_end(Parser *p, u32 mark) {
    u32 n = p->sp - mark;
    p->sp = mark;
    if (n == 0) return 0;
    u32 idx = ast_extra_push(p->ast, n);
    for (u32 i = 0; i < n; i++) ast_extra_push(p->ast, p->stack[mark + i]);
    return idx;
}

static u32 wrap_attrs(Parser *p, u32 attrs, u32 target) {
    if (!attrs) return target;
    return node(p, N_ATTRS, p->ast->token[target], attrs, target, 0);
}

// Every recursive entry point goes through these, so deeply nested input
// fails with a diagnostic, never a stack overflow.
static bool enter(Parser *p) {
    if (++p->depth > PARSE_MAX_DEPTH) {
        parse_error(p, DIAG_PARSE_TOO_DEEP, "nesting is deeper than %u levels", PARSE_MAX_DEPTH);
        return false;
    }
    return true;
}
static void leave(Parser *p) { p->depth--; }

static u32 parse_expr(Parser *p);
static u32 parse_type(Parser *p);
static u32 parse_stmt(Parser *p);
static u32 parse_block(Parser *p, const char *context);

// ---------------------------------------------------------------------------
// Expressions
//
// Precedence, lowest first (spec §5.4):
//   1 ||   2 &&   3 == != < <= > >= (non-associative)   4 |   5 ^   6 &
//   7 << >>   8 + - +| -|   9 * / % *|   then unary - ! ~ &, then postfix.

static int binary_precedence(TokenKind k) {
    switch (k) {
    case TOK_OR_OR:   return 1;
    case TOK_AND_AND: return 2;
    case TOK_EQ_EQ: case TOK_NOT_EQ: case TOK_LT: case TOK_LT_EQ: case TOK_GT: case TOK_GT_EQ:
        return 3;
    case TOK_PIPE:    return 4;
    case TOK_CARET:   return 5;
    case TOK_AMP:     return 6;
    case TOK_LSHIFT: case TOK_RSHIFT: return 7;
    case TOK_PLUS: case TOK_MINUS: case TOK_SAT_ADD: case TOK_SAT_SUB: return 8;
    case TOK_STAR: case TOK_SLASH: case TOK_PERCENT: case TOK_SAT_MUL: return 9;
    default: return 0;
    }
}

#define PREC_COMPARE 3

// Parses comma-separated expressions up to `close`; the opener is already consumed.
static u32 parse_expr_list(Parser *p, TokenKind close, const char *context) {
    u32 mark = list_begin(p);
    while (peek(p) != close && peek(p) != TOK_EOF) {
        u32 before = p->pos;
        list_push(p, parse_expr(p));
        if (p->pos == before || !accept(p, TOK_COMMA)) break;
    }
    expect(p, close, context);
    return list_end(p, mark);
}

// `name: value` pairs, used by extern spirv bindings.
static u32 parse_named_list(Parser *p, TokenKind close, const char *context) {
    u32 mark = list_begin(p);
    while (peek(p) != close && peek(p) != TOK_EOF) {
        u32 before = p->pos;
        u32 name = expect_ident(p, "for the argument");
        expect(p, TOK_COLON, "after the argument name");
        u32 value = parse_expr(p);
        list_push(p, node(p, N_NAMED_ARG, name, value, 0, 0));
        if (p->pos == before || !accept(p, TOK_COMMA)) break;
    }
    expect(p, close, context);
    return list_end(p, mark);
}

static bool is_type_name_expr(Parser *p, u32 n) {
    while (p->ast->kind[n] == N_FIELD) n = p->ast->a[n];
    return p->ast->kind[n] == N_IDENT;
}

static u32 parse_struct_literal(Parser *p, u32 type_name) {
    u32 open = advance(p);   // '{'
    ListRecovery r = list_recovery_begin(p);
    u32 mark = list_begin(p);
    bool rest = false;
    while (peek(p) != TOK_RBRACE && peek(p) != TOK_EOF) {
        u32 before = p->pos;
        if (accept(p, TOK_DOTDOT)) { rest = true; break; }   // T{ a = 1, .. }: the rest default
        list_recovery_item_start(p, &r);
        u32 name = expect_ident(p, "for the field in the struct literal");
        expect(p, TOK_EQ, "after the field name (struct literals use 'name = value')");
        u32 value = parse_expr(p);
        list_push(p, node(p, N_FIELD_INIT, name, value, 0, 0));
        list_recovery_item_end(p, &r);
        if (!accept(p, TOK_COMMA)) break;
        if (p->pos == before) advance(p);
    }
    list_recovery_end(p, &r);
    expect(p, TOK_RBRACE, rest ? "after '..' (it ends a struct literal)" : "to close the struct literal");
    u32 lit = node(p, N_STRUCT_LIT, open, type_name, list_end(p, mark), 0);
    if (rest) p->ast->flags[lit] |= NF_REST;
    return lit;
}

static u32 parse_primary(Parser *p) {
    u32 t = p->pos;
    switch (peek(p)) {
    case TOK_IDENT: {
        // The texture types are the only generic types, so `tex2d<` starts a
        // type even in an expression: bitcast(rwtex2d<u32>, index).
        static const char *generic[] = { "tex1d", "tex2d", "tex3d", "texcube", "rwtex1d", "rwtex2d", "rwtex3d" };
        if (p->toks->kind[t + 1] == TOK_LT) {
            for (u32 i = 0; i < ARRAY_COUNT(generic); i++) if (token_is_word(p, t, generic[i])) return parse_type(p);
        }
        advance(p);
        return node(p, N_IDENT, t, 0, 0, 0);
    }
    case TOK_INT:           advance(p); return node(p, N_INT, t, 0, 0, 0);
    case TOK_FLOAT:         advance(p); return node(p, N_FLOAT, t, 0, 0, 0);
    case TOK_STRING:        advance(p); return node(p, N_STRING, t, 0, 0, 0);
    case TOK_FSTRING:       advance(p); return node(p, N_FSTRING, t, 0, 0, 0);
    case TOK_FSTR_HEAD: {
        // f"text {expr:spec} text": the lexer gives the text before the first
        // hole, the hole's tokens, then a MID (spec, text, next hole) or TAIL.
        advance(p);
        u32 mark = list_begin(p);
        for (;;) {
            u32 value = parse_expr(p);
            if (peek(p) != TOK_FSTR_MID && peek(p) != TOK_FSTR_TAIL) {
                char buf[64];
                const char *found = describe_current(p, buf, sizeof buf);
                parse_error(p, DIAG_PARSE_EXPECTED, "expected '}' to close the f-string's hole, found %s", found);
                u32 depth = 0;   // skip to this f-string's next MID or TAIL (nested f-strings have their own)
                while (peek(p) != TOK_EOF) {
                    TokenKind k = peek(p);
                    if (depth == 0 && (k == TOK_FSTR_MID || k == TOK_FSTR_TAIL)) break;
                    if (k == TOK_FSTR_HEAD) depth++;
                    if (k == TOK_FSTR_TAIL && depth) depth--;
                    advance(p);
                }
                if (peek(p) == TOK_EOF) break;
            }
            u32 close = advance(p);
            list_push(p, node(p, N_FSTR_HOLE, close, value, 0, 0));
            if (p->toks->kind[close] == TOK_FSTR_TAIL) break;
        }
        return node(p, N_FSTRING, t, list_end(p, mark), 0, 0);
    }
    case TOK_KW_TRUE:
    case TOK_KW_FALSE:      advance(p); return node(p, N_BOOL, t, 0, 0, 0);
    case TOK_KW_UNDEFINED:  advance(p); return node(p, N_UNDEFINED, t, 0, 0, 0);
    case TOK_KW_NULLPTR:    advance(p); return node(p, N_NULL_LIT, t, 0, 0, 0);
    case TOK_LPAREN: {
        advance(p);
        u32 e = parse_expr(p);
        if (peek(p) == TOK_COMMA) {                       // (a, b): a tuple value
            u32 mark = list_begin(p);
            list_push(p, e);
            while (accept(p, TOK_COMMA) && peek(p) != TOK_RPAREN) {
                u32 before = p->pos;
                list_push(p, parse_expr(p));
                if (p->pos == before) break;
            }
            expect(p, TOK_RPAREN, "to close the tuple");
            return node(p, N_TUPLE_LIT, t, list_end(p, mark), 0, 0);
        }
        expect(p, TOK_RPAREN, "to close the parenthesized expression");
        return e;
    }
    case TOK_LBRACKET: {
        // A type where an expression goes (a type argument: mem.alloc(a, []const u8, n)):
        // `[]` then a type, or `[N]` then a type name or `*`. Anything else is an
        // array literal.
        u32 close = t + 1, depth = 1, commas = 0;
        while (close < p->toks->count && p->toks->kind[close] != TOK_EOF) {
            TokenKind k = (TokenKind)p->toks->kind[close];
            if (k == TOK_LBRACKET || k == TOK_LPAREN || k == TOK_LBRACE) depth++;
            if (k == TOK_RBRACKET || k == TOK_RPAREN || k == TOK_RBRACE) { if (--depth == 0) break; }
            if (k == TOK_COMMA && depth == 1) commas++;
            close++;
        }
        TokenKind after = close + 1 < p->toks->count ? (TokenKind)p->toks->kind[close + 1] : TOK_EOF;
        bool empty = close == t + 1;
        if ((empty && (after == TOK_IDENT || after == TOK_KW_CONST || after == TOK_STAR || after == TOK_LBRACKET)) ||
            (!empty && !commas && (after == TOK_IDENT || after == TOK_STAR))) {
            return parse_type(p);
        }
        advance(p);
        u32 items = parse_expr_list(p, TOK_RBRACKET, "to close the array literal");
        return node(p, N_ARRAY_LIT, t, items, 0, 0);
    }
    case TOK_STAR:   // *T: there is no prefix * in expressions, so this is a pointer type
        return parse_type(p);
    case TOK_KW_FN: case TOK_KW_EXTERN:   // a function type, as a type argument
        return parse_type(p);
    case TOK_LBRACE:
        // `{ name = value, .. }`: a struct literal whose type comes from where it
        // goes (an argument, a field, `let x: T =`, a return). A statement that
        // starts with '{' is a block (parse_stmt sees it first), and every other
        // '{' follows a type name or a parenthesized header, so here it is a literal.
        return parse_struct_literal(p, 0);
    case TOK_DOT: {
        // `.member`: an enum value whose enum comes from where it goes.
        advance(p);
        u32 name = expect_ident(p, "after '.' (an enum value is written '.member' where its type is known)");
        return node(p, N_ENUM_LIT, name, 0, 0, 0);
    }
    default: {
        char buf[64];
        const char *found = describe_current(p, buf, sizeof buf);
        parse_error(p, DIAG_PARSE_EXPECTED_EXPR, "expected an expression, found %s", found);
        return error_node(p);
    }
    }
}

static u32 parse_postfix(Parser *p) {
    u32 e = parse_primary(p);
    for (;;) {
        u32 t = p->pos;
        switch (peek(p)) {
        case TOK_LPAREN: {
            advance(p);
            u32 args = parse_expr_list(p, TOK_RPAREN, "to close the argument list");
            e = node(p, N_CALL, t, e, args, 0);
        } break;

        case TOK_LBRACKET: {
            advance(p);
            if (accept(p, TOK_DOTDOT)) {                         // a[..] or a[..hi]
                u32 hi = peek(p) != TOK_RBRACKET ? parse_expr(p) : 0;
                e = node(p, N_SLICE, t, e, node(p, N_RANGE, t, 0, hi, 0), 0);
            } else {
                u32 x = parse_expr(p);
                u32 op = p->pos;
                if (accept(p, TOK_DOTDOT)) {                     // a[lo..] or a[lo..hi]
                    u32 hi = peek(p) != TOK_RBRACKET ? parse_expr(p) : 0;
                    e = node(p, N_SLICE, t, e, node(p, N_RANGE, op, x, hi, 0), 0);
                } else if (accept(p, TOK_PLUS_COLON)) {          // a[offset +: width]
                    u32 w = parse_expr(p);
                    e = node(p, N_PART_SELECT, op, e, x, w);
                } else {
                    e = node(p, N_INDEX, t, e, x, 0);
                }
            }
            expect(p, TOK_RBRACKET, "to close the index");
        } break;

        case TOK_DOT: {
            advance(p);
            if (peek(p) == TOK_STAR) {                           // p.*: what the pointer points to
                e = node(p, N_DEREF, advance(p), e, 0, 0);
                break;
            }
            u32 name = expect_ident(p, "after '.'");
            e = node(p, N_FIELD, name, e, 0, 0);
        } break;

        case TOK_LBRACE:
            // `Name{` and `module.Name{` start a struct literal. Conditions are
            // always parenthesized, so `if (x) {` can never be mistaken for one.
            if (!is_type_name_expr(p, e)) return e;
            e = parse_struct_literal(p, e);
            break;

        default:
            return e;
        }
    }
}

static u32 parse_unary(Parser *p) {
    TokenKind k = peek(p);
    if (k == TOK_MINUS || k == TOK_BANG || k == TOK_TILDE || k == TOK_AMP) {
        if (!enter(p)) { leave(p); return error_node(p); }
        u32 op = advance(p);
        u32 operand = parse_unary(p);
        leave(p);
        return node(p, N_UNARY, op, operand, 0, 0);
    }
    return parse_postfix(p);
}

static u32 parse_binary(Parser *p, int min_prec) {
    u32 lhs = parse_unary(p);
    bool lhs_is_compare = false;
    for (;;) {
        TokenKind k = peek(p);
        int prec = binary_precedence(k);
        if (prec == 0 || prec < min_prec) break;
        if (prec == PREC_COMPARE && lhs_is_compare) {
            parse_error(p, DIAG_PARSE_CHAINED_COMPARE,
                        "comparisons cannot be chained; combine them with '&&' instead");
        }
        u32 op = advance(p);
        u32 rhs = parse_binary(p, prec + 1);
        lhs = node(p, N_BINARY, op, lhs, rhs, 0);
        lhs_is_compare = prec == PREC_COMPARE;
    }
    return lhs;
}

static u32 parse_expr(Parser *p) {
    if (!enter(p)) { leave(p); return error_node(p); }
    u32 e = parse_binary(p, 1);
    leave(p);
    return e;
}

static u32 parse_range(Parser *p) {
    u32 lo = parse_expr(p);
    u32 dots = expect(p, TOK_DOTDOT, "in the range (ranges are written 'lo..hi')");
    u32 hi = parse_expr(p);
    return node(p, N_RANGE, dots, lo, hi, 0);
}

// ---------------------------------------------------------------------------
// Types

static u32 parse_name_path(Parser *p, const char *context) {
    u32 t = expect_ident(p, context);
    u32 n = node(p, N_IDENT, t, 0, 0, 0);
    while (peek(p) == TOK_DOT && peek_n(p, 1) == TOK_IDENT) {
        advance(p);
        u32 f = advance(p);
        n = node(p, N_FIELD, f, n, 0, 0);
    }
    return n;
}

static u32 parse_type_inner(Parser *p) {
    u32 t = p->pos;
    switch (peek(p)) {
    case TOK_KW_UNIFORM:
    case TOK_KW_VARYING: {
        bool uniform = peek(p) == TOK_KW_UNIFORM;
        advance(p);
        u32 inner = parse_type(p);
        u32 n = node(p, N_TYPE_QUAL, t, inner, 0, 0);
        p->ast->flags[n] |= uniform ? NF_UNIFORM : NF_VARYING;
        return n;
    }
    case TOK_LBRACKET: {
        advance(p);
        if (accept(p, TOK_RBRACKET)) {                              // []T, []const T
            bool is_const = accept(p, TOK_KW_CONST);
            u32 elem = parse_type(p);
            u32 n = node(p, N_TYPE_SLICE, t, elem, 0, 0);
            if (is_const) p->ast->flags[n] |= NF_CONST;
            return n;
        }
        u32 len = parse_expr(p);                                    // [N]T
        expect(p, TOK_RBRACKET, "after the array length");
        u32 elem = parse_type(p);
        return node(p, N_TYPE_ARRAY, t, len, elem, 0);
    }
    case TOK_STAR: {
        advance(p);
        bool is_const = accept(p, TOK_KW_CONST);
        u32 elem = parse_type(p);
        u32 n = node(p, N_TYPE_PTR, t, elem, 0, 0);
        if (is_const) p->ast->flags[n] |= NF_CONST;
        return n;
    }
    case TOK_LPAREN: {                                              // (A, B): return tuples
        advance(p);
        u32 mark = list_begin(p);
        while (peek(p) != TOK_RPAREN && peek(p) != TOK_EOF) {
            u32 before = p->pos;
            list_push(p, parse_type(p));
            if (p->pos == before || !accept(p, TOK_COMMA)) break;
        }
        expect(p, TOK_RPAREN, "to close the tuple type");
        return node(p, N_TYPE_TUPLE, t, list_end(p, mark), 0, 0);
    }
    case TOK_KW_TYPE:
        advance(p);
        return node(p, N_TYPE_TYPE, t, 0, 0, 0);
    case TOK_KW_EXTERN:   // extern "C" fn(A) -> R: a C function pointer
    case TOK_KW_FN: {     // fn(A, B) -> R: a Lane function as a value
        bool c_abi = accept(p, TOK_KW_EXTERN);
        if (c_abi) {
            u32 abi = p->pos;
            expect(p, TOK_STRING, "after 'extern' (a C function pointer type is extern \"C\" fn(...))");
            if (!(p->toks->length[abi] == 3 && p->text.ptr[p->toks->offset[abi] + 1] == 'C')) {
                parse_error_at(p, p->toks->offset[abi], p->toks->length[abi], DIAG_PARSE_BAD_EXTERN,
                               "unknown ABI; only extern \"C\" is supported");
            }
        }
        expect(p, TOK_KW_FN, "in the function type");
        expect(p, TOK_LPAREN, "to start the function type's parameters");
        u32 mark = list_begin(p);
        while (peek(p) != TOK_RPAREN && peek(p) != TOK_EOF) {
            u32 before = p->pos;
            list_push(p, parse_type(p));
            if (p->pos == before || !accept(p, TOK_COMMA)) break;
        }
        expect(p, TOK_RPAREN, "to close the function type's parameters");
        u32 params = list_end(p, mark);
        u32 ret = accept(p, TOK_ARROW) ? parse_type(p) : 0;
        u32 n = node(p, N_TYPE_FN, t, params, ret, 0);
        if (c_abi) p->ast->flags[n] |= NF_EXTERN_C;
        return n;
    }
    case TOK_IDENT: {
        u32 name = parse_name_path(p, "for the type");
        if (peek(p) != TOK_LT) return name;
        u32 lt = advance(p);                                        // tex2d<f32x4>
        u32 mark = list_begin(p);
        while (peek(p) != TOK_GT && peek(p) != TOK_EOF) {
            u32 before = p->pos;
            list_push(p, parse_type(p));
            if (p->pos == before || !accept(p, TOK_COMMA)) break;
        }
        expect_close_angle(p);
        return node(p, N_TYPE_GENERIC, lt, name, list_end(p, mark), 0);
    }
    default: {
        char buf[64];
        const char *found = describe_current(p, buf, sizeof buf);
        parse_error(p, DIAG_PARSE_EXPECTED_TYPE, "expected a type, found %s", found);
        return error_node(p);
    }
    }
}

static u32 parse_type(Parser *p) {
    if (!enter(p)) { leave(p); return error_node(p); }
    u32 n = parse_type_inner(p);
    leave(p);
    return n;
}

// ---------------------------------------------------------------------------
// Statements

static void expect_semi(Parser *p, const char *context) { expect(p, TOK_SEMI, context); }

static bool is_assign_op(TokenKind k) {
    switch (k) {
    case TOK_EQ: case TOK_PLUS_EQ: case TOK_MINUS_EQ: case TOK_STAR_EQ: case TOK_SLASH_EQ:
    case TOK_PERCENT_EQ: case TOK_AMP_EQ: case TOK_PIPE_EQ: case TOK_CARET_EQ:
    case TOK_LSHIFT_EQ: case TOK_RSHIFT_EQ:
        return true;
    default:
        return false;
    }
}

static u32 parse_attrs(Parser *p) {
    if (peek(p) != TOK_AT) return 0;
    u32 mark = list_begin(p);
    while (peek(p) == TOK_AT) {
        advance(p);
        u32 name = expect_ident(p, "after '@'");
        u32 args = 0;
        if (accept(p, TOK_LPAREN)) args = parse_expr_list(p, TOK_RPAREN, "to close the attribute arguments");
        list_push(p, node(p, N_ATTR, name, args, 0, 0));
    }
    return list_end(p, mark);
}

static u32 parse_block(Parser *p, const char *context) {
    u32 open = p->pos;
    if (peek(p) != TOK_LBRACE) {
        expect(p, TOK_LBRACE, context);
        return node(p, N_BLOCK, open, 0, 0, 0);
    }
    advance(p);
    u32 depth = p->brace_depth;
    u32 mark = list_begin(p);
    while (peek(p) != TOK_RBRACE && peek(p) != TOK_EOF && p->brace_depth >= depth) {
        u32 before = p->pos;
        u32 s = parse_stmt(p);
        if (s) list_push(p, s);
        if (p->panic) sync_stmt(p, depth);
        if (p->pos == before) advance(p);
    }
    expect(p, TOK_RBRACE, "to close the block");
    return node(p, N_BLOCK, open, list_end(p, mark), 0, 0);
}

static u32 parse_const(Parser *p) {
    advance(p);   // const
    u32 name = expect_ident(p, "for the constant");
    u32 type = accept(p, TOK_COLON) ? parse_type(p) : 0;
    expect(p, TOK_EQ, "before the constant's value");
    u32 value = parse_expr(p);
    expect_semi(p, "after the constant");
    return node(p, N_CONST, name, type, value, 0);
}

static u32 parse_var(Parser *p, u16 flags) {
    expect(p, TOK_KW_VAR, "after 'group_shared'");
    u32 name = expect_ident(p, "for the variable");
    u32 type = accept(p, TOK_COLON) ? parse_type(p) : 0;
    u32 init = accept(p, TOK_EQ) ? parse_expr(p) : 0;
    expect_semi(p, "after the variable declaration");
    u32 n = node(p, N_VAR, name, type, init, 0);
    p->ast->flags[n] |= flags;
    return n;
}

// `let (a, b) = f();` and `var (a, b) = f();` (every name a var).
static u32 parse_tuple_decl(Parser *p, u32 kw) {
    accept(p, TOK_LPAREN);
    u32 mark = list_begin(p);
    while (peek(p) != TOK_RPAREN && peek(p) != TOK_EOF) {
        u32 before = p->pos;
        u32 t = expect_ident(p, "in the destructuring pattern");
        list_push(p, node(p, N_IDENT, t, 0, 0, 0));
        if (p->pos == before || !accept(p, TOK_COMMA)) break;
    }
    expect(p, TOK_RPAREN, "to close the destructuring pattern");
    u32 names = list_end(p, mark);
    expect(p, TOK_EQ, "after the destructuring pattern");
    u32 init = parse_expr(p);
    expect_semi(p, "after the declaration");
    u32 n = node(p, N_LET_TUPLE, kw, names, init, 0);
    if (p->toks->kind[kw] == TOK_KW_VAR) p->ast->flags[n] |= NF_MUTABLE;
    return n;
}

static u32 parse_let(Parser *p) {
    u32 kw = advance(p);   // let
    if (peek(p) == TOK_LPAREN) return parse_tuple_decl(p, kw);
    u32 name = expect_ident(p, "after 'let'");
    u32 type = accept(p, TOK_COLON) ? parse_type(p) : 0;
    expect(p, TOK_EQ, "('let' needs an initial value)");
    u32 init = parse_expr(p);
    expect_semi(p, "after the declaration");
    return node(p, N_LET, name, type, init, 0);
}

static u32 parse_if(Parser *p) {
    u32 kw = advance(p);   // if
    expect(p, TOK_LPAREN, "after 'if'");
    u32 cond = parse_expr(p);
    expect(p, TOK_RPAREN, "after the condition");
    u32 then_block = parse_block(p, "after the condition (braces are required)");
    u32 else_part = 0;
    if (accept(p, TOK_KW_ELSE)) {
        else_part = peek(p) == TOK_KW_IF ? parse_if(p) : parse_block(p, "after 'else' (braces are required)");
    }
    return node(p, N_IF, kw, cond, then_block, else_part);
}

static u32 parse_while(Parser *p) {
    u32 kw = advance(p);
    expect(p, TOK_LPAREN, "after 'while'");
    u32 cond = parse_expr(p);
    expect(p, TOK_RPAREN, "after the condition");
    u32 body = parse_block(p, "after the condition (braces are required)");
    return node(p, N_WHILE, kw, cond, body, 0);
}

static u32 parse_for(Parser *p) {
    advance(p);   // for
    expect(p, TOK_LPAREN, "after 'for'");
    u32 var = expect_ident(p, "for the loop variable");
    expect(p, TOK_KW_IN, "after the loop variable ('for (i in 0..n)')");
    u32 range = parse_range(p);
    u32 step = 0;
    if (token_is_word(p, p->pos, "step")) {
        advance(p);
        step = parse_expr(p);
    }
    expect(p, TOK_RPAREN, "to close the loop header");
    u32 body = parse_block(p, "for the loop body (braces are required)");
    return node(p, N_FOR, var, range, body, step);
}

static u32 parse_foreach(Parser *p) {
    u32 kw = advance(p);
    expect(p, TOK_LPAREN, "after 'foreach'");
    u32 mark = list_begin(p);
    for (;;) {
        u32 before = p->pos;
        u32 var = expect_ident(p, "for the loop variable");
        expect(p, TOK_KW_IN, "after the loop variable ('foreach (i in 0..n)')");
        u32 range = parse_range(p);
        list_push(p, node(p, N_FOREACH_DIM, var, range, 0, 0));
        if (p->pos == before || !accept(p, TOK_COMMA)) break;
    }
    expect(p, TOK_RPAREN, "to close the loop header");
    u32 dims = list_end(p, mark);
    u32 body = parse_block(p, "for the loop body (braces are required)");
    return node(p, N_FOREACH, kw, dims, body, 0);
}

static u32 parse_switch(Parser *p) {
    u32 kw = advance(p);
    expect(p, TOK_LPAREN, "after 'switch'");
    u32 value = parse_expr(p);
    expect(p, TOK_RPAREN, "after the switch value");
    expect(p, TOK_LBRACE, "to start the switch body");
    u32 mark = list_begin(p);
    while (peek(p) != TOK_RBRACE && peek(p) != TOK_EOF) {
        u32 before = p->pos;
        u32 t = p->pos;
        u32 values = 0;
        bool is_default = false;
        if (accept(p, TOK_KW_DEFAULT)) {
            is_default = true;
        } else if (accept(p, TOK_KW_CASE)) {
            u32 vmark = list_begin(p);
            for (;;) {
                u32 vb = p->pos;
                list_push(p, parse_expr(p));
                if (p->pos == vb || !accept(p, TOK_COMMA)) break;
            }
            values = list_end(p, vmark);
        } else {
            char buf[64];
            const char *found = describe_current(p, buf, sizeof buf);
            parse_error(p, DIAG_PARSE_EXPECTED, "expected 'case' or 'default' in the switch, found %s", found);
            break;
        }
        expect(p, TOK_COLON, is_default ? "after 'default'" : "after the case values");
        u32 body = parse_block(p, "for the case body (braces are required; there is no fall-through)");
        u32 c = node(p, N_CASE, t, values, body, 0);
        if (is_default) p->ast->flags[c] |= NF_DEFAULT;
        list_push(p, c);
        if (p->pos == before) advance(p);
    }
    u32 cases = list_end(p, mark);
    expect(p, TOK_RBRACE, "to close the switch");
    return node(p, N_SWITCH, kw, value, cases, 0);
}

static u32 parse_stmt_inner(Parser *p) {
    u32 t = p->pos;
    if (peek(p) == TOK_IDENT && token_is_word(p, t, "discard") && peek_n(p, 1) == TOK_SEMI) {
        advance(p);                                  // `discard;`: a keyword only as a statement of its own
        expect_semi(p, "after 'discard'");
        return node(p, N_DISCARD, t, 0, 0, 0);
    }
    switch (peek(p)) {
    case TOK_LBRACE:          return parse_block(p, "");
    case TOK_KW_LET:          return parse_let(p);
    case TOK_KW_VAR:
        if (peek_n(p, 1) == TOK_LPAREN) return parse_tuple_decl(p, advance(p));   // var (a, b) = f();
        return parse_var(p, 0);
    case TOK_KW_CONST:        return parse_const(p);
    case TOK_KW_GROUP_SHARED: advance(p); return parse_var(p, NF_GROUP_SHARED);
    case TOK_KW_IF:           return parse_if(p);
    case TOK_KW_WHILE:        return parse_while(p);
    case TOK_KW_FOR:          return parse_for(p);
    case TOK_KW_FOREACH:      return parse_foreach(p);
    case TOK_KW_SWITCH:       return parse_switch(p);
    case TOK_KW_RETURN: {
        advance(p);
        u32 value = peek(p) != TOK_SEMI ? parse_expr(p) : 0;
        expect_semi(p, "after the return statement");
        return node(p, N_RETURN, t, value, 0, 0);
    }
    case TOK_KW_BREAK:
        advance(p);
        expect_semi(p, "after 'break'");
        return node(p, N_BREAK, t, 0, 0, 0);
    case TOK_KW_CONTINUE:
        advance(p);
        expect_semi(p, "after 'continue'");
        return node(p, N_CONTINUE, t, 0, 0, 0);
    case TOK_KW_DEFER: {
        advance(p);
        u32 s = parse_stmt(p);
        return node(p, N_DEFER, t, s, 0, 0);
    }
    case TOK_KW_COMPTIME: {
        // comptime for: unrolled at compile time; comptime if: only the side its
        // compile-time condition picks is checked and compiled.
        advance(p);
        if (peek(p) != TOK_KW_FOR && peek(p) != TOK_KW_IF) {
            char buf[64];
            parse_error(p, DIAG_PARSE_EXPECTED, "expected 'for' or 'if' after 'comptime', found %s",
                        describe_current(p, buf, sizeof buf));
            return error_node(p);
        }
        u32 s = peek(p) == TOK_KW_FOR ? parse_for(p) : parse_if(p);
        for (u32 x = s; x && p->ast->kind[x] == N_IF; x = p->ast->c[x]) p->ast->flags[x] |= NF_COMPTIME;
        if (p->ast->kind[s] == N_FOR) p->ast->flags[s] |= NF_COMPTIME;
        return s;
    }
    case TOK_KW_FAST: {
        advance(p);
        u32 b = parse_block(p, "after 'fast'");
        p->ast->flags[b] |= NF_FAST;
        return b;
    }
    case TOK_AT: {
        u32 attrs = parse_attrs(p);
        return wrap_attrs(p, attrs, parse_stmt(p));
    }
    default: {
        u32 e = parse_expr(p);
        u32 s;
        if (is_assign_op(peek(p))) {
            u32 op = advance(p);
            u32 rhs = parse_expr(p);
            s = node(p, N_ASSIGN, op, e, rhs, 0);
        } else {
            s = node(p, N_EXPR_STMT, t, e, 0, 0);
        }
        expect_semi(p, "after the statement");
        return s;
    }
    }
}

static u32 parse_stmt(Parser *p) {
    if (!enter(p)) { leave(p); return error_node(p); }
    u32 s = parse_stmt_inner(p);
    leave(p);
    return s;
}

// ---------------------------------------------------------------------------
// Declarations

static u32 parse_params(Parser *p) {
    expect(p, TOK_LPAREN, "to start the parameter list");
    u32 mark = list_begin(p);
    while (peek(p) != TOK_RPAREN && peek(p) != TOK_EOF) {
        u32 before = p->pos;
        u32 attrs = parse_attrs(p);
        bool is_comptime = accept(p, TOK_KW_COMPTIME);
        u32 name = expect_ident(p, "for the parameter");
        expect(p, TOK_COLON, "after the parameter name (parameters are written 'name: type')");
        u32 type = parse_type(p);
        u32 n = node(p, N_PARAM, name, type, 0, 0);
        if (is_comptime) p->ast->flags[n] |= NF_COMPTIME;
        list_push(p, wrap_attrs(p, attrs, n));
        if (p->pos == before || !accept(p, TOK_COMMA)) break;
    }
    expect(p, TOK_RPAREN, "to close the parameter list");
    return list_end(p, mark);
}

static u32 parse_spirv_binding(Parser *p) {
    u32 op = expect_ident(p, "naming the SPIR-V instruction (for example OpReadClockKHR)");
    u32 operands = accept(p, TOK_LPAREN) ? parse_named_list(p, TOK_RPAREN, "to close the operand list") : 0;
    u32 meta = accept(p, TOK_LBRACKET) ? parse_named_list(p, TOK_RBRACKET, "to close the capability list") : 0;
    return node(p, N_SPIRV_BINDING, op, operands, meta, 0);
}

// `flags` carries pub/extern; `abi` is the "C" string node for extern "C".
static u32 parse_fn(Parser *p, u16 flags, u32 abi) {
    if (peek(p) == TOK_KW_SPMD) {
        advance(p);
        flags |= NF_SPMD;
    }
    if (peek(p) == TOK_KW_KERNEL) {
        if (flags & NF_SPMD) {
            parse_error(p, DIAG_PARSE_SPMD_KERNEL, "'spmd' is implied by 'kernel'; remove 'spmd'");
        }
        advance(p);
        flags |= NF_KERNEL;
    } else if (is_stage_start(p)) {               // vertex name(...) / fragment name(...)
        flags |= token_is_word(p, p->pos, "vertex") ? NF_VERTEX : NF_FRAGMENT;
        advance(p);
    } else {
        expect(p, TOK_KW_FN, (flags & NF_SPMD) ? "after 'spmd'" : "to start the function");
    }

    u32 name = expect_ident(p, "for the function");
    FnExtra fn = {0};
    fn.params = parse_params(p);
    if (accept(p, TOK_ARROW)) fn.ret = parse_type(p);

    if (flags & NF_KERNEL) {                       // grid(2) group(8, 8)
        u32 mark = list_begin(p);
        while (peek(p) == TOK_IDENT && peek_n(p, 1) == TOK_LPAREN) {
            u32 t = advance(p);
            advance(p);
            u32 args = parse_expr_list(p, TOK_RPAREN, "to close the kernel attribute");
            list_push(p, node(p, N_ATTR, t, args, 0, 0));
        }
        fn.attrs = list_end(p, mark);
    }

    if (flags & NF_EXTERN_C) {
        fn.binding = abi;
        // A body: a Lane function C can call (a callback); none: a C function Lane calls.
        if (peek(p) == TOK_LBRACE) fn.body = parse_block(p, "for the function body");
        else expect_semi(p, "after the extern declaration (or a body: a Lane function C calls)");
    } else if (flags & NF_EXTERN_SPIRV) {
        expect(p, TOK_EQ, "before the SPIR-V instruction ('= OpName')");
        fn.binding = parse_spirv_binding(p);
        expect_semi(p, "after the extern declaration");
    } else if (accept(p, TOK_SEMI)) {
        // Body-less declaration: only valid with @builtin("..."); the checker enforces that.
    } else {
        fn.body = parse_block(p, "for the function body");
    }

    u32 e = ast_extra_push(p->ast, fn.params);
    ast_extra_push(p->ast, fn.ret);
    ast_extra_push(p->ast, fn.body);
    ast_extra_push(p->ast, fn.attrs);
    ast_extra_push(p->ast, fn.binding);

    u32 n = node(p, N_FN, name, e, 0, 0);
    p->ast->flags[n] |= flags;
    return n;
}

static u32 parse_extern(Parser *p, u16 flags) {
    advance(p);   // extern
    u32 t = p->pos;
    if (peek(p) == TOK_STRING) {
        advance(p);
        if (!(p->toks->length[t] == 3 && p->text.ptr[p->toks->offset[t] + 1] == 'C')) {
            parse_error_at(p, p->toks->offset[t], p->toks->length[t], DIAG_PARSE_BAD_EXTERN,
                           "unknown ABI; only extern \"C\" is supported");
        }
        return parse_fn(p, flags | NF_EXTERN_C, node(p, N_STRING, t, 0, 0, 0));
    }
    if (token_is_word(p, t, "spirv")) {
        advance(p);
        return parse_fn(p, flags | NF_EXTERN_SPIRV, 0);
    }
    parse_error(p, DIAG_PARSE_BAD_EXTERN, "expected \"C\" or spirv after 'extern'");
    return error_node(p);
}

static u32 parse_field_list(Parser *p) {
    expect(p, TOK_LBRACE, "to start the field list");
    ListRecovery r = list_recovery_begin(p);
    u32 mark = list_begin(p);
    while (peek(p) != TOK_RBRACE && peek(p) != TOK_EOF) {
        u32 before = p->pos;
        list_recovery_item_start(p, &r);
        u32 attrs = parse_attrs(p);
        u32 name = expect_ident(p, "for the field");
        expect(p, TOK_COLON, "after the field name (fields are written 'name: type')");
        u32 type = parse_type(p);
        u32 def = accept(p, TOK_EQ) ? parse_expr(p) : 0;   // name: T = default
        list_push(p, wrap_attrs(p, attrs, node(p, N_FIELD_DECL, name, type, def, 0)));
        if (peek(p) != TOK_COMMA && peek(p) != TOK_RBRACE) expect(p, TOK_COMMA, "between fields");
        list_recovery_item_end(p, &r);
        if (!accept(p, TOK_COMMA)) break;
        if (p->pos == before) advance(p);
    }
    list_recovery_end(p, &r);
    expect(p, TOK_RBRACE, "to close the field list");
    return list_end(p, mark);
}

static u32 parse_struct(Parser *p) {
    if (accept(p, TOK_KW_PACKED)) {
        expect(p, TOK_KW_STRUCT, "after 'packed'");
        u32 name = expect_ident(p, "for the packed struct");
        expect(p, TOK_COLON, "after the name (a packed struct needs a backing type: 'packed struct F : u32')");
        u32 backing = parse_type(p);
        u32 fields = parse_field_list(p);
        return node(p, N_PACKED_STRUCT, name, fields, backing, 0);
    }
    advance(p);   // struct
    u32 name = expect_ident(p, "for the struct");
    u32 fields = parse_field_list(p);
    return node(p, N_STRUCT, name, fields, 0, 0);
}

static u32 parse_resources(Parser *p) {
    advance(p);
    u32 name = expect_ident(p, "for the resources block");
    u32 fields = parse_field_list(p);
    return node(p, N_RESOURCES, name, fields, 0, 0);
}

static u32 parse_enum(Parser *p) {
    advance(p);
    u32 name = expect_ident(p, "for the enum");
    expect(p, TOK_COLON, "after the name (an enum needs a backing type: 'enum Op : u3')");
    u32 backing = parse_type(p);
    expect(p, TOK_LBRACE, "to start the enum values");
    ListRecovery r = list_recovery_begin(p);
    u32 mark = list_begin(p);
    while (peek(p) != TOK_RBRACE && peek(p) != TOK_EOF) {
        u32 before = p->pos;
        list_recovery_item_start(p, &r);
        u32 v = expect_ident(p, "for the enum value");
        u32 value = accept(p, TOK_EQ) ? parse_expr(p) : 0;
        list_push(p, node(p, N_ENUM_VALUE, v, value, 0, 0));
        if (peek(p) != TOK_COMMA && peek(p) != TOK_RBRACE) expect(p, TOK_COMMA, "between enum values");
        list_recovery_item_end(p, &r);
        if (!accept(p, TOK_COMMA)) break;
        if (p->pos == before) advance(p);
    }
    list_recovery_end(p, &r);
    expect(p, TOK_RBRACE, "to close the enum");
    return node(p, N_ENUM, name, backing, list_end(p, mark), 0);
}

// union Action : u8 { none, move: Move, delete: u32 }: a variant without a
// type carries nothing.
static u32 parse_union(Parser *p) {
    advance(p);   // union
    u32 name = expect_ident(p, "for the union");
    u32 tag = accept(p, TOK_COLON) ? parse_type(p) : 0;
    expect(p, TOK_LBRACE, "to start the union's variants");
    ListRecovery r = list_recovery_begin(p);
    u32 mark = list_begin(p);
    while (peek(p) != TOK_RBRACE && peek(p) != TOK_EOF) {
        u32 before = p->pos;
        list_recovery_item_start(p, &r);
        u32 attrs = parse_attrs(p);
        u32 v = expect_ident(p, "for the variant");
        u32 type = accept(p, TOK_COLON) ? parse_type(p) : 0;
        list_push(p, wrap_attrs(p, attrs, node(p, N_FIELD_DECL, v, type, 0, 0)));
        if (peek(p) != TOK_COMMA && peek(p) != TOK_RBRACE) expect(p, TOK_COMMA, "between variants");
        list_recovery_item_end(p, &r);
        if (!accept(p, TOK_COMMA)) break;
        if (p->pos == before) advance(p);
    }
    list_recovery_end(p, &r);
    expect(p, TOK_RBRACE, "to close the union");
    return node(p, N_UNION, name, list_end(p, mark), tag, 0);
}

static u32 parse_import(Parser *p) {
    u32 kw = advance(p);
    u32 path = parse_name_path(p, "for the module to import");
    u32 alias = 0;
    if (accept(p, TOK_KW_AS)) {
        u32 t = expect_ident(p, "after 'as'");
        alias = node(p, N_IDENT, t, 0, 0, 0);
    }
    expect_semi(p, "after the import");
    return node(p, N_IMPORT, kw, path, alias, 0);
}

// type Name = T;   another name for T (the same type, as a C typedef)
static u32 parse_type_alias(Parser *p) {
    advance(p);
    u32 name = expect(p, TOK_IDENT, "naming the type");
    expect(p, TOK_EQ, "before the aliased type");
    u32 aliased = parse_type(p);
    expect_semi(p, "after the type alias");
    return node(p, N_TYPE_ALIAS, name, aliased, 0, 0);
}

static u32 parse_test(Parser *p, NodeKind kind) {
    advance(p);
    u32 name = expect(p, TOK_STRING, kind == N_TEST ? "naming the test" : "naming the benchmark");
    u32 body = parse_block(p, "for the body");
    return node(p, kind, name, body, 0, 0);
}

static u32 parse_decl(Parser *p) {
    u32 attrs = parse_attrs(p);
    u16 flags = accept(p, TOK_KW_PUB) ? NF_PUB : 0;
    u32 d;
    switch (peek(p)) {
    case TOK_KW_IMPORT:    d = parse_import(p); break;
    case TOK_KW_CONST:     d = parse_const(p); break;
    case TOK_KW_VAR:       d = parse_var(p, 0); break;
    case TOK_KW_FN:
    case TOK_KW_SPMD:
    case TOK_KW_KERNEL:    d = parse_fn(p, 0, 0); break;
    case TOK_KW_EXTERN:    d = parse_extern(p, 0); break;
    case TOK_KW_STRUCT:
    case TOK_KW_PACKED:    d = parse_struct(p); break;
    case TOK_KW_RESOURCES: d = parse_resources(p); break;
    case TOK_KW_ENUM:      d = parse_enum(p); break;
    case TOK_KW_TYPE:      d = parse_type_alias(p); break;
    case TOK_KW_TEST:      d = parse_test(p, N_TEST); break;
    case TOK_KW_BENCH:     d = parse_test(p, N_BENCH); break;
    case TOK_IDENT:
        if (is_stage_start(p)) { d = parse_fn(p, 0, 0); break; }
        if (is_union_start(p)) { d = parse_union(p); break; }
        // fall through
    default: {
        char buf[64];
        const char *found = describe_current(p, buf, sizeof buf);
        if (is_stmt_keyword(peek(p)) || peek(p) == TOK_IDENT) {
            parse_error(p, DIAG_PARSE_EXPECTED_DECL,
                        "expected a declaration, found %s (statements belong inside a function)", found);
        } else {
            parse_error(p, DIAG_PARSE_EXPECTED_DECL, "expected a declaration, found %s", found);
        }
        return 0;
    }
    }
    p->ast->flags[d] |= flags;
    return wrap_attrs(p, attrs, d);
}

// Parses one lexed file into `ast`. Returns the number of errors.
static u32 parse_file(Arena *arena, Diags *diags, u32 file, Str text, Tokens *toks, Ast *ast) {
    ast_init(ast, arena, toks->count);
    Parser p = {
        .ast = ast, .toks = toks, .text = text, .diags = diags, .file = file,
        .stack_cap = toks->count * 2 + 64,
    };
    p.stack = arena_array(arena, u32, p.stack_cap);
    u32 errors_before = diags->error_count;

    u32 mark = list_begin(&p);
    u32 decl_count = 0, decl_cap = 0;
    while (peek(&p) != TOK_EOF) {
        u32 before = p.pos;
        u32 d = parse_decl(&p);
        if (d) {
            if (decl_count + 1 >= decl_cap) {
                decl_cap = decl_cap ? decl_cap * 2 : 16;
                ast->decl_start = grow_array(arena, ast->decl_start, decl_count, decl_cap, sizeof(u32));
            }
            ast->decl_start[decl_count++] = before;
            list_push(&p, d);
        }
        if (p.panic) sync_decl(&p);
        if (p.pos == before) advance(&p);
    }
    if (decl_count) ast->decl_start[decl_count] = p.pos;
    ast->root = node(&p, N_FILE, p.pos, list_end(&p, mark), 0, 0);
    return diags->error_count - errors_before;
}
