// fmt.c: lane fmt, the canonical formatter for .lane files.
//
// It works on tokens, not on the syntax tree: the tree drops parentheses and
// comments, and the output must keep both. The parser still runs first (a
// file with syntax errors is left alone), and its tree labels the tokens whose
// spacing depends on what they mean: unary or binary '-', '*' in a pointer
// type or in a product, '<' opening type arguments, '{' opening a struct
// literal rather than a block.
//
// The layout:
//   - 4-space indent and lines of at most FMT_WIDTH columns where the code allows;
//   - every block's '{' and '}' on lines of their own (Allman), except that a
//     statement written on one line stays on one line while it fits;
//   - a line that does not fit breaks at its lowest-precedence binary operators,
//     each continuation line starting with the operator, or else in its widest
//     bracket group: one item per line, with a trailing comma (arrays of plain
//     literals fill each line instead);
//   - at most one blank line in a row, and none after '{' or before '}';
//   - trailing comments on consecutive lines line up, three spaces past the
//     longest code; a comment line that runs past the width is rewrapped, and a
//     trailing comment that cannot fit moves to the lines above its code.
//
// The output is lexed again before anything is written: it must hold the same
// tokens (trailing commas aside) and the same comment words, or the file is
// left as it was.

#include <io.h>      // _setmode, for lane fmt's binary stdin and stdout
#include <fcntl.h>

#define FMT_WIDTH  100
#define FMT_INDENT 4
#define FMT_NONE    0xFFFFFFFFu
#define FMT_COMMENT 0xFFFFFFFEu   // the last thing on the line is an inline comment
#define FMT_COMMA   0xFFFFFFFDu   // ... or a trailing comma the formatter added
#define FMT_INF     0x3FFFFFFFu

// Token roles, from the syntax tree.
enum {
    FR_NONE,
    FR_BINARY,         // binary operator
    FR_UNARY,          // prefix - ! ~ &
    FR_PTR,            // '*' of a pointer type
    FR_DEREF,          // '*' of p.*
    FR_TYPE_OPEN,      // '[' of []T or [N]T
    FR_TYPE_CLOSE,     // its ']'
    FR_GENERIC,        // '<' of tex2d<T>
    FR_STRUCT_LIT,     // '{' of T{ ... }, or of { ... } typed by context
    FR_ENUM_DOT,       // '.' of .member, an enum value typed by context
    FR_CALL,           // '(' of a call, a parameter list or attribute arguments
    FR_TUPLE,          // '(' of a tuple value, a tuple type or let (a, b)
    FR_ARRAY,          // '[' of an array literal
    FR_FOREACH,        // '(' of a foreach header (its dimensions take no trailing comma)
    FR_CAPS,           // '[' of an extern spirv binding's capability list
    FR_ANGLE_SPLIT,    // '>>' or '>=' that the parser split to close type arguments
};

typedef struct FmtComment {
    u32  off, len;     // in the source
    u32  nl_before;    // newlines between the previous token or comment and this one
    bool block;        // /* ... */
    bool inline_;      // a block comment with code on both sides, printed in place
    bool done;
} FmtComment;

enum { FL_CODE, FL_BLANK, FL_COMMENT };

typedef struct FmtLine {
    u32 indent;
    u32 code, code_len;   // FL_CODE: the code, in Fmt.code
    u32 cmts, ncmts;      // FL_CODE: trailing comments, in Fmt.cids; FL_COMMENT: the comment's index
    u8  kind;
} FmtLine;

typedef struct FmtBuf { char *p; u32 len, cap; } FmtBuf;

typedef struct FmtSeg { u32 hdr_lo, hdr_hi, open, close; } FmtSeg;   // a header and its block

typedef struct Fmt {
    Str         text;
    Tokens      toks;
    u8         *role;
    u8         *prec;          // FR_BINARY: precedence
    u32        *match;         // brackets: the index of the other one
    u32        *line;          // source line of each token
    u8         *drop_flat;     // a trailing comma left out when its list is on one line
    u32        *nl_before;     // newlines between the token and what precedes it
    u32        *lead_lo, *lead_hi, *trail_lo, *trail_hi;
    FmtComment *cmts;
    u32         ncmts, cmts_cap;

    FmtBuf      code;
    FmtLine    *lines;
    u32         nlines, lines_cap;
    u32        *cids;
    u32         ncids, cids_cap;
    FmtSeg     *segs;
    u32         nsegs, segs_cap;

    // the line being built
    u32         ind, code_start, cid_start, stmt_ind, last;
    bool        must_break;
} Fmt;

#define FMT_GROW(ptr, count, cap) do { \
        if ((count) == (cap)) { \
            (cap) = (cap) ? (cap) * 2 : 256; \
            (ptr) = realloc((ptr), sizeof(*(ptr)) * (size_t)(cap)); \
            if (!(ptr)) { fprintf(stderr, "lane fmt: out of memory\n"); exit(2); } \
        } \
    } while (0)

static void fb_put(FmtBuf *b, const char *s, u32 n) {
    if (b->len + n + 1 > b->cap) {
        u32 cap = b->cap ? b->cap : 4096;
        while (b->len + n + 1 > cap) cap *= 2;
        b->p = realloc(b->p, cap);
        if (!b->p) { fprintf(stderr, "lane fmt: out of memory\n"); exit(2); }
        b->cap = cap;
    }
    memcpy(b->p + b->len, s, n);
    b->len += n;
    b->p[b->len] = 0;
}
static void fb_ch(FmtBuf *b, char c) { fb_put(b, &c, 1); }
static void fb_spaces(FmtBuf *b, u32 n) { while (n--) fb_ch(b, ' '); }

static TokenKind fk(Fmt *f, u32 t) { return (TokenKind)f->toks.kind[t]; }
static const char *ftext(Fmt *f, u32 t) { return f->text.ptr + f->toks.offset[t]; }
static bool is_keyword(TokenKind k) { return k >= TOK_KW_FN && k <= TOK_KW_BENCH; }

// ---------------------------------------------------------------------------
// Setup: comments, brackets, roles

static void fmt_add_comment(Fmt *f, u32 off, u32 len, u32 nl, bool block) {
    FMT_GROW(f->cmts, f->ncmts, f->cmts_cap);
    f->cmts[f->ncmts++] = (FmtComment){ off, len, nl, block, false, false };
}

// Finds the comments in the gap before each token. The first comments on the
// previous token's line trail it; the rest lead the token.
static void fmt_scan_comments(Fmt *f) {
    const char *s = f->text.ptr;
    u32 n = f->toks.count;
    for (u32 t = 0; t < n; t++) f->trail_lo[t] = f->trail_hi[t] = 0;
    for (u32 t = 0; t < n; t++) {
        u32 i = t ? f->toks.offset[t - 1] + f->toks.length[t - 1] : 0;
        u32 end = f->toks.offset[t];
        u32 nl = 0;
        bool trailing = t > 0;
        if (t) f->trail_lo[t - 1] = f->trail_hi[t - 1] = f->ncmts;
        u32 lead_lo = FMT_NONE;
        while (i < end) {
            char c = s[i];
            if (c == '\n') { nl++; trailing = false; i++; continue; }
            if (c == ' ' || c == '\t' || c == '\r') { i++; continue; }
            u32 start = i;
            bool block = s[i + 1] == '*';
            if (block) {
                i += 2;
                while (i < end && !(s[i] == '*' && s[i + 1] == '/')) i++;
                i += 2;
            } else {
                while (i < end && s[i] != '\n') i++;
            }
            u32 len = i - start;
            while (len && (s[start + len - 1] == ' ' || s[start + len - 1] == '\t' || s[start + len - 1] == '\r')) len--;
            // A block comment with more code after it on the same line sits inline.
            bool code_after = false;
            if (block) {
                u32 j = i;
                while (j < end && (s[j] == ' ' || s[j] == '\t')) j++;
                code_after = j >= end || (s[j] != '\n' && s[j] != '\r' && s[j] != '/');
                if (j >= end && t == n - 1) code_after = false;   // nothing follows at the end of the file
            }
            if (trailing && nl == 0 && !code_after) {
                fmt_add_comment(f, start, len, 0, block);
                f->trail_hi[t - 1] = f->ncmts;
            } else {
                if (lead_lo == FMT_NONE) lead_lo = f->ncmts;
                trailing = false;
                fmt_add_comment(f, start, len, nl, block);
                if (block && code_after && nl == 0) f->cmts[f->ncmts - 1].inline_ = true;
            }
            nl = 0;
        }
        f->lead_lo[t] = lead_lo == FMT_NONE ? f->ncmts : lead_lo;
        f->lead_hi[t] = f->ncmts;
        f->nl_before[t] = nl;
    }
}

static void fmt_set_roles(Fmt *f, Ast *ast, Tokens *parsed) {
    for (u32 t = 0; t < f->toks.count; t++) {
        if (parsed->kind[t] != f->toks.kind[t]) f->role[t] = FR_ANGLE_SPLIT;
    }
    for (u32 nd = 0; nd < ast->count; nd++) {
        u32 t = ast->token[nd];
        switch ((NodeKind)ast->kind[nd]) {
        case N_BINARY:       f->role[t] = FR_BINARY; f->prec[t] = (u8)binary_precedence(fk(f, t)); break;
        case N_UNARY:        f->role[t] = FR_UNARY; break;
        case N_TYPE_PTR:     f->role[t] = FR_PTR; break;
        case N_DEREF:        f->role[t] = FR_DEREF; break;
        case N_TYPE_SLICE:
        case N_TYPE_ARRAY:   f->role[t] = FR_TYPE_OPEN; break;
        case N_TYPE_GENERIC: f->role[t] = FR_GENERIC; break;
        case N_STRUCT_LIT:   f->role[t] = FR_STRUCT_LIT; break;
        case N_ENUM_LIT:     if (t && fk(f, t - 1) == TOK_DOT) f->role[t - 1] = FR_ENUM_DOT; break;
        case N_CALL:         f->role[t] = FR_CALL; break;
        case N_TUPLE_LIT:
        case N_TYPE_TUPLE:   f->role[t] = FR_TUPLE; break;
        case N_LET_TUPLE:    if (fk(f, t + 1) == TOK_LPAREN) f->role[t + 1] = FR_TUPLE; break;
        case N_ARRAY_LIT:    f->role[t] = FR_ARRAY; break;
        case N_FN:
        case N_ATTR:         if (fk(f, t + 1) == TOK_LPAREN) f->role[t + 1] = FR_CALL; break;
        case N_SPIRV_BINDING: {
            u32 u = t + 1;
            if (fk(f, u) == TOK_LPAREN) { f->role[u] = FR_CALL; u = f->match[u] + 1; }
            if (fk(f, u) == TOK_LBRACKET) f->role[u] = FR_CAPS;
        } break;
        default: break;
        }
    }
    for (u32 t = 0; t + 1 < f->toks.count; t++) {
        if (fk(f, t) == TOK_KW_FOREACH && fk(f, t + 1) == TOK_LPAREN) f->role[t + 1] = FR_FOREACH;
        if (f->role[t] == FR_TYPE_OPEN && f->match[t] != FMT_NONE) f->role[f->match[t]] = FR_TYPE_CLOSE;
    }
    // A trailing comma is left out when its call, array or struct literal fits on one line.
    for (u32 t = 0; t + 1 < f->toks.count; t++) {
        if (fk(f, t) != TOK_COMMA) continue;
        TokenKind k = fk(f, t + 1);
        if (k != TOK_RPAREN && k != TOK_RBRACKET && k != TOK_RBRACE) continue;
        u8 r = f->role[f->match[t + 1]];
        if (r != FR_CALL && r != FR_ARRAY && r != FR_STRUCT_LIT && r != FR_CAPS) continue;
        if (f->trail_lo[t] != f->trail_hi[t] || f->lead_lo[t + 1] != f->lead_hi[t + 1]) continue;
        f->drop_flat[t] = 1;
    }
}

static void fmt_match_brackets(Fmt *f, Arena *arena) {
    u32 n = f->toks.count;
    u32 *stack = arena_array(arena, u32, n + 1);
    u32 sp = 0;
    for (u32 t = 0; t < n; t++) {
        f->match[t] = FMT_NONE;
        TokenKind k = fk(f, t);
        if (k == TOK_LPAREN || k == TOK_LBRACKET || k == TOK_LBRACE || k == TOK_FSTR_HEAD) {
            stack[sp++] = t;
        } else if ((k == TOK_RPAREN || k == TOK_RBRACKET || k == TOK_RBRACE || k == TOK_FSTR_TAIL) && sp) {
            u32 o = stack[--sp];
            f->match[o] = t;
            f->match[t] = o;
        }
    }
}

// ---------------------------------------------------------------------------
// Spacing

// `union Name`: a tagged union (union is a keyword only there).
static bool fmt_union_word(Fmt *f, u32 t) {
    return t + 1 < f->toks.count && fk(f, t) == TOK_IDENT && f->toks.length[t] == 5 &&
           memcmp(ftext(f, t), "union", 5) == 0 && fk(f, t + 1) == TOK_IDENT;
}

static bool fmt_backing_colon(Fmt *f, u32 t) {   // enum E : u8, packed struct F : u32, union U : u8
    return t >= 2 && (fk(f, t - 2) == TOK_KW_ENUM || fk(f, t - 2) == TOK_KW_STRUCT || fmt_union_word(f, t - 2));
}

// Spaces between `a` (a token, or FMT_COMMENT / FMT_COMMA) and token `b` on one line.
static u32 fmt_space(Fmt *f, u32 a, u32 b) {
    TokenKind kb = fk(f, b);
    u8 rb = f->role[b];
    if (a == FMT_NONE) return 0;
    if (a == FMT_COMMENT) return 1;
    if (a == FMT_COMMA) return kb == TOK_RPAREN || kb == TOK_RBRACKET ? 0 : 1;
    TokenKind ka = fk(f, a);
    u8 ra = f->role[a];

    if (ka == TOK_FSTR_HEAD || ka == TOK_FSTR_MID) return 0;   // f"x {value:spec} y": holes are tight
    if (kb == TOK_FSTR_MID || kb == TOK_FSTR_TAIL) return 0;
    if (ka == TOK_LBRACE) return kb == TOK_RBRACE ? 0 : 1;
    if (kb == TOK_RBRACE) return 1;
    if (kb == TOK_LBRACE) {
        if (rb != FR_STRUCT_LIT) return 1;
        if (ka == TOK_IDENT) return 0;                                   // T{ ... }
        return ka == TOK_LPAREN || ka == TOK_LBRACKET || ra == FR_UNARY ? 0 : 1;   // f({ ... }), x = { ... }
    }
    if (ka == TOK_RBRACE) {
        return kb == TOK_COMMA || kb == TOK_SEMI || kb == TOK_RPAREN || kb == TOK_RBRACKET ||
               kb == TOK_DOT || kb == TOK_LBRACKET ? 0 : 1;
    }
    if (kb == TOK_COMMA || kb == TOK_SEMI) return 0;
    if (ka == TOK_COMMA || ka == TOK_SEMI) return kb == TOK_RPAREN || kb == TOK_RBRACKET ? 0 : 1;
    if (ka == TOK_LPAREN || ka == TOK_LBRACKET) return 0;
    if (kb == TOK_RPAREN || kb == TOK_RBRACKET) return 0;
    if (rb == FR_ENUM_DOT) return ka == TOK_LPAREN || ka == TOK_LBRACKET || ra == FR_UNARY ? 0 : 1;   // x = .member
    if (ka == TOK_DOT || kb == TOK_DOT) return 0;
    if (ka == TOK_AT) return 0;
    if (ra == FR_UNARY) return ka == TOK_AMP && kb == TOK_AMP ? 1 : 0;   // & &x, not &&x
    if (ra == FR_PTR) return 0;
    if (ra == FR_DEREF && (kb == TOK_LPAREN || kb == TOK_LBRACKET)) return 0;   // p.*[i], p.*(x)
    if (ra == FR_GENERIC || rb == FR_GENERIC) return 0;
    if (((kb == TOK_GT || kb == TOK_RSHIFT) && rb != FR_BINARY) || rb == FR_ANGLE_SPLIT) return 0;   // closes type arguments
    if (ka == TOK_RBRACKET && ra == FR_TYPE_CLOSE) return 0;              // [4]u32, []const u8
    if (ka == TOK_DOTDOT || kb == TOK_DOTDOT) return 0;
    if (kb == TOK_COLON) return fmt_backing_colon(f, b) ? 1 : 0;
    if (ka == TOK_COLON) return 1;
    if (kb == TOK_LPAREN) {
        if (rb == FR_CALL) return 0;
        return ka == TOK_IDENT || ka == TOK_RPAREN || ka == TOK_RBRACKET ? 0 : 1;
    }
    if (kb == TOK_LBRACKET) {
        if (rb == FR_CAPS) return 1;
        return ka == TOK_IDENT || ka == TOK_RPAREN || ka == TOK_RBRACKET || ka == TOK_STRING ? 0 : 1;
    }
    return 1;
}

// ---------------------------------------------------------------------------
// The printer: builds FmtLines.

static bool p_has_code(Fmt *f) { return f->code.len > f->code_start; }
static u32  p_col(Fmt *f) { return f->ind + (f->code.len - f->code_start); }

static void p_finish(Fmt *f) {
    if (p_has_code(f) || f->ncids > f->cid_start) {
        FMT_GROW(f->lines, f->nlines, f->lines_cap);
        f->lines[f->nlines++] = (FmtLine){ f->ind, f->code_start, f->code.len - f->code_start,
                                           f->cid_start, f->ncids - f->cid_start, FL_CODE };
    }
    f->code_start = f->code.len;
    f->cid_start = f->ncids;
    f->last = FMT_NONE;
    f->must_break = false;
}

static void p_break(Fmt *f, u32 indent) { p_finish(f); f->ind = indent; }
static void p_begin(Fmt *f, u32 indent) { p_break(f, indent); f->stmt_ind = indent; }

static bool p_last_line_opens(Fmt *f) {
    if (!f->nlines) return true;
    FmtLine *l = &f->lines[f->nlines - 1];
    return l->kind == FL_CODE && l->code_len && f->code.p[l->code + l->code_len - 1] == '{';
}

static void p_blank(Fmt *f) {
    p_finish(f);
    if (!f->nlines || f->lines[f->nlines - 1].kind == FL_BLANK || p_last_line_opens(f)) return;
    FMT_GROW(f->lines, f->nlines, f->lines_cap);
    f->lines[f->nlines++] = (FmtLine){ 0, 0, 0, 0, 0, FL_BLANK };
}

static void p_comment_line(Fmt *f, u32 c) {
    u32 indent = f->ind;
    if (f->cmts[c].nl_before >= 2) p_blank(f);
    p_finish(f);
    FMT_GROW(f->lines, f->nlines, f->lines_cap);
    f->lines[f->nlines++] = (FmtLine){ indent, 0, 0, c, 1, FL_COMMENT };
    f->ind = indent;
}

// The comments before token t that go on lines of their own, at the current indent.
static void p_lead_comments(Fmt *f, u32 t) {
    for (u32 c = f->lead_lo[t]; c < f->lead_hi[t]; c++) {
        if (f->cmts[c].done || f->cmts[c].inline_) continue;
        f->cmts[c].done = true;
        if (p_has_code(f)) p_break(f, f->stmt_ind + FMT_INDENT);
        p_comment_line(f, c);
    }
}

static void p_raw(Fmt *f, const char *s, u32 n) { fb_put(&f->code, s, n); }

static void p_tok(Fmt *f, u32 t) {
    for (u32 c = f->lead_lo[t]; c < f->lead_hi[t]; c++) {
        FmtComment *cm = &f->cmts[c];
        if (cm->done) continue;
        if (!cm->inline_) { p_lead_comments(f, t); continue; }
        cm->done = true;
        if (f->must_break && p_has_code(f)) p_break(f, f->stmt_ind + FMT_INDENT);
        if (p_has_code(f)) fb_ch(&f->code, ' ');
        p_raw(f, f->text.ptr + cm->off, cm->len);
        f->last = FMT_COMMENT;
    }
    if (f->must_break && p_has_code(f)) p_break(f, f->stmt_ind + FMT_INDENT);
    if (p_has_code(f)) fb_spaces(&f->code, fmt_space(f, f->last, t));
    p_raw(f, ftext(f, t), f->toks.length[t]);
    f->last = t;
    if (f->trail_lo[t] < f->trail_hi[t]) {
        for (u32 c = f->trail_lo[t]; c < f->trail_hi[t]; c++) {
            if (f->cmts[c].done) continue;
            f->cmts[c].done = true;
            FMT_GROW(f->cids, f->ncids, f->cids_cap);
            f->cids[f->ncids++] = c;
        }
        f->must_break = true;
    }
}

static void p_comma(Fmt *f) { fb_ch(&f->code, ','); f->last = FMT_COMMA; }

// ---------------------------------------------------------------------------
// Measuring

static bool fmt_has_lead(Fmt *f, u32 t, bool inline_ok) {
    for (u32 c = f->lead_lo[t]; c < f->lead_hi[t]; c++) {
        if (f->cmts[c].done) continue;
        if (!inline_ok || !f->cmts[c].inline_) return true;
    }
    return false;
}

// The width of [lo, hi) printed on one line after `prev`, or FMT_INF if a
// comment forces a break inside it.
static u32 fmt_flat_width(Fmt *f, u32 lo, u32 hi, u32 prev) {
    u32 w = 0;
    u32 last_printed = hi;
    while (last_printed > lo && f->drop_flat[last_printed - 1]) last_printed--;
    for (u32 t = lo; t < hi; t++) {
        if (f->drop_flat[t]) continue;
        for (u32 c = f->lead_lo[t]; c < f->lead_hi[t]; c++) {
            FmtComment *cm = &f->cmts[c];
            if (cm->done) continue;
            if (!cm->inline_) {
                if (t == lo && prev == FMT_NONE) continue;   // goes on the lines above
                return FMT_INF;
            }
            w += (prev != FMT_NONE) + cm->len;
            prev = FMT_COMMENT;
        }
        if (t + 1 < last_printed && f->trail_lo[t] < f->trail_hi[t]) return FMT_INF;
        if (prev != FMT_NONE) w += fmt_space(f, prev, t);
        w += f->toks.length[t];
        prev = t;
    }
    return w;
}

static bool fmt_fits(Fmt *f, u32 lo, u32 hi, u32 reserve) {
    u32 w = fmt_flat_width(f, lo, hi, p_has_code(f) ? f->last : FMT_NONE);
    return w != FMT_INF && p_col(f) + w + reserve <= FMT_WIDTH;
}

static void fmt_emit_flat(Fmt *f, u32 lo, u32 hi) {
    for (u32 t = lo; t < hi; t++) {
        if (!f->drop_flat[t]) p_tok(f, t);
    }
}

// Is [a, b) a plain literal (an array element that can share a line)?
static bool fmt_simple_elem(Fmt *f, u32 a, u32 b) {
    if (b - a == 2 && f->role[a] == FR_UNARY) a++;
    if (b - a != 1) return false;
    TokenKind k = fk(f, a);
    return k == TOK_INT || k == TOK_FLOAT || k == TOK_IDENT || k == TOK_KW_TRUE || k == TOK_KW_FALSE;
}

static u32 fmt_next_comma(Fmt *f, u32 a, u32 close) {
    while (a < close) {
        TokenKind k = fk(f, a);
        if (k == TOK_COMMA) return a;
        if ((k == TOK_LPAREN || k == TOK_LBRACKET || k == TOK_LBRACE || k == TOK_FSTR_HEAD) && f->match[a] != FMT_NONE) a = f->match[a];
        a++;
    }
    return close;
}

// ---------------------------------------------------------------------------
// Runs: a statement, header or list item, broken to fit the width.

static void fmt_run(Fmt *f, u32 lo, u32 hi, u32 reserve);

// open..close broken one item per line (or filled, for arrays of literals).
static void fmt_list(Fmt *f, u32 open, u32 close) {
    u32 base = f->ind;
    u32 inner = base + FMT_INDENT;
    bool trailing = f->role[open] != FR_FOREACH;
    p_tok(f, open);

    bool fill = f->role[open] == FR_ARRAY;
    for (u32 a = open + 1; fill && a < close;) {
        u32 b = fmt_next_comma(f, a, close);
        if (!fmt_simple_elem(f, a, b)) fill = false;
        for (u32 t = a; t <= b && t < close; t++) {
            if (f->lead_lo[t] < f->lead_hi[t] || f->trail_lo[t] < f->trail_hi[t]) fill = false;
        }
        a = b + 1;
    }

    if (fill) p_break(f, inner);
    for (u32 a = open + 1; a < close;) {
        u32 b = fmt_next_comma(f, a, close);
        if (fill) {
            u32 w = fmt_flat_width(f, a, b, FMT_COMMA) + 1;
            if (p_has_code(f) && p_col(f) + w > FMT_WIDTH) p_break(f, inner);
            fmt_emit_flat(f, a, b);
        } else {
            p_break(f, inner);
            p_lead_comments(f, a);
            fmt_run(f, a, b, 1);
        }
        if (b < close) {
            p_tok(f, b);
            a = b + 1;
        } else {
            bool rest = b - a == 1 && fk(f, a) == TOK_DOTDOT;   // T{ a = 1, .. } takes no comma after '..'
            if (trailing && !rest) p_comma(f);
            a = b;
        }
    }
    if (fmt_has_lead(f, close, false)) { p_break(f, inner); p_lead_comments(f, close); }
    p_break(f, base);
    p_tok(f, close);
}

static void fmt_run(Fmt *f, u32 lo, u32 hi, u32 reserve) {
    if (lo >= hi) return;
    if (fmt_fits(f, lo, hi, reserve)) { fmt_emit_flat(f, lo, hi); return; }
    u32 base = f->ind;

    // 1. The lowest-precedence binary operators outside brackets.
    u32 lowest = 99;
    for (u32 t = lo; t < hi; t++) {
        TokenKind k = fk(f, t);
        if ((k == TOK_LPAREN || k == TOK_LBRACKET || k == TOK_LBRACE || k == TOK_FSTR_HEAD) && f->match[t] != FMT_NONE && f->match[t] < hi) {
            t = f->match[t];
            continue;
        }
        if (f->role[t] == FR_BINARY && t > lo && f->prec[t] < lowest) lowest = f->prec[t];
    }
    if (lowest != 99) {
        u32 a = lo;
        bool first = true;
        for (u32 t = lo; t <= hi; t++) {
            bool split = false;
            if (t < hi) {
                TokenKind k = fk(f, t);
                if ((k == TOK_LPAREN || k == TOK_LBRACKET || k == TOK_LBRACE || k == TOK_FSTR_HEAD) && f->match[t] != FMT_NONE && f->match[t] < hi) {
                    t = f->match[t];
                    continue;
                }
                split = f->role[t] == FR_BINARY && t > lo && f->prec[t] == lowest;
            }
            if (!split && t < hi) continue;
            if (first) {
                fmt_run(f, a, t, 0);
                first = false;
            } else {
                p_break(f, base + FMT_INDENT);
                p_tok(f, a);                       // the operator leads the line
                fmt_run(f, a + 1, t, t == hi ? reserve : 0);
            }
            a = t;
        }
        return;
    }

    // 2. An extern spirv binding breaks before its '= OpName'.
    if (fk(f, lo) == TOK_KW_EXTERN || (fk(f, lo) == TOK_KW_PUB && lo + 1 < hi && fk(f, lo + 1) == TOK_KW_EXTERN)) {
        for (u32 t = lo; t < hi; t++) {
            TokenKind k = fk(f, t);
            if ((k == TOK_LPAREN || k == TOK_LBRACKET || k == TOK_FSTR_HEAD) && f->match[t] != FMT_NONE) { t = f->match[t]; continue; }
            if (k != TOK_EQ) continue;
            fmt_run(f, lo, t, 0);
            p_break(f, base + FMT_INDENT);
            p_tok(f, t);
            fmt_run(f, t + 1, hi, reserve);
            return;
        }
    }

    // 3. The widest bracket group outside brackets, among those that open
    //    within the width (else the first).
    u32 best = FMT_NONE, best_w = 0, first = FMT_NONE;
    u32 prev = p_has_code(f) ? f->last : FMT_NONE;
    for (u32 t = lo; t < hi; t++) {
        TokenKind k = fk(f, t);
        if ((k == TOK_LPAREN || k == TOK_LBRACKET || k == TOK_LBRACE || k == TOK_FSTR_HEAD) && f->match[t] != FMT_NONE && f->match[t] < hi) {
            u32 c = f->match[t];
            if (c > t + 1 && k != TOK_FSTR_HEAD) {   // an f-string is never broken
                if (first == FMT_NONE) first = t;
                u32 pre = fmt_flat_width(f, lo, t + 1, prev);
                u32 w = fmt_flat_width(f, t, c + 1, FMT_NONE);
                if (pre != FMT_INF && p_col(f) + pre <= FMT_WIDTH && (best == FMT_NONE || w > best_w)) {
                    best = t;
                    best_w = w;
                }
            }
            t = c;
        }
    }
    if (best == FMT_NONE) best = first;
    if (best == FMT_NONE) {
        // 4. Nothing to break but an '=': the value goes on the next line.
        for (u32 t = lo + 1; t + 1 < hi; t++) {
            TokenKind k = fk(f, t);
            if ((k == TOK_LPAREN || k == TOK_LBRACKET || k == TOK_LBRACE || k == TOK_FSTR_HEAD) && f->match[t] != FMT_NONE) { t = f->match[t]; continue; }
            if (is_assign_op(k)) {
                fmt_emit_flat(f, lo, t + 1);
                p_break(f, base + FMT_INDENT);
                fmt_run(f, t + 1, hi, reserve);
                return;
            }
        }
        fmt_emit_flat(f, lo, hi);   // nothing to break: let it run long
        return;
    }

    u32 close = f->match[best];
    fmt_emit_flat(f, lo, best);
    u8 r = f->role[best];
    // A call of one argument that is an operator chain breaks like an if condition.
    bool one_chain = false;
    if (r == FR_CALL && fmt_next_comma(f, best + 1, close) == close) {
        for (u32 t = best + 1; t < close; t++) {
            TokenKind k = fk(f, t);
            if ((k == TOK_LPAREN || k == TOK_LBRACKET || k == TOK_LBRACE || k == TOK_FSTR_HEAD) && f->match[t] != FMT_NONE) { t = f->match[t]; continue; }
            if (f->role[t] == FR_BINARY) { one_chain = true; break; }
        }
    }
    bool list = !one_chain && (r == FR_CALL || r == FR_TUPLE || r == FR_ARRAY || r == FR_STRUCT_LIT || r == FR_FOREACH || r == FR_CAPS ||
                fmt_next_comma(f, best + 1, close) < close);
    if (list) {
        fmt_list(f, best, close);
    } else {
        p_tok(f, best);
        fmt_run(f, best + 1, close, 1);
        p_tok(f, close);
    }
    fmt_run(f, close + 1, hi, reserve);
}

// ---------------------------------------------------------------------------
// Statements and blocks

typedef enum { FCTX_TOP, FCTX_STMTS, FCTX_FIELDS, FCTX_SWITCH } FmtCtx;

static void fmt_items(Fmt *f, u32 t, u32 end, u32 indent, FmtCtx ctx);

static FmtCtx fmt_block_ctx(Fmt *f, u32 lo, u32 hi) {
    for (u32 t = lo; t < hi; t++) {
        TokenKind k = fk(f, t);
        if ((k == TOK_LPAREN || k == TOK_LBRACKET || k == TOK_FSTR_HEAD) && f->match[t] != FMT_NONE) { t = f->match[t]; continue; }
        if (k == TOK_KW_STRUCT || k == TOK_KW_ENUM || k == TOK_KW_RESOURCES || fmt_union_word(f, t)) return FCTX_FIELDS;
        if (k == TOK_KW_SWITCH) return FCTX_SWITCH;
    }
    return FCTX_STMTS;
}

static void fmt_block(Fmt *f, u32 open, u32 close, u32 indent, FmtCtx ctx) {
    p_begin(f, indent);
    p_tok(f, open);
    fmt_items(f, open + 1, close, indent + FMT_INDENT, ctx);
    p_finish(f);
    while (f->nlines && f->lines[f->nlines - 1].kind == FL_BLANK) f->nlines--;
    p_begin(f, indent);
    p_tok(f, close);
}

// No comment inside [lo, hi] other than a trailing one at the end.
static bool fmt_no_inner_comments(Fmt *f, u32 lo, u32 hi) {
    for (u32 t = lo; t <= hi; t++) {
        if (t > lo && f->lead_lo[t] < f->lead_hi[t]) return false;
        if (t < hi && f->trail_lo[t] < f->trail_hi[t]) return false;
    }
    return true;
}

// One statement, declaration or switch case from s; returns the token after it.
static u32 fmt_item(Fmt *f, u32 s, u32 end, u32 indent, FmtCtx ctx) {
    if (ctx == FCTX_FIELDS) {
        u32 c = fmt_next_comma(f, s, end);
        p_begin(f, indent);
        fmt_run(f, s, c, 1);
        if (c < end) { p_tok(f, c); return c + 1; }
        p_comma(f);
        return c;
    }

    // Headers and blocks: `if (a) {...} else if (b) {...} else {...}` is three.
    // Segments live on a shared stack, as blocks nest.
    u32 base = f->nsegs;
    u32 j = s, hdr = s;
    for (;;) {
        while (j < end) {
            TokenKind k = fk(f, j);
            if ((k == TOK_LPAREN || k == TOK_LBRACKET || k == TOK_FSTR_HEAD) && f->match[j] != FMT_NONE) { j = f->match[j] + 1; continue; }
            if (k == TOK_LBRACE && f->role[j] != FR_STRUCT_LIT) break;
            if (k == TOK_LBRACE && f->match[j] != FMT_NONE) { j = f->match[j] + 1; continue; }
            j++;
            if (k == TOK_SEMI) break;
        }
        if (j >= end || fk(f, j) != TOK_LBRACE || f->match[j] == FMT_NONE || fk(f, j - 1) == TOK_SEMI) break;
        FMT_GROW(f->segs, f->nsegs, f->segs_cap);
        f->segs[f->nsegs++] = (FmtSeg){ hdr, j, j, f->match[j] };
        j = f->match[j] + 1;
        if (j < end && fk(f, j) == TOK_KW_ELSE) { hdr = j; continue; }
        break;
    }
    u32 nsegs = f->nsegs - base;

    if (nsegs == 0 || f->segs[f->nsegs - 1].close + 1 != j) {   // a simple statement
        f->nsegs = base;
        if (j == s) j++;
        p_begin(f, indent);
        fmt_run(f, s, j, 0);
        return j;
    }

    u32 last = f->segs[f->nsegs - 1].close;
    p_begin(f, indent);
    if (f->line[s] == f->line[last] && fmt_no_inner_comments(f, s, last) && fmt_fits(f, s, last + 1, 0)) {
        fmt_emit_flat(f, s, last + 1);   // a one-line statement stays on one line
        f->nsegs = base;
        return last + 1;
    }
    for (u32 i = 0; i < nsegs; i++) {
        FmtSeg g = f->segs[base + i];
        if (g.hdr_lo < g.hdr_hi) {
            p_begin(f, indent);
            fmt_run(f, g.hdr_lo, g.hdr_hi, 0);
            // `if (x) {   // note` describes the header: the note stays with it.
            if (f->line[g.open] == f->line[g.hdr_hi - 1]) {
                for (u32 c = f->trail_lo[g.open]; c < f->trail_hi[g.open]; c++) {
                    if (f->cmts[c].done) continue;
                    f->cmts[c].done = true;
                    FMT_GROW(f->cids, f->ncids, f->cids_cap);
                    f->cids[f->ncids++] = c;
                }
            }
        }
        FmtCtx inner = FCTX_STMTS;
        if (ctx != FCTX_SWITCH && i == 0) inner = fmt_block_ctx(f, g.hdr_lo, g.hdr_hi);
        fmt_block(f, g.open, g.close, indent, inner);
    }
    f->nsegs = base;
    return last + 1;
}

static bool fmt_blank_before(Fmt *f, u32 t) {
    for (u32 c = f->lead_lo[t]; c < f->lead_hi[t]; c++) {
        if (!f->cmts[c].done) return f->cmts[c].nl_before >= 2;
    }
    return f->nl_before[t] >= 2;
}

static void fmt_items(Fmt *f, u32 t, u32 end, u32 indent, FmtCtx ctx) {
    bool first = true;
    while (t < end) {
        p_begin(f, indent);
        if (!first && fmt_blank_before(f, t)) p_blank(f);
        bool had_comments = fmt_has_lead(f, t, true);
        p_lead_comments(f, t);
        if (had_comments && f->nl_before[t] >= 2) p_blank(f);
        t = fmt_item(f, t, end, indent, ctx);
        first = false;
    }
    if (fmt_has_lead(f, end, false)) {
        p_begin(f, indent);
        if (!first && fmt_blank_before(f, end)) p_blank(f);
        p_lead_comments(f, end);
    }
}

// ---------------------------------------------------------------------------
// Output: line up trailing comments, rewrap long comment lines.

static bool fmt_comment_exempt(const char *s, u32 n) {   // read by tools: keep each on its own line, unwrapped
    static const char *tags[] = { "// expect:", "// explain:" };
    for (u32 i = 0; i < ARRAY_COUNT(tags); i++) {
        u32 m = (u32)strlen(tags[i]);
        if (n >= m && memcmp(s, tags[i], m) == 0) return true;
    }
    return false;
}

// Splits a line comment into its marker ("//", "///", "//!") and body (after one space).
static void fmt_comment_parts(const char *s, u32 n, u32 *marker, u32 *body, u32 *pre) {
    u32 m = 2;
    while (m < n && (s[m] == '/' || s[m] == '!')) m++;
    u32 b = m;
    if (b < n && s[b] == ' ') b++;
    u32 p = b;
    while (p < n && s[p] == ' ') p++;
    *marker = m;
    *body = b;
    *pre = p - b;
}

static bool fmt_list_marker(const char *s, u32 n) {
    if (n >= 2 && (s[0] == '-' || s[0] == '*' || s[0] == '+') && s[1] == ' ') return true;
    u32 i = 0;
    while (i < n && s[i] >= '0' && s[i] <= '9') i++;
    return i > 0 && i < n && (s[i] == '.' || s[i] == ')');
}

// Writes `words` as comment lines of at most FMT_WIDTH at `indent`; returns nothing.
static void fmt_write_wrapped(FmtBuf *out, u32 indent, const char *marker, u32 mlen, const char *words, u32 n,
                              u32 hang) {
    u32 room = FMT_WIDTH > indent + mlen + 1 + hang ? FMT_WIDTH - indent - mlen - 1 - hang : 20;
    bool first = true;
    while (n) {
        while (n && *words == ' ') { words++; n--; }
        if (!n) break;
        u32 take = n;
        if (n > room) {
            u32 cut = room;
            while (cut > 0 && words[cut] != ' ') cut--;
            if (cut == 0) {   // one long word: let it run past the width
                cut = room;
                while (cut < n && words[cut] != ' ') cut++;
            }
            take = cut;
        }
        fb_spaces(out, indent);
        fb_put(out, marker, mlen);
        fb_ch(out, ' ');
        if (!first) fb_spaces(out, hang);
        u32 len = take;
        while (len && words[len - 1] == ' ') len--;
        fb_put(out, words, len);
        fb_ch(out, '\n');
        words += take;
        n -= take;
        first = false;
    }
}

static void fmt_assemble(Fmt *f, FmtBuf *out) {
    const char *src = f->text.ptr;
    // Where each trailing comment goes: aligned in runs of consecutive lines.
    u32 *col = calloc(f->nlines + 1, sizeof(u32));
    u8 *move = calloc(f->nlines + 1, 1);
    for (u32 i = 0; i < f->nlines; i++) {
        FmtLine *l = &f->lines[i];
        if (l->kind != FL_CODE || !l->ncmts) continue;
        u32 clen = 0;
        bool block = false;
        for (u32 c = 0; c < l->ncmts; c++) {
            FmtComment *cm = &f->cmts[f->cids[l->cmts + c]];
            clen += cm->len + (c > 0);
            block |= cm->block;
        }
        FmtComment *c0 = &f->cmts[f->cids[l->cmts]];
        bool exempt = fmt_comment_exempt(src + c0->off, c0->len);
        if (l->indent + l->code_len + 3 + clen > FMT_WIDTH && !exempt && !block && l->ncmts == 1) move[i] = 1;
    }
    // A run of code lines (up to a blank line or a comment line) shares one column.
    for (u32 i = 0; i < f->nlines;) {
        if (f->lines[i].kind != FL_CODE) { i++; continue; }
        u32 j = i, widest = 0;
        while (j < f->nlines && f->lines[j].kind == FL_CODE) {
            FmtLine *l = &f->lines[j];
            u32 e = l->indent + l->code_len;
            if (l->ncmts && !move[j] && e > widest) widest = e;
            j++;
        }
        for (u32 k = i; k < j; k++) col[k] = widest + 3;
        i = j;
    }

    // A standalone comment line that runs past the width carries its overflow
    // into the next line of the same paragraph, or onto lines of its own.
    FmtBuf carry = {0};
    const char *carry_marker = NULL;
    u32 carry_mlen = 0, carry_indent = 0, carry_hang = 0;
#define FLUSH_CARRY() do { \
        if (carry.len) fmt_write_wrapped(out, carry_indent, carry_marker, carry_mlen, carry.p, carry.len, carry_hang); \
        carry.len = 0; \
    } while (0)

    for (u32 i = 0; i < f->nlines; i++) {
        FmtLine *l = &f->lines[i];
        if (l->kind == FL_BLANK) { FLUSH_CARRY(); fb_ch(out, '\n'); continue; }
        if (l->kind == FL_COMMENT) {
            FmtComment *cm = &f->cmts[l->cmts];
            const char *s = src + cm->off;
            u32 n = cm->len;
            u32 m, b, pre;
            fmt_comment_parts(s, n, &m, &b, &pre);
            bool exempt = cm->block || fmt_comment_exempt(s, n);
            bool prose = !exempt && pre == 0 && b < n;   // plain text that may be rewrapped
            if (carry.len) {
                bool joins = prose && l->indent == carry_indent && m == carry_mlen && carry_hang == 0 &&
                             memcmp(s, carry_marker, m) == 0 && !fmt_list_marker(s + b, n - b);
                if (!joins) {
                    FLUSH_CARRY();
                } else {
                    // The carried words and this line become one paragraph.
                    fb_ch(&carry, ' ');
                    fb_put(&carry, s + b, n - b);
                    u32 room = FMT_WIDTH - l->indent - m - 1;
                    if (carry.len <= room) {
                        fmt_write_wrapped(out, l->indent, s, m, carry.p, carry.len, 0);
                        carry.len = 0;
                    } else {
                        u32 cut = room;
                        while (cut > 0 && carry.p[cut] != ' ') cut--;
                        if (cut == 0) { cut = room; while (cut < carry.len && carry.p[cut] != ' ') cut++; }
                        fmt_write_wrapped(out, l->indent, s, m, carry.p, cut, 0);
                        while (cut < carry.len && carry.p[cut] == ' ') cut++;
                        memmove(carry.p, carry.p + cut, carry.len - cut);
                        carry.len -= cut;
                    }
                    continue;
                }
            }
            if (prose && l->indent + n > FMT_WIDTH) {
                u32 room = FMT_WIDTH - l->indent - m - 1;
                const char *w = s + b;
                u32 wn = n - b;
                u32 cut = room;
                while (cut > 0 && w[cut] != ' ') cut--;
                if (cut > 0) {
                    fb_spaces(out, l->indent);
                    fb_put(out, s, b + cut);
                    fb_ch(out, '\n');
                    while (cut < wn && w[cut] == ' ') cut++;
                    fb_put(&carry, w + cut, wn - cut);
                    carry_marker = s;
                    carry_mlen = m;
                    carry_indent = l->indent;
                    carry_hang = fmt_list_marker(w, wn) ? (w[0] >= '0' && w[0] <= '9' ? 3 : 2) : 0;
                    continue;
                }
            }
            fb_spaces(out, l->indent);
            fb_put(out, s, n);
            fb_ch(out, '\n');
            continue;
        }
        FLUSH_CARRY();
        if (move[i]) {   // a trailing comment too long for its line goes above it
            FmtComment *cm = &f->cmts[f->cids[l->cmts]];
            u32 m, b, pre;
            fmt_comment_parts(src + cm->off, cm->len, &m, &b, &pre);
            fmt_write_wrapped(out, l->indent, src + cm->off, m, src + cm->off + b, cm->len - b, 0);
        }
        fb_spaces(out, l->indent);
        fb_put(out, f->code.p + l->code, l->code_len);
        if (l->ncmts && !move[i]) {
            u32 end = l->indent + l->code_len;
            u32 clen = 0;
            for (u32 c = 0; c < l->ncmts; c++) clen += f->cmts[f->cids[l->cmts + c]].len + (c > 0);
            u32 at = col[i] && col[i] + clen <= FMT_WIDTH ? col[i] : end + 3;
            fb_spaces(out, at - end);
            for (u32 c = 0; c < l->ncmts; c++) {
                FmtComment *cm = &f->cmts[f->cids[l->cmts + c]];
                if (c) fb_ch(out, ' ');
                fb_put(out, src + cm->off, cm->len);
            }
        }
        fb_ch(out, '\n');
    }
    FLUSH_CARRY();
#undef FLUSH_CARRY
    free(carry.p);
    free(col);
    free(move);
}

// ---------------------------------------------------------------------------
// Checking the output

static void fmt_words(FmtBuf *out, const char *s, u32 n) {
    for (u32 i = 0; i < n;) {
        while (i < n && (s[i] == ' ' || s[i] == '\t' || s[i] == '\r' || s[i] == '\n')) i++;
        u32 e = i;
        while (e < n && s[e] != ' ' && s[e] != '\t' && s[e] != '\r' && s[e] != '\n') e++;
        if (e > i) { fb_put(out, s + i, e - i); fb_ch(out, ' '); }
        i = e;
    }
}

// The tokens (without trailing commas) as "kind:text" lines, and the words of the comments.
static void fmt_signature(Arena *arena, Str text, FmtBuf *toks_out, FmtBuf *words_out) {
    Diags d = { .arena = arena };
    u32 file = diags_add_file(&d, "<fmt>", text);
    Tokens t;
    lex_file(arena, &d, file, text, &t);
    const char *s = text.ptr;
    for (u32 i = 0; i < t.count; i++) {
        u32 lo = i ? t.offset[i - 1] + t.length[i - 1] : 0, hi = t.offset[i];
        for (u32 j = lo; j < hi;) {
            if (s[j] == '/' && s[j + 1] == '/') {
                j += 2;
                while (j < hi && (s[j] == '/' || s[j] == '!')) j++;   // the marker: "//", "///" or "//!"
                u32 e = j;
                while (e < hi && s[e] != '\n') e++;
                fmt_words(words_out, s + j, e - j);
                j = e;
            } else if (s[j] == '/' && s[j + 1] == '*') {
                u32 e = j + 2;
                while (e < hi && !(s[e] == '*' && s[e + 1] == '/')) e++;
                e += 2;
                fmt_words(words_out, s + j, e - j);
                j = e;
            } else {
                j++;
            }
        }
        TokenKind k = (TokenKind)t.kind[i];
        if (k == TOK_COMMA && i + 1 < t.count) {
            TokenKind nk = (TokenKind)t.kind[i + 1];
            if (nk == TOK_RPAREN || nk == TOK_RBRACKET || nk == TOK_RBRACE) continue;
        }
        char tag[16];
        snprintf(tag, sizeof tag, "%u:", (unsigned)k);
        fb_put(toks_out, tag, (u32)strlen(tag));
        fb_put(toks_out, s + t.offset[i], t.length[i]);
        fb_ch(toks_out, '\n');
    }
}

static bool fmt_same_program(Arena *arena, Str a, Str b) {
    u64 mark = arena->used;
    FmtBuf ta = {0}, wa = {0}, tb = {0}, wb = {0};
    fmt_signature(arena, a, &ta, &wa);
    fmt_signature(arena, b, &tb, &wb);
    bool same = ta.len == tb.len && wa.len == wb.len && memcmp(ta.p, tb.p, ta.len) == 0 &&
                (wa.len == 0 || memcmp(wa.p, wb.p, wa.len) == 0);
    free(ta.p); free(wa.p); free(tb.p); free(wb.p);
    arena_reset(arena, mark);
    return same;
}

// ---------------------------------------------------------------------------
// Entry point

typedef enum { FMT_OK, FMT_SYNTAX_ERRORS, FMT_INTERNAL } FmtStatus;

// Formats `text`. On FMT_OK, *out holds the result (malloc'd; the caller frees it).
// Syntax errors are added to `diags`.
static FmtStatus fmt_source(Arena *arena, Diags *diags, const char *path, Str text, FmtBuf *out) {
    u32 file = diags_add_file(diags, path, text);
    u32 errors = diags->error_count;
    Tokens ptoks;
    Ast ast;
    lex_file(arena, diags, file, text, &ptoks);
    parse_file(arena, diags, file, text, &ptoks, &ast);
    if (diags->error_count > errors) return FMT_SYNTAX_ERRORS;

    Fmt f = {0};
    f.text = text;
    Diags quiet = { .arena = arena };
    u32 qf = diags_add_file(&quiet, path, text);
    lex_file(arena, &quiet, qf, text, &f.toks);   // fresh tokens: the parser splits '>>' in place
    u32 n = f.toks.count;
    f.role      = arena_array(arena, u8,  n + 1);
    f.prec      = arena_array(arena, u8,  n + 1);
    f.match     = arena_array(arena, u32, n + 1);
    f.line      = arena_array(arena, u32, n + 1);
    f.drop_flat = arena_array(arena, u8,  n + 1);
    f.nl_before = arena_array(arena, u32, n + 1);
    f.lead_lo   = arena_array(arena, u32, n + 1);
    f.lead_hi   = arena_array(arena, u32, n + 1);
    f.trail_lo  = arena_array(arena, u32, n + 1);
    f.trail_hi  = arena_array(arena, u32, n + 1);
    u32 line = 0, at = 0;
    for (u32 t = 0; t < n; t++) {
        while (at < f.toks.offset[t]) line += text.ptr[at++] == '\n';
        f.line[t] = line;
    }
    fmt_match_brackets(&f, arena);
    fmt_scan_comments(&f);
    fmt_set_roles(&f, &ast, &ptoks);

    f.last = FMT_NONE;
    fmt_items(&f, 0, n - 1, 0, FCTX_TOP);
    p_finish(&f);
    while (f.nlines && f.lines[f.nlines - 1].kind == FL_BLANK) f.nlines--;

    *out = (FmtBuf){0};
    fmt_assemble(&f, out);
    if (!out->len) fb_put(out, "", 0);
    free(f.code.p);
    free(f.lines);
    free(f.cids);
    free(f.cmts);
    free(f.segs);

    if (!fmt_same_program(arena, text, (Str){ out->p, out->len })) return FMT_INTERNAL;

    // A file with CRLF line ends keeps them.
    bool crlf = false;
    for (i64 i = 0; i < text.len; i++) if (text.ptr[i] == '\n') { crlf = i > 0 && text.ptr[i - 1] == '\r'; break; }
    if (crlf) {
        FmtBuf w = {0};
        for (u32 i = 0; i < out->len; i++) {
            if (out->p[i] == '\n') fb_ch(&w, '\r');
            fb_ch(&w, out->p[i]);
        }
        if (!w.p) fb_put(&w, "", 0);
        free(out->p);
        *out = w;
    }
    return FMT_OK;
}
