// lex.c: the lexer.
// Tokens are stored as structure-of-arrays (kind / offset / length), so the
// parser streams through small dense arrays. Line and column are never
// tracked here; diagnostics compute them from the byte offset when printed.

#define LANE_KEYWORDS(X) \
    X(FN, "fn") X(SPMD, "spmd") X(KERNEL, "kernel") X(STRUCT, "struct") X(PACKED, "packed") \
    X(ENUM, "enum") X(RESOURCES, "resources") X(CONST, "const") X(LET, "let") X(VAR, "var") \
    X(IF, "if") X(ELSE, "else") X(FOR, "for") X(WHILE, "while") X(FOREACH, "foreach") X(IN, "in") \
    X(SWITCH, "switch") X(CASE, "case") X(DEFAULT, "default") X(BREAK, "break") \
    X(CONTINUE, "continue") X(RETURN, "return") X(DEFER, "defer") X(UNIFORM, "uniform") \
    X(VARYING, "varying") X(COMPTIME, "comptime") X(IMPORT, "import") X(AS, "as") X(PUB, "pub") \
    X(EXTERN, "extern") X(GROUP_SHARED, "group_shared") X(TRUE, "true") X(FALSE, "false") \
    X(TYPE, "type") X(UNDEFINED, "undefined") X(NULLPTR, "null") X(FAST, "fast") X(TEST, "test") X(BENCH, "bench")

// Ordered longest-first within each leading character: the lexer tries them in order.
#define LANE_PUNCT(X) \
    X(LSHIFT_EQ, "<<=") X(RSHIFT_EQ, ">>=") \
    X(ARROW, "->") X(DOTDOT, "..") X(PLUS_COLON, "+:") \
    X(SAT_ADD, "+|") X(SAT_SUB, "-|") X(SAT_MUL, "*|") \
    X(EQ_EQ, "==") X(NOT_EQ, "!=") X(LT_EQ, "<=") X(GT_EQ, ">=") X(AND_AND, "&&") X(OR_OR, "||") \
    X(LSHIFT, "<<") X(RSHIFT, ">>") X(PLUS_EQ, "+=") X(MINUS_EQ, "-=") X(STAR_EQ, "*=") \
    X(SLASH_EQ, "/=") X(PERCENT_EQ, "%=") X(AMP_EQ, "&=") X(PIPE_EQ, "|=") X(CARET_EQ, "^=") \
    X(LPAREN, "(") X(RPAREN, ")") X(LBRACE, "{") X(RBRACE, "}") X(LBRACKET, "[") X(RBRACKET, "]") \
    X(COMMA, ",") X(SEMI, ";") X(COLON, ":") X(DOT, ".") X(EQ, "=") X(LT, "<") X(GT, ">") \
    X(PLUS, "+") X(MINUS, "-") X(STAR, "*") X(SLASH, "/") X(PERCENT, "%") X(AMP, "&") \
    X(PIPE, "|") X(CARET, "^") X(TILDE, "~") X(BANG, "!") X(AT, "@")

typedef enum TokenKind {
    TOK_EOF,
    TOK_IDENT,
    TOK_INT,
    TOK_FLOAT,
    TOK_STRING,
    TOK_FSTRING,        // f"text" with no holes
    TOK_FSTR_HEAD,      // f"text {      (a hole's expression follows)
    TOK_FSTR_MID,       // :spec} text { (the hole's spec, if any, then text up to the next hole)
    TOK_FSTR_TAIL,      // :spec} text"
    TOK_ERROR,
#define X(name, text) TOK_KW_##name,
    LANE_KEYWORDS(X)
#undef X
#define X(name, text) TOK_##name,
    LANE_PUNCT(X)
#undef X
    TOK_COUNT
} TokenKind;

static const char *token_kind_names[TOK_COUNT] = {
    [TOK_EOF] = "end of file", [TOK_IDENT] = "identifier", [TOK_INT] = "integer literal",
    [TOK_FLOAT] = "float literal", [TOK_STRING] = "string literal", [TOK_ERROR] = "invalid token",
    [TOK_FSTRING] = "f-string", [TOK_FSTR_HEAD] = "f-string", [TOK_FSTR_MID] = "'}' closing an f-string hole",
    [TOK_FSTR_TAIL] = "'}' closing an f-string hole",
#define X(name, text) [TOK_KW_##name] = text,
    LANE_KEYWORDS(X)
#undef X
#define X(name, text) [TOK_##name] = text,
    LANE_PUNCT(X)
#undef X
};

typedef struct Tokens {
    u8  *kind;
    u32 *offset;
    u32 *length;
    u32  count;
} Tokens;

// Diagnostic codes owned by the lexer (L0001-L0099).
enum {
    DIAG_LEX_BAD_CHAR            = 1,
    DIAG_LEX_UNTERMINATED_BLOCK  = 2,
    DIAG_LEX_UNTERMINATED_STRING = 3,
    DIAG_LEX_BAD_NUMBER          = 4,
    DIAG_LEX_BAD_ESCAPE          = 5,
    DIAG_LEX_BAD_CHAR_LITERAL    = 6,
    DIAG_LEX_BAD_FSTRING         = 7,   // an f-string hole not closed, empty, or a lone '}' in its text
};

static bool is_ident_start(char c) { return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || c == '_'; }
static bool is_digit(char c)       { return c >= '0' && c <= '9'; }
static bool is_ident_char(char c)  { return is_ident_start(c) || is_digit(c); }
static bool is_hex_digit(char c)   { return is_digit(c) || (c >= 'a' && c <= 'f') || (c >= 'A' && c <= 'F'); }

typedef struct KeywordEntry { Str text; TokenKind kind; } KeywordEntry;

static const KeywordEntry keyword_table[] = {
#define X(name, text) { { text, sizeof(text) - 1 }, TOK_KW_##name },
    LANE_KEYWORDS(X)
#undef X
};

// TODO: replace with a perfect hash once the keyword set settles.
static TokenKind keyword_lookup(const char *p, u32 len) {
    for (u32 i = 0; i < ARRAY_COUNT(keyword_table); i++) {
        const KeywordEntry *k = &keyword_table[i];
        if ((u32)k->text.len == len && k->text.ptr[0] == p[0] && memcmp(k->text.ptr, p, len) == 0) {
            return k->kind;
        }
    }
    return TOK_IDENT;
}

typedef struct PunctEntry { const char *text; u8 len; TokenKind kind; } PunctEntry;

static const PunctEntry punct_table[] = {
#define X(name, text) { text, sizeof(text) - 1, TOK_##name },
    LANE_PUNCT(X)
#undef X
};

// An f-string's text, from `i` (just past `f"`, or a hole's closing '}') to
// its next hole or its end: the escapes of a string, plus '{{' and '}}' for
// braces. Returns the position after the text, and in *hole whether a hole
// ('{') ends it rather than the closing '"'.
static u32 lex_fstr_text(Diags *diags, u32 file, const char *src, u32 n, u32 i, u32 start, bool *hole) {
    *hole = false;
    while (i < n && src[i] != '\n') {
        char ch = src[i];
        if (ch == '"') return i + 1;
        if (ch == '{' && src[i + 1] == '{') { i += 2; continue; }
        if (ch == '}' && src[i + 1] == '}') { i += 2; continue; }
        if (ch == '{') {
            u32 j = i + 1;
            while (src[j] == ' ' || src[j] == '\t') j++;
            if (src[j] == '}') {
                diag_emit(diags, DIAG_ERROR, DIAG_LEX_BAD_FSTRING, file, i, j + 1 - i,
                          "empty hole '{}' in an f-string: put a value in it, or write '{{' and '}}' for braces");
                i = j + 1;
                continue;
            }
            *hole = true;
            return i + 1;
        }
        if (ch == '}') {
            diag_emit(diags, DIAG_ERROR, DIAG_LEX_BAD_FSTRING, file, i, 1,
                      "a '}' in an f-string's text is written '}}'");
            i++;
            continue;
        }
        if (ch == '\\') {
            char e = src[i + 1];
            if (e == 'n' || e == 't' || e == 'r' || e == '0' || e == '\\' || e == '"') {
                i += 2;
            } else if (e == 'x' && is_hex_digit(src[i + 2]) && is_hex_digit(src[i + 3])) {
                i += 4;
            } else {
                diag_emit(diags, DIAG_ERROR, DIAG_LEX_BAD_ESCAPE, file, i, 2, "unknown escape sequence '\\%c'", e ? e : '0');
                i += e ? 2 : 1;
            }
            continue;
        }
        i++;
    }
    diag_emit(diags, DIAG_ERROR, DIAG_LEX_UNTERMINATED_STRING, file, start, i - start,
              "f-string is not terminated before the end of the line");
    return i;
}

// Lexes `text` into `out`. `text.ptr[text.len]` must be readable and zero
// (read_entire_file guarantees this). Returns the number of errors.
static u32 lex_file(Arena *arena, Diags *diags, u32 file, Str text, Tokens *out) {
    // Upper bound: one token per byte, plus EOF. Untouched capacity is
    // reserved but never committed, so over-reserving is cheap.
    u64 cap = (u64)text.len + 1;
    out->kind   = arena_array(arena, u8,  cap);
    out->offset = arena_array(arena, u32, cap);
    out->length = arena_array(arena, u32, cap);
    out->count  = 0;

    const char *src = text.ptr;
    u32 n = (u32)text.len;
    u32 i = 0;
    u32 errors_before = diags->error_count;
    // Open f-string holes, innermost last: where each '{' is, and how many
    // brackets its expression has opened (a ':' or '}' at depth 0 ends it).
    u32 hole_open[16], hole_depth[16], holes = 0;

#define PUSH(k, start) do { \
        out->kind[out->count] = (u8)(k); \
        out->offset[out->count] = (start); \
        out->length[out->count] = i - (start); \
        out->count++; \
    } while (0)

    while (i < n) {
        char c = src[i];

        // Inside an f-string hole: the hole ends at a ':' (its spec) or '}' outside
        // any brackets of its own. A line break, '"' or ';' there means the '}' is missing.
        if (holes && hole_depth[holes - 1] == 0 && (c == '}' || c == ':' || c == '"' || c == ';' || c == '\n')) {
            u32 start = i;
            holes--;
            if (c == ':') {
                while (i < n && src[i] != '}' && src[i] != '"' && src[i] != '\n') i++;
                c = src[i];
            }
            if (c != '}') {
                diag_emit(diags, DIAG_ERROR, DIAG_LEX_BAD_FSTRING, file, hole_open[holes], 1,
                          "this f-string hole is not closed: a '}' is missing");
                if (c == '"') i++;
                PUSH(TOK_FSTR_TAIL, start);   // ends the f-string here, so the parser goes on
                continue;
            }
            bool hole;
            i = lex_fstr_text(diags, file, src, n, i + 1, start, &hole);
            PUSH(hole ? TOK_FSTR_MID : TOK_FSTR_TAIL, start);
            if (hole) { hole_open[holes] = i - 1; hole_depth[holes] = 0; holes++; }
            continue;
        }

        // Whitespace
        if (c == ' ' || c == '\t' || c == '\r' || c == '\n') { i++; continue; }

        u32 start = i;

        // f-strings: f"text {expr} text {expr:spec} text"
        if (c == 'f' && src[i + 1] == '"') {
            bool hole;
            i = lex_fstr_text(diags, file, src, n, i + 2, start, &hole);
            if (hole && holes == ARRAY_COUNT(hole_open)) {
                diag_emit(diags, DIAG_ERROR, DIAG_LEX_BAD_FSTRING, file, start, i - start, "f-strings nested too deeply");
                hole = false;
            }
            PUSH(hole ? TOK_FSTR_HEAD : TOK_FSTRING, start);
            if (hole) { hole_open[holes] = i - 1; hole_depth[holes] = 0; holes++; }
            continue;
        }

        // Comments
        if (c == '/' && src[i + 1] == '/') {
            while (i < n && src[i] != '\n') i++;
            continue;
        }
        if (c == '/' && src[i + 1] == '*') {
            i += 2;
            while (i < n && !(src[i] == '*' && src[i + 1] == '/')) i++;
            if (i >= n) {
                diag_emit(diags, DIAG_ERROR, DIAG_LEX_UNTERMINATED_BLOCK, file, start, 2,
                          "block comment is not terminated");
                break;
            }
            i += 2;
            continue;
        }

        // Identifiers and keywords
        if (is_ident_start(c)) {
            while (is_ident_char(src[i])) i++;
            PUSH(keyword_lookup(src + start, i - start), start);
            continue;
        }

        // Numbers
        if (is_digit(c)) {
            bool is_float = false, bad = false;
            if (c == '0' && (src[i + 1] == 'x' || src[i + 1] == 'X')) {
                i += 2;
                u32 digits = 0;
                while (is_hex_digit(src[i]) || src[i] == '_') { digits += src[i] != '_'; i++; }
                // Hex float: 0x1.8p3 (a '.' must be followed by a hex digit or 'p', so `0x10..n` stays a range).
                if (src[i] == '.' && (is_hex_digit(src[i + 1]) || src[i + 1] == 'p' || src[i + 1] == 'P')) {
                    is_float = true;
                    i++;
                    while (is_hex_digit(src[i]) || src[i] == '_') i++;
                }
                if (src[i] == 'p' || src[i] == 'P') {
                    is_float = true;
                    i++;
                    if (src[i] == '+' || src[i] == '-') i++;
                    if (!is_digit(src[i])) bad = true;
                    while (is_digit(src[i])) i++;
                }
                if (digits == 0) bad = true;
            } else if (c == '0' && (src[i + 1] == 'b' || src[i + 1] == 'B')) {
                i += 2;
                u32 digits = 0;
                while (src[i] == '0' || src[i] == '1' || src[i] == '_') { digits += src[i] != '_'; i++; }
                if (digits == 0 || is_digit(src[i])) bad = true;
            } else if (c == '0' && (src[i + 1] == 'o' || src[i + 1] == 'O')) {
                i += 2;
                u32 digits = 0;
                while ((src[i] >= '0' && src[i] <= '7') || src[i] == '_') { digits += src[i] != '_'; i++; }
                if (digits == 0 || is_digit(src[i])) bad = true;
            } else {
                while (is_digit(src[i]) || src[i] == '_') i++;
                // A fraction needs a digit after '.', so `0..n` lexes as INT DOTDOT IDENT.
                if (src[i] == '.' && is_digit(src[i + 1])) {
                    is_float = true;
                    i++;
                    while (is_digit(src[i]) || src[i] == '_') i++;
                }
                if (src[i] == 'e' || src[i] == 'E') {
                    is_float = true;
                    i++;
                    if (src[i] == '+' || src[i] == '-') i++;
                    if (!is_digit(src[i])) bad = true;
                    while (is_digit(src[i])) i++;
                }
            }
            if (is_ident_char(src[i])) {   // e.g. `12abc` or `0b102`
                bad = true;
                while (is_ident_char(src[i])) i++;
            }
            if (bad) {
                diag_emit(diags, DIAG_ERROR, DIAG_LEX_BAD_NUMBER, file, start, i - start,
                          "malformed number literal '%.*s'", (int)(i - start), src + start);
            }
            // Pushed as a literal even when malformed, so the parser does not
            // report a second error for the same token.
            PUSH(is_float ? TOK_FLOAT : TOK_INT, start);
            continue;
        }

        // Strings
        if (c == '"') {
            i++;
            bool closed = false;
            while (i < n && src[i] != '\n') {
                if (src[i] == '"') { closed = true; i++; break; }
                if (src[i] == '\\') {
                    char e = src[i + 1];
                    if (e == 'n' || e == 't' || e == 'r' || e == '0' || e == '\\' || e == '"') {
                        i += 2;
                    } else if (e == 'x' && is_hex_digit(src[i + 2]) && is_hex_digit(src[i + 3])) {
                        i += 4;
                    } else {
                        diag_emit(diags, DIAG_ERROR, DIAG_LEX_BAD_ESCAPE, file, i, 2,
                                  "unknown escape sequence '\\%c'", e ? e : '0');
                        i += e ? 2 : 1;
                    }
                    continue;
                }
                i++;
            }
            if (!closed) {
                diag_emit(diags, DIAG_ERROR, DIAG_LEX_UNTERMINATED_STRING, file, start, i - start,
                          "string literal is not terminated before the end of the line");
            }
            PUSH(TOK_STRING, start);
            continue;
        }

        // A character literal: one ASCII character or an escape, as an integer
        // literal (its value is decoded with the other integer literals).
        // Non-ASCII is an error: text is UTF-8, so 'é' would not equal its bytes.
        if (c == '\'') {
            i64 j = i + 1;
            bool ok = true;
            if (j < n && src[j] == '\\') {
                char e = j + 1 < n ? src[j + 1] : 0;
                if (e == 'n' || e == 't' || e == 'r' || e == '0' || e == '\\' || e == '\'' || e == '"') {
                    j += 2;
                } else if (e == 'x' && j + 3 < n && is_hex_digit(src[j + 2]) && is_hex_digit(src[j + 3])) {
                    j += 4;
                } else {
                    diag_emit(diags, DIAG_ERROR, DIAG_LEX_BAD_ESCAPE, file, j, 2, "unknown escape sequence '\\%c'", e ? e : '0');
                    j += e ? 2 : 1;
                    ok = false;
                }
            } else if (j >= n || src[j] == '\'' || src[j] == '\n') {
                diag_emit(diags, DIAG_ERROR, DIAG_LEX_BAD_CHAR_LITERAL, file, i, 2, "empty character literal");
                ok = false;
            } else if ((u8)src[j] >= 0x80) {
                diag_emit(diags, DIAG_ERROR, DIAG_LEX_BAD_CHAR_LITERAL, file, i, 1,
                          "a character literal is one ASCII character: text is UTF-8, so compare its bytes, or use a string");
                j++;
                while (j < n && ((u8)src[j] & 0xC0) == 0x80) j++;   // the rest of the UTF-8 sequence
                ok = false;
            } else {
                j++;
            }
            if (j < n && src[j] == '\'') {
                j++;
            } else {
                i64 end = j;
                while (end < n && src[end] != '\'' && src[end] != '\n') end++;
                if (ok) diag_emit(diags, DIAG_ERROR, DIAG_LEX_BAD_CHAR_LITERAL, file, i, (u32)(end - i),
                                  "a character literal holds one character (a string is \"...\")");
                j = end < n && src[end] == '\'' ? end + 1 : end;
            }
            i = j;
            PUSH(TOK_INT, start);
            continue;
        }

        // The '*' of p.* stands alone: p.*=1 is p.* = 1, not p. *= 1
        if (c == '*' && out->count && out->kind[out->count - 1] == TOK_DOT) {
            i++;
            PUSH(TOK_STAR, start);
            continue;
        }

        // Punctuation, longest match first
        bool matched = false;
        for (u32 p = 0; p < ARRAY_COUNT(punct_table); p++) {
            const PunctEntry *e = &punct_table[p];
            if (e->text[0] == c && memcmp(e->text, src + i, e->len) == 0) {
                i += e->len;
                PUSH(e->kind, start);
                if (holes) {
                    if (e->kind == TOK_LPAREN || e->kind == TOK_LBRACKET || e->kind == TOK_LBRACE) hole_depth[holes - 1]++;
                    if ((e->kind == TOK_RPAREN || e->kind == TOK_RBRACKET || e->kind == TOK_RBRACE) && hole_depth[holes - 1]) {
                        hole_depth[holes - 1]--;
                    }
                }
                matched = true;
                break;
            }
        }
        if (matched) continue;

        // Anything else
        if ((unsigned char)c >= 0x80) {
            diag_emit(diags, DIAG_ERROR, DIAG_LEX_BAD_CHAR, file, start, 1,
                      "non-ASCII character outside a string or comment");
        } else {
            diag_emit(diags, DIAG_ERROR, DIAG_LEX_BAD_CHAR, file, start, 1,
                      "unexpected character '%c'", c);
        }
        i++;   // dropped: the parser never sees it
    }

    if (holes) {
        diag_emit(diags, DIAG_ERROR, DIAG_LEX_BAD_FSTRING, file, hole_open[holes - 1], 1,
                  "this f-string hole is not closed: a '}' is missing");
        PUSH(TOK_FSTR_TAIL, i);
    }
    out->kind[out->count] = TOK_EOF;
    out->offset[out->count] = n;
    out->length[out->count] = 0;
    out->count++;

#undef PUSH
    return diags->error_count - errors_before;
}
