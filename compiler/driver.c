// driver.c: the `lane` command line.
// Only `lex` and `check` exist so far. `check` will grow parsing and type
// checking; `build`, `test`, `explain`, `fmt` and `serve` follow the roadmap.

#define LANE_VERSION "0.0.1-bootstrap"

static void print_usage(void) {
    fputs(
        "lane " LANE_VERSION "\n"
        "\n"
        "usage:\n"
        "  lane version                 print the version\n"
        "  lane lex <file>              print the tokens of one file\n"
        "  lane check [--json] <files>  check files (currently: lexing only)\n",
        stderr);
}

static int cmd_lex(Arena *arena, const char *path) {
    Diags diags = { .arena = arena };
    Str text;
    if (!read_entire_file(arena, path, &text)) {
        fprintf(stderr, "error: cannot read '%s'\n", path);
        return 1;
    }
    u32 file = diags_add_file(&diags, path, text);

    Tokens toks;
    lex_file(arena, &diags, file, text, &toks);

    for (u32 t = 0; t < toks.count; t++) {
        u32 line, col;
        offset_to_line_col(text, toks.offset[t], &line, &col);
        TokenKind k = (TokenKind)toks.kind[t];
        const char *what = k == TOK_IDENT ? "ident" : k == TOK_INT ? "int" : k == TOK_FLOAT ? "float"
                         : k == TOK_STRING ? "string" : k == TOK_ERROR ? "error" : k == TOK_EOF ? "eof"
                         : k >= TOK_KW_FN && k <= TOK_KW_BENCH ? "keyword" : "punct";
        printf("%4u:%-3u %-8s %.*s\n", line, col, what, (int)toks.length[t], text.ptr + toks.offset[t]);
    }
    diags_print(&diags, false);
    return diags.error_count ? 1 : 0;
}

static int cmd_check(Arena *arena, int argc, char **argv) {
    bool json = false;
    Diags diags = { .arena = arena };
    u64 bytes = 0, lines = 0, tokens = 0;
    u32 files = 0;

    u64 t0 = time_now_ns();
    for (int a = 0; a < argc; a++) {
        if (strcmp(argv[a], "--json") == 0) { json = true; continue; }
        Str text;
        if (!read_entire_file(arena, argv[a], &text)) {
            fprintf(stderr, "error: cannot read '%s'\n", argv[a]);
            return 1;
        }
        u32 file = diags_add_file(&diags, argv[a], text);
        Tokens toks;
        lex_file(arena, &diags, file, text, &toks);

        files++;
        bytes += (u64)text.len;
        tokens += toks.count;
        for (i64 i = 0; i < text.len; i++) lines += text.ptr[i] == '\n';
    }
    u64 t1 = time_now_ns();

    diags_print(&diags, json);
    if (!json) {
        double ms = (double)(t1 - t0) / 1e6;
        fprintf(stderr, "checked %u file(s), %llu lines, %llu bytes, %llu tokens in %.3f ms (%.0f lines/s), %u error(s)\n",
                files, (unsigned long long)lines, (unsigned long long)bytes, (unsigned long long)tokens, ms,
                ms > 0 ? (double)lines / (ms / 1000.0) : 0.0, diags.error_count);
    }
    return diags.error_count ? 1 : 0;
}

int main(int argc, char **argv) {
    if (argc < 2) { print_usage(); return 2; }

    Arena arena = arena_reserve(GB(16));   // address space only; committed on demand
    int rc;
    const char *cmd = argv[1];

    if (strcmp(cmd, "version") == 0 || strcmp(cmd, "--version") == 0) {
        printf("lane %s\n", LANE_VERSION);
        rc = 0;
    } else if (strcmp(cmd, "lex") == 0 && argc == 3) {
        rc = cmd_lex(&arena, argv[2]);
    } else if (strcmp(cmd, "check") == 0 && argc >= 3) {
        rc = cmd_check(&arena, argc - 2, argv + 2);
    } else {
        print_usage();
        rc = 2;
    }

    arena_release(&arena);
    return rc;
}
