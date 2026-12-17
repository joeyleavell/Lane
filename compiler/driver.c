// driver.c: the `lane` command line.
// `check` currently lexes and parses; type checking comes next. `build`,
// `test`, `explain`, `fmt` and `serve` follow the roadmap.

#define LANE_VERSION "0.0.2-bootstrap"

static void print_usage(void) {
    fputs(
        "lane " LANE_VERSION "\n"
        "\n"
        "usage:\n"
        "  lane version                        print the version\n"
        "  lane lex <file>                     print the tokens of one file\n"
        "  lane parse <file>                   print the syntax tree of one file\n"
        "  lane check [--json] <files|dirs>    check files (currently: lex + parse)\n"
        "  lane check --expect <files|dirs>    compare diagnostics with '// expect: L0012' comments\n",
        stderr);
}

// ---------------------------------------------------------------------------
// File collection: arguments may be files or directories (searched recursively for .lane).

typedef struct PathList {
    char **items;
    u32    count, capacity;
} PathList;

static void path_list_add(Arena *arena, PathList *list, const char *path) {
    if (list->count == list->capacity) {
        u32 cap = list->capacity ? list->capacity * 2 : 64;
        char **n = arena_array(arena, char *, cap);
        if (list->count) memcpy(n, list->items, sizeof(char *) * list->count);
        list->items = n;
        list->capacity = cap;
    }
    size_t len = strlen(path);
    char *copy = arena_array(arena, char, len + 1);
    memcpy(copy, path, len);
    list->items[list->count++] = copy;
}

static bool ends_with(const char *s, const char *suffix) {
    size_t n = strlen(s), m = strlen(suffix);
    return n >= m && _stricmp(s + n - m, suffix) == 0;
}

static void collect_lane_files(Arena *arena, const char *path, PathList *out) {
    DWORD attr = GetFileAttributesA(path);
    if (attr == INVALID_FILE_ATTRIBUTES || !(attr & FILE_ATTRIBUTE_DIRECTORY)) {
        path_list_add(arena, out, path);   // a missing file is reported when it is read
        return;
    }
    char pattern[1024];
    snprintf(pattern, sizeof pattern, "%s\\*", path);
    WIN32_FIND_DATAA fd;
    HANDLE h = FindFirstFileA(pattern, &fd);
    if (h == INVALID_HANDLE_VALUE) return;
    do {
        if (fd.cFileName[0] == '.') continue;   // ., .., and hidden folders such as .git
        char child[1024];
        snprintf(child, sizeof child, "%s\\%s", path, fd.cFileName);
        if (fd.dwFileAttributes & FILE_ATTRIBUTE_DIRECTORY) {
            collect_lane_files(arena, child, out);
        } else if (ends_with(fd.cFileName, ".lane")) {
            path_list_add(arena, out, child);
        }
    } while (FindNextFileA(h, &fd));
    FindClose(h);
}

static int compare_cstr(const void *a, const void *b) {
    return strcmp(*(const char *const *)a, *(const char *const *)b);
}

static int compare_u16(const void *a, const void *b) {
    return (int)*(const u16 *)a - (int)*(const u16 *)b;
}

// ---------------------------------------------------------------------------
// Commands

static bool load_source(Arena *arena, Diags *diags, const char *path, u32 *file, Str *text) {
    if (!read_entire_file(arena, path, text)) {
        fprintf(stderr, "error: cannot read '%s'\n", path);
        return false;
    }
    *file = diags_add_file(diags, path, *text);
    return true;
}

static int cmd_lex(Arena *arena, const char *path) {
    Diags diags = { .arena = arena };
    Str text;
    u32 file;
    if (!load_source(arena, &diags, path, &file, &text)) return 1;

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

static int cmd_parse(Arena *arena, const char *path) {
    Diags diags = { .arena = arena };
    Str text;
    u32 file;
    if (!load_source(arena, &diags, path, &file, &text)) return 1;

    Tokens toks;
    Ast ast;
    lex_file(arena, &diags, file, text, &toks);
    parse_file(arena, &diags, file, text, &toks, &ast);
    ast_dump_node(stdout, &ast, &toks, text, ast.root, 0);
    diags_print(&diags, false);
    return diags.error_count ? 1 : 0;
}

// Reads every "// expect: L0012 L0010" comment in a file. No comment means
// the file must produce no diagnostics.
static u32 read_expected_codes(Str text, u16 *codes, u32 max) {
    u32 n = 0;
    const char *tag = "// expect:";
    size_t tag_len = strlen(tag);
    for (i64 i = 0; i + (i64)tag_len <= text.len; i++) {
        if (memcmp(text.ptr + i, tag, tag_len) != 0) continue;
        i += (i64)tag_len;
        while (i < text.len && text.ptr[i] != '\n') {
            if (text.ptr[i] == 'L' && i + 4 < text.len) {
                u32 v = 0;
                bool ok = true;
                for (int d = 1; d <= 4; d++) {
                    char c = text.ptr[i + d];
                    if (c < '0' || c > '9') { ok = false; break; }
                    v = v * 10 + (u32)(c - '0');
                }
                if (ok && n < max) codes[n++] = (u16)v;
                i += ok ? 5 : 1;
            } else {
                i++;
            }
        }
    }
    return n;
}

static int cmd_check(Arena *arena, int argc, char **argv) {
    bool json = false, expect_mode = false;
    PathList paths = {0};
    for (int a = 0; a < argc; a++) {
        if (strcmp(argv[a], "--json") == 0) { json = true; continue; }
        if (strcmp(argv[a], "--expect") == 0) { expect_mode = true; continue; }
        collect_lane_files(arena, argv[a], &paths);
    }
    if (paths.count == 0) {
        fprintf(stderr, "error: no .lane files given\n");
        return 2;
    }
    qsort(paths.items, paths.count, sizeof(char *), compare_cstr);

    Diags diags = { .arena = arena };
    u64 lines = 0, bytes = 0, tokens = 0, nodes = 0;
    u64 lex_ns = 0, parse_ns = 0;
    u32 failed = 0;

    for (u32 f = 0; f < paths.count; f++) {
        Str text;
        u32 file;
        if (!load_source(arena, &diags, paths.items[f], &file, &text)) return 1;
        u32 diag_start = diags.count;

        Tokens toks;
        Ast ast;
        u64 t0 = time_now_ns();
        lex_file(arena, &diags, file, text, &toks);
        u64 t1 = time_now_ns();
        parse_file(arena, &diags, file, text, &toks, &ast);
        u64 t2 = time_now_ns();
        lex_ns += t1 - t0;
        parse_ns += t2 - t1;

        bytes += (u64)text.len;
        tokens += toks.count;
        nodes += ast.count;
        for (i64 i = 0; i < text.len; i++) lines += text.ptr[i] == '\n';

        if (expect_mode) {
            u16 want[64], got[64];
            u32 nwant = read_expected_codes(text, want, 64);
            u32 ngot = 0;
            for (u32 d = diag_start; d < diags.count && ngot < 64; d++) got[ngot++] = diags.items[d].code;
            qsort(want, nwant, sizeof(u16), compare_u16);
            qsort(got, ngot, sizeof(u16), compare_u16);
            bool ok = nwant == ngot && memcmp(want, got, sizeof(u16) * ngot) == 0;
            if (ok) {
                printf("PASS %s\n", paths.items[f]);
            } else {
                failed++;
                printf("FAIL %s: expected [", paths.items[f]);
                for (u32 i = 0; i < nwant; i++) printf("%sL%04u", i ? " " : "", want[i]);
                printf("], got [");
                for (u32 i = 0; i < ngot; i++) printf("%sL%04u", i ? " " : "", got[i]);
                printf("]\n");
                for (u32 d = diag_start; d < diags.count; d++) {
                    Diag *g = &diags.items[d];
                    u32 line, col;
                    offset_to_line_col(text, g->offset, &line, &col);
                    printf("    %u:%u: L%04u: %s\n", line, col, g->code, g->message);
                }
            }
        }
    }

    if (expect_mode) {
        printf("%u passed, %u failed\n", paths.count - failed, failed);
        return failed ? 1 : 0;
    }

    diags_print(&diags, json);
    if (!json) {
        double lex_ms = (double)lex_ns / 1e6, parse_ms = (double)parse_ns / 1e6;
        double total_s = (lex_ms + parse_ms) / 1000.0;
        fprintf(stderr,
                "checked %u file(s): %llu lines, %llu bytes, %llu tokens, %llu nodes\n"
                "  lex %.3f ms + parse %.3f ms (%.0f lines/s), %u error(s)\n",
                paths.count, (unsigned long long)lines, (unsigned long long)bytes,
                (unsigned long long)tokens, (unsigned long long)nodes, lex_ms, parse_ms,
                total_s > 0 ? (double)lines / total_s : 0.0, diags.error_count);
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
    } else if (strcmp(cmd, "parse") == 0 && argc == 3) {
        rc = cmd_parse(&arena, argv[2]);
    } else if (strcmp(cmd, "check") == 0 && argc >= 3) {
        rc = cmd_check(&arena, argc - 2, argv + 2);
    } else {
        print_usage();
        rc = 2;
    }

    arena_release(&arena);
    return rc;
}
