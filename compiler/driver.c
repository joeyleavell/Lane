// driver.c: the `lane` command line.
// `build`, `test`, `explain`, `fmt` and `serve` follow the roadmap.

#define LANE_VERSION "0.0.4-bootstrap"

static void print_usage(void) {
    fputs(
        "lane " LANE_VERSION "\n"
        "\n"
        "usage:\n"
        "  lane version                        print the version\n"
        "  lane lex <file>                     print the tokens of one file\n"
        "  lane parse <file>                   print the syntax tree of one file\n"
        "  lane check [--json] <files|dirs>    type-check modules (a directory of .lane files, or one file)\n"
        "  lane check --expect <files|dirs>    check each file alone; compare with '// expect: L0012' comments\n"
        "  lane check --parse-only ...         stop after parsing\n"
        "  lane ir [--all] <files|dirs>        print the IR of the given modules (--all: and their imports)\n"
        "  lane test [--lanes 4,8,16,64] <files|dirs>  run test blocks in the interpreter, once per lane count\n",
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

static bool dir_has_lane_files(const char *path) {
    char pattern[1024];
    snprintf(pattern, sizeof pattern, "%s\\*.lane", path);
    WIN32_FIND_DATAA fd;
    HANDLE h = FindFirstFileA(pattern, &fd);
    if (h == INVALID_HANDLE_VALUE) return false;
    FindClose(h);
    return true;
}

// Module roots under a path: a file is a module of its own; a directory that
// holds .lane files is a module; subdirectories are searched for more.
static void collect_module_roots(Arena *arena, const char *path, PathList *out) {
    DWORD attr = GetFileAttributesA(path);
    if (attr == INVALID_FILE_ATTRIBUTES || !(attr & FILE_ATTRIBUTE_DIRECTORY)) {
        path_list_add(arena, out, path);
        return;
    }
    if (dir_has_lane_files(path)) path_list_add(arena, out, path);
    char pattern[1024];
    snprintf(pattern, sizeof pattern, "%s\\*", path);
    WIN32_FIND_DATAA fd;
    HANDLE h = FindFirstFileA(pattern, &fd);
    if (h == INVALID_HANDLE_VALUE) return;
    do {
        if (fd.cFileName[0] == '.' || !(fd.dwFileAttributes & FILE_ATTRIBUTE_DIRECTORY)) continue;
        char child[1024];
        snprintf(child, sizeof child, "%s\\%s", path, fd.cFileName);
        collect_module_roots(arena, child, out);
    } while (FindNextFileA(h, &fd));
    FindClose(h);
}

// Checks one test file as a module of its own and compares the diagnostics
// it produced with its "// expect:" comment.
static bool expect_one(Arena *arena, Diags *diags, const char *path, bool parse_only) {
    u32 diag_start = diags->count;
    Str text = {0};
    if (parse_only) {
        u32 file;
        if (!load_source(arena, diags, path, &file, &text)) return false;
        Tokens toks;
        Ast ast;
        lex_file(arena, diags, file, text, &toks);
        parse_file(arena, diags, file, text, &toks, &ast);
    } else {
        Checker c;
        checker_init(&c, arena, diags);
        if (!checker_add_root(&c, path)) { fprintf(stderr, "error: cannot read '%s'\n", path); return false; }
        check_program(&c);
        text = c.modules[0]->units[0].text;
    }
    u16 want[64], got[64];
    u32 nwant = read_expected_codes(text, want, 64);
    u32 ngot = 0;
    for (u32 d = diag_start; d < diags->count && ngot < 64; d++) got[ngot++] = diags->items[d].code;
    qsort(want, nwant, sizeof(u16), compare_u16);
    qsort(got, ngot, sizeof(u16), compare_u16);
    if (nwant == ngot && memcmp(want, got, sizeof(u16) * ngot) == 0) {
        printf("PASS %s\n", path);
        return true;
    }
    printf("FAIL %s: expected [", path);
    for (u32 i = 0; i < nwant; i++) printf("%sL%04u", i ? " " : "", want[i]);
    printf("], got [");
    for (u32 i = 0; i < ngot; i++) printf("%sL%04u", i ? " " : "", got[i]);
    printf("]\n");
    for (u32 d = diag_start; d < diags->count; d++) {
        Diag *g = &diags->items[d];
        u32 line, col;
        offset_to_line_col(diags->files[g->file].text, g->offset, &line, &col);
        printf("    %s:%u:%u: L%04u: %s\n", diags->files[g->file].path, line, col, g->code, g->message);
    }
    return false;
}

static int cmd_check(Arena *arena, int argc, char **argv) {
    bool json = false, expect_mode = false, parse_only = false;
    PathList args = {0};
    for (int a = 0; a < argc; a++) {
        if (strcmp(argv[a], "--json") == 0) { json = true; continue; }
        if (strcmp(argv[a], "--expect") == 0) { expect_mode = true; continue; }
        if (strcmp(argv[a], "--parse-only") == 0) { parse_only = true; continue; }
        path_list_add(arena, &args, argv[a]);
    }
    if (args.count == 0) {
        fprintf(stderr, "error: nothing to check\n");
        return 2;
    }

    Diags diags = { .arena = arena };
    u64 t0 = time_now_ns();

    if (expect_mode) {
        PathList files = {0};
        for (u32 i = 0; i < args.count; i++) collect_lane_files(arena, args.items[i], &files);
        qsort(files.items, files.count, sizeof(char *), compare_cstr);
        u32 failed = 0;
        for (u32 f = 0; f < files.count; f++) {
            if (!expect_one(arena, &diags, files.items[f], parse_only)) failed++;
        }
        printf("%u passed, %u failed\n", files.count - failed, failed);
        return failed ? 1 : 0;
    }

    u32 module_count = 0, file_count = 0;
    u64 lines = 0;
    if (parse_only) {
        PathList files = {0};
        for (u32 i = 0; i < args.count; i++) collect_lane_files(arena, args.items[i], &files);
        qsort(files.items, files.count, sizeof(char *), compare_cstr);
        for (u32 f = 0; f < files.count; f++) {
            Str text;
            u32 file;
            if (!load_source(arena, &diags, files.items[f], &file, &text)) return 1;
            Tokens toks;
            Ast ast;
            lex_file(arena, &diags, file, text, &toks);
            parse_file(arena, &diags, file, text, &toks, &ast);
        }
    } else {
        PathList roots = {0};
        for (u32 i = 0; i < args.count; i++) collect_module_roots(arena, args.items[i], &roots);
        qsort(roots.items, roots.count, sizeof(char *), compare_cstr);
        Checker c;
        checker_init(&c, arena, &diags);
        for (u32 r = 0; r < roots.count; r++) {
            if (!checker_add_root(&c, roots.items[r])) {
                fprintf(stderr, "error: no .lane files in '%s'\n", roots.items[r]);
                return 1;
            }
        }
        check_program(&c);
        module_count = c.module_count;
    }
    for (u32 f = 0; f < diags.file_count; f++) {
        Str text = diags.files[f].text;
        for (i64 i = 0; i < text.len; i++) lines += text.ptr[i] == '\n';
        file_count++;
    }
    u64 t1 = time_now_ns();

    diags_print(&diags, json);
    if (!json) {
        double ms = (double)(t1 - t0) / 1e6;
        fprintf(stderr, "checked %u file(s)", file_count);
        if (!parse_only) fprintf(stderr, " in %u module(s)", module_count);
        fprintf(stderr, ", %llu lines in %.3f ms (%.0f lines/s): %u error(s)\n", (unsigned long long)lines, ms,
                ms > 0 ? (double)lines / (ms / 1000.0) : 0.0, diags.error_count);
    }
    return diags.error_count ? 1 : 0;
}

// Checks the modules under the given paths with lowering on. Returns false
// (after printing the diagnostics) when the program has errors.
static bool load_program(Arena *arena, Diags *diags, Checker *c, IrModule *ir, PathList *paths) {
    PathList roots = {0};
    for (u32 i = 0; i < paths->count; i++) collect_module_roots(arena, paths->items[i], &roots);
    qsort(roots.items, roots.count, sizeof(char *), compare_cstr);
    checker_init(c, arena, diags);
    memset(ir, 0, sizeof *ir);
    ir->arena = arena;
    c->ir = ir;
    for (u32 r = 0; r < roots.count; r++) {
        if (!checker_add_root(c, roots.items[r])) {
            fprintf(stderr, "error: no .lane files in '%s'\n", roots.items[r]);
            return false;
        }
    }
    check_program(c);
    if (diags->count) diags_print(diags, false);
    return diags->error_count == 0;
}

static int cmd_ir(Arena *arena, int argc, char **argv) {
    PathList paths = {0};
    bool all = false;
    for (int a = 0; a < argc; a++) {
        if (strcmp(argv[a], "--all") == 0) { all = true; continue; }
        path_list_add(arena, &paths, argv[a]);
    }
    Diags diags = { .arena = arena };
    Checker c;
    IrModule ir;
    if (!load_program(arena, &diags, &c, &ir, &paths)) return 1;
    for (u32 i = 0; i < ir.fn_count; i++) {
        IrFunc *f = ir.fns[i];
        if (!f->built || (!all && !c.modules[f->module]->root)) continue;
        ir_print_func(stdout, &c, &ir, f);
    }
    return 0;
}

// Runs every test block of the given modules, once per lane count, so a
// test also shows that its code does not depend on lane_count.
static int cmd_test(Arena *arena, int argc, char **argv) {
    PathList paths = {0};
    u32 lane_counts[8] = { 4, 8, 16, 64 };
    u32 nlanes = 4;
    for (int a = 0; a < argc; a++) {
        if (strcmp(argv[a], "--lanes") == 0 && a + 1 < argc) {
            nlanes = 0;
            for (char *p = argv[++a]; *p && nlanes < 8;) {
                u32 v = (u32)strtoul(p, &p, 10);
                if (v != 1 && v != 2 && v != 4 && v != 8 && v != 16 && v != 32 && v != 64) {
                    fprintf(stderr, "error: lane counts are powers of two from 1 to 64\n");
                    return 2;
                }
                lane_counts[nlanes++] = v;
                if (*p == ',') p++;
            }
            continue;
        }
        path_list_add(arena, &paths, argv[a]);
    }
    Diags diags = { .arena = arena };
    Checker c;
    IrModule ir;
    if (!load_program(arena, &diags, &c, &ir, &paths)) return 1;
    u32 passed = 0, failed = 0;
    u64 t0 = time_now_ns();
    for (u32 i = 0; i < ir.fn_count; i++) {
        IrFunc *f = ir.fns[i];
        if (!f->is_test || !c.modules[f->module]->root) continue;
        if (f->broken) {
            printf("FAIL %.*s: could not be lowered\n", (int)f->name.len, f->name.ptr);
            failed++;
            continue;
        }
        bool ok = true;
        for (u32 l = 0; l < nlanes && ok; l++) {
            Interp I;
            interp_init(&I, &c, &ir, lane_counts[l]);
            if (!interp_run_test(&I, i)) {
                printf("FAIL %.*s (lane_count %u)\n    %s\n", (int)f->name.len, f->name.ptr, lane_counts[l], I.message);
                ok = false;
            }
            interp_free(&I);
        }
        if (ok) printf("PASS %.*s\n", (int)f->name.len, f->name.ptr);
        ok ? passed++ : failed++;
    }
    double ms = (double)(time_now_ns() - t0) / 1e6;
    printf("%u passed, %u failed (lane counts", passed, failed);
    for (u32 l = 0; l < nlanes; l++) printf(" %u", lane_counts[l]);
    printf("; %.1f ms)\n", ms);
    return failed ? 1 : 0;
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
    } else if (strcmp(cmd, "test") == 0 && argc >= 3) {
        rc = cmd_test(&arena, argc - 2, argv + 2);
    } else if (strcmp(cmd, "ir") == 0 && argc >= 3) {
        rc = cmd_ir(&arena, argc - 2, argv + 2);
    } else if (strcmp(cmd, "check") == 0 && argc >= 3) {
        rc = cmd_check(&arena, argc - 2, argv + 2);
    } else {
        print_usage();
        rc = 2;
    }

    arena_release(&arena);
    return rc;
}
