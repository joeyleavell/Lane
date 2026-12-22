// driver.c: the `lane` command line.
// `build`, `test`, `explain`, `fmt` and `serve` follow the roadmap.


static void print_usage(void) {
    fputs(
        "lane " LANE_VERSION "\n"
        "\n"
        "usage:\n"
        "  lane version                        print the version\n"
        "  lane lex <file>                     print the tokens of one file\n"
        "  lane parse <file>                   print the syntax tree of one file\n"
        "  lane fmt [--check] <files|dirs>     format .lane files in place (--check: list the ones that would change)\n"
        "  lane fmt --stdout <file>            print one file formatted\n"
        "  lane fmt --stdin [path]             format the text on stdin (path: for messages) to stdout\n"
        "  lane check [--json] <files|dirs>    type-check modules (a directory of .lane files, or one file)\n"
        "  lane check --expect <files|dirs>    check each file alone; compare with '// expect: L0012' comments\n"
        "  lane check --parse-only ...         stop after parsing\n"
        "  lane ir [--all] <files|dirs>        print the IR of the given modules (--all: and their imports)\n"
        "  lane test [--lanes 4,8,16,64] <files|dirs>  run test blocks in the interpreter, once per lane count\n"
        "  lane test --gpu <files|dirs>        also run every dispatch on the GPU; results must match bit for bit\n"
        "  lane gpu                            show the GPU lane test --gpu uses\n"
        "  lane test --native <files|dirs>     also run every dispatch as native AVX2 code; results must match\n"
        "                                      (--opt: through the optimizing x86 backend)\n"
        "  lane eval <file|dir> <const>        print a constant's value, computed at compile time\n"
        "  lane explain [--json] <file|dir> [fn]  per line: uniform/varying, IR ops, masking, memory patterns\n"
        "  lane explain --expect <files|dirs>  check '// explain: V contiguous-load' comments\n"
        "  lane build [options] [dir]          build project.lane outputs (AVX2 executables and SPIR-V)\n"
        "                                      --target NAME builds one output\n"
        "                                      --startup selects an executable (default: last declared)\n"
        "                                      --list-targets lists output kinds and names without building\n"
        "                                      --debug describes locals in the PDB (and keeps them in memory); without it, functions and lines only\n"
        "                                      --opt runs the x86 backend's optimization passes and inlining (slower to build)\n"
        "                                      --rebuild ignores cached outputs and refreshes them\n"
        "                                      --diagnostics FILE also writes diagnostics there, a JSON object per line\n"
        "  lane serve [dir]                    coordinate the project's builds (see lane request)\n"
        "  lane request [--json] [dir] CMD     ask the coordinator: build | changed [files] | wait | status | stop\n"
        "  lane run [dir] [-- args]            run the module's main in the interpreter, with arguments\n"
        "  lane spirv [-o dir] [--lanes 32] <file|dir>  write a SPIR-V module and reflection JSON per kernel\n",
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
        if (!_stricmp(fd.cFileName, "lane-out")) continue;   // what builds write, not sources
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
// An executable's build (lane build, one output, the development backend): code generation's workers
// start before the front end and compile functions as it lowers them (native_par.c).
static const char *g_npar_root;
static bool g_npar_debug;
static struct NParQueue *g_npar;

static bool load_program(Arena *arena, Diags *diags, Checker *c, IrModule *ir, PathList *paths) {
    PathList roots = {0};
    for (u32 i = 0; i < paths->count; i++) collect_module_roots(arena, paths->items[i], &roots);
    qsort(roots.items, roots.count, sizeof(char *), compare_cstr);
    checker_init(c, arena, diags);
    memset(ir, 0, sizeof *ir);
    ir->arena = arena;
    c->ir = ir;
    c->lower_all = true;
    {   // the modules read, lexed and parsed on every core first (prefetch.c)
        u64 _tp = time_now_ns();
        static int serial = -1;
        if (serial < 0) serial = getenv("LANE_SERIAL") != NULL;
        if (!serial && !getenv("LANE_NO_PREFETCH")) prefetch_program(c, roots.items, roots.count);
        pt_add("front:prefetch (read, lex, parse)", time_now_ns() - _tp);
    }
    for (u32 r = 0; r < roots.count; r++) {
        if (!checker_add_root(c, roots.items[r])) {
            fprintf(stderr, "error: no .lane files in '%s'\n", roots.items[r]);
            return false;
        }
    }
    if (g_npar_root && !diags->error_count) g_npar = npar_start_for(c, ir, g_npar_debug, g_npar_root);
    check_program(c);
    if (diags->count) diags_print(diags, false);
    return diags->error_count == 0;
}

// The IR function of `main` in the module at `module_dir` (a full path), or UINT32_MAX.
static u32 find_main(Checker *c, IrModule *ir, const char *module_dir) {
    for (u32 fi = 0; fi < ir->fn_count; fi++) {
        IrFunc *f = ir->fns[fi];
        if (f->kind != FK_FN || f->is_comptime || !str_eq(f->name, STR("main"))) continue;
        if (_stricmp(c->modules[f->module]->key, module_dir) == 0) return fi;
    }
    return UINT32_MAX;
}

// lane run <dir>: runs the module's main in the interpreter; its result is the exit code.
static int cmd_run(Arena *arena, int argc, char **argv) {
    // lane run <dir> [-- args...]: the program's arguments come from the UTF-16
    // command line (std.os.args skips the first entry, standing in for the name).
    for (int a = 0; a < argc; a++) if (strcmp(argv[a], "--") == 0) { argc = a; break; }
    int wargc = 0;
    wchar_t **wargv = CommandLineToArgvW(GetCommandLineW(), &wargc);
    for (int a = 0; wargv && a < wargc; a++) {
        if (wcscmp(wargv[a], L"--") == 0) { g_run_argv = wargv + a; g_run_argc = wargc - a; break; }
    }
    const char *dir = argc > 0 ? argv[0] : ".";
    char full[1200];
    if (!GetFullPathNameA(dir, sizeof full, full, NULL)) snprintf(full, sizeof full, "%s", dir);
    size_t fl = strlen(full);
    if (fl > 1 && (full[fl - 1] == '\\' || full[fl - 1] == '/')) full[fl - 1] = 0;
    PathList paths = {0};
    path_list_add(arena, &paths, full);
    Diags diags = { .arena = arena };
    Checker c;
    IrModule ir;
    if (!load_program(arena, &diags, &c, &ir, &paths)) return 1;
    u32 fi = find_main(&c, &ir, full);
    if (fi == UINT32_MAX) { fprintf(stderr, "error: no 'fn main' in %s\n", full); return 1; }
    IrFunc *f = ir.fns[fi];
    if (!f->built || f->broken) { fprintf(stderr, "error: main cannot run in the interpreter yet\n"); return 1; }
    Interp *I = calloc(1, sizeof *I);
    interp_init(I, &c, &ir, 8, false);
    i32 ret = 0;
    bool ok = interp_run(I, fi, (u8 *)&ret);
    fflush(stdout);
    if (!ok) { fprintf(stderr, "error: %s\n", I->message); return 101; }
    return ret;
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
        if (!f->built || f->is_comptime || (!all && !c.modules[f->module]->root)) continue;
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
    bool use_gpu = false, lanes_given = false, use_native = false;
    for (int a = 0; a < argc; a++) {
        if (strcmp(argv[a], "--gpu") == 0) { use_gpu = true; continue; }
        if (strcmp(argv[a], "--native") == 0) { use_native = true; continue; }
        if (strcmp(argv[a], "--opt") == 0) { n2_opt = true; continue; }
        // --native --release: kernels through LLVM, as lane build --release compiles them.
        if (strcmp(argv[a], "--release") == 0) { SetEnvironmentVariableA("LANE_BACKEND", "llvm"); continue; }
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
            lanes_given = true;
            continue;
        }
        path_list_add(arena, &paths, argv[a]);
    }
    Diags diags = { .arena = arena };
    Checker c;
    IrModule ir;
    if (!load_program(arena, &diags, &c, &ir, &paths)) return 1;
    GpuRunner *runner = NULL;
    if (use_gpu) {
        char err[512];
        runner = calloc(1, sizeof *runner);
        runner->gpu = lane_gpu_create(256ull << 20, err, sizeof err);
        if (runner->gpu) spirv_maximal_reconvergence = lane_gpu_info(runner->gpu)->maximal_reconvergence;
        if (!runner->gpu) { fprintf(stderr, "error: no GPU: %s\n", err); return 1; }
        const LaneGpuInfo *gi = lane_gpu_info(runner->gpu);
        // The lane counts this GPU can run: all of them unless --lanes picked some.
        u32 kept = 0;
        if (!lanes_given) {
            for (u32 l = gi->min_lanes; l <= gi->max_lanes && kept < 8; l *= 2) lane_counts[kept++] = l;
        } else {
            for (u32 i = 0; i < nlanes; i++) {
                if (lane_counts[i] >= gi->min_lanes && lane_counts[i] <= gi->max_lanes) lane_counts[kept++] = lane_counts[i];
            }
        }
        if (!kept) { fprintf(stderr, "error: %s runs lane counts %u to %u only\n", gi->device_name, gi->min_lanes, gi->max_lanes); return 1; }
        nlanes = kept;
        printf("GPU: %s\n", gi->device_name);
    }
    NativeRunner *native = NULL;
    if (use_native) {
        if (use_gpu) { fprintf(stderr, "error: --native and --gpu cannot be combined yet\n"); return 2; }
        native = native_runner_create(&c);
        lane_counts[0] = NL;   // the AVX2 backend's lane count
        nlanes = 1;
    }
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
            interp_init(&I, &c, &ir, lane_counts[l], false);
            textures_reset();
            I.native = native;
            if (runner) {
                I.gpu = runner;
                lane_gpu_reset_heap(runner->gpu);
                gpu_runner_reset_textures(runner);
            }
            if (!interp_run(&I, i, NULL)) {
                printf("FAIL %.*s (lane_count %u)\n    %s\n", (int)f->name.len, f->name.ptr, lane_counts[l], I.message);
                ok = false;
            }
            interp_free(&I, false);
        }
        if (ok) printf("PASS %.*s\n", (int)f->name.len, f->name.ptr);
        ok ? passed++ : failed++;
    }
    double ms = (double)(time_now_ns() - t0) / 1e6;
    printf("%u passed, %u failed (lane counts", passed, failed);
    for (u32 l = 0; l < nlanes; l++) printf(" %u", lane_counts[l]);
    printf("; %.1f ms)\n", ms);
    if (native) {
        printf("native: %u dispatch(es) compared with the interpreter bit for bit (native %.2f ms, interpreter %.2f ms)\n",
               native->compared, native->native_ns / 1e6, native->interp_ns / 1e6);
    }
    if (runner) {
        printf("GPU: %u dispatch(es), %u compared with the interpreter bit for bit", runner->dispatches, runner->compared);
        if (runner->approximate) printf(", %u within 1e-3 (they divide floats, or use sqrt or transcendental functions)", runner->approximate);
        if (runner->unordered) printf(", %u as multisets (their atomics run in an order the GPU picks)", runner->unordered);
        if (runner->gpu_only) printf(", %u run on the GPU only (the interpreter cannot run them yet)", runner->gpu_only);
        printf("\n");
        lane_gpu_destroy(runner->gpu);
    }
    return failed ? 1 : 0;
}

#include "build_cache.c"
#include "module_cache.c"

// Checks the modules under `paths` (without lowering every function) and
// returns the checker. Prints diagnostics; false when there are errors.
static bool check_paths_roots(Arena *arena, Diags *diags, Checker *c, PathList *paths, bool print, ModuleCache *cache, bool recurse) {
    PathList roots = {0};
    for (u32 i = 0; i < paths->count; i++) {
        if (recurse) collect_module_roots(arena, paths->items[i], &roots);
        else path_list_add(arena, &roots, paths->items[i]);
    }
    qsort(roots.items, roots.count, sizeof(char *), compare_cstr);
    checker_init(c, arena, diags);
    for (u32 r = 0; r < roots.count; r++) {
        if (!checker_add_root(c, roots.items[r])) {
            fprintf(stderr, "error: no .lane files in '%s'\n", roots.items[r]);
            return false;
        }
    }
    if (cache && !diags->error_count) module_cache_lookup(c, cache);
    check_program(c);
    if (cache && !diags->error_count && !getenv("LANE_BUILD_CHILD")) module_cache_save(c, cache);   // (one writer: not parallel builds' children)
    if (print && diags->count) diags_print(diags, false);
    return diags->error_count == 0;
}

static bool check_paths(Arena *arena, Diags *diags, Checker *c, PathList *paths, bool print, ModuleCache *cache) {
    return check_paths_roots(arena, diags, c, paths, print, cache, true);
}

static Symbol *find_root_symbol(Checker *c, const char *name) {
    for (u32 m = 0; m < c->module_count; m++) {
        Module *mod = c->modules[m];
        if (!mod->root || mod->broken) continue;
        u32 s = module_lookup(c, mod, (Str){ name, (i64)strlen(name) });
        if (s) return c->syms[s - 1];
    }
    return NULL;
}

// lane eval <dir> <name>: prints the value of a constant, computed at compile time.
static int cmd_eval(Arena *arena, int argc, char **argv) {
    if (argc != 2) { fprintf(stderr, "usage: lane eval <file|dir> <const name>\n"); return 2; }
    PathList paths = {0};
    path_list_add(arena, &paths, argv[0]);
    Diags diags = { .arena = arena };
    Checker c;
    if (!check_paths(arena, &diags, &c, &paths, true, NULL)) return 1;
    Symbol *s = find_root_symbol(&c, argv[1]);
    if (!s || s->kind != SYM_CONST) {
        fprintf(stderr, "error: no constant named '%s' in %s\n", argv[1], argv[0]);
        return 1;
    }
    const u8 *bytes = const_value_bytes(&c, s);
    if (!bytes) { fprintf(stderr, "error: '%s' has no value\n", argv[1]); return 1; }
    char tn[128];
    printf("%s: %s = ", argv[1], TN(&c, s->type, tn));
    print_value(stdout, &c, s->type, bytes, 0);
    printf("\n");
    return 0;
}

static bool find_project_dir(const char *start, char *out, size_t size) {
    char dir[1024];
    if (!GetFullPathNameA(start, sizeof dir, dir, NULL)) return false;
    DWORD a = GetFileAttributesA(dir);
    if (a != INVALID_FILE_ATTRIBUTES && !(a & FILE_ATTRIBUTE_DIRECTORY)) {
        char *slash = strrchr(dir, '\\');
        if (slash) *slash = 0;
    }
    for (;;) {
        char probe[1100];
        snprintf(probe, sizeof probe, "%s\\project.lane", dir);
        if (GetFileAttributesA(probe) != INVALID_FILE_ATTRIBUTES) { snprintf(out, size, "%s", dir); return true; }
        char *slash = strrchr(dir, '\\');
        if (!slash) return false;
        *slash = 0;
    }
}

enum { DIAG_NO_PROJECT = 501, DIAG_NOT_A_PROJECT = 502, DIAG_BAD_MANIFEST = 503 };

static const char *enum_value_name(Checker *c, TypeId type, i64 v) {
    Symbol *e = c->syms[type_get(&c->types, type)->decl];
    for (u32 i = 0; i < e->value_count; i++) {
        if (e->values[i].value == v) {
            char *s = arena_array(c->arena, char, (u64)e->values[i].name.len + 1);
            memcpy(s, e->values[i].name.ptr, (size_t)e->values[i].name.len);
            return s;
        }
    }
    return "?";
}

static void make_dirs(const char *path) {
    char buf[1024];
    snprintf(buf, sizeof buf, "%s", path);
    for (char *p = buf; *p; p++) {
        if ((*p == '\\' || *p == '/') && p > buf && p[-1] != ':') {
            char ch = *p;
            *p = 0;
            CreateDirectoryA(buf, NULL);
            *p = ch;
        }
    }
    CreateDirectoryA(buf, NULL);
}

// Writes <out_dir>\<kernel>.spv and its reflection <kernel>.json (also for stages).
static bool write_kernel_spirv(Checker *c, IrModule *ir, u32 fi, u32 lanes, const char *out_dir) {
    IrFunc *f = ir->fns[fi];
    SpvResult r;
    if (!spirv_kernel(c, ir, fi, lanes, &r)) return false;
    char path[1200];
    snprintf(path, sizeof path, "%s\\%.*s.spv", out_dir, (int)f->name.len, f->name.ptr);
    FILE *fp = fopen(path, "wb");
    if (!fp) { fprintf(stderr, "error: cannot write %s\n", path); return false; }
    bool ok = fwrite(r.words, 4, r.count, fp) == r.count;
    if (fclose(fp) || !ok) { fprintf(stderr, "error: cannot write %s\n", path); return false; }
    snprintf(path, sizeof path, "%s\\%.*s.json", out_dir, (int)f->name.len, f->name.ptr);
    fp = fopen(path, "wb");
    if (!fp) { fprintf(stderr, "error: cannot write %s\n", path); return false; }
    char tn[128];
    bool stage = fk_stage(f->kind);
    if (stage) {
        fprintf(fp, "{\n  \"stage\": \"%s\",\n  \"entry_point\": \"%.*s\",\n  \"push_constants\": {\n    \"size\": %u,\n"
                    "    \"params\": [", f->kind == FK_VERTEX ? "vertex" : "fragment", (int)f->name.len, f->name.ptr, r.push_size);
    } else {
        fprintf(fp, "{\n  \"kernel\": \"%.*s\",\n  \"entry_point\": \"%.*s\",\n  \"lane_count\": %u,\n"
                    "  \"workgroup_size\": [%u, %u, %u],\n  \"push_constants\": {\n    \"size\": %u,\n    \"params\": [",
                (int)f->name.len, f->name.ptr, (int)f->name.len, f->name.ptr, lanes, f->group[0], f->group[1], f->group[2],
                r.push_size);
    }
    for (u32 p = 0; p < r.param_count; p++) {
        fprintf(fp, "%s\n      {\"name\": \"%.*s\", \"type\": \"%s\", \"offset\": %u, \"size\": %u}", p ? "," : "",
                (int)r.params[p].name.len, r.params[p].name.ptr, TN(c, r.params[p].type, tn), r.params[p].offset,
                r.params[p].size);
    }
    fprintf(fp, "\n    ]\n  }\n}\n");
    ok = !ferror(fp);
    if (fclose(fp) || !ok) { fprintf(stderr, "error: cannot write %s\n", path); return false; }
    if (stage) {
        printf("  %-24.*s %6u bytes  %s stage  push constants %u bytes\n", (int)f->name.len, f->name.ptr, r.count * 4,
               f->kind == FK_VERTEX ? "vertex" : "fragment", r.push_size);
    } else {
        printf("  %-24.*s %6u bytes  workgroup %ux%ux%u  push constants %u bytes\n", (int)f->name.len, f->name.ptr,
               r.count * 4, f->group[0], f->group[1], f->group[2], r.push_size);
    }
    return true;
}

// Several outputs to build (not up to date): one child `lane build --target NAME` for
// each, as many at a time as there are processors. Each output is a whole program,
// compiled and linked on its own, so they are independent; a child repeats the front
// end for its own output only (a fraction of a second). Each child's output is printed
// whole, in the manifest's order, so its "name -> path" line and diagnostics read as
// a serial build's. -1: fewer than two to build (the caller builds them itself).
typedef struct BuildChild {
    Str name;
    char log[1600];
    HANDLE process;
    bool started, done;
    DWORD code;
} BuildChild;

// Each worker knows exactly which files it emitted or verified. Never enumerate
// lane-out for publication: it can still contain retired targets and kernels.
static bool snapshot_pair(const char *proj, Str target, Str file, const char *ext, const char *other) {
    const char *snapshot = getenv("LANE_BUILD_SNAPSHOT");
    if (!snapshot) return true;
    char dir[1600];
    snprintf(dir, sizeof dir, "%s\\%.*s", snapshot, (int)target.len, target.ptr);
    make_dirs(dir);
    const char *extensions[] = {ext, other};
    for (u32 i = 0; i < ARRAY_COUNT(extensions); i++) {
        char from[1800], to[1800];
        snprintf(from, sizeof from, "%s\\lane-out\\%.*s\\%.*s.%s", proj, (int)target.len, target.ptr,
                 (int)file.len, file.ptr, extensions[i]);
        snprintf(to, sizeof to, "%s\\%.*s.%s", dir, (int)file.len, file.ptr, extensions[i]);
        if (!CopyFileA(from, to, TRUE)) {
            fprintf(stderr, "error: cannot publish %s (Windows error %lu)\n", from, GetLastError());
            return false;
        }
    }
    return true;
}

static int build_outputs_parallel(Arena *arena, Checker *c, const char *proj, TypeId out_type, u64 out_ptr, u64 out_count,
                                  u64 osize, const u8 *compiler, bool rebuild, bool debug, u32 lane_count,
                                  const void *targets, u64 target_bytes) {
    BuildChild *ch = arena_array(arena, BuildChild, out_count + 1);
    u32 n = 0, cached = 0;
    for (u64 i = 0; i < out_count; i++) {
        const u8 *o = (const u8 *)(uintptr_t)out_ptr + osize * i;
        TypeId kt;
        const u8 *kb = field_bytes(c, out_type, o, "kind", &kt);
        const char *kname = enum_value_name(c, kt, const_from_bytes(&c->types, c->syms, kt, kb));
        Str oname = slice_string(field_bytes(c, out_type, o, "name", &kt));
        Str root = slice_string(field_bytes(c, out_type, o, "root", &kt));
        char dir[1200], full[1200], out_dir[1400], stamp[1600], exe[1600];
        snprintf(dir, sizeof dir, "%s\\%.*s", proj, (int)root.len, root.ptr);
        for (char *p = dir; *p; p++) if (*p == '/') *p = '\\';
        if (!GetFullPathNameA(dir, sizeof full, full, NULL)) snprintf(full, sizeof full, "%s", dir);
        size_t fl = strlen(full);
        if (fl > 1 && full[fl - 1] == '\\') full[fl - 1] = 0;
        snprintf(out_dir, sizeof out_dir, "%s\\lane-out\\%.*s", proj, (int)oname.len, oname.ptr);
        // A native output (an executable or a library): its binary's extension.
        const char *bin = !strcmp(kname, "exe") ? "exe" : !strcmp(kname, "dll") ? "dll" : NULL;
        bool exe_output = bin != NULL;
        if (exe_output) snprintf(exe, sizeof exe, "%s\\%.*s.%s", out_dir, (int)oname.len, oname.ptr, bin);
        snprintf(stamp, sizeof stamp, "%s\\.lane-cache", out_dir);
        BuildRecord record;
        // Shader cache records have no kernel list. Re-emit to know the exact set.
        if ((bin || !getenv("LANE_BUILD_SNAPSHOT")) && compiler && !rebuild && build_key(compiler, out_dir, kname, debug, lane_count, targets, target_bytes, record.inputs)
            && build_sources(c, full, record.sources) && build_cached(arena, stamp, out_dir, oname, bin, &record)) {
            cached++;
            continue;   // (reported below, in order)
        }
        make_dirs(out_dir);
        ch[n].name = oname;
        snprintf(ch[n].log, sizeof ch[n].log, "%s\\.build-log", out_dir);
        n++;
    }
    if (n < 2) return -1;

    char self[MAX_PATH];
    DWORD sl = GetModuleFileNameA(NULL, self, MAX_PATH);
    if (!sl || sl >= MAX_PATH) return -1;
    SYSTEM_INFO si;
    GetSystemInfo(&si);
    u32 width = si.dwNumberOfProcessors ? si.dwNumberOfProcessors : 1;
    const char *wenv = getenv("LANE_BUILD_JOBS");
    if (wenv && atoi(wenv) > 0) width = (u32)atoi(wenv);
    SetEnvironmentVariableA("LANE_BUILD_CHILD", "1");   // children leave the shared module cache alone

    u32 next = 0, running = 0, printed = 0;
    u32 written = 0, exes = 0, failed = 0, skipped = 0;
    // Up-to-date outputs first, as a serial build reports them in place.
    for (u64 i = 0; i < out_count; i++) {
        const u8 *o = (const u8 *)(uintptr_t)out_ptr + osize * i;
        TypeId kt;
        Str oname = slice_string(field_bytes(c, out_type, o, "name", &kt));
        bool building = false;
        for (u32 k = 0; k < n && !building; k++) building = str_eq(ch[k].name, oname);
        if (!building) {
            const u8 *kb = field_bytes(c, out_type, o, "kind", &kt);
            const char *kn = enum_value_name(c, kt, const_from_bytes(&c->types, c->syms, kt, kb));
            bool exe_output = !strcmp(kn, "exe") || !strcmp(kn, "dll");
            if (exe_output && !snapshot_pair(proj, oname, oname, kn, "pdb")) return 1;
            printf("%.*s -> %s\\lane-out\\%.*s%s%.*s%s%s  (up to date)\n", (int)oname.len, oname.ptr, proj, (int)oname.len, oname.ptr,
                   exe_output ? "\\" : "", exe_output ? (int)oname.len : 0, oname.ptr, exe_output ? "." : "", exe_output ? kn : "");
        }
    }
    fflush(stdout);
    while (printed < n) {
        while (next < n && running < width) {
            BuildChild *b = &ch[next++];
            char cmd[4096];
            snprintf(cmd, sizeof cmd, "\"%s\" build \"%s\" --target \"%.*s\"%s%s", self, proj, (int)b->name.len, b->name.ptr,
                     rebuild ? " --rebuild" : "", debug ? " --debug" : "");
            SECURITY_ATTRIBUTES sa = { sizeof sa, NULL, TRUE };
            HANDLE log = CreateFileA(b->log, GENERIC_WRITE, FILE_SHARE_READ, &sa, CREATE_ALWAYS, FILE_ATTRIBUTE_NORMAL, NULL);
            STARTUPINFOA st;
            memset(&st, 0, sizeof st);
            st.cb = sizeof st;
            st.dwFlags = STARTF_USESTDHANDLES;
            st.hStdOutput = st.hStdError = log;
            st.hStdInput = GetStdHandle(STD_INPUT_HANDLE);
            PROCESS_INFORMATION pi;
            b->started = log != INVALID_HANDLE_VALUE
                      && CreateProcessA(NULL, cmd, NULL, NULL, TRUE, CREATE_NO_WINDOW, NULL, NULL, &st, &pi);
            if (log != INVALID_HANDLE_VALUE) CloseHandle(log);
            if (!b->started) { b->done = true; b->code = 1; continue; }
            CloseHandle(pi.hThread);
            b->process = pi.hProcess;
            running++;
        }
        // Wait for any running child.
        HANDLE hs[MAXIMUM_WAIT_OBJECTS];
        u32 at[MAXIMUM_WAIT_OBJECTS], nh = 0;
        for (u32 k = 0; k < next && nh < MAXIMUM_WAIT_OBJECTS; k++) if (ch[k].started && !ch[k].done) { hs[nh] = ch[k].process; at[nh++] = k; }
        if (nh) {
            DWORD w = WaitForMultipleObjects(nh, hs, FALSE, INFINITE);
            if (w >= WAIT_OBJECT_0 && w < WAIT_OBJECT_0 + nh) {
                BuildChild *b = &ch[at[w - WAIT_OBJECT_0]];
                GetExitCodeProcess(b->process, &b->code);
                CloseHandle(b->process);
                b->done = true;
                running--;
            }
        }
        // Print what has finished, in order: the child's lines but its project header,
        // its output list and its summary (counted into this build's).
        while (printed < n && ch[printed].done) {
            BuildChild *b = &ch[printed++];
            if (!b->started) {
                fprintf(stderr, "error: could not start a build of output \"%.*s\"\n", (int)b->name.len, b->name.ptr);
                failed++;
                continue;
            }
            Str text = {0};
            FILE *fp = fopen(b->log, "rb");
            if (fp) {
                fseek(fp, 0, SEEK_END);
                long len = ftell(fp);
                fseek(fp, 0, SEEK_SET);
                char *buf = arena_array(arena, char, (u64)len + 1);
                text.len = (i64)fread(buf, 1, (size_t)len, fp);
                text.ptr = buf;
                fclose(fp);
            }
            bool summary = false;
            for (i64 k = 0; k < text.len;) {
                i64 e = k;
                while (e < text.len && text.ptr[e] != '\n') e++;
                Str line = { text.ptr + k, e - k };
                k = e + 1;
                if (line.len && line.ptr[line.len - 1] == '\r') line.len--;   // (the child's stdout is text mode)
                if (!line.len) continue;
                u32 w1 = 0, e1 = 0;
                if (line.len >= 9 && !memcmp(line.ptr, "project \"", 9)) continue;
                if (line.len >= 2 && line.ptr[0] == ' ' && line.ptr[1] == ' ') continue;
                if (sscanf(line.ptr, "%u kernel(s) and %u executable(s) written", &w1, &e1) == 2) {
                    written += w1;
                    exes += e1;
                    summary = true;
                    const char *sk = strstr(line.ptr, "output(s) skipped");
                    if (sk && sk - line.ptr < line.len) skipped++;
                    continue;
                }
                printf("%.*s\n", (int)line.len, line.ptr);
            }
            if (b->code || !summary) failed++;
            DeleteFileA(b->log);
            fflush(stdout);
        }
    }
    printf("%u kernel(s) and %u executable(s) written", written, exes);
    if (failed) printf(", %u failed", failed);
    if (skipped) printf(", %u output(s) skipped", skipped);
    if (cached) printf(", %u output(s) up to date", cached);
    printf("\n");
    return failed ? 1 : 0;
}

// Evaluate the manifest every time. Lower the program only on a cache miss.
// dir\.compiler-path: which lane.exe built what is in dir, beside its .compiler identity,
// so a host that finds a library built by another compiler can rebuild it with its own.
static bool write_compiler_path(const char *dir) {
    char self[MAX_PATH], path[1600];
    DWORD n = GetModuleFileNameA(NULL, self, MAX_PATH);
    if (!n || n >= MAX_PATH) return false;
    snprintf(path, sizeof path, "%s\\.compiler-path", dir);
    FILE *f = fopen(path, "wb");
    if (!f) return false;
    bool ok = fwrite(self, 1, n, f) == n;
    return !fclose(f) && ok;
}

static int cmd_build(Arena *arena, int argc, char **argv) {
    u64 t_build = time_now_ns();
    u64 t_link = 0, t_spirv = 0, t_front = 0;
    bool rebuild = false, startup = false, list_targets = false;
    const char *target = NULL;
    bool debug = false;   // --debug: locals always visible in a debugger
    int kept = 0;
    for (int a = 0; a < argc; a++) {
        if (strcmp(argv[a], "--debug") == 0) debug = true;
        else if (strcmp(argv[a], "--opt") == 0) {   // the optimizing x86 backend (child builds inherit it)
            n2_opt = true;
            SetEnvironmentVariableA("LANE_OPT", "1");
        }
        else if (strcmp(argv[a], "--release") == 0) {
            // The release build: native code through LLVM's optimizer (llvm.c), the official
            // release backend. Plain lane build is the development build (the x86 backend).
            SetEnvironmentVariableA("LANE_BACKEND", "llvm");
        }
        else if (strcmp(argv[a], "--rebuild") == 0) rebuild = true;
        else if (strcmp(argv[a], "--startup") == 0) startup = true;
        else if (strcmp(argv[a], "--list-targets") == 0) list_targets = true;
        else if (strcmp(argv[a], "--backend") == 0) {
            // The low-level switch: --backend llvm (what --release selects) or x86 (the
            // development backend, the default). Child builds inherit it through LANE_BACKEND.
            if (++a == argc || (strcmp(argv[a], "llvm") != 0 && strcmp(argv[a], "x86") != 0)) {
                fprintf(stderr, "error: --backend takes llvm or x86\n");
                return 1;
            }
            SetEnvironmentVariableA("LANE_BACKEND", argv[a]);
        }
        else if (strcmp(argv[a], "--diagnostics") == 0) {
            // Diagnostics as JSON lines in FILE as well; child builds inherit it.
            if (++a == argc || !argv[a][0]) {
                fprintf(stderr, "error: --diagnostics needs a file\n");
                return 1;
            }
            DeleteFileA(argv[a]);
            SetEnvironmentVariableA("LANE_DIAGNOSTICS", argv[a]);
        }
        else if (strcmp(argv[a], "--target") == 0) {
            if (target || ++a == argc || !argv[a][0] || !strncmp(argv[a], "--", 2)) {
                fprintf(stderr, "error: specify --target once with an output name\n");
                return 1;
            }
            target = argv[a];
        }
        else argv[kept++] = argv[a];
    }
    if (kept > 1 || (list_targets && (target || startup))) {
        fprintf(stderr, "usage: lane build [--release | --opt] [--debug] [--rebuild] [--list-targets | [--startup] [--target NAME]] [dir]\n");
        return 1;
    }
    argc = kept;
    const char *start = argc > 0 ? argv[0] : ".";
    char proj[1024];
    if (!find_project_dir(start, proj, sizeof proj)) {
        fprintf(stderr, "error L%04u: no project.lane in %s or any directory above it\n", DIAG_NO_PROJECT, start);
        return 1;
    }
    PathList paths = {0};
    path_list_add(arena, &paths, proj);
    Diags diags = { .arena = arena };
    Checker c;
    u8 compiler[32];
    u64 _td = time_now_ns();
    bool identified = build_compiler_digest(compiler);
    pt_add("cache:compiler digest", time_now_ns() - _td);
    // The backend is part of each output's build key (build_key), so a release build and a
    // development build never take each other's outputs as up to date.
    bool use_llvm = llvm_selected();
    if (use_llvm && n2_opt) {
        fprintf(stderr, "error: --opt selects the x86 backend's optimizer; --release (--backend llvm) builds through LLVM\n");
        return 1;
    }
    bool use_cache = !getenv("LANE_MIR_TRACE") && !getenv("LANE_RA_TRACE") && identified;
    // Native reload hosts must distinguish compilers even across coordinator restarts.
    // The parent writes the identity before spawning workers. Every worker checks it.
    const char *snapshot = getenv("LANE_BUILD_SNAPSHOT");
    if (snapshot) {
        char path[1600];
        snprintf(path, sizeof path, "%s\\.compiler", snapshot);
        bool child = getenv("LANE_BUILD_CHILD") != NULL;
        FILE *f = identified ? fopen(path, child ? "rb" : "wb") : NULL;
        u8 expected[32];
        bool valid = f && (child ? fread(expected, sizeof expected, 1, f) == 1 && !memcmp(compiler, expected, sizeof expected)
                                 : fwrite(compiler, sizeof compiler, 1, f) == 1);
        if (f && fclose(f)) valid = false;
        if (valid && !child) valid = write_compiler_path(snapshot);
        if (!valid) {
            fprintf(stderr, "error: cannot verify compiler identity for %s\n", snapshot);
            return 1;
        }
    }
    ModuleCache cache = { .compiler = compiler, .rebuild = rebuild };
    snprintf(cache.path, sizeof cache.path, "%s\\lane-out\\.lane-modules", proj);
    // The manifest: a build of every output checks the whole project first (so an error anywhere
    // fails it); a build of one output (--target, --startup, and each child of a parallel build)
    // only project.lane and what it imports: the output's own modules are checked when it builds.
    // (Unless the output's build record may still hold: telling needs the whole project's sources.)
    bool whole = !target && !startup && !list_targets;
    if (!whole && use_cache && !rebuild) {
        char rec[1400];
        if (target) snprintf(rec, sizeof rec, "%s\\lane-out\\%s\\.lane-cache", proj, target);
        whole = !target || GetFileAttributesA(rec) != INVALID_FILE_ATTRIBUTES;
    }
    bool ok = check_paths_roots(arena, &diags, &c, &paths, false, use_cache && whole ? &cache : NULL, whole);
    g_time_manifest = time_now_ns() - t_build;
    Symbol *ps = find_root_symbol(&c, "project");
    Types *t = &c.types;
    u32 errors = 0;
    #define MANIFEST_ERROR(code, ...) do { \
            Unit *u_ = &c.modules[ps ? ps->module : 0]->units[ps ? ps->unit : 0]; \
            u32 tok_ = ps ? u_->ast.token[ps->node] : 0; \
            diag_emit(&diags, DIAG_ERROR, code, u_->file, ps ? u_->toks.offset[tok_] : 0, ps ? u_->toks.length[tok_] : 0, __VA_ARGS__); \
            errors++; \
        } while (0)
    if (!ok) { diags_print(&diags, false); return 1; }
    if (!ps || ps->kind != SYM_CONST) {
        fprintf(stderr, "error L%04u: %s\\project.lane must declare 'pub const project = build.Project{ ... };'\n",
                DIAG_NOT_A_PROJECT, proj);
        return 1;
    }
    const Type *pty = type_get(t, ps->type);
    Symbol *pdecl = pty->kind == TY_STRUCT ? c.syms[pty->decl] : NULL;
    if (!pdecl || !str_eq(pdecl->name, STR("Project")) || strcmp(c.modules[pdecl->module]->display, "std.build") != 0) {
        MANIFEST_ERROR(DIAG_NOT_A_PROJECT, "'project' must be a build.Project (import std.build)");
        diags_print(&diags, false);
        return 1;
    }
    if (!ps->is_pub) MANIFEST_ERROR(DIAG_NOT_A_PROJECT, "'project' must be pub");
    const u8 *pb = const_value_bytes(&c, ps);
    if (!pb) { diags_print(&diags, false); return 1; }

    TypeId ft;
    Str name = slice_string(field_bytes(&c, ps->type, pb, "name", &ft));
    const u8 *outs = field_bytes(&c, ps->type, pb, "outputs", &ft);
    TypeId out_type = type_get(t, ft)->elem;
    u64 out_ptr, out_count;
    memcpy(&out_ptr, outs, 8);
    memcpy(&out_count, outs + 8, 8);
    const u8 *targets = field_bytes(&c, ps->type, pb, "cpu_targets", &ft);
    TypeId target_type = type_get(t, ft)->elem;
    u64 tgt_ptr, tgt_count;
    memcpy(&tgt_ptr, targets, 8);
    memcpy(&tgt_count, targets + 8, 8);
    u32 lane_count;
    memcpy(&lane_count, field_bytes(&c, ps->type, pb, "gpu_lane_count", &ft), 4);

    if (!name.len) MANIFEST_ERROR(DIAG_BAD_MANIFEST, "the project needs a name");
    if (!out_count) MANIFEST_ERROR(DIAG_BAD_MANIFEST, "the project has no outputs; add build.exe(...) or build.spirv(...)");
    bool any_exe = false, any_spirv = false;
    u64 selected = UINT64_MAX;
    bool single = target || startup;
    Str requested = {target, target ? (i64)strlen(target) : 0};
    u64 osize = type_size(&c, out_type);
    PathList out_roots = {0};
    for (u64 i = 0; i < out_count; i++) {
        const u8 *o = (const u8 *)(uintptr_t)out_ptr + osize * i;
        TypeId kt;
        const u8 *kb = field_bytes(&c, out_type, o, "kind", &kt);
        const char *kname = enum_value_name(&c, kt, const_from_bytes(t, c.syms, kt, kb));
        Str oname = slice_string(field_bytes(&c, out_type, o, "name", &kt));
        Str root = slice_string(field_bytes(&c, out_type, o, "root", &kt));
        bool is_exe = !strcmp(kname, "exe");
        if (is_exe) any_exe = true;
        if (target ? str_eq(requested, oname) : (startup && is_exe)) {
            if (startup && !is_exe) MANIFEST_ERROR(DIAG_BAD_MANIFEST, "startup target '%s' is not an executable", target);
            selected = i;
        }
        if (!strcmp(kname, "spirv")) any_spirv = true;
        if (getenv("LANE_BUILD_SNAPSHOT")) {
            for (i64 j = 0; j < oname.len; j++) {
                if (!oname.ptr[j] || strchr("\\/:", oname.ptr[j]) || (j == oname.len - 1 && strchr(". ", oname.ptr[j])))
                    MANIFEST_ERROR(DIAG_BAD_MANIFEST, "invalid snapshot target name");
            }
        }
        if (!oname.len) MANIFEST_ERROR(DIAG_BAD_MANIFEST, "output %llu has no name", (unsigned long long)i + 1);
        for (u64 j = 0; j < i; j++) {
            const u8 *o2 = (const u8 *)(uintptr_t)out_ptr + osize * j;
            if (str_eq(slice_string(field_bytes(&c, out_type, o2, "name", &kt)), oname)) {
                MANIFEST_ERROR(DIAG_BAD_MANIFEST, "two outputs are named \"%.*s\"", (int)oname.len, oname.ptr);
            }
        }
        char dir[1200];
        snprintf(dir, sizeof dir, "%s\\%.*s", proj, (int)root.len, root.ptr);
        for (char *p = dir; *p; p++) if (*p == '/') *p = '\\';
        char full[1200];
        if (!GetFullPathNameA(dir, sizeof full, full, NULL)) snprintf(full, sizeof full, "%s", dir);
        if (!dir_has_lane_files(full)) {
            MANIFEST_ERROR(DIAG_BAD_MANIFEST, "output \"%.*s\": '%.*s' is not a module (a directory of .lane files)",
                           (int)oname.len, oname.ptr, (int)root.len, root.ptr);
        } else {
            if (single && selected == i) out_roots.count = 0;
            if (!single || selected == i) path_list_add(arena, &out_roots, full);
        }
    }
    if (any_exe && !tgt_count) MANIFEST_ERROR(DIAG_BAD_MANIFEST, "an exe output needs at least one CPU target in cpu_targets");
    if (any_spirv && (lane_count < 4 || lane_count > 64 || (lane_count & (lane_count - 1)))) {
        MANIFEST_ERROR(DIAG_BAD_MANIFEST, "gpu_lane_count must be a power of two from 4 to 64, not %u", lane_count);
    }
    if (errors) { diags_print(&diags, false); return 1; }

    if (single && selected == UINT64_MAX) {
        if (target) fprintf(stderr, "error: no output named '%s' in project.lane (use --list-targets)\n", target);
        else fprintf(stderr, "error: project.lane declares no executable startup target\n");
        return 1;
    }
    if (!list_targets) printf("project \"%.*s\" in %s\n", (int)name.len, name.ptr, proj);
    for (u64 i = 0; i < out_count; i++) {
        if (single && i != selected) continue;
        const u8 *o = (const u8 *)(uintptr_t)out_ptr + osize * i;
        TypeId kt;
        const u8 *kb = field_bytes(&c, out_type, o, "kind", &kt);
        const char *kname = enum_value_name(&c, kt, const_from_bytes(t, c.syms, kt, kb));
        Str oname = slice_string(field_bytes(&c, out_type, o, "name", &kt));
        Str root = slice_string(field_bytes(&c, out_type, o, "root", &kt));
        if (list_targets) {
            printf("%s\t%.*s\n", kname, (int)oname.len, oname.ptr);
            continue;
        }
        printf("  %-6s %-20.*s from %.*s", kname, (int)oname.len, oname.ptr, (int)root.len, root.ptr);
        if (!strcmp(kname, "exe")) {
            printf("  (CPU targets:");
            for (u64 j = 0; j < tgt_count; j++) {
                const u8 *tb = (const u8 *)(uintptr_t)tgt_ptr + type_size(&c, target_type) * j;
                printf(" %s", enum_value_name(&c, target_type, const_from_bytes(t, c.syms, target_type, tb)));
            }
            printf(")");
        } else if (!strcmp(kname, "spirv")) {
            printf("  (lane count %u)", lane_count);
        }
        printf("\n");
    }

    if (list_targets) return 0;
    if (!single && !getenv("LANE_BUILD_SERIAL") && !getenv("LANE_MIR_TRACE") && !getenv("LANE_RA_TRACE") && !getenv("LANE_TIME")) {
        int r = build_outputs_parallel(arena, &c, proj, out_type, out_ptr, out_count, osize, use_cache ? compiler : NULL,
                                       rebuild, debug, lane_count, (const void *)(uintptr_t)tgt_ptr, tgt_count * type_size(&c, target_type));
        if (r >= 0) return r;   // (-1: fewer than two outputs to build, built here as before)
    }
    bool loaded = false;
    u32 cached = 0;
    Diags out_diags = { .arena = arena };
    Checker oc;
    IrModule oir;
    t_front = time_now_ns() - t_build;
    u32 written = 0, failed = 0, skipped = 0, exes = 0;
    for (u64 i = 0; i < out_count; i++) {
        if (single && i != selected) continue;
        const u8 *o = (const u8 *)(uintptr_t)out_ptr + osize * i;
        TypeId kt;
        const u8 *kb = field_bytes(&c, out_type, o, "kind", &kt);
        const char *kname = enum_value_name(&c, kt, const_from_bytes(t, c.syms, kt, kb));
        Str oname = slice_string(field_bytes(&c, out_type, o, "name", &kt));
        Str root = slice_string(field_bytes(&c, out_type, o, "root", &kt));
        char dir[1200], full[1200], out_dir[1400];
        snprintf(dir, sizeof dir, "%s\\%.*s", proj, (int)root.len, root.ptr);
        for (char *p = dir; *p; p++) if (*p == '/') *p = '\\';
        if (!GetFullPathNameA(dir, sizeof full, full, NULL)) snprintf(full, sizeof full, "%s", dir);
        size_t fl = strlen(full);
        if (fl > 1 && full[fl - 1] == '\\') full[fl - 1] = 0;
        snprintf(out_dir, sizeof out_dir, "%s\\lane-out\\%.*s", proj, (int)oname.len, oname.ptr);
        // A native output (an executable or a library): its binary's extension.
        const char *bin = !strcmp(kname, "exe") ? "exe" : !strcmp(kname, "dll") ? "dll" : NULL;
        bool exe_output = bin != NULL;
        char stamp[1600], exe[1600];
        if (exe_output) snprintf(exe, sizeof exe, "%s\\%.*s.%s", out_dir, (int)oname.len, oname.ptr, bin);
        snprintf(stamp, sizeof stamp, "%s\\.lane-cache", out_dir);
        BuildRecord record;
        u64 lookup = time_now_ns();
        bool cacheable = use_cache && build_key(compiler, out_dir, kname, debug, lane_count,
                                                (const void *)(uintptr_t)tgt_ptr,
                                                tgt_count * type_size(&c, target_type), record.inputs);
        if ((bin || !getenv("LANE_BUILD_SNAPSHOT")) && cacheable && !rebuild && build_sources(&c, full, record.sources)
            && build_cached(arena, stamp, out_dir, oname, bin, &record)) {
            if (bin && !snapshot_pair(proj, oname, oname, bin, "pdb")) return 1;
            // FastIDE discovers the executable for Run and Debug from this line.
            printf("%.*s -> %s  (up to date)\n", (int)oname.len, oname.ptr, exe_output ? exe : out_dir);
            cached++;
            t_front += time_now_ns() - lookup;
            continue;
        }
        if (!loaded) {
            u64 _tl = time_now_ns();
            static int serial = -1;
            if (serial < 0) serial = getenv("LANE_SERIAL") != NULL;
            if (single && !strcmp(kname, "exe") && !use_llvm && !n2_opt && !serial) {
                g_npar_root = arena_strdup(arena, full);
                g_npar_debug = debug;
            }
            if (!load_program(arena, &out_diags, &oc, &oir, &out_roots)) return 1;
            g_time_load = time_now_ns() - _tl;
            loaded = true;
        }
        t_front += time_now_ns() - lookup;
        // Save the source snapshot actually lowered, even if files changed since the manifest check.
        cacheable = cacheable && build_sources(&oc, full, record.sources);
        DeleteFileA(stamp);
        if (exe_output) {
            // main and everything it reaches, as AVX2 code linked with the CPU runtime.
            // Executables are AVX2 code for now: the project must allow it.
            bool avx2 = false;
            for (u64 j = 0; j < tgt_count; j++) {
                const u8 *tb = (const u8 *)(uintptr_t)tgt_ptr + type_size(&c, target_type) * j;
                avx2 |= strcmp(enum_value_name(&c, target_type, const_from_bytes(t, c.syms, target_type, tb)), "avx2") == 0;
            }
            if (!avx2) {
                fprintf(stderr, "error L%04u: output \"%.*s\": executables are AVX2 code for now; add build.avx2 to cpu_targets\n",
                        DIAG_BAD_MANIFEST, (int)oname.len, oname.ptr);
                failed++;
                continue;
            }
            // An executable starts at main; a library at its @export functions.
            u32 exports[256], nexports = 0;
            u32 fi = UINT32_MAX;
            if (!strcmp(bin, "dll")) {
                for (u32 k = 0; k < oir.fn_count; k++) {
                    IrFunc *f = oir.fns[k];
                    if (f->kind != FK_FN || f->is_comptime || f->sym == UINT32_MAX || !oc.syms[f->sym]->exported) continue;
                    if (_stricmp(oc.modules[f->module]->key, full) != 0) continue;
                    if (nexports < 256) exports[nexports++] = k;
                }
                if (!nexports) {
                    fprintf(stderr, "error: output \"%.*s\": no @export pub fn in %s\n", (int)oname.len, oname.ptr, full);
                    failed++;
                    continue;
                }
                fi = exports[0];
            } else {
                fi = find_main(&oc, &oir, full);
            }
            if (fi == UINT32_MAX) {
                fprintf(stderr, "error: output \"%.*s\": no 'fn main' in %s\n", (int)oname.len, oname.ptr, full);
                failed++;
                continue;
            }
            make_dirs(out_dir);
            char obj[1600];
            snprintf(obj, sizeof obj, "%s\\%.*s.obj", out_dir, (int)oname.len, oname.ptr);
            u64 t0 = time_now_ns();
            bool skip = false;
            char code_obj[1700], llvm_link[8192];
            snprintf(code_obj, sizeof code_obj, "%s\\%.*s.llvm.obj", out_dir, (int)oname.len, oname.ptr);
            bool built = use_llvm ? llvm_build_obj(&oc, &oir, fi, exports, nexports, obj, code_obj, llvm_link, sizeof llvm_link, &skip)
                                  : native_build_obj(&oc, &oir, fi, exports, nexports, obj, debug, &skip, g_npar);
            // A pre-coordinator editor can still hold the ordinary executable.
            // Link this build directly in its private directory in that case.
            // Never stamp the old executable as up to date for the new sources.
            bool direct = false;
            if (built && snapshot && !nexports && GetFileAttributesA(exe) != INVALID_FILE_ATTRIBUTES) {
                HANDLE probe = CreateFileA(exe, GENERIC_WRITE, FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE,
                                           NULL, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, NULL);
                if (probe != INVALID_HANDLE_VALUE) CloseHandle(probe);
                else {
                    char dst[1400];
                    snprintf(dst, sizeof dst, "%s\\%.*s", snapshot, (int)oname.len, oname.ptr);
                    make_dirs(dst);
                    snprintf(exe, sizeof exe, "%s\\%.*s.exe", dst, (int)oname.len, oname.ptr);
                    direct = true;
                }
            }
            u64 tl = time_now_ns();
            built = built && native_link(&oc, obj, use_llvm ? llvm_link : NULL, exe, &oir, exports, nexports);
            t_link += time_now_ns() - tl;
            if (built) {
                printf("%.*s -> %s  (avx2%s, %.1f ms)\n", (int)oname.len, oname.ptr, exe, use_llvm ? " through LLVM" : "",
                       (time_now_ns() - t0) / 1e6);
                if (!direct && !snapshot_pair(proj, oname, oname, bin, "pdb")) return 1;
                exes++;
                // A directly launched host also needs its compiler identity
                // before it can accept external Lane libraries.
                if (identified && !direct) {
                    char identity[1600];
                    snprintf(identity, sizeof identity, "%s\\.compiler", out_dir);
                    FILE *f = fopen(identity, "wb");
                    if (!f) return 1;
                    bool saved = fwrite(compiler, sizeof compiler, 1, f) == 1;
                    if (fclose(f) || !saved || !write_compiler_path(out_dir)) return 1;
                }
                u64 _tr = time_now_ns();
                if (cacheable && !direct) build_remember(arena, stamp, out_dir, oname, bin, &record);
                pt_add("cache:remember", time_now_ns() - _tr);
            } else if (skip) {
                printf("%.*s: skipped (it needs the GPU host API)\n", (int)oname.len, oname.ptr);
                skipped++;
            } else {
                failed++;
            }
            continue;
        }
        if (strcmp(kname, "spirv") != 0) { skipped++; continue; }
        make_dirs(out_dir);
        printf("%.*s -> %s\n", (int)oname.len, oname.ptr, out_dir);
        u32 before = failed;
        u64 ts = time_now_ns();
        for (u32 fi = 0; fi < oir.fn_count; fi++) {
            IrFunc *f = oir.fns[fi];
            if (!f->built || f->broken || !fk_entry(f->kind)) continue;
            if (_stricmp(oc.modules[f->module]->key, full) != 0) continue;
            if (write_kernel_spirv(&oc, &oir, fi, lane_count, out_dir)
                && snapshot_pair(proj, oname, f->name, "spv", "json")) written++;
            else failed++;
        }
        t_spirv += time_now_ns() - ts;
        if (cacheable && failed == before) build_remember(arena, stamp, out_dir, oname, NULL, &record);
    }
    if (out_diags.count) diags_print(&out_diags, false);
    if (getenv("LANE_TIME")) {   // where the build's time went (bench/run.py's compile-time table)
        u64 lines = 0;
        for (u32 f = 0; f < out_diags.file_count; f++) {
            Str text = out_diags.files[f].text;
            for (i64 k = 0; k < text.len; k++) lines += text.ptr[k] == '\n';
        }
        fprintf(stderr, "T lines %llu front %.3f codegen %.3f object %.3f link %.3f spirv %.3f total %.3f\n", (unsigned long long)lines,
                t_front / 1e6, g_time_codegen / 1e6, g_time_obj / 1e6, t_link / 1e6, t_spirv / 1e6, (time_now_ns() - t_build) / 1e6);
        pt_print();
        PROCESS_MEMORY_COUNTERS pmc;
        if (K32GetProcessMemoryInfo(GetCurrentProcess(), &pmc, sizeof pmc))
            fprintf(stderr, "P memory: peak working set %.0f MB, peak commit %.0f MB\n", pmc.PeakWorkingSetSize / 1e6, pmc.PeakPagefileUsage / 1e6);
        fprintf(stderr, "P lowering (in front)    %9.3f ms\n", g_time_lower / 1e6);
        fprintf(stderr, "P manifest %.3f load_program %.3f read %.3f lex %.3f parse %.3f\n", g_time_manifest / 1e6, g_time_load / 1e6,
                g_time_read / 1e6, g_time_lex / 1e6, g_time_parse / 1e6);
    }
    printf("%u kernel(s) and %u executable(s) written", written, exes);
    if (failed) printf(", %u failed", failed);
    if (skipped) printf(", %u output(s) skipped", skipped);
    if (cached) printf(", %u output(s) up to date", cached);
    printf("\n");
    return failed ? 1 : 0;
    #undef MANIFEST_ERROR
}

// lane explain [--json] [--all] <file|dir> [name ...]: per source line, uniform or
// varying, IR operations, masking, memory access patterns and control-flow cost.
// Names pick functions; without names, every spmd fn and kernel is explained
// (--all: every function).
static int cmd_explain(Arena *arena, int argc, char **argv) {
    PathList paths = {0}, names = {0};
    bool json = false, all = false, expect = false;
    for (int a = 0; a < argc; a++) {
        if (strcmp(argv[a], "--json") == 0) { json = true; continue; }
        if (strcmp(argv[a], "--expect") == 0) { expect = true; continue; }
        if (strcmp(argv[a], "--all") == 0) { all = true; continue; }
        if (GetFileAttributesA(argv[a]) != INVALID_FILE_ATTRIBUTES) path_list_add(arena, &paths, argv[a]);
        else path_list_add(arena, &names, argv[a]);
    }
    if (!paths.count) { fprintf(stderr, "usage: lane explain [--json] [--all] <file|dir> [function ...]\n"); return 2; }
    if (expect) {
        // Each file is a module of its own; every function's explain comments must hold.
        PathList files = {0};
        for (u32 i = 0; i < paths.count; i++) collect_lane_files(arena, paths.items[i], &files);
        qsort(files.items, files.count, sizeof(char *), compare_cstr);
        u32 failed = 0;
        for (u32 fidx = 0; fidx < files.count; fidx++) {
            PathList one = {0};
            path_list_add(arena, &one, files.items[fidx]);
            Diags d1 = { .arena = arena };
            Checker c1;
            IrModule ir1;
            if (!load_program(arena, &d1, &c1, &ir1, &one)) { printf("FAIL %s: does not check\n", files.items[fidx]); failed++; continue; }
            u32 bad = 0;
            for (u32 i = 0; i < ir1.fn_count; i++) {
                IrFunc *f = ir1.fns[i];
                if (!f->built || f->broken || f->is_init || f->sym == UINT32_MAX || !c1.modules[f->module]->root) continue;
                bad += explain_expect(&c1, &ir1, i);
            }
            printf("%s %s\n", bad ? "FAIL" : "PASS", files.items[fidx]);
            failed += bad != 0;
        }
        printf("%u passed, %u failed\n", files.count - failed, failed);
        return failed ? 1 : 0;
    }
    Diags diags = { .arena = arena };
    Checker c;
    IrModule ir;
    if (!load_program(arena, &diags, &c, &ir, &paths)) return 1;
    if (json) printf("{\"functions\": [");
    u32 shown = 0;
    for (u32 i = 0; i < ir.fn_count; i++) {
        IrFunc *f = ir.fns[i];
        if (!f->built || f->broken || f->is_init || f->sym == UINT32_MAX || !c.modules[f->module]->root) continue;
        bool wanted;
        if (names.count) {
            wanted = false;
            for (u32 n = 0; n < names.count; n++) {
                Str base = c.syms[f->sym]->name;
                if (str_eq(f->name, (Str){ names.items[n], (i64)strlen(names.items[n]) }) ||
                    str_eq(base, (Str){ names.items[n], (i64)strlen(names.items[n]) })) wanted = true;
            }
        } else {
            wanted = !f->is_test && (all || f->kind != FK_FN);
        }
        if (!wanted) continue;
        explain_function(stdout, &c, &ir, i, json, shown == 0);
        shown++;
    }
    if (json) printf("\n]}\n");
    if (!shown) {
        fprintf(stderr, names.count ? "error: no function with that name\n" : "no spmd fn or kernel to explain (--all shows fn code too)\n");
        return names.count ? 1 : 0;
    }
    return 0;
}

// lane spirv [-o dir] [--lanes N] <file|dir> ...: one SPIR-V module per kernel,
// with a reflection file describing its push constants.
static int cmd_spirv(Arena *arena, int argc, char **argv) {
    PathList paths = {0};
    const char *out_dir = "lane-out\\spirv";
    u32 lanes = 32;
    for (int a = 0; a < argc; a++) {
        if (strcmp(argv[a], "-o") == 0 && a + 1 < argc) { out_dir = argv[++a]; continue; }
        if (strcmp(argv[a], "--lanes") == 0 && a + 1 < argc) { lanes = (u32)strtoul(argv[++a], NULL, 10); continue; }
        path_list_add(arena, &paths, argv[a]);
    }
    if (!paths.count) { fprintf(stderr, "usage: lane spirv [-o dir] [--lanes 32] <file|dir> ...\n"); return 2; }
    if (lanes < 4 || lanes > 64 || (lanes & (lanes - 1))) {
        fprintf(stderr, "error: --lanes must be a power of two from 4 to 64\n");
        return 2;
    }
    Diags diags = { .arena = arena };
    Checker c;
    IrModule ir;
    if (!load_program(arena, &diags, &c, &ir, &paths)) return 1;
    make_dirs(out_dir);
    u32 written = 0, failed = 0;
    for (u32 i = 0; i < ir.fn_count; i++) {
        IrFunc *f = ir.fns[i];
        if (!f->built || f->broken || !fk_entry(f->kind) || !c.modules[f->module]->root) continue;
        u32 errors_before = diags.error_count;
        if (!write_kernel_spirv(&c, &ir, i, lanes, out_dir)) {
            failed++;
            if (diags.error_count == errors_before) diags.error_count++;
            continue;
        }
        written++;
    }
    if (diags.count) diags_print(&diags, false);
    printf("%u kernel(s) and stage(s) written to %s", written, out_dir);
    if (failed) printf(", %u failed", failed);
    printf("\n");
    return failed ? 1 : 0;
}

// lane fmt: rewrite files in the canonical layout (see fmt.c).
// Exit codes: 0 done; 1 with --check, some file is not formatted; 2 a file could
// not be read or written, or formatting would have changed it; 3 some file has
// syntax errors and was left alone.
static int cmd_fmt(Arena *arena, int argc, char **argv) {
    bool check = false, to_stdout = false, from_stdin = false;
    PathList files = {0};
    for (int a = 0; a < argc; a++) {
        if (strcmp(argv[a], "--check") == 0) { check = true; continue; }
        if (strcmp(argv[a], "--stdout") == 0) { to_stdout = true; continue; }
        if (strcmp(argv[a], "--stdin") == 0) { from_stdin = true; continue; }
        if (from_stdin) path_list_add(arena, &files, argv[a]);
        else collect_lane_files(arena, argv[a], &files);
    }
    _setmode(_fileno(stdout), _O_BINARY);   // the text's own line ends, not CRLF for every '\n'

    if (from_stdin) {   // an editor's buffer: stdin to stdout
        if (check || to_stdout || files.count > 1) { print_usage(); return 2; }
        _setmode(_fileno(stdin), _O_BINARY);
        u64 cap = MB(1), len = 0;
        char *buf = malloc(cap + 1);
        for (size_t n; buf && (n = fread(buf + len, 1, cap - len, stdin)) > 0;) {
            len += n;
            if (len == cap) { cap *= 2; buf = realloc(buf, cap + 1); }
        }
        if (!buf) { fprintf(stderr, "lane fmt: out of memory\n"); return 2; }
        buf[len] = 0;   // the lexer reads one past the end
        Diags diags = { .arena = arena };
        FmtBuf out = {0};
        FmtStatus st = fmt_source(arena, &diags, files.count ? files.items[0] : "<stdin>", (Str){ buf, (i64)len }, &out);
        int rc = 0;
        if (st == FMT_SYNTAX_ERRORS) { diags_print(&diags, false); rc = 3; }
        else if (st == FMT_INTERNAL) { fprintf(stderr, "lane fmt: internal error: the formatted text would not hold the same tokens and comments\n"); rc = 2; }
        else fwrite(out.p, 1, out.len, stdout);
        free(out.p);
        free(buf);
        return rc;
    }
    if (files.count == 0 || (to_stdout && (files.count != 1 || check))) { print_usage(); return 2; }
    qsort(files.items, files.count, sizeof(char *), compare_cstr);

    bool failed = false, unformatted = false, syntax = false;
    for (u32 i = 0; i < files.count; i++) {
        const char *path = files.items[i];
        u64 mark = arena->used;
        Diags diags = { .arena = arena };
        Str text;
        if (!read_entire_file(arena, path, &text)) {
            fprintf(stderr, "error: cannot read '%s'\n", path);
            failed = true;
            continue;
        }
        FmtBuf out = {0};
        FmtStatus st = fmt_source(arena, &diags, path, text, &out);
        if (st == FMT_SYNTAX_ERRORS) {
            diags_print(&diags, false);
            fprintf(stderr, "lane fmt: %s has syntax errors; not formatted\n", path);
            syntax = true;
        } else if (st == FMT_INTERNAL) {
            fprintf(stderr, "lane fmt: %s: internal error: the formatted text would not hold the same tokens "
                            "and comments; not formatted\n", path);
            failed = true;
        } else if (to_stdout) {
            fwrite(out.p, 1, out.len, stdout);
        } else if (out.len != (u32)text.len || memcmp(out.p, text.ptr, out.len) != 0) {
            if (check) {
                printf("%s\n", path);
                unformatted = true;
            } else {
                FILE *fp = fopen(path, "wb");
                if (!fp || fwrite(out.p, 1, out.len, fp) != out.len || fclose(fp) != 0) {
                    fprintf(stderr, "error: cannot write '%s'\n", path);
                    failed = true;
                } else {
                    printf("formatted %s\n", path);
                }
            }
        }
        free(out.p);
        arena_reset(arena, mark);
    }
    return failed ? 2 : unformatted ? 1 : syntax ? 3 : 0;
}

// lane gpu: the GPU lane test --gpu would use.
static int cmd_gpu(void) {
    char err[512];
    LaneGpu *g = lane_gpu_create(16ull << 20, err, sizeof err);
    if (!g) { fprintf(stderr, "no GPU: %s\n", err); return 1; }
    const LaneGpuInfo *gi = lane_gpu_info(g);
    printf("%s\n  lane counts %u to %u\n  push constants %u bytes\n  f32 denormal flush: %s\n  maximal reconvergence: %s\n",
           gi->device_name, gi->min_lanes, gi->max_lanes, gi->max_push_constants, gi->denorm_flush_f32 ? "yes" : "no",
           gi->maximal_reconvergence ? "yes" : "no");
    lane_gpu_destroy(g);
    return 0;
}

#include "serve.c"

int main(int argc, char **argv) {
    if (argc < 2) { print_usage(); return 2; }

    prof_start();
    prof_crash_handler();
    Arena arena = arena_reserve(GB(16));   // address space only; committed on demand
    int rc;
    {   // LANE_OPT=1 (or --opt): the x86 backend's optimization passes and inlining (spec/x86-backend.md)
        char o[8];
        DWORD n = GetEnvironmentVariableA("LANE_OPT", o, sizeof o);
        n2_opt = n && n < sizeof o && strcmp(o, "0") != 0;
    }
    const char *cmd = argv[1];

    if (strcmp(cmd, "version") == 0 || strcmp(cmd, "--version") == 0) {
        printf("lane %s\n", LANE_VERSION);
        rc = 0;
    } else if (strcmp(cmd, "lex") == 0 && argc == 3) {
        rc = cmd_lex(&arena, argv[2]);
    } else if (strcmp(cmd, "parse") == 0 && argc == 3) {
        rc = cmd_parse(&arena, argv[2]);
    } else if (strcmp(cmd, "fmt") == 0) {
        rc = cmd_fmt(&arena, argc - 2, argv + 2);
    } else if (strcmp(cmd, "gpu") == 0) {
        rc = cmd_gpu();
    } else if (strcmp(cmd, "spirv") == 0) {
        rc = cmd_spirv(&arena, argc - 2, argv + 2);
    } else if (strcmp(cmd, "explain") == 0) {
        rc = cmd_explain(&arena, argc - 2, argv + 2);
    } else if (strcmp(cmd, "eval") == 0) {
        rc = cmd_eval(&arena, argc - 2, argv + 2);
    } else if (strcmp(cmd, "run") == 0) {
        return cmd_run(&arena, argc - 2, argv + 2);
    } else if (strcmp(cmd, "serve") == 0) {
        return cmd_serve(argc - 2, argv + 2);
    } else if (strcmp(cmd, "request") == 0) {
        return cmd_request(argc - 2, argv + 2);
    } else if (strcmp(cmd, "build") == 0) {
        rc = cmd_build(&arena, argc - 2, argv + 2);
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
