// prefetch.c: a program's modules read, lexed and parsed in parallel before checking.
//
// Starting from the roots, a pool of threads follows the import graph: each module's
// files are read, lexed and parsed (diagnostics into a private list), then its imports
// are resolved as the checker resolves them (import_path, under a lock) and queued.
// load_module then takes a prefetched module's units instead of reading the files
// itself, registering the files and replaying their diagnostics in its own order, so
// the result (file numbering, diagnostics, everything after) is what a serial load
// gives. A module the prefetch did not reach, or could not read, loads as before.

typedef struct PfFile {
    char  *path;
    Str    text;
    Tokens toks;
    Ast    ast;
    u32    errs;
    Diags  diags;        // the lexer's and parser's, against file 0
} PfFile;

typedef struct PfModule {
    char   *key;         // canonical path (load_module's)
    bool    ok;          // read and parsed (false: load_module does it)
    u32     nfiles;
    PfFile *files;
    Module  fake;        // import_path's module: its key, and the import root it finds
    struct PfModule *next;   // hash chain
} PfModule;

typedef struct Prefetch {
    Checker   *c;
    SRWLOCK    lock;     // the table, the work list, and import_path (which uses the checker's arena)
    CONDITION_VARIABLE more;
    PfModule **table;
    u32        table_cap;
    PfModule **work;
    u32        work_count, work_cap, active;
    bool       done;
    Arena     *arenas;
} Prefetch;

static u32 pf_hash(const char *s) {
    u32 h = 2166136261u;
    for (; *s; s++) {
        u8 ch = (u8)*s;
        if (ch >= 'A' && ch <= 'Z') ch = (u8)(ch + 32);
        h = (h ^ ch) * 16777619u;
    }
    return h;
}

// The prefetched module at a canonical path, or NULL (after the prefetch: no lock needed).
static PfModule *pf_find(Prefetch *P, const char *key) {
    if (!P) return NULL;
    for (PfModule *m = P->table[pf_hash(key) & (P->table_cap - 1)]; m; m = m->next)
        if (_stricmp(m->key, key) == 0) return m;
    return NULL;
}

// Queues the module at raw_path (canonicalized as load_module does) unless seen. Lock held.
static void pf_enqueue_locked(Prefetch *P, Arena *a, const char *raw_path) {
    char path[1024];
    DWORD plen = GetFullPathNameA(raw_path, sizeof path, path, NULL);
    if (plen == 0 || plen >= sizeof path) snprintf(path, sizeof path, "%s", raw_path);
    if (pf_find(P, path)) return;
    PfModule *m = arena_item(a, PfModule);
    m->key = arena_strdup(a, path);
    m->fake.key = m->key;
    u32 h = pf_hash(path) & (P->table_cap - 1);
    m->next = P->table[h];
    P->table[h] = m;
    if (P->work_count == P->work_cap) {
        u32 cap = P->work_cap ? 2 * P->work_cap : 64;
        PfModule **w = malloc(sizeof *w * cap);
        if (P->work_count) memcpy(w, P->work, sizeof *w * P->work_count);
        free(P->work);
        P->work = w;
        P->work_cap = cap;
    }
    P->work[P->work_count++] = m;
    WakeConditionVariable(&P->more);
}

// One module: its files (as load_module lists them), read, lexed and parsed; its imports queued.
static void pf_module(Prefetch *P, Arena *a, PfModule *m) {
    char *files[512];
    u32 nfiles = 0;
    if (path_is_dir(m->key)) {
        char pattern[1024];
        snprintf(pattern, sizeof pattern, "%s\\*.lane", m->key);
        WIN32_FIND_DATAA fd;
        HANDLE h = FindFirstFileA(pattern, &fd);
        if (h != INVALID_HANDLE_VALUE) {
            do {
                if (fd.dwFileAttributes & FILE_ATTRIBUTE_DIRECTORY) continue;
                if (nfiles == ARRAY_COUNT(files)) break;
                char full[1024];
                snprintf(full, sizeof full, "%s\\%s", m->key, fd.cFileName);
                files[nfiles++] = arena_strdup(a, full);
            } while (FindNextFileA(h, &fd));
            FindClose(h);
        }
        qsort(files, nfiles, sizeof(char *), compare_names);
    } else if (GetFileAttributesA(m->key) != INVALID_FILE_ATTRIBUTES) {
        files[nfiles++] = arena_strdup(a, m->key);
    }
    if (!nfiles) return;   // (load_module finds nothing either)
    PfFile *pf = arena_array(a, PfFile, nfiles);
    u32 errs = 0;
    for (u32 i = 0; i < nfiles; i++) {
        PfFile *f = &pf[i];
        f->path = files[i];
        if (!read_entire_file(a, files[i], &f->text)) return;   // (load_module reports it)
        f->diags = (Diags){ .arena = a };
        f->errs = lex_file(a, &f->diags, 0, f->text, &f->toks);
        f->errs += parse_file(a, &f->diags, 0, f->text, &f->toks, &f->ast);
        errs += f->errs;
    }
    m->files = pf;
    m->nfiles = nfiles;
    MemoryBarrier();
    m->ok = true;
    if (errs) return;   // a broken module is not collected: its imports are not followed
    for (u32 i = 0; i < nfiles; i++) {
        PfFile *f = &pf[i];
        Ast *ast = &f->ast;
        u32 decls = ast->a[ast->root];
        u32 n = ast_list_count(ast, decls);
        for (u32 k = 0; k < n; k++) {
            u32 d = ast_list_items(ast, decls)[k];
            if (ast->kind[d] == N_ATTRS) d = ast->b[d];
            if (ast->kind[d] != N_IMPORT) continue;
            u32 node = ast->a[d], last = ast->token[node], first_node = node;   // (path_text)
            while (ast->kind[first_node] == N_FIELD) first_node = ast->a[first_node];
            u32 start = f->toks.offset[ast->token[first_node]];
            u32 end = f->toks.offset[last] + f->toks.length[last];
            Str dotted = { f->text.ptr + start, (i64)end - start };
            char out[1024], display[256];
            AcquireSRWLockExclusive(&P->lock);
            import_path(P->c, &m->fake, dotted, out, sizeof out, display, sizeof display);
            pf_enqueue_locked(P, a, out);
            ReleaseSRWLockExclusive(&P->lock);
        }
    }
}

typedef struct PfWorker { Prefetch *P; Arena *a; } PfWorker;

static DWORD WINAPI pf_loop(LPVOID arg) {
    PfWorker *W = arg;
    Prefetch *P = W->P;
    AcquireSRWLockExclusive(&P->lock);
    for (;;) {
        while (!P->work_count && P->active) SleepConditionVariableSRW(&P->more, &P->lock, INFINITE, 0);
        if (!P->work_count) break;   // nothing queued and nothing running: done
        PfModule *m = P->work[--P->work_count];
        P->active++;
        ReleaseSRWLockExclusive(&P->lock);
        pf_module(P, W->a, m);
        AcquireSRWLockExclusive(&P->lock);
        if (--P->active == 0 && !P->work_count) WakeAllConditionVariable(&P->more);
    }
    ReleaseSRWLockExclusive(&P->lock);
    return 0;
}

static u32 npar_threads(void);   // native_par.c

// Reads, lexes and parses the modules the roots reach, on every core, into c->prefetch.
static void prefetch_program(Checker *c, char **roots, u32 nroots) {
    Prefetch *P = arena_item(c->arena, Prefetch);
    P->c = c;
    InitializeSRWLock(&P->lock);
    InitializeConditionVariable(&P->more);
    P->table_cap = 1024;
    P->table = arena_array(c->arena, PfModule *, P->table_cap);
    u32 nt = npar_threads();
    P->arenas = calloc(nt, sizeof(Arena));
    PfWorker *W = calloc(nt, sizeof *W);
    for (u32 t = 0; t < nt; t++) { P->arenas[t] = arena_reserve(GB(4)); W[t] = (PfWorker){ P, &P->arenas[t] }; }
    AcquireSRWLockExclusive(&P->lock);
    for (u32 r = 0; r < nroots; r++) pf_enqueue_locked(P, W[0].a, roots[r]);
    P->active = 1;   // (the main thread, until the threads start: no one finishes early)
    ReleaseSRWLockExclusive(&P->lock);
    HANDLE *th = calloc(nt, sizeof *th);
    for (u32 t = 1; t < nt; t++) th[t] = CreateThread(NULL, 0, pf_loop, &W[t], 0, NULL);
    AcquireSRWLockExclusive(&P->lock);
    if (--P->active == 0 && !P->work_count) WakeAllConditionVariable(&P->more);
    ReleaseSRWLockExclusive(&P->lock);
    pf_loop(&W[0]);
    for (u32 t = 1; t < nt; t++) if (th[t]) { WaitForSingleObject(th[t], INFINITE); CloseHandle(th[t]); }
    free(th);
    free(W);
    c->prefetch = P;   // (the arenas stay: the units live in them)
}

// load_module's files from the prefetch: units made, files registered and diagnostics replayed in
// load_module's order. False: not prefetched (load_module reads them).
static bool prefetch_take(Checker *c, Module *m, const char *path) {
    PfModule *pm = pf_find(c->prefetch, path);
    if (!pm || !pm->ok) return false;
    m->units = arena_array(c->arena, Unit, pm->nfiles);
    for (u32 i = 0; i < pm->nfiles; i++) {
        PfFile *f = &pm->files[i];
        Unit *u = &m->units[m->unit_count++];
        u->path = f->path;
        u->text = f->text;
        u->file = diags_add_file(c->diags, f->path, f->text);
        for (u32 k = 0; k < f->diags.count; k++) {
            Diag *d = &f->diags.items[k];
            diag_emit(c->diags, d->severity, d->code, u->file, d->offset, d->length, "%s", d->message);
        }
        u->toks = f->toks;
        u->ast = f->ast;
        if (f->errs) m->broken = true;
    }
    if (pm->fake.import_root) {   // (the probe for project.lane, done once)
        m->import_root = pm->fake.import_root;
        m->import_project = pm->fake.import_project;
    }
    return true;
}
