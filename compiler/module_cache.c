// Cache successful semantic checks for the build's manifest pass. Only
// digests persist. Cached declarations still resolve on demand, including
// the project constant, generic instances and compile-time calls.
typedef struct ModuleRecord {
    u8 key[32], api[32];
} ModuleRecord;

typedef struct ModuleCache {
    const u8 *compiler;
    char path[1200];
    bool rebuild;
    ModuleRecord *old, *current;
    u32 count, hits;
    bool *ready;
} ModuleCache;

// Include attributes, signatures and data declarations. Even a
// private type or constant can contribute to the layout of an exported type.
// Generic instantiations and declarations evaluated by the interpreter can
// depend on arbitrary bodies, so those modules expose the full closure.
static void module_interface(BuildHash *h, Checker *c, ModuleCache *cache, Module *m, Unit *u) {
    Ast *a = &u->ast;
    u32 decls = a->a[a->root];
    for (u32 i = 0; i < ast_list_count(a, decls); i++) {
        u32 d = unwrap_attrs(a, ast_list_items(a, decls)[i]);
        if (a->kind[d] == N_IMPORT || a->kind[d] == N_TEST || a->kind[d] == N_BENCH) continue;
        u32 start = a->decl_start[i], end = a->decl_start[i + 1];
        if (a->kind[d] == N_FN) {
            if (!(a->flags[d] & NF_PUB)) continue;
            u32 body = ast_fn(a, d).body;
            if (body) end = a->token[body];
        }
        // Importers see a dependency through declarations such as a field
        // of type lib.Point, but not through calls inside a private body.
        for (u32 t = start; t < end; t++) {
            if (u->toks.kind[t] != TOK_IDENT) continue;
            u32 id = module_lookup(c, m, tok_str(u, t));
            if (!id) continue;
            Symbol *s = c->syms[id - 1];
            if (s->kind == SYM_IMPORT) build_hash_bytes(h, cache->current[s->import_module].api, 32);
        }
        u32 first = u->toks.offset[start], last = end - 1;
        build_hash_bytes(h, u->text.ptr + first, u->toks.offset[last] + u->toks.length[last] - first);
    }
}

static int compare_module_record(const void *a, const void *b) {
    return memcmp(a, b, 32); // the key is the first field
}

// The compiler digest namespaces the index. Verify the entire table before
// using any interface hash. A malformed or oversized file is a cold cache.
static bool module_checksum(ModuleCache *cache, ModuleRecord *records, u32 n, u8 digest[32]) {
    BuildHash h = build_hash_start();
    build_hash_bytes(&h, cache->compiler, 32);
    build_hash_bytes(&h, records, sizeof *records * (u64)n);
    return build_hash_end(&h, digest);
}

static void module_cache_read(Checker *c, ModuleCache *cache) {
    if (cache->rebuild) return;
    FILE *f = fopen(cache->path, "rb");
    if (!f) return;
    u32 n;
    u8 expected[32], actual[32];
    if (fread(&n, sizeof n, 1, f) == 1 && n && n <= 2ull * c->module_count) {
        cache->old = arena_array(c->arena, ModuleRecord, n);
        if (fread(cache->old, sizeof(ModuleRecord), n, f) == n &&
            fread(expected, 1, 32, f) == 32 && fgetc(f) == EOF && !ferror(f) &&
            module_checksum(cache, cache->old, n, actual) && !memcmp(actual, expected, 32)) {
            cache->count = n;
            qsort(cache->old, n, sizeof(ModuleRecord), compare_module_record);
        }
    }
    fclose(f);
}

// Visit dependencies first. A module's validation key includes its entire
// source and imported interfaces. Its own interface excludes ordinary bodies.
// Use separate domains for validation and full implementation hashes.
static bool module_visit(Checker *c, ModuleCache *cache, u32 index) {
    if (cache->ready[index]) return true;
    Module *m = c->modules[index];
    ModuleRecord *r = &cache->current[index];
    u32 cursor = 0, dep;
    while (next_dependency(c, index, &cursor, &dep)) {
        if (!module_visit(c, cache, dep)) return false;
    }
    BuildHash check = build_hash_start();
    build_hash_string(&check, "check");
    build_hash_bytes(&check, m->source_hash, 32);
    cursor = 0;
    while (next_dependency(c, index, &cursor, &dep))
        build_hash_bytes(&check, cache->current[dep].api, 32);
    if (!build_hash_end(&check, r->key)) return false;

    ModuleRecord *hit = NULL;
    if (cache->count) {
        hit = bsearch(r->key, cache->old, cache->count, sizeof *r, compare_module_record);
        if (!hit) hit = bsearch(m->implementation, cache->old, cache->count, sizeof *r, compare_module_record);
    }
    if (hit) {
        *r = *hit;
        m->checked_cached = true;
        cache->hits++;
    } else {
        resolve_module(c, m);
        if (c->diags->error_count) return false;
        bool sensitive = m->evaluated;
        for (u32 i = 0; i < m->sym_count; i++) {
            Symbol *s = c->syms[m->syms[i]];
            // A global's inferred type can depend on a private helper.
            if (s->is_generic || s->kind == SYM_GLOBAL) sensitive = true;
        }
        if (sensitive) {
            memcpy(r->key, m->implementation, 32);
            memcpy(r->api, m->implementation, 32);
        } else {
            BuildHash api = build_hash_start();
            build_hash_string(&api, m->key);
            for (u32 i = 0; i < m->unit_count; i++) module_interface(&api, c, cache, m, &m->units[i]);
            if (!build_hash_end(&api, r->api)) return false;
        }
    }
    cache->ready[index] = true;
    return true;
}

static void module_cache_lookup(Checker *c, ModuleCache *cache) {
    u32 n = c->module_count;
    module_cache_read(c, cache);
    cache->current = arena_array(c->arena, ModuleRecord, n);
    cache->ready = arena_array(c->arena, bool, n);
    bool trace = getenv("LANE_CACHE_TRACE") != NULL;
    for (u32 i = 0; i < n; i++) {
        // Hashing checks the graph for cycles before visiting it.
        if (!build_hash_module(c, i) || !module_visit(c, cache, i)) { cache->current = NULL; return; }
        Module *m = c->modules[i];
        // Queue any work needed to evaluate the manifest before check_program
        // drains generic jobs and checks the call graph.
        if (m->checked_cached && m->root) {
            u32 project = module_lookup(c, m, STR("project"));
            if (project) resolve_symbol(c, project - 1);
        }
        if (trace) fprintf(stderr, "module %s %s\n", m->checked_cached ? "reuse" : "check", m->key);
    }
    if (trace || getenv("LANE_TIME"))
        fprintf(stderr, "modules: %u reused, %u checked\n", cache->hits, n - cache->hits);
}

static void module_cache_save(Checker *c, ModuleCache *cache) {
    u32 n = c->module_count;
    if (!cache->current || cache->hits == n) return;
    for (u32 i = 0; i < n; i++) {
        Module *m = c->modules[i];
        // A body that executed code at compile time depends on imported bodies.
        if (!m->checked_cached && m->evaluated) memcpy(cache->current[i].key, m->implementation, 32);
    }
    u8 digest[32];
    if (!module_checksum(cache, cache->current, n, digest)) return;
    char dir[1200];
    snprintf(dir, sizeof dir, "%s", cache->path);
    *strrchr(dir, '\\') = 0;
    CreateDirectoryA(dir, NULL);
    FILE *f = fopen(cache->path, "wb");
    if (!f) return;
    if (fwrite(&n, sizeof n, 1, f) == 1 && fwrite(cache->current, sizeof(ModuleRecord), n, f) == n)
        fwrite(digest, 1, 32, f);
    fclose(f);
}
