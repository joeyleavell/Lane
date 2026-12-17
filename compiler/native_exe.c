// native_exe.c: executables. A program's `main` and everything it reaches
// compile to one COFF object file, linked by lld-link with the CPU runtime
// (runtime/cpu/lane_cpu.c, built next to lane.exe as lane_cpu.obj).
//
// The object has three sections:
//   .text   the code; lane_main is the program's main
//   .data   __lane_data (constant data: strings, constant arrays), then
//           __lane_globals (module variables, with the values the
//           interpreter computes for their initializers at build time)
//   .rdata  __lane_strings: "file:line:col: ..." messages for failures
// Absolute addresses in the code are ADDR64 relocations.

// The extern "C" functions the CPU runtime defines.
static const char *const native_runtime_externs[] = {
    "lane_arena_reserve", "lane_arena_release", "lane_arena_push", "lane_pool_create",
    "lane_print", "lane_print_i64", "lane_print_u64", "lane_print_f64", "lane_time_ns",
};

static bool native_runtime_has(Str name) {
    for (u32 i = 0; i < ARRAY_COUNT(native_runtime_externs); i++) {
        if (str_eq(name, (Str){ native_runtime_externs[i], (i64)strlen(native_runtime_externs[i]) })) return true;
    }
    return false;
}

// ---------------------------------------------------------------------------
// COFF

typedef struct CoffReloc {
    u32 at;
    u32 sym;
    u16 type;   // 0: IMAGE_REL_AMD64_ADDR64; else the COFF type (3: ADDR32NB)
} CoffReloc;

typedef struct CoffBuf {
    u8 *p;
    u64 n, cap;
} CoffBuf;

static void cb_bytes(CoffBuf *b, const void *data, u64 n) {
    if (b->n + n > b->cap) {
        u64 cap = (b->cap + n) * 2 + 4096;
        u8 *p = realloc(b->p, cap);
        b->p = p;
        b->cap = cap;
    }
    if (data) memcpy(b->p + b->n, data, n); else memset(b->p + b->n, 0, n);
    b->n += n;
}

static void cb_u16(CoffBuf *b, u16 v) { cb_bytes(b, &v, 2); }
static void cb_u32(CoffBuf *b, u32 v) { cb_bytes(b, &v, 4); }

typedef struct CoffSection {
    const char *name;
    const u8   *data;
    u32         size;
    CoffReloc  *relocs;
    u32         reloc_count;
    u32         flags;
    u32         data_at, reloc_at;   // file offsets
} CoffSection;

typedef struct CoffSymbol {
    const char *name;
    u32         value;
    i16         section;   // 1-based; 0: undefined
    u8          external;
    u8          function;
} CoffSymbol;

static bool coff_write(const char *path, CoffSection *secs, u32 nsec, CoffSymbol *syms, u32 nsym) {
    CoffBuf b = { 0 };
    CoffBuf strtab = { 0 };
    cb_u32(&strtab, 0);   // size, patched below
    // Layout: header, section headers, each section's data then its relocations, symbols, strings.
    u64 at = 20 + 40ull * nsec;
    for (u32 i = 0; i < nsec; i++) {
        secs[i].data_at = (u32)at;
        at += secs[i].size;
        secs[i].reloc_at = (u32)at;
        bool overflow = secs[i].reloc_count >= 0xFFFF;
        at += 10ull * (secs[i].reloc_count + overflow);
    }
    u32 symtab_at = (u32)at;
    cb_u16(&b, 0x8664);              // Machine: x64
    cb_u16(&b, (u16)nsec);
    cb_u32(&b, 0);                   // TimeDateStamp: 0, so builds are reproducible
    cb_u32(&b, symtab_at);
    cb_u32(&b, nsym);
    cb_u16(&b, 0);                   // no optional header
    cb_u16(&b, 0);
    for (u32 i = 0; i < nsec; i++) {
        char name[8] = { 0 };
        memcpy(name, secs[i].name, strlen(secs[i].name));
        cb_bytes(&b, name, 8);
        cb_u32(&b, 0);               // VirtualSize
        cb_u32(&b, 0);               // VirtualAddress
        cb_u32(&b, secs[i].size);
        cb_u32(&b, secs[i].size ? secs[i].data_at : 0);
        bool overflow = secs[i].reloc_count >= 0xFFFF;
        cb_u32(&b, secs[i].reloc_count ? secs[i].reloc_at : 0);
        cb_u32(&b, 0);               // line numbers
        cb_u16(&b, overflow ? 0xFFFF : (u16)secs[i].reloc_count);
        cb_u16(&b, 0);
        cb_u32(&b, secs[i].flags | (overflow ? 0x01000000u : 0));   // IMAGE_SCN_LNK_NRELOC_OVFL
    }
    for (u32 i = 0; i < nsec; i++) {
        cb_bytes(&b, secs[i].data, secs[i].size);
        if (secs[i].reloc_count >= 0xFFFF) {   // the real count, in the first record
            cb_u32(&b, secs[i].reloc_count + 1);
            cb_u32(&b, 0);
            cb_u16(&b, 0);
        }
        for (u32 r = 0; r < secs[i].reloc_count; r++) {
            cb_u32(&b, secs[i].relocs[r].at);
            cb_u32(&b, secs[i].relocs[r].sym);
            cb_u16(&b, secs[i].relocs[r].type ? secs[i].relocs[r].type : 1);   // default IMAGE_REL_AMD64_ADDR64
        }
    }
    for (u32 i = 0; i < nsym; i++) {
        u32 len = (u32)strlen(syms[i].name);
        if (len <= 8) {
            char name[8] = { 0 };
            memcpy(name, syms[i].name, len);
            cb_bytes(&b, name, 8);
        } else {
            cb_u32(&b, 0);
            cb_u32(&b, (u32)strtab.n);
            cb_bytes(&strtab, syms[i].name, len + 1);
        }
        cb_u32(&b, syms[i].value);
        cb_u16(&b, (u16)syms[i].section);
        cb_u16(&b, syms[i].function ? 0x20 : 0);
        u8 cls = syms[i].external ? 2 : 3;   // IMAGE_SYM_CLASS_EXTERNAL / STATIC
        cb_bytes(&b, &cls, 1);
        u8 aux = 0;
        cb_bytes(&b, &aux, 1);
    }
    u32 strsize = (u32)strtab.n;
    memcpy(strtab.p, &strsize, 4);
    cb_bytes(&b, strtab.p, strtab.n);
    FILE *f = fopen(path, "wb");
    bool ok = f && fwrite(b.p, 1, b.n, f) == b.n;
    if (f) fclose(f);
    free(b.p);
    free(strtab.p);
    return ok;
}

// ---------------------------------------------------------------------------
// CodeView debug info (.debug$S): for each function a symbol (its name, code
// range and frame) and a line table, plus the file table. lld-link turns it
// into a PDB, which debuggers and the runtime's crash report read.
//
// Records: S_OBJNAME, S_COMPILE3, then per function S_GPROC32, S_FRAMEPROC,
// S_END. Addresses are relocations against .text: IMAGE_REL_AMD64_SECREL
// (offset) and IMAGE_REL_AMD64_SECTION (section index).

enum { CV_SYMBOLS = 0xF1, CV_LINES = 0xF2, CV_STRINGS = 0xF3, CV_FILES = 0xF4 };
enum { S_END = 0x0006, S_FRAMEPROC = 0x1012, S_OBJNAME = 0x1101, S_GPROC32 = 0x1110, S_COMPILE3 = 0x113C };
enum { REL_SECTION = 0x0A, REL_SECREL = 0x0B };

static void cb_pad4(CoffBuf *b) { while (b->n & 3) cb_bytes(b, NULL, 1); }
static void cb_u8(CoffBuf *b, u8 v) { cb_bytes(b, &v, 1); }

// A symbol record: u16 length, u16 kind, data, padded to 4 bytes. Returns
// the offset of its data in b.
static u32 cv_record_begin(CoffBuf *b, u16 kind) {
    cb_u16(b, 0);   // length, patched by cv_record_end
    cb_u16(b, kind);
    return (u32)b->n;
}
static void cv_record_end(CoffBuf *b, u32 data_at) {
    cb_pad4(b);
    u16 len = (u16)(b->n - data_at + 2);
    memcpy(b->p + data_at - 4, &len, 2);
}

// A subsection: u32 kind, u32 length, data (padded to 4 bytes).
static u32 cv_sub_begin(CoffBuf *b, u32 kind) { cb_u32(b, kind); cb_u32(b, 0); return (u32)b->n; }
static void cv_sub_end(CoffBuf *b, u32 data_at) {
    u32 len = (u32)(b->n - data_at);
    memcpy(b->p + data_at - 4, &len, 4);
    cb_pad4(b);
}

// A function's name in debug info: module.function, std modules by their
// name, the program's by its directory.
static void cv_name(NGen *G, IrFunc *f, char *out, u32 cap) {
    const char *mod = G->c->modules[f->module]->display;
    for (const char *q = mod; *q; q++) if (*q == '\\' || *q == '/') mod = q + 1;
    snprintf(out, cap, "%s.%.*s", mod, (int)f->name.len, f->name.ptr);
}

// Writes the .debug$S section into b and its relocations into rel (against
// symbol `text_sym`, which is .text at offset 0).
static void cv_debug(NGen *G, const char *obj_path, u32 text_sym, CoffBuf *b, CoffReloc **rel, u32 *nrel) {
    Checker *c = G->c;
    *nrel = 0;
    *rel = arena_array(c->arena, CoffReloc, 4 * G->func_count + 4);
    cb_u32(b, 4);   // CV_SIGNATURE_C13
    // Files: the string table and the checksum entries (no checksums).
    CoffBuf strs = { 0 }, files = { 0 };
    cb_u8(&strs, 0);
    u32 *file_of = arena_array(c->arena, u32, G->func_count + 1);
    const char **paths = arena_array(c->arena, const char *, G->func_count + 1);
    u32 *path_entry = arena_array(c->arena, u32, G->func_count + 1), npaths = 0;
    for (u32 i = 0; i < G->func_count; i++) {
        IrFunc *f = G->m->fns[G->funcs[i].fi];
        const char *path = c->modules[f->module]->units[f->unit].path;
        u32 k = 0;
        while (k < npaths && strcmp(paths[k], path) != 0) k++;
        if (k == npaths) {
            paths[npaths] = path;
            path_entry[npaths] = (u32)files.n;
            cb_u32(&files, (u32)strs.n);
            cb_bytes(&strs, path, strlen(path) + 1);
            cb_u8(&files, 0);   // no checksum
            cb_u8(&files, 0);
            cb_pad4(&files);
            npaths++;
        }
        file_of[i] = path_entry[k];
    }

    u32 sub = cv_sub_begin(b, CV_SYMBOLS);
    u32 r = cv_record_begin(b, S_OBJNAME);
    cb_u32(b, 0);
    cb_bytes(b, obj_path, strlen(obj_path) + 1);
    cv_record_end(b, r);
    r = cv_record_begin(b, S_COMPILE3);
    cb_u32(b, 0);            // language C (there is no code for Lane), no flags
    cb_u16(b, 0xD0);         // CV_CFL_AMD64
    for (u32 i = 0; i < 8; i++) cb_u16(b, i == 1 ? 1 : 0);   // front end and back end versions
    const char *ver = "Lane " LANE_VERSION;
    cb_bytes(b, ver, strlen(ver) + 1);
    cv_record_end(b, r);
    for (u32 i = 0; i < G->func_count; i++) {
        NFunc *nf = &G->funcs[i];
        IrFunc *f = G->m->fns[nf->fi];
        char name[512];
        cv_name(G, f, name, sizeof name);
        u32 len = nf->end - nf->start;
        r = cv_record_begin(b, S_GPROC32);
        cb_u32(b, 0); cb_u32(b, 0); cb_u32(b, 0);   // parent, end, next: the linker fills them in
        cb_u32(b, len);
        cb_u32(b, nf->prolog_end - nf->start);        // debug start: after the prologue
        cb_u32(b, len - 1);                           // debug end
        cb_u32(b, 0);                                 // no type
        (*rel)[(*nrel)++] = (CoffReloc){ (u32)b->n, text_sym, REL_SECREL };
        cb_u32(b, nf->start);                         // the addend: the function's offset in .text
        (*rel)[(*nrel)++] = (CoffReloc){ (u32)b->n, text_sym, REL_SECTION };
        cb_u16(b, 0);
        cb_u8(b, 0);                                  // flags
        cb_bytes(b, name, strlen(name) + 1);
        cv_record_end(b, r);
        r = cv_record_begin(b, S_FRAMEPROC);
        cb_u32(b, nf->frame);                         // frame size
        cb_u32(b, 0); cb_u32(b, 0);                   // padding
        cb_u32(b, 0);                                 // callee-saved registers (in the frame)
        cb_u32(b, 0); cb_u16(b, 0);                   // no exception handler
        cb_u32(b, 1u << 14 | 1u << 16);               // locals and parameters relative to rsp
        cv_record_end(b, r);
        r = cv_record_begin(b, S_END);
        cv_record_end(b, r);
    }
    cv_sub_end(b, sub);

    // Line tables: one per function, from its code offsets to lines.
    for (u32 i = 0; i < G->func_count; i++) {
        NFunc *nf = &G->funcs[i];
        if (!nf->line_count) continue;
        sub = cv_sub_begin(b, CV_LINES);
        (*rel)[(*nrel)++] = (CoffReloc){ (u32)b->n, text_sym, REL_SECREL };
        cb_u32(b, nf->start);
        (*rel)[(*nrel)++] = (CoffReloc){ (u32)b->n, text_sym, REL_SECTION };
        cb_u16(b, 0);
        cb_u16(b, 0);                                 // flags: no columns
        cb_u32(b, nf->end - nf->start);
        cb_u32(b, file_of[i]);
        cb_u32(b, nf->line_count);
        cb_u32(b, 12 + 8 * nf->line_count);
        for (u32 k = 0; k < nf->line_count; k++) {
            NLine *l = &G->lines[nf->line_first + k];
            cb_u32(b, l->offset - nf->start);
            cb_u32(b, (l->line & 0xFFFFFF) | 1u << 31);   // a statement
        }
        cv_sub_end(b, sub);
    }
    sub = cv_sub_begin(b, CV_FILES);
    cb_bytes(b, files.p, files.n);
    cv_sub_end(b, sub);
    sub = cv_sub_begin(b, CV_STRINGS);
    cb_bytes(b, strs.p, strs.n);
    cv_sub_end(b, sub);
    free(strs.p);
    free(files.p);
}

// ---------------------------------------------------------------------------
// Module variables at build time

// Finds where a pointer value from the interpreter's memory goes in the
// executable: constant data or another module variable. Returns false if
// it points anywhere else.
static bool native_translate_ptr(NGen *G, Interp *I, u64 p, u32 *sym, i64 *addend) {
    u64 data = (u64)(uintptr_t)G->m->data;
    if (p >= data && p < data + G->m->data_size) { *sym = ng_sym(G, NSYM_DATA, NULL); *addend = (i64)(p - data); return true; }
    for (u32 g = 0; g < G->m->global_count && g < I->global_cap; g++) {
        if (!G->global_off[g] || !I->global_mem[g]) continue;
        u64 base = (u64)(uintptr_t)I->global_mem[g], size = type_size(G->c, G->m->globals[g].type);
        if (p >= base && p < base + size) { *sym = ng_sym(G, NSYM_GLOBALS, NULL); *addend = (i64)(G->global_off[g] - 1 + (p - base)); return true; }
    }
    return false;
}

// Rewrites the pointers in a value of type t at bytes[off] into relocations.
static bool native_global_ptrs(NGen *G, Interp *I, TypeId t, u8 *bytes, u32 off, CoffReloc *relocs, u32 *nrel, u32 cap,
                               u32 globals_base) {
    const Type ty = *type_get(G->t, t);
    switch ((TypeKind)ty.kind) {
    case TY_PTR: case TY_SLICE: {
        u64 p;
        memcpy(&p, bytes + off, 8);
        if (!p) return true;
        u32 sym;
        i64 addend;
        if (!native_translate_ptr(G, I, p, &sym, &addend) || *nrel == cap) return false;
        memcpy(bytes + off, &addend, 8);
        relocs[(*nrel)++] = (CoffReloc){ globals_base + off, sym, 0 };
        return true;
    }
    case TY_STRUCT: case TY_RESOURCES: {
        Symbol *s = G->c->syms[ty.decl];
        type_size(G->c, t);
        for (u32 i = 0; i < s->field_count; i++) {
            if (!native_global_ptrs(G, I, s->fields[i].type, bytes, off + (u32)s->fields[i].offset, relocs, nrel, cap, globals_base)) return false;
        }
        return true;
    }
    case TY_ARRAY: {
        u64 es = type_size(G->c, ty.elem);
        for (u64 i = 0; i < ty.count; i++) {
            if (!native_global_ptrs(G, I, ty.elem, bytes, off + (u32)(es * i), relocs, nrel, cap, globals_base)) return false;
        }
        return true;
    }
    case TY_TUPLE:
        for (u32 i = 0; i < type_tuple_count(G->t, t); i++) {
            if (!native_global_ptrs(G, I, type_tuple_elem(G->t, t, i), bytes, off + (u32)tuple_offset(G->c, t, i), relocs, nrel, cap,
                                    globals_base)) return false;
        }
        return true;
    default:
        return true;
    }
}

// ---------------------------------------------------------------------------
// Programs

// Compiles main (and everything it calls and dispatches) into an object
// file. Diagnostics go to c->diags; `where` is the node they point at when
// a problem is not in code (a module variable's value).
static bool native_build_obj(Checker *c, IrModule *m, u32 main_fi, const char *obj_path, bool *skipped) {
    *skipped = false;
    NGen *G = arena_item(c->arena, NGen);
    G->c = c;
    G->m = m;
    G->t = &c->types;
    G->arena = c->arena;
    G->x.arena = c->arena;
    G->obj = true;
    G->entry_fi = main_fi;
    G->fn_labels = arena_array(c->arena, u32, m->fn_count + 1);
    G->global_table = arena_array(c->arena, u8 *, m->global_count + 1);
    G->global_used = arena_array(c->arena, u8, m->global_count + 1);
    G->global_off = arena_array(c->arena, u32, m->global_count + 1);
    u32 entry = native_fn_label(G, main_fi);
    for (u32 q = 0; q < G->queue_count && !G->failed; q++) {
        IrFunc *f = m->fns[G->queue[q]];
        SavedCtx saved = ctx_enter(c, f->module, f->unit);
        ng_function(G, G->queue[q]);
        ctx_leave(c, saved);
    }
    if (G->failed) { *skipped = G->gpu_host; return false; }
    if (!x_finish(&G->x)) { diag_emit(c->diags, DIAG_ERROR, 701, 0, 0, 0, "internal: a native label was never placed"); return false; }

    // Every extern must come from the runtime.
    for (u32 i = 0; i < G->extern_count; i++) {
        Symbol *s = c->syms[G->externs[i]];
        if (native_runtime_has(s->name)) continue;
        Unit *u = &c->modules[s->module]->units[s->unit];
        u32 tok = u->ast.token[s->node];
        bool gpu = s->name.len > 9 && memcmp(s->name.ptr, "lane_gpu_", 9) == 0;
        if (gpu) {
            if (!G->gpu_host) diag_emit(c->diags, DIAG_WARNING, 705, u->file, u->toks.offset[tok], u->toks.length[tok],
                                        "not built: '%.*s' is part of the std.gpu host API, which executables get with roadmap M3",
                                        (int)s->name.len, s->name.ptr);
            G->gpu_host = true;
        } else {
            diag_emit(c->diags, DIAG_ERROR, 702, u->file, u->toks.offset[tok], u->toks.length[tok],
                      "extern function '%.*s' has no implementation in the CPU runtime", (int)s->name.len, s->name.ptr);
        }
        G->failed = true;
    }
    if (G->failed) { *skipped = G->gpu_host && c->diags->error_count == 0; return false; }

    // Module variables: the values their initializers give, computed now.
    u32 data_size = (u32)((m->data_size + 15) & ~15ull);
    u32 globals_base = data_size;
    u32 data_total = globals_base + G->globals_size;
    u8 *data = calloc(1, data_total + 16);
    if (m->data_size) memcpy(data, m->data, m->data_size);
    CoffReloc *drel = arena_array(c->arena, CoffReloc, 4096);
    u32 ndrel = 0;
    if (G->globals_size) {
        Interp *I = calloc(1, sizeof *I);
        interp_init(I, c, m, 8, false);
        for (u32 g = 0; g < m->global_count && !G->failed; g++) {
            if (!G->global_off[g]) continue;
            IrGlobal *gl = &m->globals[g];
            Frame fr = { m->fns[main_fi], NULL, NULL };
            IrInst probe = { .op = IR_GLOBAL_ADDR, .imm = g };
            u8 *p = global_address(I, &fr, &probe);
            Symbol *s = c->syms[gl->sym];
            Unit *u = &c->modules[s->module]->units[s->unit];
            u32 tok = u->ast.token[s->node];
            if (I->failed || !p) {
                diag_emit(c->diags, DIAG_ERROR, 703, u->file, u->toks.offset[tok], u->toks.length[tok],
                          "the initial value of '%.*s' could not be computed at build time: %s", (int)s->name.len, s->name.ptr, I->message);
                G->failed = true;
                break;
            }
            u32 off = globals_base + G->global_off[g] - 1;
            memcpy(data + off, p, type_size(c, gl->type));
        }
        // Pointers in module variables become relocations.
        for (u32 g = 0; g < m->global_count && !G->failed; g++) {
            if (!G->global_off[g]) continue;
            IrGlobal *gl = &m->globals[g];
            u32 off = globals_base + G->global_off[g] - 1;
            // Translate in a copy laid at offset 0, then put it back.
            u64 size = type_size(c, gl->type);
            u8 *copy = calloc(1, size + 8);
            memcpy(copy, data + off, size);
            u32 before = ndrel;
            bool ok = native_global_ptrs(G, I, gl->type, copy, 0, drel, &ndrel, 4096, off);
            (void)before;
            memcpy(data + off, copy, size);
            free(copy);
            if (!ok) {
                Symbol *s = c->syms[gl->sym];
                Unit *u = &c->modules[s->module]->units[s->unit];
                u32 tok = u->ast.token[s->node];
                diag_emit(c->diags, DIAG_ERROR, 703, u->file, u->toks.offset[tok], u->toks.length[tok],
                          "'%.*s' holds a pointer that is only known at run time; set it in main instead", (int)s->name.len, s->name.ptr);
                G->failed = true;
            }
        }
        // (The interpreter's memory is kept: nothing else uses it.)
    }
    if (G->failed) { free(data); return false; }

    // Unwind data: .xdata holds each function's UNWIND_INFO, .pdata its
    // RUNTIME_FUNCTION (start, end, info), relative to the image (ADDR32NB).
    u32 xdata_size = ng_unwind(G, NULL, NULL);
    u8 *xdata = arena_array(c->arena, u8, xdata_size + 4);
    u32 *unwind_at = arena_array(c->arena, u32, G->func_count + 1);
    ng_unwind(G, xdata, unwind_at);
    u32 *pdata = arena_array(c->arena, u32, 3 * G->func_count + 1);
    CoffReloc *prel = arena_array(c->arena, CoffReloc, 3 * G->func_count + 1);
    u32 sym_text = G->sym_count + 1, sym_xdata = G->sym_count + 2;
    for (u32 i = 0; i < G->func_count; i++) {
        pdata[3 * i] = G->funcs[i].start;
        pdata[3 * i + 1] = G->funcs[i].end;
        pdata[3 * i + 2] = unwind_at[i];
        prel[3 * i] = (CoffReloc){ 12 * i, sym_text, 3 };
        prel[3 * i + 1] = (CoffReloc){ 12 * i + 4, sym_text, 3 };
        prel[3 * i + 2] = (CoffReloc){ 12 * i + 8, sym_xdata, 3 };
    }

    // Symbols: the backend's (data blocks and called functions), then
    // lane_main and the section starts the unwind data refers to, then one
    // per function (named module.function, so debuggers and profilers name
    // the code; a name used twice, by generic instances, gets #2, #3, ...).
    u32 nsym = G->sym_count + 3 + G->func_count;
    CoffSymbol *syms = arena_array(c->arena, CoffSymbol, nsym);
    for (u32 i = 0; i < G->sym_count; i++) {
        const char *n = G->syms[i].name;
        if (n == NSYM_DATA || strcmp(n, NSYM_DATA) == 0) syms[i] = (CoffSymbol){ n, 0, 2, 0, 0 };
        else if (strcmp(n, NSYM_GLOBALS) == 0) syms[i] = (CoffSymbol){ n, globals_base, 2, 0, 0 };
        else if (strcmp(n, NSYM_STRINGS) == 0) syms[i] = (CoffSymbol){ n, 0, 3, 0, 0 };
        else syms[i] = (CoffSymbol){ n, 0, 0, 1, 1 };
    }
    syms[G->sym_count] = (CoffSymbol){ "lane_main", G->x.labels[entry], 1, 1, 1 };
    syms[sym_text] = (CoffSymbol){ "__lane_text", 0, 1, 0, 0 };
    syms[sym_xdata] = (CoffSymbol){ "__lane_xdata", 0, 4, 0, 0 };
    for (u32 i = 0; i < G->func_count; i++) {
        char name[512];
        cv_name(G, G->m->fns[G->funcs[i].fi], name, sizeof name);
        u32 same = 0;
        for (u32 k = 0; k < i; k++) {
            char other[512];
            cv_name(G, G->m->fns[G->funcs[k].fi], other, sizeof other);
            same += strcmp(other, name) == 0;
        }
        if (same) snprintf(name + strlen(name), sizeof name - strlen(name), "#%u", same + 1);
        char *copy = arena_array(c->arena, char, strlen(name) + 1);
        memcpy(copy, name, strlen(name) + 1);
        syms[G->sym_count + 3 + i] = (CoffSymbol){ copy, G->funcs[i].start, 1, 1, 1 };
    }

    CoffReloc *trel = arena_array(c->arena, CoffReloc, G->x.reloc_count + 1);
    for (u32 i = 0; i < G->x.reloc_count; i++) trel[i] = (CoffReloc){ G->x.relocs[i].at, G->x.relocs[i].sym, 0 };
    CoffBuf dbg = { 0 };
    CoffReloc *drel_dbg;
    u32 ndrel_dbg;
    cv_debug(G, obj_path, sym_text, &dbg, &drel_dbg, &ndrel_dbg);
    CoffSection secs[6] = {
        { ".text", G->x.code, G->x.n, trel, G->x.reloc_count, 0x60500020u, 0, 0 },    // code, execute, read, align 16
        { ".data", data, data_total, drel, ndrel, 0xC0500040u, 0, 0 },                // data, read, write, align 16
        { ".rdata", (const u8 *)G->strings, G->strings_n, NULL, 0, 0x40500040u, 0, 0 },   // data, read, align 16
        { ".xdata", xdata, xdata_size, NULL, 0, 0x40300040u, 0, 0 },                     // data, read, align 4
        { ".pdata", (const u8 *)pdata, 12 * G->func_count, prel, 3 * G->func_count, 0x40300040u, 0, 0 },
        { ".debug$S", dbg.p, (u32)dbg.n, drel_dbg, ndrel_dbg, 0x42100040u, 0, 0 },          // discardable, read, align 1
    };
    bool ok = coff_write(obj_path, secs, 6, syms, nsym);
    free(dbg.p);
    free(data);
    if (!ok) diag_emit(c->diags, DIAG_ERROR, 704, 0, 0, 0, "cannot write %s", obj_path);
    return ok;
}

// ---------------------------------------------------------------------------
// Linking

// lld-link: on PATH, else in the default LLVM install location.
static bool find_lld_link(char *out, u32 cap) {
    char buf[MAX_PATH];
    if (SearchPathA(NULL, "lld-link.exe", NULL, MAX_PATH, buf, NULL)) { snprintf(out, cap, "%s", buf); return true; }
    char pf[MAX_PATH];
    if (GetEnvironmentVariableA("ProgramFiles", pf, MAX_PATH)) {
        snprintf(buf, sizeof buf, "%s\\LLVM\\bin\\lld-link.exe", pf);
        if (GetFileAttributesA(buf) != INVALID_FILE_ATTRIBUTES) { snprintf(out, cap, "%s", buf); return true; }
    }
    return false;
}

// Runs a command line, capturing its output. Returns the exit code, or -1.
static int run_capture(char *cmdline, char *out, u32 cap) {
    SECURITY_ATTRIBUTES sa = { sizeof sa, NULL, TRUE };
    HANDLE rd, wr;
    if (!CreatePipe(&rd, &wr, &sa, 0)) return -1;
    SetHandleInformation(rd, HANDLE_FLAG_INHERIT, 0);
    STARTUPINFOA si;
    memset(&si, 0, sizeof si);
    si.cb = sizeof si;
    si.dwFlags = STARTF_USESTDHANDLES;
    si.hStdOutput = wr;
    si.hStdError = wr;
    si.hStdInput = GetStdHandle(STD_INPUT_HANDLE);
    PROCESS_INFORMATION pi;
    if (!CreateProcessA(NULL, cmdline, NULL, NULL, TRUE, CREATE_NO_WINDOW, NULL, NULL, &si, &pi)) {
        CloseHandle(rd);
        CloseHandle(wr);
        return -1;
    }
    CloseHandle(wr);
    u32 n = 0;
    DWORD got;
    char tmp[4096];
    while (ReadFile(rd, tmp, sizeof tmp, &got, NULL) && got) {
        for (DWORD i = 0; i < got && n + 1 < cap; i++) out[n++] = tmp[i];
    }
    if (cap) out[n] = 0;
    CloseHandle(rd);
    WaitForSingleObject(pi.hProcess, INFINITE);
    DWORD code = 0;
    GetExitCodeProcess(pi.hProcess, &code);
    CloseHandle(pi.hProcess);
    CloseHandle(pi.hThread);
    return (int)code;
}

// The CPU runtime object: next to lane.exe.
static bool find_runtime_obj(char *out, u32 cap) {
    char exe[MAX_PATH];
    DWORD n = GetModuleFileNameA(NULL, exe, MAX_PATH);
    if (!n || n >= MAX_PATH) return false;
    char *slash = strrchr(exe, '\\');
    if (slash) *slash = 0;
    snprintf(out, cap, "%s\\lane_cpu.obj", exe);
    return GetFileAttributesA(out) != INVALID_FILE_ATTRIBUTES;
}

static bool native_link(Checker *c, const char *obj_path, const char *exe_path) {
    char lld[MAX_PATH], rt[MAX_PATH];
    if (!find_lld_link(lld, sizeof lld)) {
        diag_emit(c->diags, DIAG_ERROR, 704, 0, 0, 0, "lld-link was not found: install LLVM, or put lld-link.exe on PATH");
        return false;
    }
    if (!find_runtime_obj(rt, sizeof rt)) {
        diag_emit(c->diags, DIAG_ERROR, 704, 0, 0, 0, "the CPU runtime (lane_cpu.obj) is missing next to lane.exe: run build.bat");
        return false;
    }
    char cmd[6 * MAX_PATH + 256];
    // /DEBUG: a PDB next to the executable, for debuggers and the runtime's crash report.
    char pdb[MAX_PATH];
    snprintf(pdb, sizeof pdb, "%s", exe_path);
    char *dot = strrchr(pdb, '.');
    if (dot) strcpy(dot, ".pdb");
    snprintf(cmd, sizeof cmd, "\"%s\" /nologo /subsystem:console /stack:0x1000000 /debug:full /pdb:\"%s\" /out:\"%s\" \"%s\" \"%s\"",
             lld, pdb, exe_path, obj_path, rt);
    char out[8192];
    int code = run_capture(cmd, out, sizeof out);
    if (code != 0) {
        diag_emit(c->diags, DIAG_ERROR, 704, 0, 0, 0, "linking %s failed:\n%s", exe_path, code < 0 ? "lld-link could not be started" : out);
        return false;
    }
    return true;
}
