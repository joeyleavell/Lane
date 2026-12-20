// diag.c: structured diagnostics.
// Every diagnostic has a stable code (spec section 14). They are collected
// first and printed at the end, as text or as JSON (--json).

typedef enum DiagSeverity { DIAG_ERROR, DIAG_WARNING, DIAG_NOTE } DiagSeverity;

typedef struct Diag {
    DiagSeverity severity;
    u16          code;       // printed as L%04u
    u32          file;       // index into Diags.files
    u32          offset;     // byte offset of the primary span
    u32          length;
    const char  *message;    // arena-owned
} Diag;

typedef struct SourceFile {
    const char *path;
    Str         text;
} SourceFile;

typedef struct Diags {
    Arena      *arena;
    Diag       *items;
    u32         count, capacity;
    SourceFile *files;
    u32         file_count, file_capacity;
    u32         error_count;
} Diags;

static u32 diags_add_file(Diags *d, const char *path, Str text) {
    if (d->file_count == d->file_capacity) {
        u32 cap = d->file_capacity ? d->file_capacity * 2 : 64;
        SourceFile *n = arena_array(d->arena, SourceFile, cap);
        if (d->file_count) memcpy(n, d->files, sizeof(SourceFile) * d->file_count);
        d->files = n;
        d->file_capacity = cap;
    }
    d->files[d->file_count] = (SourceFile){ path, text };
    return d->file_count++;
}

static void diag_emitv(Diags *d, DiagSeverity sev, u16 code, u32 file, u32 offset, u32 length,
                       const char *fmt, va_list args) {
    if (d->count == d->capacity) {
        u32 cap = d->capacity ? d->capacity * 2 : 64;
        Diag *n = arena_array(d->arena, Diag, cap);
        if (d->count) memcpy(n, d->items, sizeof(Diag) * d->count);
        d->items = n;
        d->capacity = cap;
    }
    char buf[512];
    int n = vsnprintf(buf, sizeof buf, fmt, args);
    if (n < 0) n = 0;
    if (n >= (int)sizeof buf) n = (int)sizeof buf - 1;
    char *msg = arena_array(d->arena, char, n + 1);
    memcpy(msg, buf, (size_t)n);

    d->items[d->count++] = (Diag){ sev, code, file, offset, length, msg };
    if (sev == DIAG_ERROR) d->error_count++;
}

static void diag_emit(Diags *d, DiagSeverity sev, u16 code, u32 file, u32 offset, u32 length,
                      const char *fmt, ...) {
    va_list args;
    va_start(args, fmt);
    diag_emitv(d, sev, code, file, offset, length, fmt, args);
    va_end(args);
}

// Line and column are computed only when printing, so the lexer never tracks them.
static void offset_to_line_col(Str text, u32 offset, u32 *line, u32 *col) {
    u32 l = 1, c = 1;
    for (u32 i = 0; i < offset && i < (u32)text.len; i++) {
        if (text.ptr[i] == '\n') { l++; c = 1; } else { c++; }
    }
    *line = l;
    *col = c;
}

static const char *severity_name(DiagSeverity s) {
    return s == DIAG_ERROR ? "error" : s == DIAG_WARNING ? "warning" : "note";
}

static void json_write_string(FILE *f, const char *s) {
    fputc('"', f);
    for (; *s; s++) {
        unsigned char ch = (unsigned char)*s;
        if (ch == '"' || ch == '\\') { fputc('\\', f); fputc(ch, f); }
        else if (ch == '\n') fputs("\\n", f);
        else if (ch < 0x20) fprintf(f, "\\u%04x", ch);
        else fputc(ch, f);
    }
    fputc('"', f);
}

// Source order: by file, then offset. Ties keep the order they were reported in.
static void diags_sort(Diags *d) {
    for (u32 i = 1; i < d->count; i++) {
        Diag g = d->items[i];
        u32 j = i;
        while (j > 0 && (d->items[j - 1].file > g.file ||
                         (d->items[j - 1].file == g.file && d->items[j - 1].offset > g.offset))) {
            d->items[j] = d->items[j - 1];
            j--;
        }
        d->items[j] = g;
    }
}

// With LANE_DIAGNOSTICS set (lane build --diagnostics, lane serve), every
// printed diagnostic is also appended to that file as one JSON object per line,
// with an absolute path. Each line is one append, so the parallel child builds
// of one lane build can share the file.
static void diags_append_ndjson(Diags *d) {
    const char *dst = getenv("LANE_DIAGNOSTICS");
    if (!dst || !*dst || !d->count) return;
    HANDLE h = CreateFileA(dst, FILE_APPEND_DATA, FILE_SHARE_READ | FILE_SHARE_WRITE, NULL, OPEN_ALWAYS,
                           FILE_ATTRIBUTE_NORMAL, NULL);
    if (h == INVALID_HANDLE_VALUE) return;
    for (u32 i = 0; i < d->count; i++) {
        Diag *g = &d->items[i];
        SourceFile *src = &d->files[g->file];
        u32 line, col;
        offset_to_line_col(src->text, g->offset, &line, &col);
        char full[1024];
        if (!GetFullPathNameA(src->path, sizeof full, full, NULL)) snprintf(full, sizeof full, "%s", src->path);
        char buf[4096];
        int n = snprintf(buf, sizeof buf, "{\"severity\":\"%s\",\"code\":\"L%04u\",\"file\":\"",
                         severity_name(g->severity), g->code);
        for (const char *p = full; *p && n < (int)sizeof buf - 8; p++) {
            if (*p == '\\' || *p == '"') buf[n++] = '\\';
            buf[n++] = *p;
        }
        n += snprintf(buf + n, sizeof buf - (size_t)n, "\",\"line\":%u,\"col\":%u,\"length\":%u,\"message\":\"",
                      line, col, g->length);
        for (const char *p = g->message; *p && n < (int)sizeof buf - 8; p++) {
            unsigned char ch = (unsigned char)*p;
            if (ch == '"' || ch == '\\') { buf[n++] = '\\'; buf[n++] = (char)ch; }
            else if (ch == '\n') { buf[n++] = '\\'; buf[n++] = 'n'; }
            else if (ch >= 0x20) buf[n++] = (char)ch;
        }
        n += snprintf(buf + n, sizeof buf - (size_t)n, "\"}\n");
        DWORD wrote;
        WriteFile(h, buf, (DWORD)n, &wrote, NULL);
    }
    CloseHandle(h);
}

static void diags_print(Diags *d, bool json) {
    FILE *f = json ? stdout : stderr;
    diags_sort(d);
    diags_append_ndjson(d);
    if (json) fputs("[", f);
    for (u32 i = 0; i < d->count; i++) {
        Diag *g = &d->items[i];
        SourceFile *src = &d->files[g->file];
        u32 line, col;
        offset_to_line_col(src->text, g->offset, &line, &col);
        if (json) {
            fprintf(f, "%s\n  {\"severity\":\"%s\",\"code\":\"L%04u\",\"file\":",
                    i ? "," : "", severity_name(g->severity), g->code);
            json_write_string(f, src->path);
            fprintf(f, ",\"line\":%u,\"col\":%u,\"offset\":%u,\"length\":%u,\"message\":",
                    line, col, g->offset, g->length);
            json_write_string(f, g->message);
            fputs("}", f);
        } else {
            fprintf(f, "%s:%u:%u: %s L%04u: %s\n", src->path, line, col,
                    severity_name(g->severity), g->code, g->message);
        }
    }
    if (json) fputs("\n]\n", f);
}
