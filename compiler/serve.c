// serve.c: the build coordinator. `lane serve [dir]` owns one project's builds;
// editors, the engine's editor, agents and the CLI ask it through `lane request`
// instead of each running `lane build`.
//
// - Changes are coalesced: a build starts once no change has arrived for
//   SERVE_QUIET_MS, and covers every change before it.
// - Every build has an id. A change that arrives while a build runs makes that
//   build stale: its result is dropped and a new build follows.
// - A build that succeeds becomes the working build: its outputs are copied to
//   lane-out\builds\<id>\ (lane-out\builds\current.json names it), so a running
//   game or editor never holds the files the next build writes. A failed build
//   leaves the working build as it was.
// - Results carry the diagnostics as data (lane build --diagnostics) and the
//   build's text output.
//
// Protocol: a named pipe per project folder. A client connects, writes one line
// and reads one JSON object, then the server closes the connection:
//   changed [paths]   note changes (a build follows when they settle)
//   build             ask for a build even without changes
//   wait              reply once nothing is pending or running: the latest result
//   status            reply now: what is running, the latest result, the working build
//   stop              end the server
// Windows only, like the build itself.

#define SERVE_QUIET_MS 150
#define SERVE_KEEP 4                       // working builds kept on disk
#define SERVE_IDLE_S 3600                 // exits after this long without requests (LANE_SERVE_IDLE: seconds)
#define SERVE_LOG_CAP (256u << 10)

typedef struct ServeState {
    SRWLOCK lock;
    CONDITION_VARIABLE wake;
    char proj[1024];
    char self[MAX_PATH];
    char pipe[128];
    u32 next_id;
    bool pending;          // changes or a build request not yet built
    u64 last_change;
    bool building;
    u32 building_id;
    bool touched;          // a change arrived during the running build
    u32 stale;             // builds dropped as stale
    u32 latest_id;         // the latest build that was not stale
    int latest_state;      // 0 none, 1 ok, 2 failed
    char *latest_diag;     // JSON array (malloc)
    char *latest_log;      // JSON string, escaped (malloc)
    u64 latest_ms;
    u32 latest_errors;     // error diagnostics of the latest build
    u32 working_id;
    char working_dir[1200];
    u64 last_request;
    u64 idle_ns;
} ServeState;

static ServeState S;

static void serve_pipe_name(const char *proj, char *out, size_t size) {
    u64 h = 0xcbf29ce484222325ull;
    for (const char *p = proj; *p; p++) {
        char ch = *p;
        if (ch >= 'A' && ch <= 'Z') ch = (char)(ch - 'A' + 'a');
        if (ch == '/') ch = '\\';
        h = (h ^ (u8)ch) * 0x100000001b3ull;
    }
    snprintf(out, size, "\\\\.\\pipe\\lane-build-%016llx", (unsigned long long)h);
}

// The whole file (malloc, NUL-terminated); NULL when it cannot be read.
static char *serve_read_file(const char *path, size_t cap, size_t *out_len) {
    HANDLE h = CreateFileA(path, GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_WRITE, NULL, OPEN_EXISTING, 0, NULL);
    if (h == INVALID_HANDLE_VALUE) return NULL;
    LARGE_INTEGER size;
    GetFileSizeEx(h, &size);
    size_t n = (size_t)size.QuadPart;
    size_t skip = n > cap ? n - cap : 0;   // keep the end of a long log
    if (skip) {
        LARGE_INTEGER at;
        at.QuadPart = (LONGLONG)skip;
        SetFilePointerEx(h, at, NULL, FILE_BEGIN);
    }
    char *buf = (char *)malloc(n - skip + 1);
    DWORD got = 0;
    if (buf) ReadFile(h, buf, (DWORD)(n - skip), &got, NULL);
    CloseHandle(h);
    if (!buf) return NULL;
    buf[got] = 0;
    if (out_len) *out_len = got;
    return buf;
}

// `s` as a JSON string (malloc).
static char *serve_json_string(const char *s) {
    size_t n = strlen(s);
    char *out = (char *)malloc(n * 6 + 3);
    if (!out) return NULL;
    size_t k = 0;
    out[k++] = '"';
    for (; *s; s++) {
        unsigned char ch = (unsigned char)*s;
        if (ch == '"' || ch == '\\') { out[k++] = '\\'; out[k++] = (char)ch; }
        else if (ch == '\n') { out[k++] = '\\'; out[k++] = 'n'; }
        else if (ch == '\r') continue;
        else if (ch == '\t') { out[k++] = '\\'; out[k++] = 't'; }
        else if (ch < 0x20) k += (size_t)sprintf(out + k, "\\u%04x", ch);
        else out[k++] = (char)ch;
    }
    out[k++] = '"';
    out[k] = 0;
    return out;
}

// The JSON lines of a diagnostics file as one JSON array (malloc).
static char *serve_diag_array(const char *path) {
    size_t len = 0;
    char *lines = serve_read_file(path, 64u << 20, &len);
    size_t cap = len + 8;
    char *out = (char *)malloc(cap);
    if (!out) { free(lines); return NULL; }
    size_t k = 0;
    out[k++] = '[';
    bool first = true;
    for (size_t i = 0; lines && i < len;) {
        size_t e = i;
        while (e < len && lines[e] != '\n') e++;
        if (e > i && lines[i] == '{') {
            if (!first) out[k++] = ',';
            memcpy(out + k, lines + i, e - i);
            k += e - i;
            first = false;
        }
        i = e + 1;
    }
    out[k++] = ']';
    out[k] = 0;
    free(lines);
    return out;
}

static void serve_delete_tree(const char *dir) {
    char pattern[1400];
    snprintf(pattern, sizeof pattern, "%s\\*", dir);
    WIN32_FIND_DATAA fd;
    HANDLE f = FindFirstFileA(pattern, &fd);
    if (f != INVALID_HANDLE_VALUE) {
        do {
            if (!strcmp(fd.cFileName, ".") || !strcmp(fd.cFileName, "..")) continue;
            char p[1400];
            snprintf(p, sizeof p, "%s\\%s", dir, fd.cFileName);
            if (fd.dwFileAttributes & FILE_ATTRIBUTE_DIRECTORY) serve_delete_tree(p);
            else DeleteFileA(p);
        } while (FindNextFileA(f, &fd));
        FindClose(f);
    }
    RemoveDirectoryA(dir);   // fails while a file in it is in use: kept, tried again later
}

// lane-out\<output>\ for each output folder into dst\<output>\ (files only,
// without build bookkeeping).
static bool serve_copy_outputs(const char *proj, const char *dst) {
    char out[1200], pattern[1300];
    snprintf(out, sizeof out, "%s\\lane-out", proj);
    snprintf(pattern, sizeof pattern, "%s\\*", out);
    make_dirs(dst);
    WIN32_FIND_DATAA fd;
    HANDLE f = FindFirstFileA(pattern, &fd);
    if (f == INVALID_HANDLE_VALUE) return false;
    bool ok = true;
    do {
        if (!(fd.dwFileAttributes & FILE_ATTRIBUTE_DIRECTORY) || fd.cFileName[0] == '.') continue;
        if (!_stricmp(fd.cFileName, "builds")) continue;
        char from[1400], to[1400], files[1500];
        snprintf(from, sizeof from, "%s\\%s", out, fd.cFileName);
        snprintf(to, sizeof to, "%s\\%s", dst, fd.cFileName);
        make_dirs(to);
        snprintf(files, sizeof files, "%s\\*", from);
        WIN32_FIND_DATAA g;
        HANDLE h = FindFirstFileA(files, &g);
        if (h == INVALID_HANDLE_VALUE) continue;
        do {
            if (g.dwFileAttributes & FILE_ATTRIBUTE_DIRECTORY) continue;
            const char *ext = strrchr(g.cFileName, '.');
            if (g.cFileName[0] == '.' || (ext && (!_stricmp(ext, ".obj") || !_stricmp(ext, ".pdb")))) continue;
            char a[1600], b[1600];
            snprintf(a, sizeof a, "%s\\%s", from, g.cFileName);
            snprintf(b, sizeof b, "%s\\%s", to, g.cFileName);
            if (!CopyFileA(a, b, FALSE)) ok = false;
        } while (FindNextFileA(h, &g));
        FindClose(h);
    } while (FindNextFileA(f, &fd));
    FindClose(f);
    return ok;
}

// Runs `lane build` for build `id`; its exit code.
static DWORD serve_run_build(u32 id, const char *diag_path, const char *log_path) {
    DeleteFileA(diag_path);
    SetEnvironmentVariableA("LANE_DIAGNOSTICS", diag_path);
    SECURITY_ATTRIBUTES sa = { sizeof sa, NULL, TRUE };
    HANDLE log = CreateFileA(log_path, GENERIC_WRITE, FILE_SHARE_READ, &sa, CREATE_ALWAYS, FILE_ATTRIBUTE_NORMAL, NULL);
    if (log == INVALID_HANDLE_VALUE) return 1;
    char cmd[2400];
    snprintf(cmd, sizeof cmd, "\"%s\" build \"%s\"", S.self, S.proj);
    STARTUPINFOA st;
    memset(&st, 0, sizeof st);
    st.cb = sizeof st;
    st.dwFlags = STARTF_USESTDHANDLES;
    st.hStdOutput = st.hStdError = log;
    st.hStdInput = NULL;
    PROCESS_INFORMATION pi;
    DWORD code = 1;
    if (CreateProcessA(NULL, cmd, NULL, NULL, TRUE, CREATE_NO_WINDOW, NULL, S.proj, &st, &pi)) {
        CloseHandle(pi.hThread);
        WaitForSingleObject(pi.hProcess, INFINITE);
        GetExitCodeProcess(pi.hProcess, &code);
        CloseHandle(pi.hProcess);
    }
    CloseHandle(log);
    (void)id;
    return code;
}

static void serve_write_current(void) {
    char path[1300];
    snprintf(path, sizeof path, "%s\\lane-out\\builds\\current.json", S.proj);
    char *dir = serve_json_string(S.working_dir);
    FILE *f = fopen(path, "wb");
    if (f && dir) fprintf(f, "{\"id\":%u,\"dir\":%s}\n", S.working_id, dir);
    if (f) fclose(f);
    free(dir);
}

static DWORD WINAPI serve_builder(void *arg) {
    (void)arg;
    char builds[1200];
    snprintf(builds, sizeof builds, "%s\\lane-out\\builds", S.proj);
    make_dirs(builds);
    for (;;) {
        AcquireSRWLockExclusive(&S.lock);
        for (;;) {
            u64 now = time_now_ns();
            if (!S.building && now - S.last_request > S.idle_ns) ExitProcess(0);
            if (S.pending) {
                u64 quiet = (u64)SERVE_QUIET_MS * 1000000ull;
                if (now - S.last_change >= quiet) break;
                SleepConditionVariableSRW(&S.wake, &S.lock, (DWORD)((quiet - (now - S.last_change)) / 1000000ull) + 1, 0);
            } else {
                SleepConditionVariableSRW(&S.wake, &S.lock, 1000, 0);
            }
        }
        u32 id = ++S.next_id;
        S.pending = false;
        S.building = true;
        S.building_id = id;
        S.touched = false;
        ReleaseSRWLockExclusive(&S.lock);

        char diag[1300], logp[1300];
        snprintf(diag, sizeof diag, "%s\\.diagnostics-%u", builds, id);
        snprintf(logp, sizeof logp, "%s\\.log-%u", builds, id);
        u64 t0 = time_now_ns();
        DWORD code = serve_run_build(id, diag, logp);
        u64 ms = (time_now_ns() - t0) / 1000000ull;

        AcquireSRWLockShared(&S.lock);
        bool stale = S.touched;
        ReleaseSRWLockShared(&S.lock);
        char *diags = NULL, *logj = NULL;
        char dir[1200] = "";
        bool copied = false;
        if (!stale) {
            diags = serve_diag_array(diag);
            char *text = serve_read_file(logp, SERVE_LOG_CAP, NULL);
            logj = serve_json_string(text ? text : "");
            free(text);
            if (code == 0) {
                snprintf(dir, sizeof dir, "%s\\%u", builds, id);
                copied = serve_copy_outputs(S.proj, dir);
            }
        }
        DeleteFileA(diag);
        DeleteFileA(logp);

        AcquireSRWLockExclusive(&S.lock);
        S.building = false;
        if (stale || S.touched) {
            S.stale++;   // a newer build follows (pending is set)
            free(diags);
            free(logj);
        } else {
            free(S.latest_diag);
            free(S.latest_log);
            S.latest_diag = diags;
            S.latest_log = logj;
            S.latest_id = id;
            S.latest_ms = ms;
            S.latest_errors = 0;
            for (const char *p = diags; p && (p = strstr(p, "\"severity\":\"error\"")); p++) S.latest_errors++;
            S.latest_state = code == 0 && copied ? 1 : 2;
            if (S.latest_state == 1) {
                S.working_id = id;
                snprintf(S.working_dir, sizeof S.working_dir, "%s", dir);
                serve_write_current();
            }
        }
        WakeAllConditionVariable(&S.wake);
        u32 keep_from = S.working_id > SERVE_KEEP ? S.working_id - SERVE_KEEP : 0;
        ReleaseSRWLockExclusive(&S.lock);
        // Old working builds: removed when nothing holds their files.
        for (u32 old = keep_from > 32 ? keep_from - 32 : 1; old < keep_from; old++) {
            char p[1300];
            snprintf(p, sizeof p, "%s\\%u", builds, old);
            serve_delete_tree(p);
        }
    }
}

static const char *serve_state_name(int s) { return s == 1 ? "ok" : s == 2 ? "failed" : "none"; }

// The reply to status (diagnostics false) or wait (true); caller holds the lock.
static char *serve_reply(bool full) {
    char *proj = serve_json_string(S.proj);
    char *wdir = serve_json_string(S.working_dir);
    const char *diags = full && S.latest_diag ? S.latest_diag : "[]";
    const char *log = full && S.latest_log ? S.latest_log : "\"\"";
    size_t cap = strlen(proj) + strlen(wdir) + strlen(diags) + strlen(log) + 512;
    char *out = (char *)malloc(cap);
    if (out) {
        snprintf(out, cap,
                 "{\"project\":%s,\"building\":%s,\"building_id\":%u,\"pending\":%s,\"latest\":%u,"
                 "\"state\":\"%s\",\"errors\":%u,\"ms\":%llu,\"working\":%u,\"working_dir\":%s,\"stale\":%u,"
                 "\"diagnostics\":%s,\"log\":%s}\n",
                 proj, S.building ? "true" : "false", S.building ? S.building_id : 0, S.pending ? "true" : "false",
                 S.latest_id, serve_state_name(S.latest_state), S.latest_errors, (unsigned long long)S.latest_ms, S.working_id, wdir,
                 S.stale, diags, log);
    }
    free(proj);
    free(wdir);
    return out;
}

static void serve_send(HANDLE h, const char *text) {
    DWORD wrote;
    if (text) WriteFile(h, text, (DWORD)strlen(text), &wrote, NULL);
    FlushFileBuffers(h);
}

static DWORD WINAPI serve_client(void *arg) {
    HANDLE h = (HANDLE)arg;
    char line[8192];
    DWORD n = 0, got;
    while (n < sizeof line - 1 && ReadFile(h, line + n, (DWORD)(sizeof line - 1 - n), &got, NULL) && got) {
        n += got;
        if (memchr(line, '\n', n)) break;
    }
    line[n] = 0;
    char *nlp = strchr(line, '\n');
    if (nlp) *nlp = 0;
    if (n && line[strlen(line) - 1] == '\r') line[strlen(line) - 1] = 0;

    AcquireSRWLockExclusive(&S.lock);
    S.last_request = time_now_ns();
    if (!strncmp(line, "changed", 7) || !strcmp(line, "build")) {
        S.pending = true;
        S.last_change = time_now_ns();
        if (S.building) S.touched = true;
        WakeAllConditionVariable(&S.wake);
        ReleaseSRWLockExclusive(&S.lock);
        serve_send(h, "{\"ok\":true}\n");
    } else if (!strcmp(line, "wait")) {
        while (S.pending || S.building) SleepConditionVariableSRW(&S.wake, &S.lock, INFINITE, 0);
        char *r = serve_reply(true);
        ReleaseSRWLockExclusive(&S.lock);
        serve_send(h, r);
        free(r);
    } else if (!strcmp(line, "status")) {
        char *r = serve_reply(false);
        ReleaseSRWLockExclusive(&S.lock);
        serve_send(h, r);
        free(r);
    } else if (!strcmp(line, "stop")) {
        ReleaseSRWLockExclusive(&S.lock);
        serve_send(h, "{\"ok\":true}\n");
        DisconnectNamedPipe(h);
        CloseHandle(h);
        ExitProcess(0);
    } else {
        ReleaseSRWLockExclusive(&S.lock);
        serve_send(h, "{\"error\":\"unknown request\"}\n");
    }
    DisconnectNamedPipe(h);
    CloseHandle(h);
    return 0;
}

static bool serve_project(const char *start, char *proj, size_t size) {
    char full[1024];
    if (!GetFullPathNameA(start, sizeof full, full, NULL)) return false;
    return find_project_dir(full, proj, size);
}

// lane serve [--compiler PATH] [dir]. Builds run PATH (default: this executable).
// lane request starts the server from a copy, so the server never holds the
// compiler's own file and the compiler can be rebuilt while it runs.
static int cmd_serve(int argc, char **argv) {
    InitializeSRWLock(&S.lock);
    InitializeConditionVariable(&S.wake);
    DWORD sl = GetModuleFileNameA(NULL, S.self, MAX_PATH);
    if (!sl || sl >= MAX_PATH) return 1;
    if (argc >= 2 && !strcmp(argv[0], "--compiler")) {
        snprintf(S.self, sizeof S.self, "%s", argv[1]);
        argc -= 2;
        argv += 2;
    }
    if (!serve_project(argc > 0 ? argv[0] : ".", S.proj, sizeof S.proj)) {
        fprintf(stderr, "error L%04u: no project.lane in %s or any directory above it\n", DIAG_NO_PROJECT,
                argc > 0 ? argv[0] : ".");
        return 1;
    }
    serve_pipe_name(S.proj, S.pipe, sizeof S.pipe);
    S.last_request = time_now_ns();
    const char *idle = getenv("LANE_SERVE_IDLE");
    S.idle_ns = (idle && atoi(idle) > 0 ? (u64)atoi(idle) : SERVE_IDLE_S) * 1000000000ull;
    HANDLE first = CreateNamedPipeA(S.pipe, PIPE_ACCESS_DUPLEX | FILE_FLAG_FIRST_PIPE_INSTANCE,
                                    PIPE_TYPE_BYTE | PIPE_READMODE_BYTE | PIPE_WAIT, PIPE_UNLIMITED_INSTANCES,
                                    1u << 16, 1u << 16, 0, NULL);
    if (first == INVALID_HANDLE_VALUE) {
        printf("lane serve: already serving %s\n", S.proj);
        return 0;
    }
    // Pick up the working build an earlier server left.
    char cur[1300];
    snprintf(cur, sizeof cur, "%s\\lane-out\\builds\\current.json", S.proj);
    char *text = serve_read_file(cur, 1u << 16, NULL);
    if (text) {
        const char *idp = strstr(text, "\"id\":");
        if (idp) S.working_id = S.next_id = (u32)strtoul(idp + 5, NULL, 10);
        snprintf(S.working_dir, sizeof S.working_dir, "%s\\lane-out\\builds\\%u", S.proj, S.working_id);
        free(text);
    }
    printf("lane serve: %s on %s\n", S.proj, S.pipe);
    fflush(stdout);
    HANDLE builder = CreateThread(NULL, 0, serve_builder, NULL, 0, NULL);
    if (!builder) return 1;
    HANDLE h = first;
    for (;;) {
        if (ConnectNamedPipe(h, NULL) || GetLastError() == ERROR_PIPE_CONNECTED) {
            HANDLE t = CreateThread(NULL, 0, serve_client, h, 0, NULL);
            if (t) CloseHandle(t);
            else CloseHandle(h);
        } else {
            CloseHandle(h);
        }
        h = CreateNamedPipeA(S.pipe, PIPE_ACCESS_DUPLEX, PIPE_TYPE_BYTE | PIPE_READMODE_BYTE | PIPE_WAIT,
                             PIPE_UNLIMITED_INSTANCES, 1u << 16, 1u << 16, 0, NULL);
        if (h == INVALID_HANDLE_VALUE) return 1;
    }
}

// One request, one reply (malloc), starting the server when asked to.
static char *request_send(const char *proj, const char *line, bool start) {
    char pipe[128];
    serve_pipe_name(proj, pipe, sizeof pipe);
    HANDLE h = INVALID_HANDLE_VALUE;
    for (int tries = 0; tries < 100; tries++) {
        h = CreateFileA(pipe, GENERIC_READ | GENERIC_WRITE, 0, NULL, OPEN_EXISTING, 0, NULL);
        if (h != INVALID_HANDLE_VALUE) break;
        DWORD err = GetLastError();
        if (err == ERROR_PIPE_BUSY) { WaitNamedPipeA(pipe, 2000); continue; }
        if (!start) return NULL;
        if (tries == 0) {
            // The server runs from a copy in the temp folder and builds with this compiler.
            char self[MAX_PATH], temp[MAX_PATH], copy[MAX_PATH + 64], cmd[3000];
            DWORD sl = GetModuleFileNameA(NULL, self, MAX_PATH);
            DWORD tl = GetTempPathA(MAX_PATH, temp);
            if (!sl || sl >= MAX_PATH || !tl || tl >= MAX_PATH) return NULL;
            snprintf(copy, sizeof copy, "%slane-serve-%s.exe", temp, pipe + strlen("\\\\.\\pipe\\lane-build-"));
            if (!CopyFileA(self, copy, FALSE) && GetFileAttributesA(copy) == INVALID_FILE_ATTRIBUTES) {
                snprintf(copy, sizeof copy, "%s", self);   // no copy: run this one
            }
            snprintf(cmd, sizeof cmd, "\"%s\" serve --compiler \"%s\" \"%s\"", copy, self, proj);
            STARTUPINFOA st;
            memset(&st, 0, sizeof st);
            st.cb = sizeof st;
            PROCESS_INFORMATION pi;
            // Out of the caller's job where it may (an editor's build job would end it with the build).
            DWORD flags = DETACHED_PROCESS | CREATE_NEW_PROCESS_GROUP;
            if (!CreateProcessA(NULL, cmd, NULL, NULL, FALSE, flags | CREATE_BREAKAWAY_FROM_JOB, NULL, temp, &st, &pi)
                && !CreateProcessA(NULL, cmd, NULL, NULL, FALSE, flags, NULL, temp, &st, &pi)) {
                return NULL;
            }
            CloseHandle(pi.hThread);
            CloseHandle(pi.hProcess);
        }
        Sleep(50);
    }
    if (h == INVALID_HANDLE_VALUE) return NULL;
    DWORD wrote;
    WriteFile(h, line, (DWORD)strlen(line), &wrote, NULL);
    WriteFile(h, "\n", 1, &wrote, NULL);
    size_t cap = 1u << 16, n = 0;
    char *buf = (char *)malloc(cap);
    DWORD got;
    while (buf && ReadFile(h, buf + n, (DWORD)(cap - n - 1), &got, NULL) && got) {
        n += got;
        if (n + 1 == cap) {
            cap *= 2;
            char *grown = (char *)realloc(buf, cap);
            if (!grown) break;
            buf = grown;
        }
    }
    CloseHandle(h);
    if (buf) buf[n] = 0;
    return buf;
}

// The value of string field `key` in a flat reply, unescaped (malloc), or NULL.
static char *request_string(const char *json, const char *key) {
    char pat[64];
    snprintf(pat, sizeof pat, "\"%s\":\"", key);
    const char *p = strstr(json, pat);
    if (!p) return NULL;
    p += strlen(pat);
    char *out = (char *)malloc(strlen(p) + 1);
    if (!out) return NULL;
    size_t k = 0;
    for (; *p && *p != '"'; p++) {
        if (*p == '\\' && p[1]) {
            p++;
            if (*p == 'n') out[k++] = '\n';
            else if (*p == 't') out[k++] = '\t';
            else if (*p == 'u' && p[1] && p[2] && p[3] && p[4]) {
                char hex[5] = { p[1], p[2], p[3], p[4], 0 };
                out[k++] = (char)strtoul(hex, NULL, 16);
                p += 4;
            }
            else out[k++] = *p;
        } else {
            out[k++] = *p;
        }
    }
    out[k] = 0;
    return out;
}

// lane request [--json] [dir] build | changed [files] | wait | status | stop
static int cmd_request(int argc, char **argv) {
    bool json = false;
    const char *dir = ".";
    int a = 0;
    for (; a < argc; a++) {
        if (!strcmp(argv[a], "--json")) json = true;
        else break;
    }
    static const char *ops[] = { "build", "changed", "wait", "status", "stop" };
    bool is_op = false;
    for (int k = 0; a < argc && k < 5; k++) is_op = is_op || !strcmp(argv[a], ops[k]);
    if (a < argc && !is_op) dir = argv[a++];
    if (a >= argc) {
        fprintf(stderr, "usage: lane request [--json] [dir] build | changed [files] | wait | status | stop\n");
        return 2;
    }
    const char *op = argv[a++];
    char proj[1024];
    if (!serve_project(dir, proj, sizeof proj)) {
        fprintf(stderr, "error L%04u: no project.lane in %s or any directory above it\n", DIAG_NO_PROJECT, dir);
        return 1;
    }
    bool start = strcmp(op, "stop") != 0;
    char line[8192];
    int n = snprintf(line, sizeof line, "%s", op);
    for (; a < argc && n < (int)sizeof line - 2; a++) n += snprintf(line + n, sizeof line - (size_t)n, " %s", argv[a]);
    char *reply = request_send(proj, line, start);
    if (!reply) {
        if (!start) { printf("lane request: no server\n"); return 0; }
        fprintf(stderr, "error: could not reach or start the build coordinator\n");
        return 1;
    }
    // build: ask, then wait for the result like lane build would print it.
    if (!strcmp(op, "build")) {
        free(reply);
        reply = request_send(proj, "wait", true);
        if (!reply) { fprintf(stderr, "error: the build coordinator went away\n"); return 1; }
    }
    int rc = 0;
    if (json || (strcmp(op, "build") && strcmp(op, "wait"))) {
        fputs(reply, stdout);
    } else {
        char *log = request_string(reply, "log");
        char *state = request_string(reply, "state");
        if (log) fputs(log, stdout);
        rc = state && !strcmp(state, "ok") ? 0 : 1;
        char *wdir = request_string(reply, "working_dir");
        if (rc == 0 && wdir) printf("working build: %s\n", wdir);
        free(log);
        free(state);
        free(wdir);
    }
    if (json && (!strcmp(op, "build") || !strcmp(op, "wait"))) rc = strstr(reply, "\"state\":\"ok\"") ? 0 : 1;
    free(reply);
    return rc;
}
