// A sampling profiler for one-threaded runs: starts a program, then every
// 250 us suspends its main thread, records the instruction pointer and
// resumes it. Prints "<rva> <count>" for each address seen, most first.
// bench/tools/profile.py turns them into Lane lines through the PDB.
//
//   sample <program> [args...]
#include <windows.h>
#include <psapi.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#pragma comment(lib, "psapi.lib")
#pragma comment(lib, "winmm.lib")

typedef struct { unsigned long long rva; unsigned count; } Hit;
static Hit *hits;
static size_t nhits, caphits;

static void add(unsigned long long rva) {
    for (size_t i = 0; i < nhits; i++) if (hits[i].rva == rva) { hits[i].count++; return; }
    if (nhits == caphits) { caphits = caphits ? caphits * 2 : 4096; hits = realloc(hits, caphits * sizeof *hits); }
    hits[nhits++] = (Hit){ rva, 1 };
}

static int by_count(const void *a, const void *b) { return (int)((const Hit *)b)->count - (int)((const Hit *)a)->count; }

int main(int argc, char **argv) {
    if (argc < 2) { fprintf(stderr, "usage: sample <program> [args...]\n"); return 2; }
    char cmd[4096] = "";
    for (int i = 1; i < argc; i++) {
        strcat_s(cmd, sizeof cmd, "\"");
        strcat_s(cmd, sizeof cmd, argv[i]);
        strcat_s(cmd, sizeof cmd, "\" ");
    }
    STARTUPINFOA si = { sizeof si };
    PROCESS_INFORMATION pi;
    if (!CreateProcessA(NULL, cmd, NULL, NULL, FALSE, 0, NULL, NULL, &si, &pi)) { fprintf(stderr, "cannot start %s\n", argv[1]); return 1; }
    timeBeginPeriod(1);
    unsigned long long base = 0;
    LARGE_INTEGER f, t0, t;
    QueryPerformanceFrequency(&f);
    unsigned samples = 0;
    while (WaitForSingleObject(pi.hProcess, 0) == WAIT_TIMEOUT) {
        if (!base) {
            HMODULE m;
            DWORD need;
            if (EnumProcessModules(pi.hProcess, &m, sizeof m, &need)) base = (unsigned long long)(uintptr_t)m;
        }
        if (SuspendThread(pi.hThread) != (DWORD)-1) {
            CONTEXT c = { .ContextFlags = CONTEXT_CONTROL };
            if (GetThreadContext(pi.hThread, &c) && base && c.Rip >= base) { add(c.Rip - base); samples++; }
            ResumeThread(pi.hThread);
        }
        QueryPerformanceCounter(&t0);
        do QueryPerformanceCounter(&t); while ((double)(t.QuadPart - t0.QuadPart) / (double)f.QuadPart < 250e-6);
    }
    qsort(hits, nhits, sizeof *hits, by_count);
    fprintf(stderr, "%u samples\n", samples);
    for (size_t i = 0; i < nhits; i++) printf("%llx %u\n", hits[i].rva, hits[i].count);
    return 0;
}
