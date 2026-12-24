// main.c: the Lane bootstrap compiler, built as a single translation unit.
//
// Every .c file is included here exactly once, in dependency order. This
// keeps a full rebuild of the compiler to one compiler invocation (about a
// second) and needs no build system beyond build.bat.

#include "base.h"
#include "base.c"
#include "diag.c"
#include "prof.c"
#define LANE_HELPER static
#include "../runtime/cpu/lane_os.h"
#include "lex.c"
#include "ast.c"
#include "parse.c"
#include "types.c"
#include "check.c"
#include "prefetch.c"
#include "check_expr.c"
#include "fstring.c"
#include "meta.c"
#include "threads.c"
#include "check_stmt.c"
#include "ir.c"
#include "lower.c"
#include "interp.c"
#include "comptime.c"
#include "explain.c"
#include "simt.c"
#include "spirv.c"
#include "spirv_gen.c"
#include "../runtime/gpu/lane_gpu.h"
#ifdef LANE_HAVE_VULKAN
#include "../runtime/gpu/lane_gpu.c"
#else
#include "gpu_stub.c"
#endif
#include "gpu_run.c"
#include "../runtime/cpu/lane_cpu.h"
#include "../runtime/cpu/lane_cpu_helpers.h"
#include "x86.c"
#include "native.c"
#include "native_gen.c"
#include "native_inline.c"
#include "native2.c"
#include "native_mem.c"
#include "native_run.c"
#include "native_par.c"
#include "native_exe.c"
#include "llvm.c"
#include "fmt.c"
#include "driver.c"
