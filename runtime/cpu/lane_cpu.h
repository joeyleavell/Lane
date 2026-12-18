// lane_cpu.h: what native Lane code (from the x86 backend) and the CPU
// runtime share. The compiler includes this too: its JIT (`lane test
// --native`) and the executables `lane build` links use the same layout.
//
// Every Lane function compiled to x86-64 has the signature of LaneFn:
//   args  the parameters, in the backend's slot layout
//   ret   where the result goes (NULL for none)
//   ctx   the dispatch context below
//   mask  the entry mask: LANE_CPU_LANES u32s, 0 or ~0 (SPMD code)

#ifndef LANE_CPU_H
#define LANE_CPU_H

#include <stdint.h>

enum { LANE_CPU_LANES = 8 };   // AVX2

enum {
    LANE_FAIL_BOUNDS = 1,
    LANE_FAIL_UNREACHABLE = 2,
    LANE_FAIL_EXPECT = 3,
    LANE_FAIL_CRASH = 4,
};

typedef struct LaneCtx {
    uint32_t    global_id[3][LANE_CPU_LANES];
    uint32_t    local_id[3][LANE_CPU_LANES];
    uint32_t    group_id[3];
    uint32_t    group_count[3];
    uint32_t    subgroup;
    uint32_t    failed;           // a LANE_FAIL_ kind, or 0
    uint32_t    fail_fn, fail_node, fail_lane;
    uint64_t    fail_a, fail_b;   // bounds: the index and the length
    uint8_t    *shared;           // group_shared memory of the workgroup
    uint32_t    csr_ftz;          // MXCSR for f32 code: FTZ and DAZ
    uint32_t    csr_default;      // MXCSR for f64 code
    const char *fail_where;       // executables: "file:line:col: what failed"
    // A kernel call runs gangs subgroup .. gang_end - 1 of its workgroup (one
    // when gang_end <= subgroup + 1): between gangs it loads the next gang's
    // local ids and mask from these tables, and adds group_base for global_id.
    uint32_t    gang_end;
    uint32_t    group_base[3];    // group_id * the group size, per dimension
    const uint32_t *gang_local;   // [gang][3][LANE_CPU_LANES]
    const uint32_t *gang_mask;    // [gang][LANE_CPU_LANES]
    // Kernels with one-dimensional workgroups of whole gangs: after its last
    // gang the call goes on to workgroup group_id[0] + 1, up to group_end - 1
    // (0: this one only), with no barrier or shared memory between them.
    uint32_t    group_end;
} LaneCtx;

typedef void (*LaneFn)(uint8_t *args, uint8_t *ret, LaneCtx *ctx, uint8_t *mask);

// What native code passes to lane_dispatch for cpu.dispatch.
typedef struct LaneDispatch {
    LaneFn   fn;
    uint8_t *args;             // the kernel's arguments, in slot layout
    uint32_t count[3];         // grid points per dimension
    uint32_t group[3];         // the kernel's workgroup size
    uint32_t shared_size;      // bytes of group_shared memory
    uint32_t barrier;          // whether the kernel calls group_barrier
    void    *pool;             // the cpu.Pool's handle (NULL: the last pool created)
} LaneDispatch;

// Bit operations (nh_bitop's op).
enum { LANE_BITOP_REVERSE = 1, LANE_BITOP_BYTE_SWAP = 2, LANE_BITOP_ROTL = 3, LANE_BITOP_ROTR = 4 };

#endif
