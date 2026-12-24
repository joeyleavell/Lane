// native2.c: the second x86 backend (spec/x86-backend.md).
//
// IR function -> instruction selection -> MIR on virtual registers ->
// liveness, linear scan, spills -> machine code through x86.c.
//
// ng_function tries this first (nx_function); a function that uses an
// operation not covered yet goes through the first backend (native.c,
// native_gen.c), which shares the calling convention, frame slots, failure
// exits and unwind records.

enum { RC_GP, RC_Y };
enum { VR_NONE = 0, VR_RSP = 1, VR_FIRST = 2 };

typedef struct MMem {
    u32 base, index;   // virtual registers (VR_RSP: the frame)
    u8  scale;
    i32 disp;
} MMem;

typedef enum MKind {
    M_NOP,
    // GP (64-bit registers)
    M_MOV, M_MOVI, M_ALU, M_ALUI, M_IMUL, M_SHIFTI, M_NORM, M_SETCC, M_SETCCI, M_CMOV, M_LEA, M_LOAD, M_STORE,
    M_DIVU, M_SYM,
    // Y (ymm registers)
    M_VOP, M_VBLEND, M_VCONST, M_VBCAST, M_VMOV, M_VLOAD, M_VSTORE, M_VMOVMSK, M_VTOGP, M_SLOAD, M_SSTORE,
    // expansions
    M_CLOAD, M_CSTORE, M_GATHER, M_SCATTER, M_BOUNDS, M_EXPECT, M_FAIL, M_VUDIV, M_VCMPWIDE, M_LANEIDS, M_MASKANY,
    M_U2F, M_ZEXTQ, M_CALL, M_CVTI2F, M_VMINMAX, M_VF2I, M_MINMAXI, M_ABSI, M_AOS, M_VSHIFTI, M_PACKQ, M_HI128, M_JOIN128, M_CALLX, M_VADDRS, M_VSHIFTQ, M_GLOBAL, M_BITS, M_MATHCALL, M_CVTT2SI, M_SHIFTV, M_U64F, M_BITCNT, M_F2I64, M_DIVS, M_F2I64V, M_ILANES, M_PREFIX, M_DISPATCH, M_DYN, M_TEX, M_BARRIER, M_LDIV, M_LDIVS, M_STEPQR, M_FMA, M_ATOMIC, M_COPY, M_FILL,
    // control
    M_JMP, M_BR, M_EXIT, M_LATCH, M_BOUNDS_FAST, M_BRMASK,
} MKind;

enum { A_ADD = 0, A_OR = 1, A_AND = 4, A_SUB = 5, A_XOR = 6 };   // x86's ALU numbers

typedef struct MInst {
    u16 op;
    u8  sub, w;            // op-specific (ALU op, condition, shift kind); 64-bit or qword form
    u8  map, pp, opc;      // M_VOP: the VEX instruction
    u8  imm8, has_imm8;
    u8  nu, nt, has_m;
    u8  csr;               // the MXCSR its floating point needs: 0 any, 1 default (f64), 2 flush-to-zero (f32)
    u8  l0;                // contiguous access or bounds check: the index operand is lane 0's, in a GPR
    u8  n32;               // a general register operation in its 32-bit form (the result zero-extended)
    u32 d, d2;             // results
    u32 u[5];              // operands
    u32 t[5];              // temporaries (registers for the expansion's own use)
    MMem m;
    i64 imm;
    u32 node;              // the IR node: lines and failure reports
    u32 aux, aux2;
    u32 tgt[2];            // MIR blocks (branches)
} MInst;

typedef struct MBlock {
    MInst *ins;
    u32    n, cap;
    u32    succ[2], nsucc;
    u32    label;
    u8     cold;    // laid out after every hot block
    u8     slow;    // rare/fallback path: laid out after hot loop, discounted in RA
} MBlock;

typedef struct N2 {
    NGen    *G;
    u32      emitted;       // machine instructions made so far (LANE_MIR_HIST)
    IrFunc  *f;
    u32      fi;
    bool     kernel, entry;
    const char *why;        // the first operation not covered
    bool     told;   // its error is reported (not only `why`)
    // virtual registers
    u8      *vclass;
    u32      nvreg, vcap;
    // IR values -> parts (virtual registers per leaf; varying 8-byte leaves: two)
    u32    **pv;            // per IR value (NULL: not selected)
    u32     *uses;          // per IR value: uses
    u8      *folded;        // per IR value: an elem_addr folded into its accesses
    // blocks
    MBlock  *b;
    u32      nb, bcap;
    u32      cur;
    u32     *mb_of_ir;      // IR block -> MIR block
    u32      latch, top, entry_b;
    bool     entry_ok;      // the entry block exists (constants go there)
    u32     *hoisted;       // per IR value: its eight-lane broadcast, made once in the entry block
    u32      call_area, ret_area, call_size, ret_size;
    u8       csr_mode;      // stamped on instructions selected now
    IrValue  sel_v, why_v;  // the IR instruction being selected; the one refused (for the trace)
    u32      ext_area, ext_size, alloca_area, alloca_size;
    u32      aos_area, aos_size;   // elements accessed lane by lane: each leaf's lanes, one after another
    u32      dyn_area, dyn_size;   // extract_dyn / insert_dyn: the aggregate, then one element
    u32      tex_area, tex_size;   // texture access: each operand's lanes, and the helper's block
    u32      home_area, home_size; // --debug: every value a named local takes, kept (slot layout)
    u32     *home;                 // per IR value: its frame offset there, or 0
    struct N2Mem *mem;             // large values in memory (native_mem.c; NULL: the function has none) ...
    u32      mem_area, mem_size;   // ... and their storage
    u32     *ir_mb, *ir_n;         // per IR value: the MIR block its code ended in, and that block's length then
    u32     *lane0;                // per linear varying index: lane 0's value in a GPR (lane k's is it + k)
    MInst  **remat;                // per vreg: its constant's instruction, when one defines it and nothing else
    MInst  **vconst;               // per vreg: the vector constant defining it, if one does (and nothing else)
    u32     *sg, *sg_first, *sg_n; // per vreg: where it is live, as [start, end] position pairs (lo..hi with holes)
    u32     *hot_len;              // per vreg: live length in non-cold, non-slow blocks
    float   *bw;                   // per MIR block: 10 to the loops around it
    u32     *idom;                 // per MIR block: its immediate dominator (UINT32_MAX: unreachable)
    u32     *pcount, *preds;       // per MIR block: predecessors preds[pcount[b] .. pcount[b + 1])
    u32     *loops;                // per MIR block: the natural loops it is in (n2_loops) ...
    float   *lw;                   // ... and its weight from them (10 a loop, or a small constant trip count)
    u32     *mb_first, *mi_end;    // after emission: each block's first instruction (layout order), each one's code end
    u32      spill_at;             // the spill area's frame offset
    u32     *alloca_off;    // per IR value (alloca): frame offset
    bool     uses_f64;
    u32     *lay;           // the order blocks are laid out in (hot), then the cold ones
    u32      nlay, laycap;
    u32     *order, norder; // the blocks in layout order: hot, then cold
    u32      argp, ctxp, maskp, retp, entry_mask;   // virtual registers
    // allocation
    u32     *lo, *hi;
    i8      *phys;          // per virtual register: register, -1 spilled
    float   *weight;        // per virtual register: uses and definitions, 10x per loop level
    i32     *spill;         // frame offset of a spilled register
    u32      spill_size;
    u32      y_pool;        // allocatable ymm registers (0 .. y_pool - 1); y_pool .. 15 hold spills
} N2;

static u32 n2_vreg(N2 *N, int cls) {
    if (N->nvreg == N->vcap) {
        u32 cap = N->vcap * 2;
        u8 *c = arena_array(N->G->arena, u8, cap);
        memcpy(c, N->vclass, N->vcap);
        N->vclass = c;
        N->vcap = cap;
    }
    N->vclass[N->nvreg] = (u8)cls;
    return N->nvreg++;
}

static bool n2_no(N2 *N, const char *why) { if (!N->why) { N->why = why; N->why_v = N->sel_v; } return false; }

static u32 n2_block(N2 *N) {
    if (N->nb == N->bcap) {
        u32 cap = N->bcap ? N->bcap * 2 : 16;
        MBlock *nbk = arena_array(N->G->arena, MBlock, cap);
        if (N->nb) memcpy(nbk, N->b, sizeof(MBlock) * N->nb);
        N->b = nbk;
        N->bcap = cap;
    }
    memset(&N->b[N->nb], 0, sizeof(MBlock));
    return N->nb++;
}

// Block layout: a block made while selecting goes right after the current one
// (cold blocks go last).
static void n2_lay_after(N2 *N, u32 b, u32 after) {
    if (N->nlay == N->laycap) {
        u32 cap = N->laycap ? N->laycap * 2 : 32;
        u32 *l = arena_array(N->G->arena, u32, cap);
        if (N->nlay) memcpy(l, N->lay, sizeof(u32) * N->nlay);
        N->lay = l;
        N->laycap = cap;
    }
    u32 at = N->nlay;
    if (after != UINT32_MAX) for (u32 i = 0; i < N->nlay; i++) if (N->lay[i] == after) { at = i + 1; break; }
    memmove(&N->lay[at + 1], &N->lay[at], sizeof(u32) * (N->nlay - at));
    N->lay[at] = b;
    N->nlay++;
}

static void n2_jump(N2 *N, u32 to);
static u32 n2_y_const64(N2 *N, u64 bits);
static void n2_u2d(N2 *N, u32 y, u32 out[2]);
static u32 n2_lane0_of(N2 *N, IrValue x);
static u32 n2_iminmax(N2 *N, u32 a, u32 b, bool is_max, bool sg);
static void n2_call_lanes(N2 *N, bool varying, bool dbl, u32 args[][2], u32 nargs, const void *fn, u32 out[2]);
static void n2_leaf_regs(N2 *N, IrValue o, u32 idx, bool varying, u32 out[2]);
static u32 n2_fma3(N2 *N, u32 x, u32 y, u32 z, bool dbl, bool scalar);
enum { IL_POPCNT, IL_CLZ, IL_CTZ, IL_DIVU, IL_REMU, IL_DIVS, IL_REMS, IL_BITOP, IL_MIN, IL_MAX, IL_ABS, IL_CLAMP, IL_SATC, IL_I2F };   // M_ILANES
typedef struct N2Sat { i64 lo; u64 hi; u8 ssg, tsg, tbits; } N2Sat;
static void n2_int_lanes(N2 *N, u8 op, u32 code, IrValue *ops, u32 *lis, u32 nargs, NLeaf *sl, NLeaf *rl, u32 *out);
static MInst *n2_emit(N2 *N, u16 op) {
    MBlock *bl = &N->b[N->cur];
    if (bl->n == bl->cap) {
        u32 cap = bl->cap ? bl->cap * 2 : 32;
        MInst *ni = arena_array(N->G->arena, MInst, cap);
        if (bl->n) memcpy(ni, bl->ins, sizeof(MInst) * bl->n);
        bl->ins = ni;
        bl->cap = cap;
    }
    MInst *i = &bl->ins[bl->n++];
    memset(i, 0, sizeof *i);
    i->op = op;
    i->csr = N->csr_mode;
    N->emitted++;
    return i;
}

// ---------------------------------------------------------------------------
// Parts: how an IR value lives in virtual registers.

static bool n2_leaf_ok(NLeaf *l) {
    if (l->kind == LF_BOOL) return true;
    if (l->kind == LF_FLOAT) return l->bits == 32 || l->bits == 64;
    return true;   // 33..63 bits are held in qwords, re-normalized where they can leave their width
}

static bool n2_type_ok(N2 *N, TypeId t) {
    NLeaves *ls = leaves(N->G, t);
    if (!ls->ok) return false;
    for (u32 i = 0; i < ls->n; i++) if (!n2_leaf_ok(&ls->l[i])) return false;
    return true;
}

static u32 n2_nparts(N2 *N, TypeId t, bool varying) {
    NLeaves *ls = leaves(N->G, t);
    u32 n = 0;
    for (u32 i = 0; i < ls->n; i++) n += varying && ls->l[i].size == 8 ? 2 : 1;
    return n;
}

// The parts of leaf `li` start at this index.
static u32 n2_leaf_part(N2 *N, TypeId t, bool varying, u32 li) {
    NLeaves *ls = leaves(N->G, t);
    u32 n = 0;
    for (u32 i = 0; i < li && i < ls->n; i++) n += varying && ls->l[i].size == 8 ? 2 : 1;
    return n;
}

static int n2_leaf_class(NLeaf *l, bool varying) { return varying || l->kind == LF_FLOAT ? RC_Y : RC_GP; }

static u32 *n2_parts_new(N2 *N, IrValue v, u32 count) {
    u32 *p = arena_array(N->G->arena, u32, count + 1);
    N->pv[v] = p;
    return p;
}

// Large uniform aggregates, held in memory (native_mem.c).
static bool n2_in_mem(N2 *N, IrValue v);
static bool n2_big_value(N2 *N, IrValue v);
static u32 n2_mem_leaf(N2 *N, IrValue v, u32 li);
static u32 *n2_mem_parts(N2 *N, IrValue v);
static u32 n2_mem_addr(N2 *N, IrValue v);
static void n2_mem_put(N2 *N, IrValue v, u32 base, i32 off);
static MMem n2_mem_loc(N2 *N, IrValue v);
static void n2_mem_move(N2 *N, MMem d, MMem s, u32 size);
static int n2_mem_inst(N2 *N, IrValue v, IrInst *in);
static void n2_mem_result(N2 *N, IrValue v);
static void n2_mem_phi_copies(N2 *N, u32 ir_pred, u32 ir_succ);
static void n2_mem_plan(N2 *N, const u32 *order, u32 norder);
static void n2_x_copy(X86 *x, XMem d, XMem s, u32 n, bool overlap);
static void n2_x_fill(X86 *x, XMem d, u32 n, int y);

// (A value in memory: its leaves loaded here, at every call.)
static u32 *n2_parts(N2 *N, IrValue v) { return !N->pv[v] && n2_in_mem(N, v) ? n2_mem_parts(N, v) : N->pv[v]; }

// New virtual registers for every part of v.
static u32 *n2_def(N2 *N, IrValue v) {
    IrInst *in = &N->f->insts[v];
    NLeaves *ls = leaves(N->G, in->type);
    u32 *p = n2_parts_new(N, v, n2_nparts(N, in->type, in->varying));
    u32 k = 0;
    for (u32 i = 0; i < ls->n; i++) {
        int cls = n2_leaf_class(&ls->l[i], in->varying);
        p[k++] = n2_vreg(N, cls);
        if (in->varying && ls->l[i].size == 8) p[k++] = n2_vreg(N, cls);
    }
    return p;
}

static bool vy2(N2 *N, IrValue v) { return N->f->insts[v].varying; }
static TypeId vt2(N2 *N, IrValue v) { return N->f->insts[v].type; }
static NLeaf *lf2(N2 *N, IrValue v, u32 li) { return &leaves(N->G, vt2(N, v))->l[li]; }

// ---------------------------------------------------------------------------
// Selection helpers

static u32 n2_gp_mov(N2 *N, u32 src) { u32 d = n2_vreg(N, RC_GP); MInst *i = n2_emit(N, M_MOV); i->d = d; i->u[0] = src; i->nu = 1; return d; }

static u32 n2_gp_imm(N2 *N, i64 v) { u32 d = n2_vreg(N, RC_GP); MInst *i = n2_emit(N, M_MOVI); i->d = d; i->imm = v; return d; }

static u32 n2_gp_load(N2 *N, u32 base, i32 disp, u8 size, bool sg) {
    u32 d = n2_vreg(N, RC_GP);
    MInst *i = n2_emit(N, M_LOAD);
    i->d = d;
    i->has_m = 1;
    i->m = (MMem){ base, 0, 1, disp };
    i->aux = size;
    i->sub = sg;
    return d;
}

static void n2_gp_store(N2 *N, u32 base, i32 disp, u32 v, u8 size) {
    MInst *i = n2_emit(N, M_STORE);
    i->u[0] = v;
    i->nu = 1;
    i->has_m = 1;
    i->m = (MMem){ base, 0, 1, disp };
    i->aux = size;
}

static u32 n2_y_load(N2 *N, u32 base, i32 disp) {
    u32 d = n2_vreg(N, RC_Y);
    MInst *i = n2_emit(N, M_VLOAD);
    i->d = d;
    i->has_m = 1;
    i->m = (MMem){ base, 0, 1, disp };
    return d;
}

static void n2_y_store(N2 *N, u32 base, i32 disp, u32 v) {
    MInst *i = n2_emit(N, M_VSTORE);
    i->u[0] = v;
    i->nu = 1;
    i->has_m = 1;
    i->m = (MMem){ base, 0, 1, disp };
}

// Constants are made in the entry block (value numbering then keeps one of
// each; one the allocator spills is made again where it is used).
static u32 n2_y_const(N2 *N, u32 bits, bool q) {
    u32 d = n2_vreg(N, RC_Y);
    u32 saved = N->cur;
    if (N->entry_ok) N->cur = N->entry_b;
    MInst *i = n2_emit(N, M_VCONST);
    i->d = d;
    i->imm = q ? (i64)bits | (i64)((u64)bits << 32) : (i64)bits;
    i->w = q;
    N->cur = saved;
    return d;
}

// d = a op b (VEX three-operand). b may be 0 for one-operand forms.
static u32 n2_y_op(N2 *N, int map, int pp, u8 opc, bool w, u32 a, u32 b) {
    u32 d = n2_vreg(N, RC_Y);
    MInst *i = n2_emit(N, M_VOP);
    i->d = d;
    i->map = (u8)map; i->pp = (u8)pp; i->opc = opc; i->w = w;
    if (a) i->u[i->nu++] = a;
    if (b) i->u[i->nu++] = b;
    i->aux = a ? 0 : 1;   // 1: no first source (vvvv unused)
    return d;
}

static u32 n2_y_opi(N2 *N, int map, int pp, u8 opc, u32 a, u32 b, u8 imm) {
    u32 d = n2_y_op(N, map, pp, opc, false, a, b);
    MInst *i = &N->b[N->cur].ins[N->b[N->cur].n - 1];
    i->imm8 = imm;
    i->has_imm8 = 1;
    return d;
}

static u32 n2_y_bcast(N2 *N, u32 gp, bool q) {
    u32 d = n2_vreg(N, RC_Y);
    MInst *i = n2_emit(N, M_VBCAST);
    i->d = d;
    i->u[0] = gp;
    i->nu = 1;
    i->w = q;
    return d;
}

static u32 n2_y_blend(N2 *N, u32 mask, u32 yes, u32 no) {
    if (yes == no) return yes;
    u32 d = n2_vreg(N, RC_Y);
    MInst *i = n2_emit(N, M_VBLEND);
    i->d = d;
    i->u[0] = mask; i->u[1] = yes; i->u[2] = no;
    i->nu = 3;
    return d;
}

static u32 n2_const_bits(N2 *N, IrValue v) { return (u32)N->f->consts[N->f->insts[v].imm]; }

// A kernel's parameter selected in the entry block (in the gang prefix): what is
// made from it may go there too. A parameter after the prefix (behind a local
// array's alloca, say) is loaded in the gang loop: its broadcast in the entry
// block would read the register before the load.
static bool n2_param_at_entry(N2 *N, IrValue v) {
    return N->kernel && N->f->insts[v].op == IR_PARAM && N->ir_mb[v] == N->entry_b;
}

// Part k of v as eight lanes: varying parts as they are, uniform ones broadcast.
// Constants and a kernel's parameters are broadcast once, in the entry block.
static u32 n2_y(N2 *N, IrValue v, u32 k) {
    u32 *p = N->pv[v];
    if (!p && n2_in_mem(N, v)) {   // one leaf
        u32 r = n2_mem_leaf(N, v, k);
        return N->vclass[r] == RC_Y ? n2_y_op(N, VEX_0F38, VEX_66, 0x58, false, 0, r) : n2_y_bcast(N, r, lf2(N, v, k)->size == 8);
    }
    if (vy2(N, v)) return p[k];
    IrInst *in = &N->f->insts[v];
    NLeaves *ls = leaves(N->G, in->type);
    NLeaf *l = &ls->l[k];   // uniform: one part per leaf
    bool hoist = (in->op == IR_CONST || n2_param_at_entry(N, v)) && ls->n == 1;
    if (hoist && N->hoisted[v]) return N->hoisted[v];
    u32 saved = N->cur;
    if (hoist) N->cur = N->entry_b;
    u32 r;
    if (in->op == IR_CONST && l->size == 4) {
        u32 bits = n2_const_bits(N, v);
        if (l->kind == LF_BOOL) bits = bits ? ~0u : 0;
        r = n2_y_const(N, bits, false);
    } else if (l->kind == LF_FLOAT) {
        r = n2_y_op(N, VEX_0F38, VEX_66, 0x58, false, 0, p[k]);   // vpbroadcastd ymm, xmm
    } else {
        r = n2_y_bcast(N, p[k], l->size == 8);
    }
    N->cur = saved;
    if (hoist) N->hoisted[v] = r;
    return r;
}

// The two halves (lanes 0-3, 4-7) of an 8-byte leaf of v as qwords.
static void n2_yq(N2 *N, IrValue v, u32 k, u32 out[2]) {
    u32 *p = N->pv[v];
    if (!p && n2_in_mem(N, v)) {
        u32 r = n2_mem_leaf(N, v, k);
        out[0] = out[1] = N->vclass[r] == RC_Y ? n2_y_op(N, VEX_0F38, VEX_66, 0x59, false, 0, r) : n2_y_bcast(N, r, true);
        return;
    }
    if (vy2(N, v)) { out[0] = p[k]; out[1] = p[k + 1]; return; }
    IrInst *in = &N->f->insts[v];
    if (in->op == IR_CONST) { out[0] = out[1] = n2_y_const64(N, N->f->consts[in->imm]); return; }
    if (N->vclass[p[k]] == RC_Y) out[0] = out[1] = n2_y_op(N, VEX_0F38, VEX_66, 0x59, false, 0, p[k]);   // vpbroadcastq ymm, xmm
    else out[0] = out[1] = n2_y_bcast(N, p[k], true);
}

// Lanes 4-7 of v into the low half of a new register; two halves into one.
static u32 n2_hi128(N2 *N, u32 a) {
    u32 d = n2_vreg(N, RC_Y);
    MInst *i = n2_emit(N, M_HI128);
    i->d = d; i->u[0] = a; i->nu = 1;
    return d;
}

static u32 n2_join128(N2 *N, u32 lo, u32 hi) {
    u32 d = n2_vreg(N, RC_Y);
    MInst *i = n2_emit(N, M_JOIN128);
    i->d = d; i->u[0] = lo; i->u[1] = hi; i->nu = 2;
    return d;
}

// ---------------------------------------------------------------------------
// Instruction selection

static bool n2_slot_read(N2 *N, IrValue v, TypeId t, bool varying, u32 base, i32 off) {
    NLeaves *ls = leaves(N->G, t);
    u32 *p = n2_parts_new(N, v, n2_nparts(N, t, varying));
    u32 k = 0;
    for (u32 i = 0; i < ls->n; i++) {
        NLeaf *l = &ls->l[i];
        if (varying) {
            p[k++] = n2_y_load(N, base, off);
            if (l->size == 8) p[k++] = n2_y_load(N, base, off + 32);
            off += (i32)(l->size * NL);
        } else if (l->kind == LF_FLOAT) {
            u32 d = n2_vreg(N, RC_Y);
            MInst *in = n2_emit(N, M_SLOAD);
            in->d = d; in->has_m = 1; in->m = (MMem){ base, 0, 1, off }; in->w = l->size == 8;
            p[k++] = d;
            off += l->size;
        } else {
            p[k++] = n2_gp_load(N, base, off, l->size, l->sg || l->kind == LF_BOOL);
            off += l->size;
        }
    }
    return true;
}

static void n2_slot_write(N2 *N, IrValue v, u32 base, i32 off) {
    IrInst *in = &N->f->insts[v];
    NLeaves *ls = leaves(N->G, in->type);
    u32 *p = n2_parts(N, v);
    u32 k = 0;
    for (u32 i = 0; i < ls->n; i++) {
        NLeaf *l = &ls->l[i];
        if (in->varying) {
            n2_y_store(N, base, off, p[k++]);
            if (l->size == 8) n2_y_store(N, base, off + 32, p[k++]);
            off += (i32)(l->size * NL);
        } else if (l->kind == LF_FLOAT) {
            MInst *s = n2_emit(N, M_SSTORE);
            s->u[0] = p[k++]; s->nu = 1; s->has_m = 1; s->m = (MMem){ base, 0, 1, off }; s->w = l->size == 8;
            off += l->size;
        } else {
            n2_gp_store(N, base, off, p[k++], l->size);
            off += l->size;
        }
    }
}

// GP normalization after 64-bit arithmetic on a narrower leaf: sign- or
// zero-extended from its width.
static u32 n2_gp_norm(N2 *N, u32 v, NLeaf *l) {
    if (l->kind != LF_INT || l->bits == 64) return v;
    u32 d = n2_vreg(N, RC_GP);
    MInst *i = n2_emit(N, M_NORM);
    i->d = d; i->u[0] = v; i->nu = 1; i->sub = l->sg; i->imm8 = (u8)(64 - l->bits);
    return d;
}

// vpslld / vpsrld / vpsrad by an immediate (/6, /2, /4).
static u32 n2_vshift(N2 *N, u32 a, u8 kind, u8 count) {
    u32 d = n2_vreg(N, RC_Y);
    MInst *i = n2_emit(N, M_VSHIFTI);
    i->d = d; i->u[0] = a; i->nu = 1; i->sub = kind; i->imm8 = count;
    return d;
}

// Lanes of a narrow integer back to its width (sign- or zero-extended).
static u32 n2_ynorm(N2 *N, u32 r, NLeaf *l) {
    if (l->kind != LF_INT || l->bits >= 32) return r;
    if (l->sg) return n2_vshift(N, n2_vshift(N, r, 6, (u8)(32 - l->bits)), 4, (u8)(32 - l->bits));
    return n2_y_op(N, VEX_0F, VEX_66, 0xDB, false, r, n2_y_const(N, (1u << l->bits) - 1, false));
}

// vpsllq (/6) / vpsrlq (/2) by an immediate.
static u32 n2_vshiftq(N2 *N, u32 a, u8 sub, u8 amount) {
    u32 d = n2_vreg(N, RC_Y);
    MInst *i = n2_emit(N, M_VSHIFTQ);
    i->d = d; i->u[0] = a; i->nu = 1; i->sub = sub; i->imm8 = amount;
    return d;
}

// x >> k (arithmetic) on qwords, which AVX2 lacks: ((x ^ s) >>> k) ^ s, s the sign.
static u32 n2_sraq_v(N2 *N, u32 x, u32 k, bool var) {
    u32 sgn = n2_y_op(N, VEX_0F38, VEX_66, 0x37, false, n2_y_const(N, 0, false), x);   // vpcmpgtq 0 > x
    u32 t = n2_y_op(N, VEX_0F, VEX_66, 0xEF, false, x, sgn);
    t = var ? n2_y_op(N, VEX_0F38, VEX_66, 0x45, true, t, k) : n2_vshiftq(N, t, 2, (u8)k);
    return n2_y_op(N, VEX_0F, VEX_66, 0xEF, false, t, sgn);
}

// A narrow integer in qword lanes (33..63 bits) re-normalized.
static u32 n2_ynorm64(N2 *N, u32 r, NLeaf *l) {
    if (l->kind != LF_INT || l->bits >= 64) return r;
    if (!l->sg) return n2_y_op(N, VEX_0F, VEX_66, 0xDB, false, r, n2_y_const64(N, (1ull << l->bits) - 1));
    return n2_sraq_v(N, n2_vshiftq(N, r, 6, (u8)(64 - l->bits)), 64 - l->bits, false);
}

// Two qword halves -> eight dwords (their low halves).
static u32 n2_packq(N2 *N, u32 lo, u32 hi) {
    u32 d = n2_vreg(N, RC_Y);
    MInst *i = n2_emit(N, M_PACKQ);
    i->d = d; i->u[0] = lo; i->u[1] = hi; i->nu = 2;
    return d;
}

static u32 n2_y_const64(N2 *N, u64 bits) {   // in the entry block, as n2_y_const
    u32 d = n2_vreg(N, RC_Y);
    u32 saved = N->cur;
    if (N->entry_ok) N->cur = N->entry_b;
    MInst *i = n2_emit(N, M_VCONST);
    i->d = d;
    i->imm = (i64)bits;
    i->w = 1;
    N->cur = saved;
    return d;
}

// A bool constant: 0 false, 1 true, -1 not a constant.
static int n2_bool_const(N2 *N, IrValue v) {
    IrInst *in = &N->f->insts[v];
    if (in->op != IR_CONST || leaves(N->G, in->type)->n != 1 || lf2(N, v, 0)->kind != LF_BOOL) return -1;
    return N->f->consts[in->imm] ? 1 : 0;
}

static bool n2_binary(N2 *N, IrValue v, IrInst *in) {
    if (!n2_type_ok(N, in->type) || !n2_type_ok(N, vt2(N, in->a)) || !n2_type_ok(N, vt2(N, in->b))) return n2_no(N, "a leaf type");
    if ((in->op == IR_AND || in->op == IR_OR) && leaves(N->G, in->type)->n == 1 && lf2(N, v, 0)->kind == LF_BOOL) {
        // mask | false, mask & true (and the other way round): the mask itself
        for (int side = 0; side < 2; side++) {
            IrValue k = side ? in->a : in->b, o = side ? in->b : in->a;
            int c = n2_bool_const(N, k);
            if (c < 0 || vy2(N, o) != in->varying) continue;
            if ((in->op == IR_OR && c == 0) || (in->op == IR_AND && c == 1)) {
                u32 *d = n2_parts_new(N, v, 1);
                d[0] = n2_parts(N, o)[0];
                return true;
            }
        }
    }
    NLeaves *ls = leaves(N->G, in->type);
    if (n2_nparts(N, vt2(N, in->b), false) != ls->n && n2_nparts(N, vt2(N, in->b), false) != 1) return n2_no(N, "mixed operand shapes");
    u32 *d = n2_parts_new(N, v, n2_nparts(N, in->type, in->varying));
    u32 k = 0;
    for (u32 li = 0; li < ls->n; li++) {
        NLeaf *l = &ls->l[li];
        u32 bl = leaves(N->G, vt2(N, in->b))->n == 1 ? 0 : li;
        bool fl = l->kind == LF_FLOAT, bo = l->kind == LF_BOOL;
        bool wraps = in->op == IR_ADD || in->op == IR_SUB || in->op == IR_MUL || in->op == IR_SHL;   // can leave a narrow width
        if (fl && in->op == IR_REM) {   // fmod, as the interpreter: the C helper, lane by lane
            u32 args[2][2], out[2];
            n2_leaf_regs(N, in->a, li, in->varying, args[0]);
            n2_leaf_regs(N, in->b, bl, in->varying, args[1]);
            bool dbl = l->size == 8;
            n2_call_lanes(N, in->varying, dbl, args, 2, dbl ? (const void *)nh_fmod : (const void *)nh_fmodf, out);
            d[k++] = out[0];
            if (in->varying && dbl) d[k++] = out[1];
            continue;
        }
        if (in->varying) {
            if (l->size == 8) {   // two halves of four lanes: 64-bit integers, f64
                u8 opc = 0;
                int pp = VEX_66;
                if (fl) opc = in->op == IR_ADD ? 0x58 : in->op == IR_SUB ? 0x5C : in->op == IR_MUL ? 0x59 : in->op == IR_DIV ? 0x5E : 0;
                else opc = in->op == IR_ADD ? 0xD4 : in->op == IR_SUB ? 0xFB : in->op == IR_AND ? 0xDB : in->op == IR_OR ? 0xEB
                         : in->op == IR_XOR ? 0xEF : 0;
                bool shift = in->op == IR_SHL || in->op == IR_SHR;
                if (!fl && !bo && (in->op == IR_DIV || in->op == IR_REM)) {   // lane by lane
                    IrValue ops[2] = { in->a, in->b };
                    u32 lis[2] = { li, bl };
                    u8 op = in->op == IR_DIV ? (l->sg ? IL_DIVS : IL_DIVU) : (l->sg ? IL_REMS : IL_REMU);
                    n2_int_lanes(N, op, 0, ops, lis, 2, l, l, &d[k]);
                    k += 2;
                    continue;
                }
                if (!opc && (fl || bo || !(in->op == IR_MUL || shift))) return n2_no(N, "this 64-bit vector operation");
                u32 a[2], b[2];
                n2_yq(N, in->a, n2_leaf_part(N, vt2(N, in->a), vy2(N, in->a), li), a);
                NLeaf *cl = lf2(N, in->b, bl);
                if (shift && cl->size == 4) {   // a narrower count, widened (negative: huge, so past the width)
                    u32 c = n2_y(N, in->b, n2_leaf_part(N, vt2(N, in->b), vy2(N, in->b), bl));
                    b[0] = n2_y_op(N, VEX_0F38, VEX_66, cl->sg ? 0x25 : 0x35, false, 0, c);
                    b[1] = n2_vreg(N, RC_Y);
                    MInst *z = n2_emit(N, M_ZEXTQ);
                    z->d = b[1]; z->u[0] = c; z->nu = 1; z->sub = cl->sg;
                } else {
                    n2_yq(N, in->b, n2_leaf_part(N, vt2(N, in->b), vy2(N, in->b), bl), b);
                }
                for (u32 h = 0; h < 2; h++) {
                    u32 r;
                    if (opc) {
                        r = n2_y_op(N, VEX_0F, pp, opc, false, a[h], b[h]);
                    } else if (in->op == IR_MUL) {   // lo*lo + ((hi*lo + lo*hi) << 32)
                        u32 lo = n2_y_op(N, VEX_0F, VEX_66, 0xF4, false, a[h], b[h]);   // vpmuludq
                        u32 c1 = n2_y_op(N, VEX_0F, VEX_66, 0xF4, false, n2_vshiftq(N, a[h], 2, 32), b[h]);
                        u32 c2 = n2_y_op(N, VEX_0F, VEX_66, 0xF4, false, a[h], n2_vshiftq(N, b[h], 2, 32));
                        u32 c = n2_vshiftq(N, n2_y_op(N, VEX_0F, VEX_66, 0xD4, false, c1, c2), 6, 32);
                        r = n2_y_op(N, VEX_0F, VEX_66, 0xD4, false, lo, c);
                    } else if (in->op == IR_SHL) {
                        r = n2_y_op(N, VEX_0F38, VEX_66, 0x47, true, a[h], b[h]);   // vpsllvq: counts past 63 give 0
                    } else if (!l->sg) {
                        r = n2_y_op(N, VEX_0F38, VEX_66, 0x45, true, a[h], b[h]);   // vpsrlvq
                    } else {
                        r = n2_sraq_v(N, a[h], b[h], true);                          // past 63: the sign
                    }
                    d[k++] = wraps && !fl ? n2_ynorm64(N, r, l) : r;
                }
                continue;
            }
            u32 a = n2_y(N, in->a, n2_leaf_part(N, vt2(N, in->a), vy2(N, in->a), li));
            u32 b = n2_y(N, in->b, n2_leaf_part(N, vt2(N, in->b), vy2(N, in->b), bl));
            int map = VEX_0F, pp = VEX_66;
            u8 opc = 0;
            switch (in->op) {
            case IR_ADD: if (fl) { opc = 0x58; pp = VEX_NP; } else if (!bo) opc = 0xFE; break;
            case IR_SUB: if (fl) { opc = 0x5C; pp = VEX_NP; } else if (!bo) opc = 0xFA; break;
            case IR_MUL: if (fl) { opc = 0x59; pp = VEX_NP; } else if (!bo) { opc = 0x40; map = VEX_0F38; } break;
            case IR_DIV: if (fl) { opc = 0x5E; pp = VEX_NP; } break;
            case IR_AND: if (!fl) opc = 0xDB; break;
            case IR_OR:  if (!fl) opc = 0xEB; break;
            case IR_XOR: if (!fl) opc = 0xEF; break;
            case IR_SHL: if (!fl && !bo) { opc = 0x47; map = VEX_0F38; } break;
            case IR_SHR: if (!fl && !bo) { opc = l->sg ? 0x46 : 0x45; map = VEX_0F38; } break;
            default: break;
            }
            if ((in->op == IR_DIV || in->op == IR_REM) && !fl && !bo && l->sg) {
                // Through f64, exact for 32-bit operands (a quotient just below an integer
                // stays below it); x / 0 is 0, x % 0 is x, MIN / -1 is MIN (the conversion's overflow).
                u32 h[2];
                for (u32 q = 0; q < 2; q++) {
                    u32 xa = q ? n2_hi128(N, a) : a, xb = q ? n2_hi128(N, b) : b;
                    u32 fa = n2_y_op(N, VEX_0F, VEX_F3, 0xE6, false, 0, xa), fb = n2_y_op(N, VEX_0F, VEX_F3, 0xE6, false, 0, xb);   // vcvtdq2pd
                    h[q] = n2_y_op(N, VEX_0F, VEX_66, 0xE6, false, 0, n2_y_op(N, VEX_0F, VEX_66, 0x5E, false, fa, fb));            // vcvttpd2dq(a / b)
                }
                u32 zero = n2_y_op(N, VEX_0F, VEX_66, 0x76, false, b, n2_y_const(N, 0, false));
                u32 quo = n2_y_op(N, VEX_0F, VEX_66, 0xDF, false, zero, n2_join128(N, h[0], h[1]));   // vpandn: 0 where b == 0
                if (in->op == IR_DIV) { d[k++] = n2_ynorm(N, quo, l); continue; }
                d[k++] = n2_y_op(N, VEX_0F, VEX_66, 0xFA, false, a, n2_y_op(N, VEX_0F38, VEX_66, 0x40, false, quo, b));   // a - q * b
                continue;
            }
            if ((in->op == IR_DIV || in->op == IR_REM) && !fl && !bo && !l->sg && l->bits == 32 && !vy2(N, in->b) &&
                N->f->insts[in->b].op == IR_CONST && n2_const_bits(N, in->b) &&
                !(n2_const_bits(N, in->b) & (n2_const_bits(N, in->b) - 1))) {
                // by a power of two: a shift, or a mask (i / lane_count, i % 8)
                u32 dc = n2_const_bits(N, in->b);
                u8 sh = 0;
                while ((1u << sh) != dc) sh++;
                if (in->op == IR_DIV) d[k++] = sh ? n2_vshift(N, a, 2, sh) : a;
                else d[k++] = n2_y_op(N, VEX_0F, VEX_66, 0xDB, false, a, n2_y_const(N, dc - 1, false));   // vpand
                continue;
            }
            if ((in->op == IR_DIV || in->op == IR_REM) && !fl && !bo && !l->sg) {
                // Through f64 (exact for u32): q = floor(a / b), x / 0 = 0, x % 0 = x. As plain
                // vector instructions, so a % b and a / b share the division, and a uniform
                // divisor (a parameter, a constant) is converted once, in the entry block.
                IrInst *bi = &N->f->insts[in->b];
                bool hoist_b = !vy2(N, in->b) && (bi->op == IR_CONST || n2_param_at_entry(N, in->b)) && N->entry_ok;
                u32 l0 = vy2(N, in->a) && l->bits == 32 ? n2_lane0_of(N, in->a) : 0;
                if (l0 && hoist_b) {
                    // A linear index (lanes lane0 + k) by a uniform divisor: lane 0's quotient by
                    // a multiply (M = 2^64 / d, rounded up, made once), the rest from it.
                    u32 saved = N->cur;
                    N->cur = N->entry_b;
                    u32 dv;
                    if (bi->op == IR_CONST) dv = n2_gp_imm(N, (i64)(u32)n2_const_bits(N, in->b));
                    else dv = n2_parts(N, in->b)[bl];
                    u32 m = n2_vreg(N, RC_GP), all = n2_gp_imm(N, -1);
                    MInst *mi = n2_emit(N, M_DIVU);   // (2^64 - 1) / d + 1 (d of 0 or 1: unused)
                    mi->d = m; mi->u[0] = all; mi->u[1] = dv; mi->nu = 2; mi->w = 1;
                    u32 m1 = n2_vreg(N, RC_GP);
                    mi = n2_emit(N, M_ALUI);
                    mi->d = m1; mi->u[0] = m; mi->nu = 1; mi->sub = A_ADD; mi->imm = 1;
                    u32 ids = n2_vreg(N, RC_Y);
                    n2_emit(N, M_LANEIDS)->d = ids;
                    N->cur = saved;
                    u32 q = n2_vreg(N, RC_Y), r = n2_vreg(N, RC_Y);
                    MInst *i = n2_emit(N, M_LDIV);   // both: i / w and i % w share it (value numbering)
                    i->d = q; i->d2 = r; i->u[0] = l0; i->u[1] = dv; i->u[2] = m1; i->u[3] = ids; i->nu = 4;
                    i->t[0] = n2_vreg(N, RC_Y); i->t[1] = n2_vreg(N, RC_Y); i->nt = 2;
                    d[k++] = in->op == IR_REM ? r : q;
                    continue;
                }
                u32 fa[2], fb[2], bz;
                n2_u2d(N, a, fa);
                u32 saved = N->cur;
                if (hoist_b) N->cur = N->entry_b;
                n2_u2d(N, b, fb);
                bz = n2_y_op(N, VEX_0F, VEX_66, 0x76, false, b, n2_y_const(N, 0, false));   // b == 0
                N->cur = saved;
                u32 two31 = n2_y_const64(N, 0x41E0000000000000ull), qh[2];
                for (u32 h = 0; h < 2; h++) {
                    u32 qd = n2_y_op(N, VEX_0F, VEX_66, 0x5E, false, fa[h], fb[h]);         // vdivpd
                    qd = n2_y_opi(N, VEX_0F3A, VEX_66, 0x09, 0, qd, 0x09);                   // floor
                    qd = n2_y_op(N, VEX_0F, VEX_66, 0x5C, false, qd, two31);                 // - 2^31: fits i32
                    qh[h] = n2_y_op(N, VEX_0F, VEX_66, 0xE6, false, 0, qd);                  // vcvttpd2dq
                }
                u32 q = n2_y_op(N, VEX_0F, VEX_66, 0xEF, false, n2_join128(N, qh[0], qh[1]), n2_y_const(N, 0x80000000u, false));
                q = n2_y_op(N, VEX_0F, VEX_66, 0xDF, false, bz, q);                          // 0 where b == 0
                if (in->op == IR_REM) q = n2_y_op(N, VEX_0F, VEX_66, 0xFA, false, a, n2_y_op(N, VEX_0F38, VEX_66, 0x40, false, q, b));
                d[k++] = q;
                continue;
            }
            if (!opc) return n2_no(N, "this vector operation");
            IrInst *sc = &N->f->insts[in->b];
            if ((in->op == IR_SHL || in->op == IR_SHR) && sc->op == IR_CONST && !vy2(N, in->b) &&
                leaves(N->G, vt2(N, in->b))->n == 1 && n2_const_bits(N, in->b) < l->bits) {   // by a constant: an immediate
                u32 r = n2_vshift(N, a, in->op == IR_SHL ? 6 : l->sg ? 4 : 2, (u8)n2_const_bits(N, in->b));
                d[k++] = wraps ? n2_ynorm(N, r, l) : r;
                continue;
            }
            u32 r = n2_y_op(N, map, pp, opc, false, a, b);
            d[k++] = wraps && !fl ? n2_ynorm(N, r, l) : r;
            continue;
        }
        // uniform
        u32 *pa = n2_parts(N, in->a), *pb = n2_parts(N, in->b);
        u32 a = pa[li], b = pb[bl];
        if (fl) {
            u8 opc = in->op == IR_ADD ? 0x58 : in->op == IR_SUB ? 0x5C : in->op == IR_MUL ? 0x59 : in->op == IR_DIV ? 0x5E : 0;
            if (!opc) return n2_no(N, "this float operation");
            IrInst *ca = &N->f->insts[in->a], *cb = &N->f->insts[in->b];
            if (ca->op == IR_CONST && cb->op == IR_CONST && leaves(N->G, in->type)->n == 1) {
                // both constants: the result, made here, when every value is a finite normal
                // number (then no rounding mode, flush to zero or NaN rule can make it differ)
                bool dbl = l->bits == 64, ok;
                u64 bits = 0;
                if (dbl) {
                    double x, y, r;
                    u64 xb = N->f->consts[ca->imm], yb = N->f->consts[cb->imm];
                    memcpy(&x, &xb, 8); memcpy(&y, &yb, 8);
                    r = in->op == IR_ADD ? x + y : in->op == IR_SUB ? x - y : in->op == IR_MUL ? x * y : x / y;
                    ok = isnormal(x) && isnormal(y) && isnormal(r);
                    memcpy(&bits, &r, 8);
                } else {
                    float x, y, r;
                    u32 xb = (u32)N->f->consts[ca->imm], yb = (u32)N->f->consts[cb->imm], rb;
                    memcpy(&x, &xb, 4); memcpy(&y, &yb, 4);
                    r = in->op == IR_ADD ? x + y : in->op == IR_SUB ? x - y : in->op == IR_MUL ? x * y : x / y;
                    ok = isnormal(x) && isnormal(y) && isnormal(r);
                    memcpy(&rb, &r, 4);
                    bits = rb;
                }
                if (ok) { d[k++] = dbl ? n2_y_const64(N, bits) : n2_y_const(N, (u32)bits, false); continue; }
            }
            d[k++] = n2_y_op(N, VEX_0F, l->bits == 64 ? VEX_F2 : VEX_F3, opc, false, a, b);   // vaddsd, vaddss and the like
            continue;
        }
        if (in->op == IR_DIV || in->op == IR_REM) {
            if (bo) return n2_no(N, "dividing bools");
            if (l->sg) {
                u32 r = n2_vreg(N, RC_GP);
                MInst *i = n2_emit(N, M_DIVS);
                i->d = r; i->u[0] = a; i->u[1] = b; i->nu = 2; i->sub = in->op == IR_REM;
                d[k++] = n2_gp_norm(N, r, l);
                continue;
            }
            u32 r = n2_vreg(N, RC_GP);
            MInst *i = n2_emit(N, M_DIVU);
            i->d = r; i->u[0] = a; i->u[1] = b; i->nu = 2; i->sub = in->op == IR_REM; i->w = l->size == 8;
            d[k++] = r;
            continue;
        }
        if (in->op == IR_MUL) {
            if (bo) return n2_no(N, "bool multiply");
            u32 r = n2_vreg(N, RC_GP);
            MInst *i = n2_emit(N, M_IMUL);
            i->d = r; i->u[0] = a; i->u[1] = b; i->nu = 2;
            d[k++] = n2_gp_norm(N, r, l);
            continue;
        }
        if (in->op == IR_SHL || in->op == IR_SHR) {
            IrInst *bi = &N->f->insts[in->b];
            if (bi->op != IR_CONST) {   // counts past the width give 0 (or the sign), as the interpreter
                u32 r = n2_vreg(N, RC_GP);
                MInst *i = n2_emit(N, M_SHIFTV);
                i->d = r; i->u[0] = a; i->u[1] = b; i->nu = 2;
                i->sub = in->op == IR_SHL ? SH_SHL : l->sg ? SH_SAR : SH_SHR;
                i->imm8 = (u8)l->bits;
                d[k++] = n2_gp_norm(N, r, l);
                continue;
            }
            u64 c = N->f->consts[bi->imm];
            u32 r;
            if (c >= l->bits) {
                if (in->op == IR_SHR && l->sg) {   // the sign, everywhere
                    r = n2_vreg(N, RC_GP);
                    MInst *i = n2_emit(N, M_SHIFTI);
                    i->d = r; i->u[0] = a; i->nu = 1; i->sub = SH_SAR; i->imm8 = 63;
                } else {
                    r = n2_gp_imm(N, 0);
                }
            } else {
                r = n2_vreg(N, RC_GP);
                MInst *i = n2_emit(N, M_SHIFTI);
                i->d = r; i->u[0] = a; i->nu = 1;
                i->sub = in->op == IR_SHL ? SH_SHL : l->sg ? SH_SAR : SH_SHR;
                i->imm8 = (u8)c;
            }
            d[k++] = n2_gp_norm(N, r, l);
            continue;
        }
        u8 op = in->op == IR_ADD ? A_ADD : in->op == IR_SUB ? A_SUB : in->op == IR_AND ? A_AND : in->op == IR_OR ? A_OR
              : in->op == IR_XOR ? A_XOR : 0xFF;
        if (op == 0xFF || (bo && (op == A_ADD || op == A_SUB))) return n2_no(N, "this integer operation");
        u32 r = n2_vreg(N, RC_GP);
        IrInst *cb = &N->f->insts[in->b];
        if (!bo && cb->op == IR_CONST && leaves(N->G, vt2(N, in->b))->n == 1) {   // x op constant: an immediate
            NLeaf *bl2 = lf2(N, in->b, 0);
            u64 raw = N->f->consts[cb->imm];
            i64 cv = bl2->bits == 64 ? (i64)raw : bl2->sg ? (i64)((i64)(raw << (64 - bl2->bits)) >> (64 - bl2->bits)) : (i64)(raw & ((1ull << bl2->bits) - 1));
            if (cv >= INT32_MIN && cv <= INT32_MAX) {
                MInst *i = n2_emit(N, M_ALUI);
                i->d = r; i->u[0] = a; i->nu = 1; i->sub = op; i->imm = cv;
                d[k++] = n2_gp_norm(N, r, l);
                continue;
            }
        }
        MInst *i = n2_emit(N, M_ALU);
        i->d = r; i->u[0] = a; i->u[1] = b; i->nu = 2; i->sub = op;
        d[k++] = bo ? r : n2_gp_norm(N, r, l);
    }
    return true;
}

// Saturating add, subtract and multiply, as the interpreter: exact, then
// clamped to the type's range.
static bool n2_sat(N2 *N, IrValue v, IrInst *in) {
    if (!n2_type_ok(N, in->type) || !n2_type_ok(N, vt2(N, in->b))) return n2_no(N, "saturating this type");
    NLeaves *ls = leaves(N->G, in->type);
    u32 nb = leaves(N->G, vt2(N, in->b))->n;
    if (nb != 1 && nb != ls->n) return n2_no(N, "mixed operand shapes");
    u32 *d = n2_parts_new(N, v, n2_nparts(N, in->type, in->varying));
    u8 op = in->op;
    for (u32 li = 0; li < ls->n; li++) {
        NLeaf *l = &ls->l[li];
        if (l->kind != LF_INT || l->size != 4) return n2_no(N, "saturating these leaves");
        u32 bli = nb == 1 ? 0 : li;
        i64 lo = l->sg ? -(i64)(1ull << (l->bits - 1)) : 0;
        i64 hi = l->sg ? (i64)((1ull << (l->bits - 1)) - 1) : (i64)((1ull << l->bits) - 1);
        if (!in->varying) {
            u32 a = n2_parts(N, in->a)[li], b = n2_parts(N, in->b)[bli];
            u32 r = n2_vreg(N, RC_GP);   // exact in 64 bits (u32 * u32 as unsigned)
            if (op == IR_SAT_MUL) {
                MInst *i = n2_emit(N, M_IMUL);
                i->d = r; i->u[0] = a; i->u[1] = b; i->nu = 2;
            } else {
                MInst *i = n2_emit(N, M_ALU);
                i->d = r; i->u[0] = a; i->u[1] = b; i->nu = 2; i->sub = op == IR_SAT_ADD ? A_ADD : A_SUB;
            }
            if (l->sg) {
                r = n2_iminmax(N, r, n2_gp_imm(N, lo), true, true);
                r = n2_iminmax(N, r, n2_gp_imm(N, hi), false, true);
            } else {
                if (op == IR_SAT_SUB) r = n2_iminmax(N, r, n2_gp_imm(N, 0), true, true);
                r = n2_iminmax(N, r, n2_gp_imm(N, hi), false, false);
            }
            d[li] = r;
            continue;
        }
        u32 a = n2_y(N, in->a, li), b = n2_y(N, in->b, bli);
        u8 opc = op == IR_SAT_ADD ? 0xFE : op == IR_SAT_SUB ? 0xFA : 0x40;
        int map = op == IR_SAT_MUL ? VEX_0F38 : VEX_0F;
        if (l->bits < 32) {   // exact in 32 bits (a product needs 16 bits or fewer)
            if (op == IR_SAT_MUL && l->bits > 16) return n2_no(N, "a saturating multiply this wide");
            u32 r = n2_y_op(N, map, VEX_66, opc, false, a, b);
            if (l->sg) {
                r = n2_y_op(N, VEX_0F38, VEX_66, 0x3D, false, r, n2_y_const(N, (u32)lo, false));   // vpmaxsd
                r = n2_y_op(N, VEX_0F38, VEX_66, 0x39, false, r, n2_y_const(N, (u32)hi, false));   // vpminsd
            } else {
                if (op == IR_SAT_SUB) r = n2_y_op(N, VEX_0F38, VEX_66, 0x3D, false, r, n2_y_const(N, 0, false));
                else r = n2_y_op(N, VEX_0F38, VEX_66, 0x3B, false, r, n2_y_const(N, (u32)hi, false));   // vpminud
            }
            d[li] = r;
            continue;
        }
        if (op == IR_SAT_MUL) return n2_no(N, "a saturating 32-bit multiply");
        if (!l->sg) {   // a + min(b, ~a); a - min(a, b)
            if (op == IR_SAT_ADD) {
                u32 na = n2_y_op(N, VEX_0F, VEX_66, 0xEF, false, a, n2_y_const(N, ~0u, false));
                d[li] = n2_y_op(N, VEX_0F, VEX_66, 0xFE, false, a, n2_y_op(N, VEX_0F38, VEX_66, 0x3B, false, b, na));
            } else {
                d[li] = n2_y_op(N, VEX_0F, VEX_66, 0xFA, false, a, n2_y_op(N, VEX_0F38, VEX_66, 0x3B, false, a, b));
            }
            continue;
        }
        // Signed: overflowed where the sign came out wrong; then a < 0 ? min : max.
        u32 r = n2_y_op(N, VEX_0F, VEX_66, opc, false, a, b);
        u32 x1 = n2_y_op(N, VEX_0F, VEX_66, 0xEF, false, a, r);
        u32 x2 = op == IR_SAT_ADD ? n2_y_op(N, VEX_0F, VEX_66, 0xEF, false, b, r) : n2_y_op(N, VEX_0F, VEX_66, 0xEF, false, a, b);
        u32 ovf = n2_y_op(N, VEX_0F, VEX_66, 0xDB, false, x1, x2);
        u32 sat = n2_y_op(N, VEX_0F, VEX_66, 0xEF, false, n2_vshift(N, a, 4, 31), n2_y_const(N, 0x7FFFFFFFu, false));
        d[li] = n2_y_blend(N, ovf, sat, r);
    }
    return true;
}

// Bit fields joined, the first highest: r = (r << bits) | (item & mask).
static bool n2_concat(N2 *N, IrValue v, IrInst *in) {
    u32 *items = ir_list_items(N->f, in->list);
    u32 n = ir_list_count(N->f, in->list);
    if (!n2_type_ok(N, in->type) || leaves(N->G, in->type)->n != 1) return n2_no(N, "concat of this type");
    NLeaf *rl = lf2(N, v, 0);
    if (rl->kind != LF_INT) return n2_no(N, "concat of this type");
    u32 *d = n2_parts_new(N, v, 1);
    u32 r = 0;
    for (u32 j = 0; j < n; j++) {
        IrValue it = items[j];
        if (!n2_type_ok(N, vt2(N, it)) || leaves(N->G, vt2(N, it))->n != 1) return n2_no(N, "concat of these items");
        NLeaf *pl = lf2(N, it, 0);
        if (pl->kind == LF_FLOAT) return n2_no(N, "a concat of floats");
        if (in->varying) {
            if (rl->size != 4 || pl->size != 4) return n2_no(N, "a varying concat this wide");
            u32 t = n2_y(N, it, 0);
            if (pl->bits < 32) t = n2_y_op(N, VEX_0F, VEX_66, 0xDB, false, t, n2_y_const(N, (u32)((1ull << pl->bits) - 1), false));
            r = !r || pl->bits >= 32 ? t : n2_y_op(N, VEX_0F, VEX_66, 0xEB, false, n2_vshift(N, r, 6, (u8)pl->bits), t);
            continue;
        }
        u32 t = n2_parts(N, it)[0];
        if (pl->bits < 64) {
            u32 m = n2_gp_imm(N, (i64)((1ull << pl->bits) - 1)), tt = n2_vreg(N, RC_GP);
            MInst *i = n2_emit(N, M_ALU);
            i->d = tt; i->u[0] = t; i->u[1] = m; i->nu = 2; i->sub = A_AND;
            t = tt;
        }
        if (!r || pl->bits >= 64) { r = t; continue; }
        u32 sh = n2_vreg(N, RC_GP);
        MInst *i = n2_emit(N, M_SHIFTI);
        i->d = sh; i->u[0] = r; i->nu = 1; i->sub = SH_SHL; i->imm8 = (u8)pl->bits;
        u32 o = n2_vreg(N, RC_GP);
        MInst *k = n2_emit(N, M_ALU);
        k->d = o; k->u[0] = sh; k->u[1] = t; k->nu = 2; k->sub = A_OR;
        r = o;
    }
    if (!r) r = in->varying ? n2_y_const(N, 0, false) : n2_gp_imm(N, 0);
    d[0] = in->varying ? n2_ynorm(N, r, rl) : n2_gp_norm(N, r, rl);
    return true;
}

// u32 lanes as two halves of f64 (lanes 0-3, 4-7), exactly: (x - 2^31 as i32) + 2^31.
static void n2_u2d(N2 *N, u32 y, u32 out[2]) {
    u32 x = n2_y_op(N, VEX_0F, VEX_66, 0xEF, false, y, n2_y_const(N, 0x80000000u, false));
    u32 two31 = n2_y_const64(N, 0x41E0000000000000ull);
    out[0] = n2_y_op(N, VEX_0F, VEX_66, 0x58, false, n2_y_op(N, VEX_0F, VEX_F3, 0xE6, false, 0, x), two31);
    out[1] = n2_y_op(N, VEX_0F, VEX_66, 0x58, false, n2_y_op(N, VEX_0F, VEX_F3, 0xE6, false, 0, n2_hi128(N, x)), two31);
}

static bool n2_compare(N2 *N, IrValue v, IrInst *in) {
    if (!n2_type_ok(N, vt2(N, in->a)) || !n2_type_ok(N, vt2(N, in->b))) return n2_no(N, "a compared type");
    NLeaves *ls = leaves(N->G, vt2(N, in->a));
    u32 nb = leaves(N->G, vt2(N, in->b))->n;
    if (nb != 1 && nb != ls->n) return n2_no(N, "comparing mixed shapes");
    u32 *d = n2_parts_new(N, v, ls->n);
    for (u32 li = 0; li < ls->n; li++) {   // leaf by leaf (vectors compare per component)
    NLeaf *l = &ls->l[li];
    u32 bl = nb == 1 ? 0 : li;
    u32 pa = n2_leaf_part(N, vt2(N, in->a), vy2(N, in->a), li), pb = n2_leaf_part(N, vt2(N, in->b), vy2(N, in->b), bl);
    bool fl = l->kind == LF_FLOAT;
    if (in->varying) {
        if (l->size == 8) {
            // i < len(s): a u32 widened against a uniform 64-bit length, in 32 bits
            IrInst *cv = &N->f->insts[in->a];
            bool wide = ls->n == 1 && cv->op == IR_CONVERT && vy2(N, cv->a) && !vy2(N, in->b) && !l->sg &&
                        leaves(N->G, vt2(N, cv->a))->n == 1 && lf2(N, cv->a, 0)->size == 4 && !lf2(N, cv->a, 0)->sg &&
                        lf2(N, cv->a, 0)->kind == LF_INT && (in->op == IR_LT || in->op == IR_GE || in->op == IR_GT || in->op == IR_LE);
            if (!wide) {
                // two halves of four lanes, packed to one mask
                u32 a[2], b[2], h[2];
                n2_yq(N, in->a, pa, a);
                n2_yq(N, in->b, pb, b);
                bool neg = false;
                for (u32 q = 0; q < 2; q++) {
                    if (fl) {
                        static const u8 pred[] = { 0x00, 0x04, 0x11, 0x12, 0x1E, 0x1D };
                        h[q] = n2_y_opi(N, VEX_0F, VEX_66, 0xC2, a[q], b[q], pred[in->op - IR_EQ]);   // vcmppd
                        continue;
                    }
                    u32 x = a[q], y = b[q];
                    if (!l->sg && in->op != IR_EQ && in->op != IR_NE) {
                        u32 sgn = n2_y_const64(N, 0x8000000000000000ull);
                        x = n2_y_op(N, VEX_0F, VEX_66, 0xEF, false, x, sgn);
                        y = n2_y_op(N, VEX_0F, VEX_66, 0xEF, false, y, sgn);
                    }
                    switch (in->op) {
                    case IR_EQ: h[q] = n2_y_op(N, VEX_0F38, VEX_66, 0x29, false, x, y); break;
                    case IR_NE: h[q] = n2_y_op(N, VEX_0F38, VEX_66, 0x29, false, x, y); neg = true; break;
                    case IR_GT: h[q] = n2_y_op(N, VEX_0F38, VEX_66, 0x37, false, x, y); break;
                    case IR_LT: h[q] = n2_y_op(N, VEX_0F38, VEX_66, 0x37, false, y, x); break;
                    case IR_LE: h[q] = n2_y_op(N, VEX_0F38, VEX_66, 0x37, false, x, y); neg = true; break;
                    default:    h[q] = n2_y_op(N, VEX_0F38, VEX_66, 0x37, false, y, x); neg = true; break;
                    }
                }
                u32 r = n2_packq(N, h[0], h[1]);
                if (neg) r = n2_y_op(N, VEX_0F, VEX_66, 0xEF, false, r, n2_y_const(N, ~0u, false));
                d[li] = r;
                continue;
            }
            u32 r = n2_vreg(N, RC_Y);
            u32 l0 = lf2(N, cv->a, 0)->bits == 32 ? n2_lane0_of(N, cv->a) : 0;
            MInst *i = n2_emit(N, M_VCMPWIDE);
            i->d = r; i->u[0] = l0 ? l0 : n2_parts(N, cv->a)[0]; i->u[1] = n2_parts(N, in->b)[0]; i->nu = 2; i->sub = (u8)in->op;
            i->l0 = l0 != 0;
            i->t[0] = n2_vreg(N, RC_Y); i->nt = 1;
            d[li] = r;
            continue;
        }
        if (fl) {
            u32 a = n2_y(N, in->a, pa), b = n2_y(N, in->b, pb);
            static const u8 pred[] = { 0x00, 0x04, 0x11, 0x12, 0x1E, 0x1D };   // EQ_OQ NEQ_UQ LT_OQ LE_OQ GT_OQ GE_OQ
            d[li] = n2_y_opi(N, VEX_0F, VEX_NP, 0xC2, a, b, pred[in->op - IR_EQ]);
            continue;
        }
        if (!l->sg && l->kind == LF_INT && in->op != IR_EQ && in->op != IR_NE) {
            IrInst *ia = &N->f->insts[in->a], *ib = &N->f->insts[in->b];
            bool ca = ls->n == 1 && ia->op == IR_CONST && !vy2(N, in->a);
            bool cb = ls->n == 1 && ib->op == IR_CONST && !vy2(N, in->b);
            u32 va = ca ? (u32)n2_const_bits(N, in->a) : 0;
            u32 vb = cb ? (u32)n2_const_bits(N, in->b) : 0;
            if ((cb && vb == 0) || (ca && va == 0)) {
                bool rhs0 = cb && vb == 0;
                // x < 0 or 0 > x is always false; x >= 0 or 0 <= x is always true.
                if ((rhs0 && in->op == IR_LT) || (!rhs0 && in->op == IR_GT)) { d[li] = n2_y_const(N, 0, false); continue; }
                if ((rhs0 && in->op == IR_GE) || (!rhs0 && in->op == IR_LE)) { d[li] = n2_y_const(N, ~0u, false); continue; }
                u32 x = rhs0 ? n2_y(N, in->a, pa) : n2_y(N, in->b, pb);
                u32 r = n2_y_op(N, VEX_0F, VEX_66, 0x76, false, x, n2_y_const(N, 0, false));   // x == 0
                if ((rhs0 && in->op == IR_GT) || (!rhs0 && in->op == IR_LT))
                    r = n2_y_op(N, VEX_0F, VEX_66, 0xEF, false, r, n2_y_const(N, ~0u, false));
                d[li] = r;
                continue;
            }
            if ((!ca && !cb) || in->op == IR_GE || in->op == IR_LE) {
                // unsigned order via vpmaxud: a >= b iff max_u(a, b) == a; a <= b iff max_u(a, b) == b
                u32 a = n2_y(N, in->a, pa), b = n2_y(N, in->b, pb);
                u32 mx = n2_y_op(N, VEX_0F38, VEX_66, 0x3F, false, a, b);   // vpmaxud
                bool cmp_a = in->op == IR_GE || in->op == IR_LT;
                u32 r = n2_y_op(N, VEX_0F, VEX_66, 0x76, false, mx, cmp_a ? a : b);   // vpcmpeqd
                if (in->op == IR_LT || in->op == IR_GT)
                    r = n2_y_op(N, VEX_0F, VEX_66, 0xEF, false, r, n2_y_const(N, ~0u, false));
                d[li] = r;
                continue;
            }
        }
        u32 a = n2_y(N, in->a, pa), b = n2_y(N, in->b, pb);
        if (!l->sg && l->kind == LF_INT && in->op != IR_EQ && in->op != IR_NE) {
            // unsigned order through signed: flip the sign bits (of a constant, now)
            u32 s = n2_y_const(N, 0x80000000u, false);
            IrInst *ia = &N->f->insts[in->a], *ib = &N->f->insts[in->b];
            a = ls->n == 1 && ia->op == IR_CONST && !vy2(N, in->a) ? n2_y_const(N, n2_const_bits(N, in->a) ^ 0x80000000u, false)
                                                      : n2_y_op(N, VEX_0F, VEX_66, 0xEF, false, a, s);
            b = ls->n == 1 && ib->op == IR_CONST && !vy2(N, in->b) ? n2_y_const(N, n2_const_bits(N, in->b) ^ 0x80000000u, false)
                                                      : n2_y_op(N, VEX_0F, VEX_66, 0xEF, false, b, s);
        }
        u32 r;
        bool negate = false;
        switch (in->op) {
        case IR_EQ: r = n2_y_op(N, VEX_0F, VEX_66, 0x76, false, a, b); break;
        case IR_NE: r = n2_y_op(N, VEX_0F, VEX_66, 0x76, false, a, b); negate = true; break;
        case IR_GT: r = n2_y_op(N, VEX_0F, VEX_66, 0x66, false, a, b); break;
        case IR_LT: r = n2_y_op(N, VEX_0F, VEX_66, 0x66, false, b, a); break;
        case IR_LE: r = n2_y_op(N, VEX_0F, VEX_66, 0x66, false, a, b); negate = true; break;
        default:    r = n2_y_op(N, VEX_0F, VEX_66, 0x66, false, b, a); negate = true; break;   // GE
        }
        if (negate) r = n2_y_op(N, VEX_0F, VEX_66, 0xEF, false, r, n2_y_const(N, ~0u, false));
        d[li] = r;
        continue;
    }
    if (fl) {
        static const u8 pred[] = { 0x00, 0x04, 0x11, 0x12, 0x1E, 0x1D };
        bool dbl = l->bits == 64;
        u32 m = n2_y_opi(N, VEX_0F, dbl ? VEX_F2 : VEX_F3, 0xC2, n2_parts(N, in->a)[pa], n2_parts(N, in->b)[pb], pred[in->op - IR_EQ]);
        u32 r = n2_vreg(N, RC_GP);
        MInst *i = n2_emit(N, M_VTOGP);
        i->d = r; i->u[0] = m; i->nu = 1; i->sub = 1; i->w = dbl;   // -1 or 0
        d[li] = r;
        continue;
    }
    static const u8 cc_s[] = { CC_E, CC_NE, 0xC, 0xE, 0xF, 0xD };   // e ne l le g ge
    static const u8 cc_u[] = { CC_E, CC_NE, CC_B, CC_BE, CC_A, CC_AE };
    u32 r = n2_vreg(N, RC_GP);
    MInst *i = n2_emit(N, M_SETCC);
    i->d = r; i->u[0] = n2_parts(N, in->a)[pa]; i->u[1] = n2_parts(N, in->b)[pb]; i->nu = 2;
    i->sub = (l->sg ? cc_s : cc_u)[in->op - IR_EQ];
    d[li] = r;
    }
    return true;
}

// One leaf: the source's parts sp (one, or two qword halves) into d.
// A 32-bit integer known below 2^31 (x & c, x >> c): it converts as an i32.
static bool n2_below31(N2 *N, IrValue v) {
    IrInst *x = &N->f->insts[v];
    if (x->op == IR_AND)
        for (u32 k = 0; k < 2; k++) {
            IrValue c = k ? x->b : x->a;
            if (N->f->insts[c].op == IR_CONST && n2_const_bits(N, c) <= 0x7FFFFFFFu) return true;
        }
    if (x->op == IR_SHR && N->f->insts[x->b].op == IR_CONST && n2_const_bits(N, x->b) >= 1 && n2_const_bits(N, x->b) < 32 &&
        !leaves(N->G, x->type)->l[0].sg && leaves(N->G, x->type)->l[0].bits == 32)
        return true;
    return false;
}

static bool n2_conv_leaf(N2 *N, IrInst *in, IrValue whole, bool svary, const u32 *sp, NLeaf *s, NLeaf *t, u32 *d) {
    if (in->varying && !svary && (s->size == 8 || s->kind == LF_FLOAT)) return n2_no(N, "converting a uniform value to a varying one");
    // The source's lanes (4-byte leaves); a scalar source broadcast (hoisted when constant).
    u32 a4 = !in->varying ? 0 : svary ? sp[0] : whole ? n2_y(N, whole, 0) : n2_y_bcast(N, sp[0], false);
    bool fits = (t->sg == s->sg && t->bits >= s->bits) || (t->sg && !s->sg && t->bits > s->bits);
    if (in->varying && s->kind == LF_INT && s->size == 8 && t->kind == LF_FLOAT) {
        // 64-bit integers to floats lane by lane, as the interpreter: through f64
        if (!whole) return n2_no(N, "converting this aggregate");
        IrValue ops[1] = { whole };
        u32 lis[1] = { 0 };
        n2_int_lanes(N, IL_I2F, 0, ops, lis, 1, s, t, d);
        return true;
    }
    if (in->imm == CONV_SAT && t->kind == LF_INT && s->kind == LF_INT && !fits) {
        // Clamped to the target's range: unsigned sources compared unsigned, negatives to 0 for unsigned targets.
        i64 lo = t->sg ? (t->bits >= 64 ? INT64_MIN : -(i64)(1ull << (t->bits - 1))) : 0;
        u64 hi = t->sg ? (t->bits >= 64 ? (u64)INT64_MAX : (1ull << (t->bits - 1)) - 1) : (t->bits >= 64 ? ~0ull : (1ull << t->bits) - 1);
        if (in->varying && (s->size == 8 || t->size == 8)) {   // lane by lane
            if (!whole) return n2_no(N, "converting this aggregate");
            N2Sat *st = arena_item(N->G->arena, N2Sat);
            st->lo = lo; st->hi = hi; st->ssg = s->sg; st->tsg = t->sg; st->tbits = (u8)t->bits;
            IrValue ops[1] = { whole };
            u32 lis[1] = { 0 };
            n2_int_lanes(N, IL_SATC, 0, ops, lis, 1, s, t, d);
            for (u32 q = N->b[N->cur].n; q-- > 0;) {   // the bounds, on the expansion just emitted
                if (N->b[N->cur].ins[q].op == M_ILANES) { N->b[N->cur].ins[q].imm = (i64)(uintptr_t)st; break; }
            }
            return true;
        }
        if (in->varying) {
            u32 r = a4;
            if (t->sg && !s->sg) r = n2_y_op(N, VEX_0F38, VEX_66, 0x3B, false, r, n2_y_const(N, (u32)hi, false));
            else if (t->sg) {
                r = n2_y_op(N, VEX_0F38, VEX_66, 0x3D, false, r, n2_y_const(N, (u32)lo, false));
                r = n2_y_op(N, VEX_0F38, VEX_66, 0x39, false, r, n2_y_const(N, (u32)hi, false));
            } else {
                if (s->sg) r = n2_y_op(N, VEX_0F38, VEX_66, 0x3D, false, r, n2_y_const(N, 0, false));
                if (t->bits < 32) r = n2_y_op(N, VEX_0F38, VEX_66, 0x3B, false, r, n2_y_const(N, (u32)hi, false));
            }
            d[0] = r;
            return true;
        }
        u32 r = sp[0];
        if (t->sg && !s->sg) r = n2_iminmax(N, r, n2_gp_imm(N, (i64)hi), false, false);
        else if (t->sg) {
            r = n2_iminmax(N, r, n2_gp_imm(N, lo), true, true);
            r = n2_iminmax(N, r, n2_gp_imm(N, (i64)hi), false, true);
        } else {
            if (s->sg) r = n2_iminmax(N, r, n2_gp_imm(N, 0), true, true);
            if (t->bits < 64) r = n2_iminmax(N, r, n2_gp_imm(N, (i64)hi), false, false);
        }
        d[0] = r;
        return true;
    }
    if (s->kind == LF_BOOL && t->kind != LF_BOOL) {   // 0 or 1
        if (in->varying) {
            if (t->size != 4) return n2_no(N, "a bool to this type");
            u32 one = n2_vshift(N, a4, 2, 31);
            d[0] = t->kind == LF_FLOAT ? n2_y_op(N, VEX_0F, VEX_NP, 0x5B, false, 0, one) : one;   // vcvtdq2ps
            return true;
        }
        u32 one = n2_vreg(N, RC_GP), z = n2_gp_imm(N, 0);
        MInst *i = n2_emit(N, M_ALU);
        i->d = one; i->u[0] = z; i->u[1] = sp[0]; i->nu = 2; i->sub = A_SUB;
        if (t->kind == LF_INT) { d[0] = one; return true; }
        u32 r = n2_vreg(N, RC_Y);
        MInst *c = n2_emit(N, M_CVTI2F);
        c->d = r; c->u[0] = one; c->nu = 1; c->w = t->bits == 64;
        d[0] = r;
        return true;
    }
    if (t->kind == LF_BOOL && s->kind != LF_BOOL) {   // != 0 (NaN too)
        if (in->varying) {
            if (s->size != 4) return n2_no(N, "this type to a bool");
            if (s->kind == LF_FLOAT) { d[0] = n2_y_opi(N, VEX_0F, VEX_NP, 0xC2, a4, n2_y_const(N, 0, false), 4); return true; }   // vcmpps neq_uq
            u32 eq = n2_y_op(N, VEX_0F, VEX_66, 0x76, false, a4, n2_y_const(N, 0, false));
            d[0] = n2_y_op(N, VEX_0F, VEX_66, 0xEF, false, eq, n2_y_const(N, ~0u, false));
            return true;
        }
        u32 r = n2_vreg(N, RC_GP);
        if (s->kind == LF_FLOAT) {
            u32 c = n2_y_opi(N, VEX_0F, s->bits == 64 ? VEX_F2 : VEX_F3, 0xC2, sp[0], n2_y_const(N, 0, false), 4);
            MInst *i = n2_emit(N, M_VTOGP);
            i->d = r; i->u[0] = c; i->nu = 1; i->w = s->bits == 64; i->sub = 1;
        } else {
            u32 z = n2_gp_imm(N, 0);
            MInst *i = n2_emit(N, M_SETCC);
            i->d = r; i->u[0] = sp[0]; i->u[1] = z; i->nu = 2; i->sub = CC_NE;
        }
        d[0] = r;
        return true;
    }
    if (!in->varying && t->kind == LF_FLOAT && s->kind == LF_INT && s->bits == 64) {
        // As the interpreter: through f64 (u64 correctly rounded), then to f32.
        u32 r = n2_vreg(N, RC_Y);
        MInst *i = n2_emit(N, s->sg ? M_CVTI2F : M_U64F);
        i->d = r; i->u[0] = sp[0]; i->nu = 1; i->w = 1;
        d[0] = t->bits == 64 ? r : n2_y_op(N, VEX_0F, VEX_F2, 0x5A, false, 0, r);   // vcvtsd2ss
        return true;
    }
    if (t->kind == LF_INT && s->kind == LF_INT) {
        if (in->varying) {
            if (s->size == 4 && t->size == 8) {   // widen: two qword halves (the source is already normalized)
                u32 a = a4;
                u8 opc = s->sg ? 0x25 : 0x35;   // vpmovsxdq / vpmovzxdq
                d[0] = n2_y_op(N, VEX_0F38, VEX_66, opc, false, 0, a);
                u32 hi = n2_vreg(N, RC_Y);
                MInst *i = n2_emit(N, M_ZEXTQ);   // the upper four lanes, widened
                i->d = hi; i->u[0] = a; i->nu = 1; i->sub = s->sg;
                d[1] = hi;
                return true;
            }
            if (s->size == 8 && t->size == 8) {
                bool same = s->bits == t->bits && s->sg == t->sg;
                d[0] = same ? sp[0] : n2_ynorm64(N, sp[0], t);
                d[1] = same ? sp[1] : n2_ynorm64(N, sp[1], t);
                return true;
            }
            if (s->size == 8) {   // narrow: the low dwords
                d[0] = n2_ynorm(N, n2_packq(N, sp[0], sp[1]), t);
                return true;
            }
            d[0] = n2_ynorm(N, a4, t);
            return true;
        }
        d[0] = t->bits == 64 ? sp[0] : n2_gp_norm(N, n2_gp_mov(N, sp[0]), t);
        return true;
    }
    if (t->kind == LF_FLOAT && s->kind == LF_FLOAT) {
        if (t->bits == s->bits) { d[0] = sp[0]; if (in->varying && t->size == 8) d[1] = sp[1]; return true; }
        if (!in->varying) {
            d[0] = t->bits == 64 ? n2_y_op(N, VEX_0F, VEX_F3, 0x5A, false, 0, sp[0])    // vcvtss2sd
                                 : n2_y_op(N, VEX_0F, VEX_F2, 0x5A, false, 0, sp[0]);   // vcvtsd2ss
            return true;
        }
        if (t->bits == 64) {   // f32 -> f64: four lanes at a time
            u32 a = sp[0];
            d[0] = n2_y_op(N, VEX_0F, VEX_NP, 0x5A, false, 0, a);              // vcvtps2pd
            d[1] = n2_y_op(N, VEX_0F, VEX_NP, 0x5A, false, 0, n2_hi128(N, a));
            return true;
        }
        d[0] = n2_join128(N, n2_y_op(N, VEX_0F, VEX_66, 0x5A, false, 0, sp[0]), n2_y_op(N, VEX_0F, VEX_66, 0x5A, false, 0, sp[1]));   // f64 -> f32
        return true;
    }
    if (t->kind == LF_FLOAT && s->kind == LF_INT && (s->bits <= 32 || s->sg)) {
        bool small = s->bits < 32 || s->sg || (s->bits == 32 && leaves(N->G, N->f->insts[in->a].type)->n == 1 && n2_below31(N, in->a));   // fits i32 (or is i64, uniform below)
        if (in->varying) {
            if (s->size == 8) return n2_no(N, "a 64-bit vector to float");
            u32 a = a4;
            if (t->bits == 32) {
                if (small) { d[0] = n2_y_op(N, VEX_0F, VEX_NP, 0x5B, false, 0, a); return true; }   // vcvtdq2ps
                u32 r = n2_vreg(N, RC_Y);
                MInst *i = n2_emit(N, M_U2F);   // u32 -> f32, correctly rounded
                i->d = r; i->u[0] = a; i->nu = 1; i->t[0] = n2_vreg(N, RC_Y); i->t[1] = n2_vreg(N, RC_Y); i->nt = 2;
                d[0] = r;
                return true;
            }
            // to f64, exactly: i32 directly; u32 as (x - 2^31) + 2^31
            u32 x = small ? a : n2_y_op(N, VEX_0F, VEX_66, 0xEF, false, a, n2_y_const(N, 0x80000000u, false));
            u32 lo = n2_y_op(N, VEX_0F, VEX_F3, 0xE6, false, 0, x);             // vcvtdq2pd
            u32 hi = n2_y_op(N, VEX_0F, VEX_F3, 0xE6, false, 0, n2_hi128(N, x));
            if (!small) {
                u32 c = n2_y_const64(N, 0x41E0000000000000ull);
                lo = n2_y_op(N, VEX_0F, VEX_66, 0x58, false, lo, c);
                hi = n2_y_op(N, VEX_0F, VEX_66, 0x58, false, hi, c);
            }
            d[0] = lo;
            d[1] = hi;
            return true;
        }
        u32 r = n2_vreg(N, RC_Y);
        MInst *i = n2_emit(N, M_CVTI2F);   // the integer is held normalized in 64 bits: exact input
        i->d = r; i->u[0] = sp[0]; i->nu = 1; i->w = t->bits == 64;
        d[0] = r;
        return true;
    }
    if (t->kind == LF_INT && s->kind == LF_FLOAT && in->varying && t->bits == 32 && t->sg && s->bits == 32) {
        // f32 -> i32 as the interpreter: NaN 0, saturating, else toward zero
        u32 r = n2_vreg(N, RC_Y);
        MInst *i = n2_emit(N, M_VF2I);
        i->d = r; i->u[0] = a4; i->nu = 1; i->t[0] = n2_vreg(N, RC_Y); i->nt = 1;
        d[0] = r;
        return true;
    }
    if (t->kind == LF_INT && s->kind == LF_FLOAT && in->varying && t->bits == 32 && !t->sg && s->bits == 32) {
        // f32 -> u32 as the interpreter (NaN 0, toward zero, saturating), in f32: m = max(x, 0) (NaN and
        // negatives: 0); from 2^31 on, 2^31 off first (exact there) and bit 31 back after; 2^32 on: all ones
        u32 m = n2_y_op(N, VEX_0F, VEX_NP, 0x5F, false, a4, n2_y_const(N, 0, false));              // vmaxps
        u32 c31 = n2_y_const(N, 0x4F000000u, false);                                                // 2^31
        u32 big = n2_y_opi(N, VEX_0F, VEX_NP, 0xC2, m, c31, 0x1D);                                  // m >= 2^31
        u32 y = n2_y_op(N, VEX_0F, VEX_NP, 0x5C, false, m, n2_y_op(N, VEX_0F, VEX_NP, 0x54, false, big, c31));
        u32 r = n2_y_op(N, VEX_0F, VEX_F3, 0x5B, false, 0, y);                                     // vcvttps2dq
        r = n2_y_op(N, VEX_0F, VEX_66, 0xEF, false, r, n2_vshift(N, big, 6, 31));                   // bit 31 back
        u32 sat = n2_y_opi(N, VEX_0F, VEX_NP, 0xC2, m, n2_y_const(N, 0x4F800000u, false), 0x1D);   // m >= 2^32
        d[0] = n2_y_op(N, VEX_0F, VEX_66, 0xEB, false, r, sat);
        return true;
    }
    if (t->kind == LF_INT && s->kind == LF_FLOAT && t->bits == 64 && in->varying) {
        u32 lo, hi;
        if (s->bits == 64) { lo = sp[0]; hi = sp[1]; }
        else { lo = n2_y_op(N, VEX_0F, VEX_NP, 0x5A, false, 0, a4); hi = n2_y_op(N, VEX_0F, VEX_NP, 0x5A, false, 0, n2_hi128(N, a4)); }
        n2_y_store(N, VR_RSP, F_SCRATCH, lo);
        n2_y_store(N, VR_RSP, F_SCRATCH + 32, hi);
        MInst *i = n2_emit(N, M_F2I64V);
        i->sub = t->sg; i->t[0] = n2_vreg(N, RC_Y); i->t[1] = n2_vreg(N, RC_Y); i->nt = 2;
        d[0] = n2_y_load(N, VR_RSP, F_SCRATCH + 64);
        d[1] = n2_y_load(N, VR_RSP, F_SCRATCH + 96);
        return true;
    }
    if (t->kind == LF_INT && s->kind == LF_FLOAT && t->bits > 32 && !in->varying) {
        // To a 64-bit integer (or 33..63 bits, saturating at 64 and then narrowed: only i64/u64 are exact here)
        if (t->bits != 64) return n2_no(N, "a float to this integer");
        u32 x = s->bits == 64 ? sp[0] : n2_y_op(N, VEX_0F, VEX_F3, 0x5A, false, 0, sp[0]);   // vcvtss2sd
        u32 r = n2_vreg(N, RC_GP);
        MInst *i = n2_emit(N, M_F2I64);
        i->d = r; i->u[0] = x; i->nu = 1; i->sub = t->sg; i->t[0] = n2_vreg(N, RC_Y); i->nt = 1;
        d[0] = r;
        return true;
    }
    if (t->kind == LF_INT && s->kind == LF_FLOAT && t->bits <= 32) {
        // As the interpreter, in f64 (every bound exact): NaN 0, then toward
        // zero, saturating to the target's range.
        double lo = t->sg ? -(double)(1ull << (t->bits - 1)) : 0.0;
        double hi = t->sg ? (double)((1ull << (t->bits - 1)) - 1) : (double)((1ull << t->bits) - 1);
        u64 lob, hib, off = 0x41E0000000000000ull;   // 2^31
        memcpy(&lob, &lo, 8);
        memcpy(&hib, &hi, 8);
        u32 halves[2], nh = in->varying ? 2 : 1;
        if (!in->varying) halves[0] = s->bits == 64 ? sp[0] : n2_y_op(N, VEX_0F, VEX_F3, 0x5A, false, 0, sp[0]);   // vcvtss2sd
        else if (s->bits == 64) { halves[0] = sp[0]; halves[1] = sp[1]; }
        else { halves[0] = n2_y_op(N, VEX_0F, VEX_NP, 0x5A, false, 0, a4); halves[1] = n2_y_op(N, VEX_0F, VEX_NP, 0x5A, false, 0, n2_hi128(N, a4)); }
        bool big_u = !t->sg && t->bits == 32;
        for (u32 h = 0; h < nh; h++) {
            u32 x = halves[h];
            u32 nan = n2_y_opi(N, VEX_0F, VEX_66, 0xC2, x, x, 3);                  // vcmppd unordered
            x = n2_y_op(N, VEX_0F, VEX_66, 0x55, false, nan, x);                     // vandnpd: NaN -> 0
            x = n2_y_opi(N, VEX_0F3A, VEX_66, 0x09, 0, x, 11);                       // vroundpd toward zero
            x = n2_y_op(N, VEX_0F, VEX_66, 0x5F, false, x, n2_y_const64(N, lob));    // vmaxpd
            x = n2_y_op(N, VEX_0F, VEX_66, 0x5D, false, x, n2_y_const64(N, hib));    // vminpd
            if (!in->varying) {
                u32 r = n2_vreg(N, RC_GP);
                MInst *c = n2_emit(N, M_CVTT2SI);   // exact: |x| < 2^32
                c->d = r; c->u[0] = x; c->nu = 1;
                d[0] = r;
                return true;
            }
            if (big_u) x = n2_y_op(N, VEX_0F, VEX_66, 0x5C, false, x, n2_y_const64(N, off));   // vsubpd 2^31
            halves[h] = n2_y_op(N, VEX_0F, VEX_66, 0xE6, false, 0, x);                         // vcvttpd2dq
        }
        u32 r = n2_join128(N, halves[0], halves[1]);
        if (big_u) r = n2_y_op(N, VEX_0F, VEX_66, 0xEF, false, r, n2_y_const(N, 0x80000000u, false));
        d[0] = r;
        return true;
    }
    return n2_no(N, "this conversion");
}


static bool n2_convert(N2 *N, IrValue v, IrInst *in) {
    if (!n2_type_ok(N, in->type) || !n2_type_ok(N, vt2(N, in->a))) return n2_no(N, "a converted type");
    NLeaves *ts = leaves(N->G, in->type), *ss = leaves(N->G, vt2(N, in->a));
    if (ts->n != ss->n) return n2_no(N, "converting aggregates");
    bool svary = vy2(N, in->a);
    u32 *d = n2_parts_new(N, v, n2_nparts(N, in->type, in->varying));
    u32 *src = n2_parts(N, in->a);
    for (u32 li = 0; li < ts->n; li++) {
        u32 dp = n2_leaf_part(N, in->type, in->varying, li), sp = n2_leaf_part(N, vt2(N, in->a), svary, li);
        if (!n2_conv_leaf(N, in, ts->n == 1 ? in->a : 0, svary, &src[sp], &ss->l[li], &ts->l[li], &d[dp])) return false;
    }
    return true;
}

// The member's leaves of an aggregate type: first leaf index and count.
static bool n2_member_leaves(N2 *N, TypeId t, u32 member, u32 *first, u32 *count) {
    const Type ty = *type_get(N->G->t, t);
    TypeId mt = 0;
    u32 before = 0;
    switch ((TypeKind)ty.kind) {
    case TY_VECTOR: case TY_ARRAY: mt = ty.elem; before = member * leaves(N->G, mt)->n; break;
    case TY_MATRIX: {   // a column: `bits` rows
        u32 per = leaves(N->G, ty.elem)->n * ty.bits;
        *first = member * per; *count = per;
        return member < ty.count;
    }
    case TY_TUPLE:
        if (member >= type_tuple_count(N->G->t, t)) return false;
        for (u32 i = 0; i < member; i++) before += leaves(N->G, type_tuple_elem(N->G->t, t, i))->n;
        mt = type_tuple_elem(N->G->t, t, member);
        break;
    case TY_STRUCT: case TY_RESOURCES: {
        Symbol *s = N->G->c->syms[ty.decl];
        if (member >= s->field_count) return false;
        for (u32 i = 0; i < member; i++) before += leaves(N->G, s->fields[i].type)->n;
        mt = s->fields[member].type;
        break;
    }
    case TY_SLICE: before = member; *first = before; *count = 1; return member < 2;
    default: return false;
    }
    *first = before;
    *count = leaves(N->G, mt)->n;
    return true;
}

// Lane's min and max (a NaN operand gives the other), as the first backend.
static u32 n2_fminmax_w(N2 *N, u32 a, u32 b, bool is_max, bool dbl) {
    u32 r = n2_vreg(N, RC_Y);
    MInst *i = n2_emit(N, M_VMINMAX);
    i->d = r; i->u[0] = a; i->u[1] = b; i->nu = 2; i->sub = is_max; i->w = dbl;
    i->t[0] = n2_vreg(N, RC_Y); i->nt = 1;
    return r;
}

static u32 n2_fminmax(N2 *N, u32 a, u32 b, bool is_max) { return n2_fminmax_w(N, a, b, is_max, false); }

// One element-wise f64 math operation on a register of f64s (both halves, or a scalar).
static u32 n2_math64(N2 *N, u32 kind, u32 a, u32 b, u32 c) {
    switch (kind) {
    case MATH_SQRT:  return n2_y_op(N, VEX_0F, VEX_66, 0x51, false, 0, a);
    case MATH_FLOOR: return n2_y_opi(N, VEX_0F3A, VEX_66, 0x09, 0, a, 9);
    case MATH_CEIL:  return n2_y_opi(N, VEX_0F3A, VEX_66, 0x09, 0, a, 10);
    case MATH_ROUND: return n2_y_opi(N, VEX_0F3A, VEX_66, 0x09, 0, a, 8);
    case MATH_ABS:   return n2_y_op(N, VEX_0F, VEX_66, 0x54, false, a, n2_y_const64(N, 0x7FFFFFFFFFFFFFFFull));
    case MATH_MIN:   return n2_fminmax_w(N, a, b, false, true);
    case MATH_MAX:   return n2_fminmax_w(N, a, b, true, true);
    case MATH_CLAMP: return n2_fminmax_w(N, n2_fminmax_w(N, a, b, true, true), c, false, true);
    default:         return 0;
    }
}

// Uniform integer min and max: compare and move.
static u32 n2_iminmax(N2 *N, u32 a, u32 b, bool is_max, bool sg) {
    u32 r = n2_vreg(N, RC_GP);
    MInst *i = n2_emit(N, M_MINMAXI);
    i->d = r; i->u[0] = a; i->u[1] = b; i->nu = 2; i->sub = is_max; i->w = sg;
    return r;
}

static bool n2_math_uniform(N2 *N, IrValue v, IrInst *in) {
    if (!n2_type_ok(N, in->type) || !n2_type_ok(N, vt2(N, in->a))) return n2_no(N, "math on this type");
    NLeaves *la = leaves(N->G, vt2(N, in->a));
    for (u32 i = 0; i < la->n; i++) if ((la->l[i].kind == LF_FLOAT && la->l[i].size != 4) || la->l[i].kind == LF_BOOL) return n2_no(N, "math on these leaves");
    bool fl = la->l[0].kind == LF_FLOAT, sg = la->l[0].sg;
    u32 kind = in->imm, n = la->n;
    u32 *d = n2_parts_new(N, v, leaves(N->G, in->type)->n);
    u32 *pa = n2_parts(N, in->a), *pb = in->b ? n2_parts(N, in->b) : NULL, *pc = in->c ? n2_parts(N, in->c) : NULL;
    u32 nb = in->b ? leaves(N->G, vt2(N, in->b))->n : 0, nc = in->c ? leaves(N->G, vt2(N, in->c))->n : 0;
    if (fl) {
        // the vector sequences on the scalars' registers (the low lane is the value)
        if (kind == MATH_DOT || kind == MATH_LENGTH || kind == MATH_NORMALIZE) {
            u32 acc = 0;   // the first product, then a fused multiply-add per element (as the interpreter)
            for (u32 i = 0; i < n; i++) {
                u32 b = kind == MATH_DOT ? pb[i] : pa[i];
                acc = i ? n2_fma3(N, pa[i], b, acc, false, true) : n2_y_op(N, VEX_0F, VEX_NP, VPS_MUL, false, pa[i], b);
            }
            if (kind == MATH_DOT) { d[0] = acc; return true; }
            u32 len = n2_y_op(N, VEX_0F, VEX_NP, VPS_SQRT, false, 0, acc);
            if (kind == MATH_LENGTH) { d[0] = len; return true; }
            for (u32 i = 0; i < n; i++) d[i] = n2_y_op(N, VEX_0F, VEX_NP, VPS_DIV, false, pa[i], len);
            return true;
        }
        if (kind == MATH_CROSS) {
            for (u32 i = 0; i < 3; i++) {
                u32 j = (i + 1) % 3, q = (i + 2) % 3;
                u32 x1 = n2_y_op(N, VEX_0F, VEX_NP, VPS_MUL, false, pa[j], pb[q]);
                u32 x2 = n2_y_op(N, VEX_0F, VEX_NP, VPS_MUL, false, pa[q], pb[j]);
                d[i] = n2_y_op(N, VEX_0F, VEX_NP, VPS_SUB, false, x1, x2);
            }
            return true;
        }
        for (u32 li = 0; li < leaves(N->G, in->type)->n; li++) {
            u32 a = pa[li], b = pb ? pb[nb == 1 ? 0 : li] : 0, c = pc ? pc[nc == 1 ? 0 : li] : 0;
            switch (kind) {
            case MATH_SQRT:  d[li] = n2_y_op(N, VEX_0F, VEX_NP, VPS_SQRT, false, 0, a); break;
            case MATH_FLOOR: d[li] = n2_y_opi(N, VEX_0F3A, VEX_66, 0x08, 0, a, 9); break;
            case MATH_CEIL:  d[li] = n2_y_opi(N, VEX_0F3A, VEX_66, 0x08, 0, a, 10); break;
            case MATH_ROUND: d[li] = n2_y_opi(N, VEX_0F3A, VEX_66, 0x08, 0, a, 8); break;
            case MATH_ABS: {
                u32 m = n2_y_op(N, VEX_0F, VEX_NP, VPS_MUL, false, a, n2_y_const(N, 0x3F800000u, false));
                d[li] = n2_y_op(N, VEX_0F, VEX_NP, VPS_AND, false, m, n2_y_const(N, 0x7FFFFFFFu, false));
                break;
            }
            case MATH_MIN: d[li] = n2_fminmax(N, a, b, false); break;
            case MATH_MAX: d[li] = n2_fminmax(N, a, b, true); break;
            case MATH_CLAMP: d[li] = n2_fminmax(N, n2_fminmax(N, a, b, true), c, false); break;
            default: return n2_no(N, "this uniform float math");
            }
        }
        return true;
    }
    for (u32 li = 0; li < leaves(N->G, in->type)->n; li++) {
        u32 a = pa[li], b = pb ? pb[nb == 1 ? 0 : li] : 0, c = pc ? pc[nc == 1 ? 0 : li] : 0;
        NLeaf *l = lf2(N, v, li);
        // Held normalized in 64 bits: comparisons there are the type's.
        switch (kind) {
        case MATH_POPCOUNT: case MATH_CLZ: case MATH_CTZ: {
            u32 r = n2_vreg(N, RC_GP);
            MInst *i = n2_emit(N, M_BITCNT);
            i->d = r; i->u[0] = a; i->nu = 1; i->sub = (u8)(kind == MATH_POPCOUNT ? 0 : kind == MATH_CLZ ? 1 : 2);
            i->imm8 = (u8)la->l[li].bits;
            d[li] = r;
            break;
        }
        case MATH_MIN: d[li] = n2_iminmax(N, a, b, false, sg); break;
        case MATH_MAX: d[li] = n2_iminmax(N, a, b, true, sg); break;
        case MATH_CLAMP: d[li] = n2_iminmax(N, n2_iminmax(N, a, b, true, sg), c, false, sg); break;
        case MATH_ABS: {
            if (!sg) { d[li] = a; break; }
            u32 r = n2_vreg(N, RC_GP);
            MInst *i = n2_emit(N, M_ABSI);
            i->d = r; i->u[0] = a; i->nu = 1;
            d[li] = n2_gp_norm(N, r, l);
            break;
        }
        default: return n2_no(N, "this uniform integer math");
        }
    }
    return true;
}

// A C helper (float in, float out) on each lane of one leaf: operand j's
// lanes go to the scratch area at + 64 j, the results come back from + 192.
// args[j]: the operand's register (two qword halves for varying f64). f32
// values are flushed on the way, as the interpreter reads and writes them.
static void n2_call_lanes(N2 *N, bool varying, bool dbl, u32 args[][2], u32 nargs, const void *fn, u32 out[2]) {
    u32 one = dbl ? 0 : n2_y_const(N, 0x3F800000u, false);
    for (u32 j = 0; j < nargs; j++) {
        i32 at = F_SCRATCH + 64 * (i32)j;
        if (varying && dbl) {
            n2_y_store(N, VR_RSP, at, args[j][0]);
            n2_y_store(N, VR_RSP, at + 32, args[j][1]);
        } else if (varying) {
            n2_y_store(N, VR_RSP, at, n2_y_op(N, VEX_0F, VEX_NP, VPS_MUL, false, args[j][0], one));
        } else {
            u32 r = dbl ? args[j][0] : n2_y_op(N, VEX_0F, VEX_NP, VPS_MUL, false, args[j][0], one);
            MInst *st = n2_emit(N, M_SSTORE);
            st->u[0] = r; st->nu = 1; st->has_m = 1; st->m = (MMem){ VR_RSP, 0, 1, at }; st->w = dbl;
        }
    }
    MInst *c = n2_emit(N, M_MATHCALL);
    c->imm = (i64)(uintptr_t)fn;
    c->aux = varying ? NL : 1;
    c->aux2 = nargs;
    c->w = dbl;
    if (varying && dbl) {
        out[0] = n2_y_load(N, VR_RSP, F_SCRATCH + 192);
        out[1] = n2_y_load(N, VR_RSP, F_SCRATCH + 224);
    } else if (varying) {
        out[0] = n2_y_op(N, VEX_0F, VEX_NP, VPS_MUL, false, n2_y_load(N, VR_RSP, F_SCRATCH + 192), one);
    } else {
        u32 r = n2_vreg(N, RC_Y);
        MInst *ld = n2_emit(N, M_SLOAD);
        ld->d = r; ld->has_m = 1; ld->m = (MMem){ VR_RSP, 0, 1, F_SCRATCH + 192 }; ld->w = dbl;
        out[0] = dbl ? r : n2_y_op(N, VEX_0F, VEX_NP, VPS_MUL, false, r, one);
    }
}

// The operand's register(s) for leaf idx: two halves for varying 8-byte leaves.
static void n2_leaf_regs(N2 *N, IrValue o, u32 idx, bool varying, u32 out[2]) {
    NLeaf *l = &leaves(N->G, vt2(N, o))->l[idx];
    u32 part = n2_leaf_part(N, vt2(N, o), vy2(N, o), idx);
    out[1] = 0;
    if (!varying) { out[0] = n2_parts(N, o)[part]; return; }
    if (l->size == 8) { n2_yq(N, o, part, out); return; }
    out[0] = n2_y(N, o, part);
}

// sin, cos, exp, log, pow, atan2 and fma: the C helpers the first backend calls.
static bool n2_math_call(N2 *N, IrValue v, IrInst *in) {
    if (!n2_type_ok(N, in->type)) return n2_no(N, "math of this type");
    NLeaves *ls = leaves(N->G, in->type);
    bool dbl = ls->l[0].size == 8;
    for (u32 li = 0; li < ls->n; li++) if (ls->l[li].kind != LF_FLOAT || ls->l[li].size != ls->l[0].size) return n2_no(N, "math on these leaves");
    u32 kind = in->imm;
    IrValue ops[3] = { in->a, in->b, in->c };
    u32 nargs = kind == MATH_FMA ? 3 : kind == MATH_POW || kind == MATH_ATAN2 ? 2 : 1;
    for (u32 j = 0; j < nargs; j++) if (!ops[j] || (!in->varying && vy2(N, ops[j]))) return n2_no(N, "math operands");
    const void *fn = dbl ? (kind == MATH_FMA ? (const void *)nh_fma : kind == MATH_SIN ? (const void *)nh_sin : kind == MATH_COS ? (const void *)nh_cos : kind == MATH_TAN ? (const void *)nh_tan
                                : kind == MATH_EXP ? (const void *)nh_exp : kind == MATH_LOG ? (const void *)nh_log : kind == MATH_ATAN2 ? (const void *)nh_atan2 : (const void *)nh_pow)
                         : (kind == MATH_FMA ? (const void *)nh_fmaf : kind == MATH_SIN ? (const void *)nh_sinf : kind == MATH_COS ? (const void *)nh_cosf : kind == MATH_TAN ? (const void *)nh_tanf
                                : kind == MATH_EXP ? (const void *)nh_expf : kind == MATH_LOG ? (const void *)nh_logf : kind == MATH_ATAN2 ? (const void *)nh_atan2f : (const void *)nh_powf);
    u32 *d = n2_parts_new(N, v, n2_nparts(N, in->type, in->varying));
    u32 k = 0;
    for (u32 li = 0; li < ls->n; li++) {
        u32 args[3][2];
        for (u32 j = 0; j < nargs; j++) n2_leaf_regs(N, ops[j], leaves(N->G, vt2(N, ops[j]))->n == 1 ? 0 : li, in->varying, args[j]);
        u32 out[2];
        n2_call_lanes(N, in->varying, dbl, args, nargs, fn, out);
        d[k++] = out[0];
        if (in->varying && dbl) d[k++] = out[1];
    }
    return true;
}

// Integer operations AVX2 has no instruction for, lane by lane in GP
// registers: operand j's lanes as qwords at F_SCRATCH + 64 j, the results
// (qwords) back from F_SCRATCH + 192.

// The qword halves of operand o's leaf li (4-byte lanes widened by their sign).
static void n2_qhalves(N2 *N, IrValue o, u32 li, u32 out[2]) {
    NLeaf *l = lf2(N, o, li);
    u32 part = n2_leaf_part(N, vt2(N, o), vy2(N, o), li);
    if (l->size == 8) { n2_yq(N, o, part, out); return; }
    u32 c = n2_y(N, o, part);
    out[0] = n2_y_op(N, VEX_0F38, VEX_66, l->sg ? 0x25 : 0x35, false, 0, c);
    out[1] = n2_vreg(N, RC_Y);
    MInst *z = n2_emit(N, M_ZEXTQ);
    z->d = out[1]; z->u[0] = c; z->nu = 1; z->sub = l->sg;
}

static void n2_int_lanes(N2 *N, u8 op, u32 code, IrValue *ops, u32 *lis, u32 nargs, NLeaf *sl, NLeaf *rl, u32 *out) {
    for (u32 j = 0; j < nargs; j++) {
        u32 q[2];
        n2_qhalves(N, ops[j], lis[j], q);
        n2_y_store(N, VR_RSP, F_SCRATCH + 64 * (i32)j, q[0]);
        n2_y_store(N, VR_RSP, F_SCRATCH + 64 * (i32)j + 32, q[1]);
    }
    MInst *i = n2_emit(N, M_ILANES);
    i->sub = op; i->imm8 = (u8)sl->bits; i->w = sl->sg; i->aux = code; i->aux2 = nargs;
    u32 lo = n2_y_load(N, VR_RSP, F_SCRATCH + 192), hi = n2_y_load(N, VR_RSP, F_SCRATCH + 224);
    if (rl->kind == LF_FLOAT) {   // f64s (IL_I2F)
        if (rl->bits == 64) { out[0] = lo; out[1] = hi; }
        else out[0] = n2_join128(N, n2_y_op(N, VEX_0F, VEX_66, 0x5A, false, 0, lo), n2_y_op(N, VEX_0F, VEX_66, 0x5A, false, 0, hi));   // vcvtpd2ps
        return;
    }
    if (rl->size == 8) { out[0] = n2_ynorm64(N, lo, rl); out[1] = n2_ynorm64(N, hi, rl); }
    else out[0] = n2_ynorm(N, n2_packq(N, lo, hi), rl);
}

// Varying integer math done lane by lane: bit counts and bit operations, and
// 64-bit min, max, abs and clamp.
static bool n2_math_int_lanes(N2 *N, IrValue v, IrInst *in) {
    NLeaves *ls = leaves(N->G, in->type), *la = leaves(N->G, vt2(N, in->a));
    u32 kind = in->imm;
    u32 *d = n2_parts_new(N, v, n2_nparts(N, in->type, true));
    u32 k = 0;
    for (u32 li = 0; li < ls->n; li++) {
        NLeaf *sl = &la->l[li < la->n ? li : 0], *rl = &ls->l[li];
        if (sl->kind != LF_INT) return n2_no(N, "math on these leaves");
        IrValue ops[3] = { in->a, in->b, in->c };
        u32 lis[3] = { li, 0, 0 }, nargs = 1, code = 0;
        u8 op;
        switch (kind) {
        case MATH_POPCOUNT: op = IL_POPCNT; break;
        case MATH_CLZ:      op = IL_CLZ; break;
        case MATH_CTZ:      op = IL_CTZ; break;
        case MATH_BIT_REVERSE: op = IL_BITOP; code = LANE_BITOP_REVERSE; break;
        case MATH_BYTE_SWAP:   op = IL_BITOP; code = LANE_BITOP_BYTE_SWAP; break;
        case MATH_ROTL:        op = IL_BITOP; code = LANE_BITOP_ROTL; nargs = 2; break;   // the amount: b's first component, as the interpreter
        case MATH_ROTR:        op = IL_BITOP; code = LANE_BITOP_ROTR; nargs = 2; break;
        case MATH_MIN: op = IL_MIN; nargs = 2; break;
        case MATH_MAX: op = IL_MAX; nargs = 2; break;
        case MATH_ABS: op = IL_ABS; break;
        case MATH_CLAMP: op = IL_CLAMP; nargs = 3; break;
        default: return n2_no(N, "this integer math");
        }
        if (op != IL_BITOP && nargs >= 2) {
            lis[1] = leaves(N->G, vt2(N, in->b))->n == 1 ? 0 : li;
            if (nargs == 3) lis[2] = leaves(N->G, vt2(N, in->c))->n == 1 ? 0 : li;
        }
        n2_int_lanes(N, op, code << 8 | sl->bits, ops, lis, nargs, sl, rl, &d[k]);
        k += rl->size == 8 ? 2 : 1;
    }
    return true;
}

// x * y + z rounded once: vfmadd/vfmsub/vfnmadd/vfnmsub (packed for a gang, scalar for a uniform).
// mode: 0 fmadd (+x*y+z), 1 fmsub (+x*y-z), 2 fnmadd (-x*y+z), 3 fnmsub (-x*y-z).
static u32 n2_fma3m(N2 *N, u32 x, u32 y, u32 z, bool dbl, bool scalar, u32 mode) {
    u32 d = n2_vreg(N, RC_Y);
    MInst *i = n2_emit(N, M_FMA);
    i->d = d; i->u[0] = x; i->u[1] = y; i->u[2] = z; i->nu = 3;
    i->w = dbl; i->sub = scalar; i->aux = mode;
    return d;
}

static u32 n2_fma3(N2 *N, u32 x, u32 y, u32 z, bool dbl, bool scalar) {
    return n2_fma3m(N, x, y, z, dbl, scalar, 0);
}

static bool n2_fma(N2 *N, IrValue v, IrInst *in) {
    if (!n2_type_ok(N, in->type)) return n2_no(N, "fma of this type");
    NLeaves *ls = leaves(N->G, in->type);
    bool dbl = ls->l[0].size == 8;
    for (u32 li = 0; li < ls->n; li++) if (ls->l[li].kind != LF_FLOAT || ls->l[li].size != ls->l[0].size) return n2_no(N, "fma on these leaves");
    IrValue ops[3] = { in->a, in->b, in->c };
    for (u32 j = 0; j < 3; j++) if (!ops[j] || (!in->varying && vy2(N, ops[j]))) return n2_no(N, "fma operands");
    // Fold negated operands into vfmsub / vfnmadd / vfnmsub (exact under FTZ/IEEE-754).
    u32 mode = 0;
    if (N->f->insts[ops[0]].op == IR_NEG && N->pv[N->f->insts[ops[0]].a]) { ops[0] = N->f->insts[ops[0]].a; mode ^= 2; }
    else if (N->f->insts[ops[1]].op == IR_NEG && N->pv[N->f->insts[ops[1]].a]) { ops[1] = N->f->insts[ops[1]].a; mode ^= 2; }
    if (N->f->insts[ops[2]].op == IR_NEG && N->pv[N->f->insts[ops[2]].a]) { ops[2] = N->f->insts[ops[2]].a; mode ^= 1; }
    u32 *d = n2_parts_new(N, v, n2_nparts(N, in->type, in->varying));
    u32 k = 0, nh = in->varying && dbl ? 2 : 1;
    for (u32 li = 0; li < ls->n; li++) {
        u32 r[3][2];
        for (u32 j = 0; j < 3; j++) n2_leaf_regs(N, ops[j], leaves(N->G, vt2(N, ops[j]))->n == 1 ? 0 : li, in->varying, r[j]);
        for (u32 h = 0; h < nh; h++) d[k++] = n2_fma3m(N, r[0][h], r[1][h], r[2][h], dbl, !in->varying, mode);
    }
    return true;
}

static bool n2_math(N2 *N, IrValue v, IrInst *in) {
    if (in->imm == MATH_FMA && n2_type_ok(N, vt2(N, in->a)) && lf2(N, in->a, 0)->kind == LF_FLOAT) return n2_fma(N, v, in);
    {
        u32 kind = in->imm;
        if ((kind == MATH_SIN || kind == MATH_COS || kind == MATH_TAN || kind == MATH_EXP || kind == MATH_LOG || kind == MATH_POW || kind == MATH_ATAN2 || kind == MATH_FMA) &&
            n2_type_ok(N, vt2(N, in->a)) && lf2(N, in->a, 0)->kind == LF_FLOAT)
            return n2_math_call(N, v, in);
    }
    if (n2_type_ok(N, vt2(N, in->a)) && lf2(N, in->a, 0)->kind == LF_FLOAT && lf2(N, in->a, 0)->bits == 64) {
        // f64: each leaf (two halves when varying, the scalar when uniform)
        if (!n2_type_ok(N, in->type)) return n2_no(N, "f64 math of this type");
        u32 nl = leaves(N->G, in->type)->n;
        u32 *d = n2_parts_new(N, v, n2_nparts(N, in->type, in->varying));
        u32 k = 0;
        u32 kind = in->imm;
        if (kind == MATH_DOT || kind == MATH_LENGTH || kind == MATH_NORMALIZE || kind == MATH_CROSS) {
            // As the interpreter: every product and sum rounded, in order (per half when varying).
            u32 na = leaves(N->G, vt2(N, in->a))->n, nh = in->varying ? 2 : 1;
            u32 A[16][2], B[16][2];
            if (na > 16) return n2_no(N, "f64 math on a vector this long");
            for (u32 i = 0; i < na; i++) {
                n2_leaf_regs(N, in->a, i, in->varying, A[i]);
                if (in->b) n2_leaf_regs(N, in->b, i, in->varying, B[i]);
            }
            for (u32 h = 0; h < nh; h++) {
                if (kind == MATH_CROSS) {
                    for (u32 i = 0; i < 3; i++) {
                        u32 j = (i + 1) % 3, q = (i + 2) % 3;
                        u32 x1 = n2_y_op(N, VEX_0F, VEX_66, 0x59, false, A[j][h], B[q][h]);
                        u32 x2 = n2_y_op(N, VEX_0F, VEX_66, 0x59, false, A[q][h], B[j][h]);
                        d[i * nh + h] = n2_y_op(N, VEX_0F, VEX_66, 0x5C, false, x1, x2);
                    }
                    continue;
                }
                u32 acc = 0;   // the first product, then a fused multiply-add per element (as the interpreter)
                for (u32 i = 0; i < na; i++) {
                    u32 y = kind == MATH_DOT ? B[i][h] : A[i][h];
                    acc = i ? n2_fma3(N, A[i][h], y, acc, true, !in->varying) : n2_y_op(N, VEX_0F, VEX_66, 0x59, false, A[i][h], y);
                }
                if (kind == MATH_DOT) { d[h] = acc; continue; }
                u32 len = n2_y_op(N, VEX_0F, VEX_66, 0x51, false, 0, acc);
                if (kind == MATH_LENGTH) { d[h] = len; continue; }
                for (u32 i = 0; i < na; i++) d[i * nh + h] = n2_y_op(N, VEX_0F, VEX_66, 0x5E, false, A[i][h], len);
            }
            return true;
        }
        for (u32 li = 0; li < nl; li++) {
            u32 nb = in->b ? leaves(N->G, vt2(N, in->b))->n : 0, nc = in->c ? leaves(N->G, vt2(N, in->c))->n : 0;
            if (in->varying) {
                u32 a[2], b[2] = { 0, 0 }, c[2] = { 0, 0 };
                n2_yq(N, in->a, n2_leaf_part(N, vt2(N, in->a), vy2(N, in->a), li), a);
                if (in->b) n2_yq(N, in->b, n2_leaf_part(N, vt2(N, in->b), vy2(N, in->b), nb == 1 ? 0 : li), b);
                if (in->c) n2_yq(N, in->c, n2_leaf_part(N, vt2(N, in->c), vy2(N, in->c), nc == 1 ? 0 : li), c);
                for (u32 q = 0; q < 2; q++) {
                    u32 r = n2_math64(N, in->imm, a[q], b[q], c[q]);
                    if (!r) return n2_no(N, "this f64 math");
                    d[k++] = r;
                }
            } else {
                u32 a = n2_parts(N, in->a)[li];
                u32 b = in->b ? n2_parts(N, in->b)[nb == 1 ? 0 : li] : 0, c = in->c ? n2_parts(N, in->c)[nc == 1 ? 0 : li] : 0;
                u32 r = n2_math64(N, in->imm, a, b, c);
                if (!r) return n2_no(N, "this f64 math");
                d[k++] = r;
            }
        }
        return true;
    }
    if (!in->varying) return n2_math_uniform(N, v, in);
    if (n2_type_ok(N, vt2(N, in->a)) && n2_type_ok(N, in->type) && lf2(N, in->a, 0)->kind == LF_INT) {
        u32 kind = in->imm;
        bool wide = false;
        NLeaves *la = leaves(N->G, vt2(N, in->a));
        for (u32 i = 0; i < la->n; i++) wide |= la->l[i].size == 8;
        if (wide || kind == MATH_POPCOUNT || kind == MATH_CLZ || kind == MATH_CTZ || kind == MATH_BIT_REVERSE ||
            kind == MATH_BYTE_SWAP || kind == MATH_ROTL || kind == MATH_ROTR)
            return n2_math_int_lanes(N, v, in);
    }
    if (!n2_type_ok(N, in->type) || !n2_type_ok(N, vt2(N, in->a))) return n2_no(N, "math on this type");
    NLeaves *la = leaves(N->G, vt2(N, in->a));
    for (u32 i = 0; i < la->n; i++) if (la->l[i].size != 4 || la->l[i].kind == LF_BOOL) return n2_no(N, "math on these leaves");
    if (in->b && n2_nparts(N, vt2(N, in->b), true) != leaves(N->G, vt2(N, in->b))->n) return n2_no(N, "math on wide operands");
    bool fl = la->l[0].kind == LF_FLOAT, sg = la->l[0].sg;
    u32 kind = in->imm, n = la->n;
    u32 *d = n2_parts_new(N, v, n2_nparts(N, in->type, true));
    if (fl && (kind == MATH_DOT || kind == MATH_LENGTH || kind == MATH_NORMALIZE)) {
        // a[0] * b[0], then a fused multiply-add per element (each rounded once), as the interpreter.
        u32 acc = 0;
        for (u32 i = 0; i < n; i++) {
            u32 a = n2_y(N, in->a, i);
            u32 b = kind == MATH_DOT ? n2_y(N, in->b, i) : a;
            acc = i ? n2_fma3(N, a, b, acc, false, false) : n2_y_op(N, VEX_0F, VEX_NP, VPS_MUL, false, a, b);
        }
        if (kind == MATH_DOT) { d[0] = acc; return true; }
        u32 len = n2_y_op(N, VEX_0F, VEX_NP, VPS_SQRT, false, 0, acc);
        if (kind == MATH_LENGTH) { d[0] = len; return true; }
        for (u32 i = 0; i < n; i++) d[i] = n2_y_op(N, VEX_0F, VEX_NP, VPS_DIV, false, n2_y(N, in->a, i), len);
        return true;
    }
    if (fl && kind == MATH_CROSS) {
        for (u32 i = 0; i < 3; i++) {
            u32 j = (i + 1) % 3, q = (i + 2) % 3;
            u32 x1 = n2_y_op(N, VEX_0F, VEX_NP, VPS_MUL, false, n2_y(N, in->a, j), n2_y(N, in->b, q));
            u32 x2 = n2_y_op(N, VEX_0F, VEX_NP, VPS_MUL, false, n2_y(N, in->a, q), n2_y(N, in->b, j));
            d[i] = n2_y_op(N, VEX_0F, VEX_NP, VPS_SUB, false, x1, x2);
        }
        return true;
    }
    u32 nout = leaves(N->G, in->type)->n;
    for (u32 li = 0; li < nout; li++) {
        u32 a = n2_y(N, in->a, li);
        u32 b = in->b ? n2_y(N, in->b, leaves(N->G, vt2(N, in->b))->n == 1 ? 0 : li) : 0;
        u32 c = in->c ? n2_y(N, in->c, leaves(N->G, vt2(N, in->c))->n == 1 ? 0 : li) : 0;
        u32 r = 0;
        if (fl) {
            switch (kind) {
            case MATH_SQRT:  r = n2_y_op(N, VEX_0F, VEX_NP, VPS_SQRT, false, 0, a); break;
            case MATH_FLOOR: r = n2_y_opi(N, VEX_0F3A, VEX_66, 0x08, 0, a, 9); break;
            case MATH_CEIL:  r = n2_y_opi(N, VEX_0F3A, VEX_66, 0x08, 0, a, 10); break;
            case MATH_ROUND: r = n2_y_opi(N, VEX_0F3A, VEX_66, 0x08, 0, a, 8); break;
            case MATH_ABS: {   // * 1.0 flushes a denormal, as the interpreter reads it
                u32 m = n2_y_op(N, VEX_0F, VEX_NP, VPS_MUL, false, a, n2_y_const(N, 0x3F800000u, false));
                r = n2_y_op(N, VEX_0F, VEX_NP, VPS_AND, false, m, n2_y_const(N, 0x7FFFFFFFu, false));
                break;
            }
            case MATH_MIN: r = n2_fminmax(N, a, b, false); break;
            case MATH_MAX: r = n2_fminmax(N, a, b, true); break;
            case MATH_CLAMP: r = n2_fminmax(N, n2_fminmax(N, a, b, true), c, false); break;
            default: return n2_no(N, "this float math");
            }
        } else {
            switch (kind) {
            case MATH_ABS: r = sg ? n2_y_op(N, VEX_0F38, VEX_66, 0x1E, false, 0, a) : a; break;
            case MATH_MIN: r = n2_y_op(N, VEX_0F38, VEX_66, sg ? 0x39 : 0x3B, false, a, b); break;
            case MATH_MAX: r = n2_y_op(N, VEX_0F38, VEX_66, sg ? 0x3D : 0x3F, false, a, b); break;
            case MATH_CLAMP:
                r = n2_y_op(N, VEX_0F38, VEX_66, sg ? 0x39 : 0x3B, false, n2_y_op(N, VEX_0F38, VEX_66, sg ? 0x3D : 0x3F, false, a, b), c);
                break;
            default: return n2_no(N, "this integer math");
            }
            r = n2_ynorm(N, r, lf2(N, v, li));   // abs(-128) in an i8
        }
        d[li] = r;
    }
    return true;
}

// Uniform v into a varying slot: every leaf broadcast to all lanes.
static void n2_slot_write_bcast(N2 *N, IrValue v, u32 base, i32 off) {
    NLeaves *ls = leaves(N->G, vt2(N, v));
    for (u32 li = 0; li < ls->n; li++) {
        if (ls->l[li].size == 8) { u32 q[2]; n2_yq(N, v, li, q); n2_y_store(N, base, off, q[0]); n2_y_store(N, base, off + 32, q[1]); }
        else n2_y_store(N, base, off, n2_y(N, v, li));
        off += (i32)(ls->l[li].size * NL);
    }
}

// An argument, its parameter as varying as it is, into the argument block at [rsp + off].
static void n2_arg_write(N2 *N, IrValue v, u32 off) {
    if (n2_big_value(N, v)) n2_gp_store(N, VR_RSP, (i32)off, n2_mem_addr(N, v), 8);
    else n2_slot_write(N, v, VR_RSP, (i32)off);
}

// The result of call c (a value v of type t): a large one is written where v lives.
static bool n2_call_result(N2 *N, IrValue v, TypeId t, bool varying, MInst *c) {
    if (!c->w) return true;
    if (!varying && ng_big(N->G, t)) {
        MMem m = n2_mem_loc(N, v);
        if (m.base != VR_RSP) c->u[c->nu++] = m.base;
        c->m.disp = m.disp;
        return true;
    }
    c->m.disp = (i32)N->ret_area;
    if (!n2_type_ok(N, t)) return n2_no(N, "a result type");
    return n2_slot_read(N, v, t, varying, VR_RSP, (i32)N->ret_area);
}

// A call to a Lane function: arguments and the mask in the call area (slot
// layout), the result from the return area; the convention of both backends.
static bool n2_call(N2 *N, IrValue v, IrInst *in) {
    IrFunc *f = N->f, *g = N->G->m->fns[in->imm];
    if (g->kind == FK_KERNEL) return n2_no(N, "calling a kernel");
    u32 *items = ir_list_items(f, in->list);
    u32 n = ir_list_count(f, in->list);
    u32 off = N->call_area;
    for (u32 i = 0; i < n && i < g->param_count; i++) {
        bool pv = g->kind != FK_FN && g->param_varying[i];
        IrValue a = items[i];
        if (!n2_big_value(N, a) && !n2_type_ok(N, g->param_types[i])) return n2_no(N, "an argument type");
        if (pv == vy2(N, a)) {
            n2_arg_write(N, a, off);
        } else if (pv) {   // a uniform argument for a varying parameter
            n2_slot_write_bcast(N, a, VR_RSP, (i32)off);
        } else {
            return n2_no(N, "a varying argument for a uniform parameter");
        }
        off += arg_size(N->G, g->param_types[i], pv);
    }
    u32 mask_off = off;
    if (g->kind == FK_SPMD) {
        u32 m = in->c ? (vy2(N, in->c) ? n2_parts(N, in->c)[0] : n2_y_bcast(N, n2_parts(N, in->c)[0], false)) : n2_y_const(N, ~0u, false);
        n2_y_store(N, VR_RSP, (i32)mask_off, m);
    }
    MInst *c = n2_emit(N, M_CALL);
    c->aux = in->imm;
    c->aux2 = mask_off;
    c->w = in->type && in->type != N->G->t->t_void;
    return n2_call_result(N, v, in->type, in->varying, c);
}

static bool n2_mem_write(N2 *N, IrValue v, u32 base, i32 off);

// A call through a Lane function value: as n2_call, the arguments by their
// own types (fn code: uniform), the target from the extern area's slot 23.
static bool n2_call_ptr(N2 *N, IrValue v, IrInst *in) {
    IrFunc *f = N->f;
    u32 *items = ir_list_items(f, in->list);
    u32 n = ir_list_count(f, in->list);
    if (vy2(N, in->a)) return n2_no(N, "a varying function value");
    u32 off = N->call_area;
    for (u32 i = 0; i < n; i++) {
        IrValue a = items[i];
        if (vy2(N, a)) return n2_no(N, "a varying argument through a function value");
        if (!n2_big_value(N, a) && !n2_type_ok(N, vt2(N, a))) return n2_no(N, "an argument type");
        n2_arg_write(N, a, off);
        off += arg_size(N->G, vt2(N, a), false);
    }
    u32 target = N->ext_area + 8 * 23;
    n2_mem_write(N, in->a, VR_RSP, (i32)target);
    MInst *c = n2_emit(N, M_CALL);
    c->sub = 1;
    c->imm = target;
    c->aux2 = off;   // no mask: a fn
    c->w = in->type && in->type != N->G->t->t_void;
    return n2_call_result(N, v, in->type, false, c);
}

// The bounds check `if (i < len(s)) { s[i] }` leaves: the mask already says
// i < len(s), so it cannot fail.
static bool n2_same_len(N2 *N, IrValue a, IrValue b) {
    if (a == b) return true;
    IrInst *x = &N->f->insts[a], *y = &N->f->insts[b];
    return x->op == IR_SLICE_LEN && y->op == IR_SLICE_LEN && x->a == y->a;
}

static bool n2_mask_proves(N2 *N, IrValue mask, IrValue idx, IrValue len, u32 depth) {
    if (!mask || depth > 4) return false;
    IrInst *m = &N->f->insts[mask];
    if (m->op == IR_AND) return n2_mask_proves(N, m->a, idx, len, depth + 1) || n2_mask_proves(N, m->b, idx, len, depth + 1);
    if (m->op != IR_LT || !n2_same_len(N, m->b, len)) return false;
    if (m->a == idx) return true;
    IrInst *cv = &N->f->insts[m->a];
    return cv->op == IR_CONVERT && cv->a == idx && !lf2(N, idx, 0)->sg;
}

// A uniform value's memory image (leaves at their offsets) at [base + off].
static bool n2_mem_write(N2 *N, IrValue v, u32 base, i32 off) {
    if (n2_in_mem(N, v)) { n2_mem_put(N, v, base, off); return true; }
    NLeaves *ls = leaves(N->G, vt2(N, v));
    u32 *p = n2_parts(N, v);
    for (u32 li = 0; li < ls->n; li++) {
        NLeaf *l = &ls->l[li];
        i32 at = off + (i32)l->mem_off;
        if (l->kind == LF_FLOAT) {
            MInst *x = n2_emit(N, M_SSTORE);
            x->u[0] = p[li]; x->nu = 1; x->has_m = 1; x->m = (MMem){ base, 0, 1, at }; x->w = l->size == 8;
        } else if (l->kind == LF_BOOL) {
            u32 one = n2_vreg(N, RC_GP);
            MInst *a1 = n2_emit(N, M_ALUI);
            a1->d = one; a1->u[0] = p[li]; a1->nu = 1; a1->sub = A_AND; a1->imm = 1;
            n2_gp_store(N, base, at, one, (u8)l->mem_size);
        } else {
            n2_gp_store(N, base, at, p[li], (u8)l->mem_size);
        }
    }
    return true;
}

static void n2_mem_read(N2 *N, IrValue v, TypeId t, u32 base, i32 off) {
    NLeaves *ls = leaves(N->G, t);
    u32 *d = n2_parts_new(N, v, ls->n);
    for (u32 li = 0; li < ls->n; li++) {
        NLeaf *l = &ls->l[li];
        i32 at = off + (i32)l->mem_off;
        if (l->kind == LF_FLOAT) {
            u32 r = n2_vreg(N, RC_Y);
            MInst *x = n2_emit(N, M_SLOAD);
            x->d = r; x->has_m = 1; x->m = (MMem){ base, 0, 1, at }; x->w = l->size == 8;
            d[li] = r;
        } else if (l->kind == LF_BOOL) {
            u32 b = n2_gp_load(N, base, at, (u8)l->mem_size, false);
            u32 r = n2_vreg(N, RC_GP), z = n2_gp_imm(N, 0);
            MInst *ng = n2_emit(N, M_ALU);
            ng->d = r; ng->u[0] = z; ng->u[1] = b; ng->nu = 2; ng->sub = A_SUB;
            d[li] = r;
        } else {
            d[li] = n2_gp_load(N, base, at, (u8)l->mem_size, l->sg);
        }
    }
}

typedef struct N2ExtArg { u32 img; u8 kind; } N2ExtArg;   // kind: 0 in a GP register, 1 f32, 2 f64, 3 by address
typedef struct N2Ext {
    u32       sym, nargs, ret_img;
    u32       target_img;        // a call through a pointer: where the target is (0: the symbol sym)
    u8        ret_kind;          // 0 none, 1 GP, 2 f32, 3 f64, 4 through a hidden pointer
    N2ExtArg  args[24];
} N2Ext;

static const char *n2_cstr(NGen *G, Str s) {
    char *p = arena_array(G->arena, char, (u64)s.len + 1);
    memcpy(p, s.ptr, (size_t)s.len);
    return p;
}

// An extern "C" call (Windows x64): every argument's memory image in the
// extern area; the call loads registers and stack slots from them.
static bool n2_call_extern(N2 *N, IrValue v, IrInst *in) {
    IrFunc *f = N->f;
    if (!N->G->obj) {   // the JIT: only the runtime's functions the compiler has too (std.cpu's atomics)
        if (in->op == IR_CALL_C) return n2_no(N, "a call through a C function pointer in the JIT");
        if (!nh_find(n2_cstr(N->G, N->G->c->syms[in->imm]->name))) return n2_no(N, "an extern call in the JIT");
    }
    u32 *items = ir_list_items(f, in->list);
    u32 n = ir_list_count(f, in->list);
    bool has_ret = in->type && in->type != N->G->t->t_void;
    u64 rsize = has_ret ? type_size(N->G->c, in->type) : 0;
    bool large = has_ret && ng_big(N->G, in->type);
    bool fret = has_ret && !large && leaves(N->G, in->type)->n == 1 && lf2(N, v, 0)->kind == LF_FLOAT;
    bool big_ret = has_ret && !fret && rsize != 1 && rsize != 2 && rsize != 4 && rsize != 8;
    if (n + big_ret > 20) return n2_no(N, "an extern call with this many arguments");
    if (has_ret && !large && !n2_type_ok(N, in->type)) return n2_no(N, "an extern result type");
    N2Ext *x = arena_item(N->G->arena, N2Ext);
    x->sym = in->imm;
    x->nargs = n;
    u32 big = N->ext_area + 8 * 24;
    for (u32 i = 0; i < n; i++) {
        IrValue a = items[i];
        if (vy2(N, a)) return n2_no(N, "a varying extern argument");
        bool la = n2_big_value(N, a);
        if (!la && !n2_type_ok(N, vt2(N, a))) return n2_no(N, "an extern argument type");
        u64 as = type_size(N->G->c, vt2(N, a));
        bool fl = !la && leaves(N->G, vt2(N, a))->n == 1 && lf2(N, a, 0)->kind == LF_FLOAT;
        u32 img;
        if (fl || as == 1 || as == 2 || as == 4 || as == 8) {
            img = N->ext_area + 8 * i;
            x->args[i].kind = fl ? (lf2(N, a, 0)->bits == 64 ? 2 : 1) : 0;
        } else {
            img = big;
            big += (u32)((as + 15) & ~15ull);
            x->args[i].kind = 3;
        }
        x->args[i].img = img;
        n2_mem_write(N, a, VR_RSP, (i32)img);
    }
    MMem rl = large ? n2_mem_loc(N, v) : (MMem){ 0 };
    bool copy_ret = large && rl.base != VR_RSP;   // (returned: through the frame, the call writes there)
    x->ret_img = large && !copy_ret ? (u32)rl.disp : big;
    x->ret_kind = !has_ret ? 0 : big_ret ? 4 : fret ? (lf2(N, v, 0)->bits == 64 ? 3 : 2) : 1;
    if (in->op == IR_CALL_C) {
        x->target_img = N->ext_area + 8 * 23;
        n2_mem_write(N, in->a, VR_RSP, (i32)x->target_img);
    }
    MInst *c = n2_emit(N, M_CALLX);
    c->imm = (i64)(uintptr_t)x;
    if (copy_ret) n2_mem_move(N, rl, (MMem){ VR_RSP, 0, 1, (i32)big }, (u32)rsize);
    else if (has_ret && !large) n2_mem_read(N, v, in->type, VR_RSP, (i32)x->ret_img);
    return true;
}

static u32 n2_lane_bits(N2 *N, IrValue a, IrValue mask);

// IR_ATOMIC: lane by lane in lane order, inline (M_ATOMIC: lock xadd, xchg,
// lock cmpxchg). Through the scratch area: the addresses at +0 (eight qwords),
// the values at +64 and +128, the lanes' bits at +256; the old values come
// back at +192.
static bool n2_atomic(N2 *N, IrValue v, IrInst *in) {
    IrFunc *f = N->f;
    NLeaves *ls = leaves(N->G, in->type);
    if (!ls->ok || ls->n != 1 || ls->l[0].kind != LF_INT || (ls->l[0].bits != 32 && ls->l[0].bits != 64))
        return n2_no(N, "an atomic of this type");
    bool q = ls->l[0].size == 8;
    u32 *items = ir_list_items(f, in->list);
    u32 nvals = ir_list_count(f, in->list);
    u32 pa[2];
    n2_yq(N, in->a, 0, pa);
    n2_y_store(N, VR_RSP, F_SCRATCH, pa[0]);
    n2_y_store(N, VR_RSP, F_SCRATCH + 32, pa[1]);
    for (u32 k = 0; k < nvals; k++) {
        i32 at = F_SCRATCH + 64 + 64 * (i32)k;
        if (q) {
            u32 h[2];
            n2_yq(N, items[k], 0, h);
            n2_y_store(N, VR_RSP, at, h[0]);
            n2_y_store(N, VR_RSP, at + 32, h[1]);
        } else {
            n2_y_store(N, VR_RSP, at, n2_y(N, items[k], 0));
        }
    }
    n2_gp_store(N, VR_RSP, F_SCRATCH + 256, n2_lane_bits(N, 0, in->c), 4);
    MInst *i = n2_emit(N, M_ATOMIC);
    i->sub = (u8)in->imm;
    i->w = q;
    i->aux = ls->l[0].sg;
    u32 *d = n2_parts_new(N, v, q ? 2 : 1);
    d[0] = n2_y_load(N, VR_RSP, F_SCRATCH + 192);
    if (q) d[1] = n2_y_load(N, VR_RSP, F_SCRATCH + 224);
    return true;
}

// Per-lane addresses (two qword halves) of base + index * size.
static bool n2_vaddr(N2 *N, IrValue v, IrInst *in) {
    u32 b[2];
    n2_yq(N, in->a, 0, b);
    u32 *d = n2_parts_new(N, v, 2);
    if (in->op == IR_FIELD_ADDR) {
        u32 c = n2_y_const64(N, in->imm);
        d[0] = n2_y_op(N, VEX_0F, VEX_66, 0xD4, false, b[0], c);
        d[1] = n2_y_op(N, VEX_0F, VEX_66, 0xD4, false, b[1], c);
        return true;
    }
    u64 es = type_size(N->G->c, type_get(N->G->t, in->type)->elem);
    NLeaf *il = lf2(N, in->b, 0);
    u32 ix[2];
    if (il->size == 8) {
        n2_yq(N, in->b, 0, ix);
    } else if (vy2(N, in->b)) {
        u32 a = n2_parts(N, in->b)[0];
        ix[0] = n2_y_op(N, VEX_0F38, VEX_66, il->sg ? 0x25 : 0x35, false, 0, a);
        ix[1] = n2_vreg(N, RC_Y);
        MInst *z = n2_emit(N, M_ZEXTQ);
        z->d = ix[1]; z->u[0] = a; z->nu = 1; z->sub = il->sg;
    } else {
        ix[0] = ix[1] = n2_y_bcast(N, n2_parts(N, in->b)[0], true);   // held normalized in 64 bits
    }
    for (u32 q = 0; q < 2; q++) {
        u32 off;
        if (es && !(es & (es - 1))) {
            u32 sh = 0;
            while ((1ull << sh) < es) sh++;
            off = n2_vreg(N, RC_Y);
            MInst *t = n2_emit(N, M_VSHIFTQ);
            t->d = off; t->u[0] = ix[q]; t->nu = 1; t->imm8 = (u8)sh;
        } else {
            off = n2_y_op(N, VEX_0F, VEX_66, 0xF4, false, ix[q], n2_y_const64(N, es));   // vpmuludq
        }
        d[q] = n2_y_op(N, VEX_0F, VEX_66, 0xD4, false, b[q], off);
    }
    return true;
}

// One combining step of a reduction on qwords (f64 or 64-bit integers).
static u32 n2_red64(N2 *N, NLeaf *l, u32 kind, u32 a, u32 b) {
    if (l->kind == LF_FLOAT) {
        if (kind == RED_ADD) return n2_y_op(N, VEX_0F, VEX_66, 0x58, false, a, b);
        return n2_fminmax_w(N, a, b, kind == RED_MAX, true);
    }
    switch (kind) {
    case RED_ADD: return n2_y_op(N, VEX_0F, VEX_66, 0xD4, false, a, b);
    case RED_AND: return n2_y_op(N, VEX_0F, VEX_66, 0xDB, false, a, b);
    case RED_OR:  return n2_y_op(N, VEX_0F, VEX_66, 0xEB, false, a, b);
    default: {   // min / max through a 64-bit compare (unsigned: the sign bits flipped)
        u32 x = a, y = b;
        if (!l->sg) {
            u32 sgn = n2_y_const64(N, 0x8000000000000000ull);
            x = n2_y_op(N, VEX_0F, VEX_66, 0xEF, false, a, sgn);
            y = n2_y_op(N, VEX_0F, VEX_66, 0xEF, false, b, sgn);
        }
        u32 gt = n2_y_op(N, VEX_0F38, VEX_66, 0x37, false, x, y);   // a > b
        return kind == RED_MIN ? n2_y_blend(N, gt, b, a) : n2_y_blend(N, gt, a, b);
    }
    }
}

// A reduction across the lanes, leaf by leaf, in the interpreter's order:
// neighbours first (0+1, 2+3, ...), then pairs, then the halves; inactive
// lanes hold the identity.
static bool n2_reduce(N2 *N, IrValue v, IrInst *in) {
    NLeaves *ls = leaves(N->G, in->type);
    u32 kind = in->imm;
    bool wide = false;
    for (u32 li = 0; li < ls->n; li++) wide |= ls->l[li].size == 8;
    if (wide) {
        // Qword halves (lanes 0-3, 4-7), each in the same order: neighbours, then pairs; then the halves.
        u32 m = in->c ? n2_y(N, in->c, 0) : 0, mq[2] = { 0, 0 };
        if (m) {
            mq[0] = n2_y_op(N, VEX_0F38, VEX_66, 0x25, false, 0, m);
            mq[1] = n2_vreg(N, RC_Y);
            MInst *z = n2_emit(N, M_ZEXTQ);
            z->d = mq[1]; z->u[0] = m; z->nu = 1; z->sub = 1;
        }
        u32 *d = n2_parts_new(N, v, ls->n);
        for (u32 li = 0; li < ls->n; li++) {
            NLeaf *l = &ls->l[li];
            if (l->size != 8) return n2_no(N, "a reduction of mixed leaves");
            u64 id = 0;
            if (l->kind == LF_FLOAT) {
                double f = kind == RED_ADD ? 0.0 : kind == RED_MIN ? INFINITY : -INFINITY;
                memcpy(&id, &f, 8);
            } else if (kind == RED_AND) {
                id = ~0ull;
            } else if (kind == RED_MIN) {
                id = l->sg ? (l->bits >= 64 ? (u64)INT64_MAX : (1ull << (l->bits - 1)) - 1) : (l->bits >= 64 ? ~0ull : (1ull << l->bits) - 1);
            } else if (kind == RED_MAX) {
                id = l->sg ? (u64)(l->bits >= 64 ? INT64_MIN : -(i64)(1ull << (l->bits - 1))) : 0;
            }
            u32 h[2];
            n2_leaf_regs(N, in->a, li, true, h);
            if (!vy2(N, in->a)) n2_yq(N, in->a, n2_leaf_part(N, vt2(N, in->a), false, li), h);
            #define COMBINE(x, y) n2_red64(N, l, kind, x, y)
            for (u32 q = 0; q < 2; q++) {
                if (m) h[q] = n2_y_blend(N, mq[q], h[q], n2_y_const64(N, id));
                h[q] = COMBINE(h[q], n2_y_opi(N, VEX_0F, VEX_66, 0x70, 0, h[q], 0x4E));   // the neighbouring qword
                h[q] = COMBINE(h[q], n2_hi128(N, h[q]));                                  // the other pair
            }
            u32 r = COMBINE(h[0], h[1]);
            #undef COMBINE
            if (l->kind == LF_INT && kind == RED_ADD) r = n2_ynorm64(N, r, l);
            if (l->kind == LF_FLOAT) { d[li] = r; continue; }
            u32 g = n2_vreg(N, RC_GP);
            MInst *t = n2_emit(N, M_VTOGP);
            t->d = g; t->u[0] = r; t->nu = 1; t->w = 1;
            d[li] = g;
        }
        return true;
    }
    u32 mask = in->c ? n2_y(N, in->c, 0) : 0;
    u32 *d = n2_parts_new(N, v, ls->n);
    for (u32 li = 0; li < ls->n; li++) {
        NLeaf *l = &ls->l[li];
        u32 a = n2_y(N, in->a, li);
        if (mask) {
            u32 id = 0;
            if (l->kind == LF_FLOAT) {
                float f = kind == RED_ADD ? 0.0f : kind == RED_MIN ? INFINITY : -INFINITY;
                memcpy(&id, &f, 4);
            } else if (kind == RED_AND) {
                id = ~0u;
            } else if (l->kind == LF_INT && kind == RED_MIN) {
                id = l->sg ? (u32)((1ull << (l->bits - 1)) - 1) : (u32)((1ull << l->bits) - 1);
            } else if (l->kind == LF_INT && kind == RED_MAX) {
                id = l->sg ? (u32)(-(i64)(1ull << (l->bits - 1))) : 0;
            }
            a = n2_y_blend(N, mask, a, n2_y_const(N, id, false));
        }
        for (u32 step = 0; step < 3; step++) {
            u32 b = step == 0 ? n2_y_opi(N, VEX_0F, VEX_66, 0x70, 0, a, 0xB1)    // vpshufd: neighbours
                  : step == 1 ? n2_y_opi(N, VEX_0F, VEX_66, 0x70, 0, a, 0x4E)    // the other pair
                  : n2_hi128(N, a);
            if (l->kind == LF_FLOAT) {
                if (kind == RED_ADD) a = n2_y_op(N, VEX_0F, VEX_NP, 0x58, false, a, b);
                else a = n2_fminmax(N, a, b, kind == RED_MAX);
            } else {
                u8 map = VEX_0F, opc;
                switch (kind) {
                case RED_ADD: opc = 0xFE; break;
                case RED_AND: opc = 0xDB; break;
                case RED_OR:  opc = 0xEB; break;
                case RED_MIN: map = VEX_0F38; opc = l->sg ? 0x39 : 0x3B; break;
                default:      map = VEX_0F38; opc = l->sg ? 0x3D : 0x3F; break;
                }
                a = n2_y_op(N, map, VEX_66, opc, false, a, b);
            }
        }
        if (l->kind == LF_INT && kind == RED_ADD && l->bits < 32) a = n2_ynorm(N, a, l);
        if (l->kind == LF_FLOAT) { d[li] = a; continue; }
        u32 r = n2_vreg(N, RC_GP);
        MInst *t = n2_emit(N, M_VTOGP);
        t->d = r; t->u[0] = a; t->nu = 1; t->sub = l->kind == LF_BOOL || l->sg;
        d[li] = r;
    }
    return true;
}

// A bit field read or written at a run-time offset, as the interpreter: the
// base taken unsigned, offsets past 63 (or negative) touching nothing.
static bool n2_bits(N2 *N, IrValue v, IrInst *in) {
    bool get = in->op == IR_BITS_GET;
    IrValue offv = get ? in->b : in->c;
    NLeaf *bl = lf2(N, in->a, 0), *ol = lf2(N, offv, 0), *rl = lf2(N, v, 0);
    NLeaf *xl = get ? NULL : lf2(N, in->b, 0);
    if (bl->kind != LF_INT || ol->kind != LF_INT) return n2_no(N, "a bit field of this type");
    u64 wmask = in->imm >= 64 ? ~0ull : (1ull << in->imm) - 1;
    u32 *d = n2_parts_new(N, v, 1);
    if (in->varying) {
        if (bl->size != 4 || ol->size != 4 || rl->size != 4 || (xl && xl->size != 4)) return n2_no(N, "a varying bit field of these widths");
        u32 base = n2_y(N, in->a, 0), off = n2_y(N, offv, 0);
        if (bl->bits < 32) base = n2_y_op(N, VEX_0F, VEX_66, 0xDB, false, base, n2_y_const(N, (u32)((1ull << bl->bits) - 1), false));
        u32 wm = n2_y_const(N, (u32)wmask, false), r;
        if (get) {
            r = n2_y_op(N, VEX_0F38, VEX_66, 0x45, false, base, off);   // vpsrlvd: counts past 31 give 0
            r = n2_y_op(N, VEX_0F, VEX_66, 0xDB, false, r, wm);
        } else {
            u32 xv = n2_y_op(N, VEX_0F, VEX_66, 0xDB, false, n2_y(N, in->b, 0), wm);
            u32 xs = n2_y_op(N, VEX_0F38, VEX_66, 0x47, false, xv, off);   // vpsllvd
            u32 ms = n2_y_op(N, VEX_0F38, VEX_66, 0x47, false, wm, off);
            r = n2_y_op(N, VEX_0F, VEX_66, 0xDF, false, ms, base);         // vpandn: base without the field
            r = n2_y_op(N, VEX_0F, VEX_66, 0xEB, false, r, xs);
        }
        d[0] = n2_ynorm(N, r, rl);
        return true;
    }
    u32 r = n2_vreg(N, RC_GP);
    MInst *i = n2_emit(N, M_BITS);
    i->d = r;
    i->u[0] = n2_parts(N, in->a)[0];
    i->u[1] = n2_parts(N, offv)[0];
    i->nu = 2;
    if (!get) i->u[i->nu++] = n2_parts(N, in->b)[0];
    i->t[0] = n2_vreg(N, RC_GP);
    i->t[1] = n2_vreg(N, RC_GP);
    i->nt = 2;
    i->sub = get;
    i->imm = (i64)wmask;
    i->aux = bl->bits;
    d[0] = n2_gp_norm(N, r, rl);
    return true;
}

// An exclusive running sum across the lanes, in lane order as the interpreter:
// lane k gets the sum of the active lanes before it.
static bool n2_prefix(N2 *N, IrValue v, IrInst *in) {
    if (!n2_type_ok(N, in->type)) return n2_no(N, "a prefix sum of this type");
    NLeaves *ls = leaves(N->G, in->type);
    u32 *d = n2_parts_new(N, v, n2_nparts(N, in->type, true));
    u32 k = 0;
    for (u32 li = 0; li < ls->n; li++) {
        NLeaf *l = &ls->l[li];
        if (l->kind == LF_BOOL) return n2_no(N, "a prefix sum of bools");
        u32 h[2];
        n2_leaf_regs(N, in->a, li, true, h);
        if (l->size == 8 && !vy2(N, in->a)) n2_yq(N, in->a, n2_leaf_part(N, vt2(N, in->a), false, li), h);
        n2_y_store(N, VR_RSP, F_SCRATCH, h[0]);
        if (l->size == 8) n2_y_store(N, VR_RSP, F_SCRATCH + 32, h[1]);
        if (in->c) n2_y_store(N, VR_RSP, F_SCRATCH + 64, n2_y(N, in->c, 0));
        MInst *i = n2_emit(N, M_PREFIX);
        i->sub = l->kind == LF_FLOAT; i->w = l->size == 8; i->aux2 = in->c != 0;
        i->t[0] = n2_vreg(N, RC_Y); i->nt = 1;
        u32 lo = n2_y_load(N, VR_RSP, F_SCRATCH + 128);
        if (l->size == 8) {
            u32 hi = n2_y_load(N, VR_RSP, F_SCRATCH + 160);
            d[k++] = l->kind == LF_INT ? n2_ynorm64(N, lo, l) : lo;
            d[k++] = l->kind == LF_INT ? n2_ynorm64(N, hi, l) : hi;
        } else {
            d[k++] = n2_ynorm(N, lo, l);
        }
    }
    return true;
}

// Matrix (and vector) products, as the interpreter: column-major, each
// element acc = 0, acc += a[r, j] * b[j, c] in j order, every step rounded.
static bool n2_matmul(N2 *N, IrValue v, IrInst *in) {
    if (!n2_type_ok(N, in->type) || !n2_type_ok(N, vt2(N, in->a)) || !n2_type_ok(N, vt2(N, in->b))) return n2_no(N, "a product of this type");
    const Type ta = *type_get(N->G->t, vt2(N, in->a)), tb = *type_get(N->G->t, vt2(N, in->b));
    u32 a_rows = ta.kind == TY_MATRIX ? ta.bits : 1, a_cols = (u32)ta.count;
    u32 b_rows = tb.kind == TY_MATRIX ? tb.bits : (u32)tb.count, b_cols = tb.kind == TY_MATRIX ? (u32)tb.count : 1;
    NLeaf *l = lf2(N, in->a, 0);
    if (l->kind != LF_FLOAT) return n2_no(N, "a product of integers");
    bool dbl = l->size == 8;
    u32 na = leaves(N->G, vt2(N, in->a))->n, nb = leaves(N->G, vt2(N, in->b))->n;
    if (na > 16 || nb > 16) return n2_no(N, "a product this large");
    u32 A[16][2], B[16][2];
    for (u32 i = 0; i < na; i++) { n2_leaf_regs(N, in->a, i, in->varying, A[i]); if (dbl && in->varying && !vy2(N, in->a)) n2_yq(N, in->a, i, A[i]); }
    for (u32 i = 0; i < nb; i++) { n2_leaf_regs(N, in->b, i, in->varying, B[i]); if (dbl && in->varying && !vy2(N, in->b)) n2_yq(N, in->b, i, B[i]); }
    u32 nh = in->varying && dbl ? 2 : 1;
    int pp = dbl ? VEX_66 : VEX_NP;
    u32 *d = n2_parts_new(N, v, n2_nparts(N, in->type, in->varying));
    for (u32 c = 0; c < b_cols; c++) {
        for (u32 r = 0; r < a_rows; r++) {
            for (u32 h = 0; h < nh; h++) {
                u32 acc = dbl ? n2_y_const64(N, 0) : n2_y_const(N, 0, false);
                for (u32 j = 0; j < a_cols; j++) {
                    u32 prod = n2_y_op(N, VEX_0F, pp, 0x59, false, A[j * a_rows + r][h], B[c * b_rows + j][h]);
                    acc = n2_y_op(N, VEX_0F, pp, 0x58, false, acc, prod);
                }
                d[(c * a_rows + r) * nh + h] = acc;
            }
        }
    }
    return true;
}

// The active lanes as bits (a mask bool, or every lane).
static u32 n2_lane_bits(N2 *N, IrValue a, IrValue mask) {
    u32 y = 0;
    if (a) y = n2_y(N, a, 0);
    if (mask) {
        u32 m = vy2(N, mask) ? n2_parts(N, mask)[0] : n2_y_bcast(N, n2_parts(N, mask)[0], false);
        y = y ? n2_y_op(N, VEX_0F, VEX_66, 0xDB, false, y, m) : m;
    }
    if (!y) return n2_gp_imm(N, (1 << NL) - 1);
    u32 r = n2_vreg(N, RC_GP);
    MInst *i = n2_emit(N, M_VMOVMSK);
    i->d = r; i->u[0] = y; i->nu = 1;
    return r;
}

static u32 n2_bitcnt(N2 *N, u32 a, u8 sub, u8 bits) {
    u32 r = n2_vreg(N, RC_GP);
    MInst *i = n2_emit(N, M_BITCNT);
    i->d = r; i->u[0] = a; i->nu = 1; i->sub = sub; i->imm8 = bits;
    return r;
}

// Lane `idx` (a GP register, 0..7) of value a, leaf by leaf, as a uniform value.
static bool n2_pick_lane(N2 *N, IrValue v, IrValue a, u32 idx) {
    if (!n2_type_ok(N, vt2(N, a))) return n2_no(N, "picking a lane of this type");
    NLeaves *ls = leaves(N->G, vt2(N, a));
    u32 *d = n2_parts_new(N, v, ls->n);
    if (!vy2(N, a)) { u32 *p = n2_parts(N, a); for (u32 li = 0; li < ls->n; li++) d[li] = p[li]; return true; }
    for (u32 li = 0; li < ls->n; li++) {
        NLeaf *l = &ls->l[li];
        u32 h[2];
        n2_leaf_regs(N, a, li, true, h);
        n2_y_store(N, VR_RSP, F_SCRATCH, h[0]);
        if (l->size == 8) n2_y_store(N, VR_RSP, F_SCRATCH + 32, h[1]);
        MMem m = { VR_RSP, idx, (u8)l->size, F_SCRATCH };
        u32 r;
        if (l->kind == LF_FLOAT) {
            r = n2_vreg(N, RC_Y);
            MInst *x = n2_emit(N, M_SLOAD);
            x->d = r; x->has_m = 1; x->m = m; x->w = l->size == 8;
        } else {
            r = n2_vreg(N, RC_GP);
            MInst *x = n2_emit(N, M_LOAD);
            x->d = r; x->has_m = 1; x->m = m; x->aux = l->size; x->sub = l->kind == LF_BOOL || l->sg;
        }
        d[li] = r;
    }
    return true;
}

// cpu.dispatch from native code: the kernel's arguments in its slot layout
// in the call area, the LaneDispatch descriptor at F_SCRATCH, then lane_dispatch.
static bool npar_is_lowered(struct NParQueue *P, u32 fi);   // native_par.c

static bool n2_dispatch(N2 *N, IrValue v, IrInst *in) {
    (void)v;
    if (!N->G->obj) return n2_no(N, "cpu.dispatch in the JIT");
    if (in->varying) return n2_no(N, "cpu.dispatch from SPMD code");
    IrFunc *f = N->f, *k = N->G->m->fns[in->imm];
    if (ir_traces(N->G->m, in->imm)) {
        Unit *u = &N->G->c->modules[f->module]->units[f->unit];
        u32 tok = u->ast.token[in->node];
        ng_diag(N->G, DIAG_ERROR, 706, u->file, u->toks.offset[tok], u->toks.length[tok], RAYS_ON_CPU, (int)k->name.len, k->name.ptr);
        N->G->failed = N->told = true;
        return n2_no(N, "a kernel that traces rays");
    }
    if (N->G->worker && !npar_is_lowered(N->G->par, in->imm)) {   // (its group and shared memory are not known yet)
        N->G->par_retry = true;
        N->G->failed = true;
        return n2_no(N, "a dispatch of a kernel not lowered yet");
    }
    u32 *items = ir_list_items(f, in->list);
    u32 n = ir_list_count(f, in->list);
    u32 off = N->call_area;
    for (u32 i = 0; i + 1 < n && i < k->param_count; i++) {
        bool pv = k->param_varying[i];
        IrValue a = items[i + 1];
        if (!n2_big_value(N, a) && !n2_type_ok(N, k->param_types[i])) return n2_no(N, "a dispatch argument type");
        if (pv != vy2(N, a)) {
            if (vy2(N, a)) return n2_no(N, "a varying dispatch argument");
            NLeaves *ls = leaves(N->G, k->param_types[i]);
            u32 o = off;
            for (u32 li = 0; li < ls->n; li++) {
                if (ls->l[li].size == 8) { u32 q[2]; n2_yq(N, a, li, q); n2_y_store(N, VR_RSP, (i32)o, q[0]); n2_y_store(N, VR_RSP, (i32)o + 32, q[1]); }
                else n2_y_store(N, VR_RSP, (i32)o, n2_y(N, a, li));
                o += ls->l[li].size * NL;
            }
        } else {
            n2_arg_write(N, a, off);
        }
        off += arg_size(N->G, k->param_types[i], pv);
    }
    u32 dims = leaves(N->G, vt2(N, items[0]))->n;
    for (u32 d = 0; d < 3; d++) {
        u32 c = d < dims ? n2_parts(N, items[0])[d] : n2_gp_imm(N, 1);
        n2_gp_store(N, VR_RSP, F_SCRATCH + (i32)offsetof(LaneDispatch, count) + (i32)(4 * d), c, 4);
    }
    u32 pool = in->a ? n2_parts(N, in->a)[0] : 0;
    MInst *i = n2_emit(N, M_DISPATCH);
    i->aux = in->imm;
    if (pool) { i->u[0] = pool; i->nu = 1; }
    return true;
}

// gpu.spirv(k): the kernel's words, once in the object's constant data.
static bool n2_gpu_spirv(N2 *N, IrValue v, IrInst *in) {
    NGen *G = N->G;
    if (!G->obj) return n2_no(N, "gpu.spirv in the JIT");
    IrFunc *k = G->m->fns[in->imm];
    // A worker leaves the kernel to the merge (one thread), which makes its SPIR-V, places it in the data
    // and fills in the address and length (native_par.c); the one-thread backend makes it here.
    if (!G->worker && !k->spv_data_at) {
        u32 errors = G->c->diags->error_count;
        if (!kernel_spirv(G->c, G->m, in->imm, module_gpu_lanes(G->c, N->f->module))) {
            if (G->c->diags->error_count == errors) ng_fail(G, in->node, "this kernel as SPIR-V");
            G->failed = true;   // reported once, here; the output is not written
        } else {
            u64 at = data_reserve(G->m, (u64)k->spv_count * 4, 4);
            memcpy(G->m->data + at, k->spv_words, (size_t)k->spv_count * 4);
            k->spv_data_at = (u32)at + 1;
        }
    }
    {
        u32 lanes = module_gpu_lanes(G->c, N->f->module);
        u32 *d = n2_parts_new(N, v, 2);
        u32 r = n2_vreg(N, RC_GP), q = n2_vreg(N, RC_GP);
        MInst *i = n2_emit(N, M_SYM);
        i->d = r; i->sub = 3; i->imm = (i64)in->imm | (i64)lanes << 32;
        MInst *j = n2_emit(N, M_SYM);
        j->d = q; j->sub = 4; j->imm = (i64)in->imm | (i64)lanes << 32;
        d[0] = r;
        d[1] = q;
        return true;
    }
}

// A uniform aggregate's element at a run-time index, read or replaced, as
// the interpreter: an index out of range reads zeros and writes nothing.
static bool n2_dyn(N2 *N, IrValue v, IrInst *in) {
    if (in->varying || vy2(N, in->a) || vy2(N, in->b)) return n2_no(N, "a varying run-time index");
    TypeId agg = vt2(N, in->a);
    if (!n2_type_ok(N, agg)) return n2_no(N, "indexing this type");
    const Type *ty = type_get(N->G->t, agg);
    if (ty->kind != TY_ARRAY && ty->kind != TY_VECTOR) return n2_no(N, "indexing this type at run time");
    // An element's leaves are consecutive in the slot layout (4 or 8 bytes each, mixed or not),
    // so element k is the esz bytes at k * esz.
    u32 esz = slot_size(N->G, ty->elem, false);
    u32 area = N->dyn_area, spot = area + (slot_size(N->G, agg, false) + 7) / 8 * 8;
    n2_slot_write(N, in->a, VR_RSP, (i32)area);
    if (in->op == IR_INSERT_DYN) n2_slot_write(N, in->c, VR_RSP, (i32)spot);
    MInst *i = n2_emit(N, M_DYN);
    i->u[0] = n2_parts(N, in->b)[0]; i->nu = 1;
    i->sub = in->op == IR_INSERT_DYN;
    i->aux = (u32)ty->count;
    i->aux2 = esz;
    i->imm = (i64)area | (i64)spot << 32;
    if (in->op == IR_EXTRACT_DYN) n2_slot_read(N, v, in->type, false, VR_RSP, (i32)spot);
    else n2_slot_read(N, v, in->type, false, VR_RSP, (i32)area);
    return true;
}

// Texture load, store and sample (the JIT's textures): the interpreter's C
// helpers, lane by lane. The area at tex_area: handles (+0), samplers (+32),
// coordinate d (+64 + 32 d as f32, or + 64 d as i64 qwords), texel leaf j
// (+256 + 32 j), the mask (+384), the helper's block (+448: coordinates, then
// the texel at +32).
typedef struct N2Tex { u8 kind, ncoord, nleaf, lanes, masked; u8 off[4], size[4], sg[4], fl[4]; u16 builtin; } N2Tex;

static bool n2_texture(N2 *N, IrValue v, IrInst *in) {
    u16 b = (u16)in->imm;
    NGen *G = N->G;
    if (G->obj) {
        // As the first backend: the GPU host API is reported once (a warning;
        // the executable is not built); other builtins are errors.
        if (strncmp(builtin_info[b].name, "gpu.", 4) == 0) {
            if (!G->gpu_host) {
                IrFunc *f = N->f;
                Unit *u = &G->c->modules[f->module]->units[f->unit];
                u32 tok = u->ast.token[in->node];
                ng_diag(G, DIAG_WARNING, 705, u->file, u->toks.offset[tok], u->toks.length[tok],
                          "not built: %s is part of the std.gpu host API, which executables get with roadmap M3",
                          builtin_info[b].name);
            }
            G->gpu_host = true;
        } else {
            ng_fail(G, in->node, "%s in executables", builtin_info[b].name);
        }
        G->failed = true;
        if (in->type && in->type != G->t->t_void && n2_type_ok(N, in->type)) {   // a placeholder: nothing is written
            NLeaves *ls = leaves(G, in->type);
            u32 *d = n2_parts_new(N, v, n2_nparts(N, in->type, in->varying));
            for (u32 k = 0; k < n2_nparts(N, in->type, in->varying); k++) d[k] = n2_leaf_class(&ls->l[0], in->varying) == RC_Y ? n2_y_const(N, 0, false) : n2_gp_imm(N, 0);
        }
        return true;
    }
    // Sampled access: sample_lod, and (with args[3] at +160) sample_cmp_lod, gather4 and gather4_cmp.
    bool sampled = b == B_SAMPLE_LOD || b == B_SAMPLE_CMP_LOD || b == B_GATHER4 || b == B_GATHER4_CMP;
    if (b != B_LOAD && b != B_STORE && !sampled) return n2_no(N, "this builtin");
    u32 *args = ir_list_items(N->f, in->list);
    IrValue coord = sampled ? args[2] : args[1];
    TypeId tt = b == B_STORE ? vt2(N, args[2]) : in->type;
    if (!n2_type_ok(N, tt) || !n2_type_ok(N, vt2(N, coord))) return n2_no(N, "a texel or coordinate of this type");
    NLeaves *tl = leaves(N->G, tt), *cl = leaves(N->G, vt2(N, coord));
    if (tl->n > 4 || cl->n > 3) return n2_no(N, "a texel this large");
    N2Tex *t = arena_item(N->G->arena, N2Tex);
    t->kind = b == B_LOAD ? 0 : b == B_STORE ? 1 : b == B_SAMPLE_LOD ? 2 : 3;
    t->builtin = b;
    t->ncoord = (u8)cl->n;
    t->nleaf = (u8)tl->n;
    for (u32 j = 0; j < tl->n; j++) {
        NLeaf *l = &tl->l[j];
        if (l->size != 4 || l->mem_size > 4 || l->kind == LF_BOOL) return n2_no(N, "a texel with these leaves");
        t->off[j] = (u8)l->mem_off; t->size[j] = (u8)l->mem_size; t->sg[j] = l->sg; t->fl[j] = l->kind == LF_FLOAT;
    }
    bool any_vary = false;
    for (u32 j = 0; j < ir_list_count(N->f, in->list); j++) any_vary |= vy2(N, args[j]);
    if (in->c && vy2(N, in->c)) any_vary = true;
    t->lanes = (u8)(b == B_STORE ? (any_vary ? NL : 1) : (in->varying ? NL : 1));
    u32 T = N->tex_area;
    n2_y_store(N, VR_RSP, (i32)T, n2_y(N, args[0], 0));
    if (sampled) n2_y_store(N, VR_RSP, (i32)T + 32, n2_y(N, args[1], 0));
    if (t->kind == 3) n2_y_store(N, VR_RSP, (i32)T + 160, n2_y(N, args[3], 0));
    for (u32 dd = 0; dd < cl->n; dd++) {
        if (sampled) {
            if (cl->l[dd].kind != LF_FLOAT || cl->l[dd].size != 4) return n2_no(N, "these coordinates");
            n2_y_store(N, VR_RSP, (i32)(T + 64 + 32 * dd), n2_y(N, coord, n2_leaf_part(N, vt2(N, coord), vy2(N, coord), dd)));
        } else {
            if (cl->l[dd].kind != LF_INT) return n2_no(N, "these coordinates");
            u32 q[2];
            n2_qhalves(N, coord, dd, q);
            n2_y_store(N, VR_RSP, (i32)(T + 64 + 64 * dd), q[0]);
            n2_y_store(N, VR_RSP, (i32)(T + 64 + 64 * dd + 32), q[1]);
        }
    }
    if (b == B_STORE) for (u32 j = 0; j < tl->n; j++) n2_y_store(N, VR_RSP, (i32)(T + 256 + 32 * j), n2_y(N, args[2], j));
    if (b == B_STORE && in->c) {
        t->masked = 1;
        n2_y_store(N, VR_RSP, (i32)T + 384, vy2(N, in->c) ? n2_parts(N, in->c)[0] : n2_y_bcast(N, n2_parts(N, in->c)[0], false));
    }
    MInst *i = n2_emit(N, M_TEX);
    i->imm = (i64)(uintptr_t)t;
    i->node = in->node;
    if (b == B_STORE) return true;
    u32 *d = n2_parts_new(N, v, tl->n);
    for (u32 j = 0; j < tl->n; j++) {
        i32 at = (i32)(T + 256 + 32 * j);
        if (in->varying) { d[j] = n2_y_load(N, VR_RSP, at); continue; }
        if (tl->l[j].kind == LF_FLOAT) {
            u32 r = n2_vreg(N, RC_Y);
            MInst *x = n2_emit(N, M_SLOAD);
            x->d = r; x->has_m = 1; x->m = (MMem){ VR_RSP, 0, 1, at };
            d[j] = r;
        } else {
            d[j] = n2_gp_load(N, VR_RSP, at, 4, tl->l[j].sg);
        }
    }
    return true;
}

// Linear indices (global_id.x, lane_id, and sums and differences of them with
// uniform values, converted): lane k's value is lane 0's + k (wrapped to the
// type). Contiguous accesses and their bounds checks need only lane 0's, a
// scalar, so the index vectors themselves are usually never made.
static u32 n2_lane0_of(N2 *N, IrValue x) {
    if (!x) return 0;
    if (!vy2(N, x)) {
        if (!n2_type_ok(N, vt2(N, x)) || leaves(N->G, vt2(N, x))->n != 1 || lf2(N, x, 0)->kind != LF_INT) return 0;
        u32 *p = n2_parts(N, x);
        return p ? p[0] : 0;
    }
    return N->lane0[x];
}

static void n2_note_lane0(N2 *N, IrValue v, IrInst *in) {
    if (!in->varying || !n2_type_ok(N, in->type) || leaves(N->G, in->type)->n != 1) return;
    NLeaf *l = lf2(N, v, 0);
    if (l->kind != LF_INT) return;
    IrFunc *f = N->f;
    u32 r = 0;
    switch (in->op) {
    case IR_LANE_ID: r = n2_gp_imm(N, 0); break;
    case IR_EXTRACT: {   // global_id.x and the like: lane 0's component from the context
        IrInst *src = &f->insts[in->a];
        if ((src->op != IR_GLOBAL_ID && src->op != IR_LOCAL_ID) || in->imm > 2) return;
        i32 base = src->op == IR_GLOBAL_ID ? CTX_OFF(global_id) : CTX_OFF(local_id);
        r = n2_gp_load(N, N->ctxp, base + (i32)(in->imm * NL * 4), 4, false);
        break;
    }
    case IR_ADD: case IR_SUB: {
        u32 a = n2_lane0_of(N, in->a), b = n2_lane0_of(N, in->b);
        if (!a || !b || vy2(N, in->a) == vy2(N, in->b)) return;   // exactly one varying: lanes stay consecutive
        if (in->op == IR_SUB && vy2(N, in->b)) return;   // u - i: lanes go down
        u32 t = n2_vreg(N, RC_GP);
        IrInst *ci = &f->insts[in->b];
        i64 cv = 0;
        bool imm = ci->op == IR_CONST && !vy2(N, in->b) && lf2(N, in->b, 0)->bits <= 32;
        if (imm) { cv = (i64)(u32)n2_const_bits(N, in->b); if (lf2(N, in->b, 0)->sg) cv = (i32)(u32)cv; }
        if (imm && cv >= INT32_MIN && cv <= INT32_MAX) {   // i + 1, i - 1: an immediate
            MInst *i = n2_emit(N, M_ALUI);
            i->d = t; i->u[0] = a; i->nu = 1; i->sub = in->op == IR_ADD ? A_ADD : A_SUB; i->imm = cv;
        } else {
            MInst *i = n2_emit(N, M_ALU);
            i->d = t; i->u[0] = a; i->u[1] = b; i->nu = 2; i->sub = in->op == IR_ADD ? A_ADD : A_SUB;
        }
        r = n2_gp_norm(N, t, l);
        break;
    }
    case IR_CONVERT: case IR_BITCAST: {
        if (in->op == IR_CONVERT && in->imm == CONV_SAT) return;
        u32 a = n2_lane0_of(N, in->a);
        if (!a || !vy2(N, in->a) || lf2(N, in->a, 0)->kind != LF_INT) return;
        NLeaf *sl = lf2(N, in->a, 0);
        // widening keeps lanes consecutive; narrowing wraps them as lane 0's does
        r = sl->bits == l->bits && sl->sg == l->sg ? a : n2_gp_norm(N, n2_gp_mov(N, a), l);
        break;
    }
    default: return;
    }
    N->lane0[v] = r;
}

// The leaves of an element M_AOS moves lane by lane: how many, then for each its offset in
// the element, bytes in memory, signed (| 2 when 8 bytes a lane), and bool. NULL: not these leaves.
static u32 *n2_aos_leaves(N2 *N, NLeaves *ls) {
    u32 *table = arena_array(N->G->arena, u32, 4 * ls->n + 1), *o = table;
    *o++ = ls->n;
    for (u32 li = 0; li < ls->n; li++) {
        NLeaf *l = &ls->l[li];
        if (l->mem_size > 8 || (l->size == 8 && l->mem_size != 8)) return NULL;
        *o++ = l->mem_off;
        *o++ = l->mem_size;
        *o++ = l->sg | (l->size == 8 ? 2 : 0);
        *o++ = l->kind == LF_BOOL;
    }
    return table;
}

static bool n2_inst(N2 *N, IrValue v, IrInst *in) {
    IrFunc *f = N->f;
    switch ((IrOp)in->op) {
    case IR_CONST: {
        if (!n2_type_ok(N, in->type) || leaves(N->G, in->type)->n != 1) return n2_no(N, "a constant of this type");
        NLeaf *l = lf2(N, v, 0);
        u64 bits = f->consts[in->imm];
        if (l->kind == LF_BOOL) bits = bits ? ~0ull : 0;
        u32 *d = n2_parts_new(N, v, n2_nparts(N, in->type, in->varying));
        u32 saved = N->cur;
        N->cur = N->entry_b;   // made once, before everything
        if (in->varying && l->size == 8) { d[0] = n2_y_const64(N, bits); d[1] = n2_y_const64(N, bits); }
        else if (l->kind == LF_FLOAT && l->bits == 64) d[0] = n2_y_const64(N, bits);
        else if (in->varying || l->kind == LF_FLOAT) d[0] = n2_y_const(N, (u32)bits, false);   // scalar: the low lane
        else d[0] = n2_gp_imm(N, (i64)bits);
        N->cur = saved;
        return true;
    }
    case IR_UNDEF: {
        if (!n2_type_ok(N, in->type)) return n2_no(N, "undef of this type");
        u32 n = n2_nparts(N, in->type, in->varying);
        u32 *d = n2_parts_new(N, v, n);
        NLeaves *ls = leaves(N->G, in->type);
        u32 k = 0;
        for (u32 i = 0; i < ls->n; i++) {
            if (n2_leaf_class(&ls->l[i], in->varying) == RC_Y) {
                d[k++] = n2_y_const(N, 0, false);
                if (in->varying && ls->l[i].size == 8) d[k++] = n2_y_const(N, 0, false);
            } else {
                d[k++] = n2_gp_imm(N, 0);
            }
        }
        return true;
    }
    case IR_PARAM:
        if (!n2_type_ok(N, in->type)) return n2_no(N, "a parameter type");
        return n2_slot_read(N, v, in->type, in->varying, N->argp, (i32)param_block_offset(N->G, f, in->imm));
    case IR_ENTRY_MASK: {
        u32 *d = n2_parts_new(N, v, 1);
        d[0] = N->entry_mask = n2_y_load(N, N->maskp, 0);
        return true;
    }
    case IR_GLOBAL_ID: case IR_LOCAL_ID: case IR_GROUP_ID: case IR_GROUP_COUNT: {
        u32 *d = n2_parts_new(N, v, 3);
        for (u32 k = 0; k < 3; k++) {
            if (in->op == IR_GLOBAL_ID && k == 0 && N->kernel && f->group[1] == 1 && f->group[2] == 1) {
                // 1-D: lane 0's and the lane numbers (lane k's is lane 0's + k where a lane is on), in
                // registers: the latch then adds to lane 0's in the context alone
                u32 l0 = n2_gp_load(N, N->ctxp, CTX_OFF(global_id), 4, false);
                u32 ids = n2_vreg(N, RC_Y);
                n2_emit(N, M_LANEIDS)->d = ids;
                d[k] = n2_y_op(N, VEX_0F, VEX_66, 0xFE, false, n2_y_bcast(N, l0, false), ids);
                continue;
            }
            if (in->op == IR_GLOBAL_ID || in->op == IR_LOCAL_ID) {
                i32 base = in->op == IR_GLOBAL_ID ? CTX_OFF(global_id) : CTX_OFF(local_id);
                d[k] = n2_y_load(N, N->ctxp, base + (i32)(k * NL * 4));
            } else {
                i32 base = in->op == IR_GROUP_ID ? CTX_OFF(group_id) : CTX_OFF(group_count);
                d[k] = n2_gp_load(N, N->ctxp, base + (i32)(k * 4), 4, false);
            }
        }
        return true;
    }
    case IR_SUBGROUP_ID: {
        u32 *d = n2_parts_new(N, v, 1);
        d[0] = n2_gp_load(N, N->ctxp, CTX_OFF(subgroup), 4, false);
        return true;
    }
    case IR_LANE_COUNT: { u32 *d = n2_parts_new(N, v, 1); d[0] = n2_gp_imm(N, NL); return true; }
    case IR_LANE_ID: {
        u32 *d = n2_parts_new(N, v, 1);
        u32 r = n2_vreg(N, RC_Y);
        MInst *i = n2_emit(N, M_LANEIDS);
        i->d = r;
        d[0] = r;
        return true;
    }
    case IR_ADD: case IR_SUB: case IR_MUL: case IR_DIV: case IR_REM: case IR_AND: case IR_OR: case IR_XOR:
    case IR_SHL: case IR_SHR:
        return n2_binary(N, v, in);
    case IR_NOT: case IR_NEG: {   // leaf by leaf
        if (!n2_type_ok(N, in->type)) return n2_no(N, "negating this type");
        NLeaves *ls = leaves(N->G, in->type);
        u32 *d = n2_parts_new(N, v, n2_nparts(N, in->type, in->varying));
        u32 k = 0;
        for (u32 li = 0; li < ls->n; li++) {
            NLeaf *l = &ls->l[li];
            u32 part = n2_leaf_part(N, vt2(N, in->a), vy2(N, in->a), li);
            if (in->varying && l->size == 8) {   // per qword half
                u32 q[2];
                n2_yq(N, in->a, part, q);
                for (u32 h = 0; h < 2; h++) {
                    if (in->op == IR_NOT) d[k++] = n2_ynorm64(N, n2_y_op(N, VEX_0F, VEX_66, 0xEF, false, q[h], n2_y_const(N, ~0u, false)), l);
                    else if (l->kind == LF_FLOAT) d[k++] = n2_y_op(N, VEX_0F, VEX_66, 0x57, false, q[h], n2_y_const64(N, 0x8000000000000000ull));   // vxorpd: the sign
                    else d[k++] = n2_ynorm64(N, n2_y_op(N, VEX_0F, VEX_66, 0xFB, false, n2_y_const(N, 0, false), q[h]), l);   // vpsubq
                }
                continue;
            }
            if (in->varying) {
                u32 a = n2_y(N, in->a, part);
                if (in->op == IR_NOT) d[k++] = n2_ynorm(N, n2_y_op(N, VEX_0F, VEX_66, 0xEF, false, a, n2_y_const(N, ~0u, false)), l);
                else if (l->kind == LF_FLOAT) d[k++] = n2_y_op(N, VEX_0F, VEX_NP, 0x59, false, a, n2_y_const(N, 0xBF800000u, false));
                else d[k++] = n2_ynorm(N, n2_y_op(N, VEX_0F, VEX_66, 0xFA, false, n2_y_const(N, 0, false), a), l);
                continue;
            }
            u32 a = n2_parts(N, in->a)[part];
            if (l->kind == LF_FLOAT) {
                if (in->op != IR_NEG) return n2_no(N, "not on a float");
                if (l->size == 8) d[k++] = n2_y_op(N, VEX_0F, VEX_66, 0x57, false, a, n2_y_const64(N, 0x8000000000000000ull));
                else d[k++] = n2_y_op(N, VEX_0F, VEX_F3, 0x59, false, a, n2_y_const(N, 0xBF800000u, false));
                continue;
            }
            u32 r = n2_vreg(N, RC_GP);
            if (in->op == IR_NOT) {
                MInst *i = n2_emit(N, M_ALUI);   // xor -1
                i->d = r; i->u[0] = a; i->nu = 1; i->sub = A_XOR; i->imm = -1;
                d[k++] = l->kind == LF_BOOL ? r : n2_gp_norm(N, r, l);
            } else {
                u32 z = n2_gp_imm(N, 0);
                MInst *i = n2_emit(N, M_ALU);    // 0 - a
                i->d = r; i->u[0] = z; i->u[1] = a; i->nu = 2; i->sub = A_SUB;
                d[k++] = n2_gp_norm(N, r, l);
            }
        }
        return true;
    }
    case IR_EQ: case IR_NE: case IR_LT: case IR_LE: case IR_GT: case IR_GE:
        return n2_compare(N, v, in);
    case IR_CONVERT:
        return n2_convert(N, v, in);
    case IR_BITCAST: case IR_SPLAT: {
        if (!n2_type_ok(N, in->type) || !n2_type_ok(N, vt2(N, in->a))) return n2_no(N, "a bitcast type");
        NLeaves *ts = leaves(N->G, in->type), *ss = leaves(N->G, vt2(N, in->a));
        if (in->op == IR_SPLAT) {   // a scalar into every component (and lane)
            if (ss->n != 1) return n2_no(N, "splatting an aggregate");
            u32 *d = n2_parts_new(N, v, n2_nparts(N, in->type, in->varying));
            u32 k = 0;
            for (u32 i = 0; i < ts->n; i++) {
                if (in->varying) {
                    if (ts->l[i].size == 8) { u32 q[2]; n2_yq(N, in->a, 0, q); d[k++] = q[0]; d[k++] = q[1]; }
                    else d[k++] = n2_y(N, in->a, 0);
                } else {
                    d[k++] = n2_parts(N, in->a)[0];
                }
            }
            return true;
        }
        if (ts->n != ss->n && !in->varying && !vy2(N, in->a) && type_size(N->G->c, in->type) <= SCRATCH_SIZE) {
            // uniform, split differently (u8x4 <-> u32, a struct <-> its words): through its memory image
            n2_mem_write(N, in->a, VR_RSP, F_SCRATCH);
            n2_mem_read(N, v, in->type, VR_RSP, F_SCRATCH);
            return true;
        }
        if (ts->n != ss->n || in->varying != vy2(N, in->a)) return n2_no(N, "this bitcast");
        u32 *d = n2_parts_new(N, v, n2_nparts(N, in->type, in->varying));
        u32 *src = n2_parts(N, in->a);
        u32 k = 0;
        for (u32 i = 0; i < ts->n; i++) {
            if (ts->l[i].size != ss->l[i].size) return n2_no(N, "a bitcast between sizes");
            int tc = n2_leaf_class(&ts->l[i], in->varying), sc = n2_leaf_class(&ss->l[i], in->varying);
            if (tc == sc) {
                NLeaf *tl = &ts->l[i], *sl = &ss->l[i];
                bool renorm = tl->kind == LF_INT && tl->bits < 64 && (sl->kind != LF_INT || sl->sg != tl->sg || sl->bits != tl->bits);
                if (renorm && in->varying) {   // e.g. u12 -> i12: the lanes held zero-extended, now sign-extended
                    if (tl->size == 8) return n2_no(N, "a bitcast to this integer");
                    d[k] = tl->bits < 32 ? n2_ynorm(N, src[k], tl) : src[k];
                    k++;
                    continue;
                }
                if (renorm) { d[k] = n2_gp_norm(N, src[k], tl); k++; continue; }
                d[k] = src[k]; k++;
                if (in->varying && ts->l[i].size == 8) { d[k] = src[k]; k++; }
                continue;
            }
            if (tc == RC_GP) {   // a uniform float's bits into an integer
                u32 r = n2_vreg(N, RC_GP);
                MInst *x = n2_emit(N, M_VTOGP);
                x->d = r; x->u[0] = src[k]; x->nu = 1; x->sub = 0; x->w = ts->l[i].size == 8;
                d[k++] = r;
            } else {
                u32 r = n2_vreg(N, RC_Y);
                MInst *x = n2_emit(N, M_VBCAST);   // low lane (broadcast is harmless)
                x->d = r; x->u[0] = src[k]; x->nu = 1; x->w = ts->l[i].size == 8;
                d[k++] = r;
            }
        }
        return true;
    }
    case IR_EXTRACT: {
        u32 first, count;
        if (!n2_member_leaves(N, vt2(N, in->a), in->imm, &first, &count)) return n2_no(N, "extracting from this type");
        bool va = vy2(N, in->a);
        if (va != in->varying) return n2_no(N, "a uniform extract from a varying value");
        u32 *src = n2_parts(N, in->a);
        if (!src) return n2_no(N, "an extract before its value");
        u32 start = n2_leaf_part(N, vt2(N, in->a), va, first);
        u32 n = n2_nparts(N, in->type, in->varying);
        u32 *d = n2_parts_new(N, v, n);
        for (u32 k = 0; k < n; k++) d[k] = src[start + k];
        (void)count;
        return true;
    }
    case IR_INSERT: {   // a with member imm replaced by b
        u32 first, count;
        if (!n2_member_leaves(N, in->type, in->imm, &first, &count)) return n2_no(N, "inserting into this type");
        if (!n2_type_ok(N, in->type)) return n2_no(N, "an insert of this type");
        if ((vy2(N, in->a) || vy2(N, in->b)) && !in->varying) return n2_no(N, "a uniform insert of varying values");
        u32 n = n2_nparts(N, in->type, in->varying);
        u32 *d = n2_parts_new(N, v, n);
        if (vy2(N, in->a) == in->varying) {
            u32 *pa = n2_parts(N, in->a);
            for (u32 k = 0; k < n; k++) d[k] = pa[k];
        } else {   // a uniform aggregate becoming varying: broadcast it
            NLeaves *la = leaves(N->G, in->type);
            u32 k = 0;
            for (u32 li = 0; li < la->n; li++) {
                if (la->l[li].size == 8) { u32 q[2]; n2_yq(N, in->a, li, q); d[k++] = q[0]; d[k++] = q[1]; }
                else d[k++] = n2_y(N, in->a, li);
            }
        }
        u32 at = n2_leaf_part(N, in->type, in->varying, first);
        NLeaves *ls = leaves(N->G, vt2(N, in->b));
        u32 k = at;
        u32 *pb = vy2(N, in->b) == in->varying ? n2_parts(N, in->b) : NULL;
        for (u32 li = 0; li < ls->n; li++) {
            if (pb) {
                u32 bp = n2_leaf_part(N, vt2(N, in->b), vy2(N, in->b), li);
                d[k++] = pb[bp];
                if (in->varying && ls->l[li].size == 8) d[k++] = pb[bp + 1];
            } else if (ls->l[li].size == 8) {
                u32 q[2];
                n2_yq(N, in->b, li, q);
                d[k++] = q[0];
                d[k++] = q[1];
            } else {
                d[k++] = n2_y(N, in->b, li);
            }
        }
        return true;
    }
    case IR_MAKE: {
        u32 *items = ir_list_items(f, in->list);
        u32 n = ir_list_count(f, in->list);
        if (!n2_type_ok(N, in->type)) return n2_no(N, "a make of this type");
        for (u32 i = 0; i < n; i++) if (vy2(N, items[i]) && !in->varying) return n2_no(N, "a uniform make of varying members");
        u32 *d = n2_parts_new(N, v, n2_nparts(N, in->type, in->varying));
        u32 k = 0;
        for (u32 i = 0; i < n; i++) {
            u32 *p = n2_parts(N, items[i]);
            if (vy2(N, items[i]) == in->varying) {
                u32 c = n2_nparts(N, vt2(N, items[i]), vy2(N, items[i]));
                for (u32 j = 0; j < c; j++) d[k++] = p[j];
                continue;
            }
            // a uniform member of a varying aggregate: broadcast, leaf by leaf
            NLeaves *ls = leaves(N->G, vt2(N, items[i]));
            for (u32 li = 0; li < ls->n; li++) {
                if (ls->l[li].size == 8) { u32 q[2]; n2_yq(N, items[i], li, q); d[k++] = q[0]; d[k++] = q[1]; }
                else d[k++] = n2_y(N, items[i], li);
            }
        }
        return true;
    }
    case IR_SLICE_MAKE: {
        if (in->varying) return n2_no(N, "a varying slice");
        u32 *d = n2_parts_new(N, v, 2);
        d[0] = n2_parts(N, in->a)[0];
        d[1] = n2_parts(N, in->b)[0];
        return true;
    }
    case IR_SLICE_PTR: case IR_SLICE_LEN: {
        if (in->varying) return n2_no(N, "a varying slice");
        u32 *d = n2_parts_new(N, v, 1);
        d[0] = n2_parts(N, in->a)[in->op == IR_SLICE_LEN ? 1 : 0];
        return true;
    }
    case IR_SELECT: {
        if (!n2_type_ok(N, in->type)) return n2_no(N, "a select of this type");
        u32 n = n2_nparts(N, in->type, in->varying);
        u32 *d = n2_parts_new(N, v, n);
        u32 ncond = leaves(N->G, vt2(N, in->a))->n;   // a bool, or one per component (boolx3)
        if (in->varying) {
            NLeaves *ls = leaves(N->G, in->type);
            if (in->b == in->c) {   // uniform-to-varying broadcast (used by native_inline.c)
                u32 k = 0;
                for (u32 li = 0; li < ls->n; li++) {
                    u32 kb = n2_leaf_part(N, in->type, vy2(N, in->b), li);
                    if (ls->l[li].size == 8) {
                        u32 yb[2];
                        n2_yq(N, in->b, kb, yb);
                        d[k++] = yb[0]; d[k++] = yb[1];
                    } else {
                        d[k++] = n2_y(N, in->b, kb);
                    }
                }
                return true;
            }
            if (ncond != 1 && ncond != ls->n) return n2_no(N, "a select with this condition");
            u32 k = 0;
            for (u32 li = 0; li < ls->n; li++) {
                u32 m = n2_y(N, in->a, ncond == 1 ? 0 : li);
                u32 kb = n2_leaf_part(N, in->type, vy2(N, in->b), li), kc = n2_leaf_part(N, in->type, vy2(N, in->c), li);
                if (ls->l[li].size == 8) {
                    u32 yb[2], yc[2];
                    n2_yq(N, in->b, kb, yb);
                    n2_yq(N, in->c, kc, yc);
                    u32 lo = n2_y_op(N, VEX_0F38, VEX_66, 0x25, false, 0, m);   // the mask as qwords (vpmovsxdq)
                    u32 hi = n2_vreg(N, RC_Y);
                    MInst *z = n2_emit(N, M_ZEXTQ);
                    z->d = hi; z->u[0] = m; z->nu = 1; z->sub = 1;
                    d[k++] = n2_y_blend(N, lo, yb[0], yc[0]);
                    d[k++] = n2_y_blend(N, hi, yb[1], yc[1]);
                } else {
                    d[k++] = n2_y_blend(N, m, n2_y(N, in->b, kb), n2_y(N, in->c, kc));
                }
            }
            return true;
        }
        u32 *pb = n2_parts(N, in->b), *pc = n2_parts(N, in->c);
        if (ncond != 1 && ncond != n) return n2_no(N, "a select with this condition");
        for (u32 k = 0; k < n; k++) {
            u32 c = n2_parts(N, in->a)[ncond == 1 ? 0 : k];
            if (N->vclass[pb[k]] != RC_GP) {
                u32 m = n2_y_bcast(N, c, false);
                d[k] = n2_y_blend(N, m, pb[k], pc[k]);
                continue;
            }
            u32 r = n2_vreg(N, RC_GP);
            MInst *i = n2_emit(N, M_CMOV);
            i->d = r; i->u[0] = c; i->u[1] = pb[k]; i->u[2] = pc[k]; i->nu = 3;
            d[k] = r;
        }
        return true;
    }
    case IR_ELEM_ADDR: case IR_FIELD_ADDR: {
        if (N->folded[v]) return true;   // its accesses compute it
        if (in->varying) return n2_vaddr(N, v, in);
        u32 *d = n2_parts_new(N, v, 1);
        u32 base = n2_parts(N, in->a)[0];
        u32 r = n2_vreg(N, RC_GP);
        MMem m = { base, 0, 1, 0 };
        if (in->op == IR_FIELD_ADDR) {
            m.disp = (i32)in->imm;
        } else {
            u64 es = type_size(N->G->c, type_get(N->G->t, in->type)->elem);
            u32 idx = n2_parts(N, in->b)[0];
            if (es == 1 || es == 2 || es == 4 || es == 8) {
                m.index = idx;
                m.scale = (u8)es;
            } else {
                u32 size = n2_gp_imm(N, (i64)es);
                u32 off = n2_vreg(N, RC_GP);
                MInst *mu = n2_emit(N, M_IMUL);
                mu->d = off; mu->u[0] = idx; mu->u[1] = size; mu->nu = 2;
                m.index = off;
            }
        }
        MInst *i = n2_emit(N, M_LEA);
        i->d = r;
        i->has_m = 1;
        i->m = m;
        d[0] = r;
        return true;
    }
    case IR_LOAD: case IR_STORE: {
        bool load = in->op == IR_LOAD;
        TypeId vt = load ? in->type : vt2(N, in->b);
        if (!n2_type_ok(N, vt)) return n2_no(N, "loading this type");
        IrInst *ea = &f->insts[in->a];
        u32 mask = in->c ? (vy2(N, in->c) ? n2_parts(N, in->c)[0] : 0) : 0;
        // A uniform mask on a vector access (an spmd fn's body called from fn code, outside
        // foreach): every lane on or every lane off, as a bool is held (0 or -1), broadcast.
        if (in->c && !vy2(N, in->c) && (in->flags != ACC_SCALAR || vy2(N, in->a))) mask = n2_y_bcast(N, n2_parts(N, in->c)[0], false);
        NLeaves *ls = leaves(N->G, vt);
        bool narrow = ls->n == 1 && (ls->l[0].mem_size < 4 || ls->l[0].kind == LF_BOOL);
        if (in->flags == ACC_CONTIGUOUS && N->folded[in->a] && ls->n == 1 && ls->l[0].size == 8 && ls->l[0].mem_size == 8) {
            // eight 8-byte elements: two vector moves of four
            NLeaf *il = lf2(N, ea->b, 0);
            u32 q[2] = { 0, 0 };
            if (!load) n2_yq(N, in->b, 0, q);   // first: selecting it may emit (a broadcast)
            MInst *i = n2_emit(N, load ? M_CLOAD : M_CSTORE);
            i->u[0] = n2_parts(N, ea->a)[0];
            i->u[1] = n2_parts(N, ea->b)[0];
            i->nu = 2;
            if (N->lane0[ea->b]) { i->u[1] = N->lane0[ea->b]; i->l0 = 1; }
            else if (il->size == 8) { i->u[2] = n2_parts(N, ea->b)[1]; i->nu = 3; i->w = 1; }
            i->aux = il->size == 8 ? 64 : il->bits;
            i->sub = il->sg;
            i->aux2 = mask;
            i->imm8 = 8;
            if (mask) i->u[i->nu++] = mask;
            i->t[0] = n2_vreg(N, RC_Y); i->t[1] = n2_vreg(N, RC_Y); i->nt = 2;
            if (load) {
                i->d = n2_vreg(N, RC_Y);
                i->d2 = n2_vreg(N, RC_Y);
                u32 *d = n2_parts_new(N, v, 2);
                d[0] = i->d;
                d[1] = i->d2;
            } else {
                i->u[i->nu++] = q[0];
                i->u[i->nu++] = q[1];
            }
            return true;
        }
        bool simple4 = ls->n == 1 && ls->l[0].size == 4 && ls->l[0].mem_size == 4;
        bool gather8 = load && ls->n == 1 && ls->l[0].size == 8 && ls->l[0].mem_size == 8;
        bool scatter_ok = simple4 && vy2(N, ea->b) && lf2(N, ea->b, 0)->size == 4;
        if ((in->flags == ACC_CONTIGUOUS || in->flags == ACC_GATHER) && N->folded[in->a] &&
            (ls->n > 1 || narrow || (in->flags == ACC_GATHER && !simple4 && !gather8) || (in->flags == ACC_GATHER && !load && !scatter_ok))) {
            // Elements of several leaves (f32x4, structs), narrow ones, scatters:
            // lane by lane, each leaf's lanes in the function's element area.
            u32 *offs = n2_aos_leaves(N, ls);
            if (!offs) return n2_no(N, "an element with these leaves");
            NLeaf *il = lf2(N, ea->b, 0);
            if (!vy2(N, ea->b) || il->kind != LF_INT) return n2_no(N, "this element index");
            if (!load) {
                u32 at = 0;
                for (u32 li = 0; li < ls->n; li++) {
                    if (ls->l[li].size == 8) {
                        u32 q[2];
                        n2_yq(N, in->b, n2_leaf_part(N, vt, vy2(N, in->b), li), q);
                        n2_y_store(N, VR_RSP, (i32)(N->aos_area + at), q[0]);
                        n2_y_store(N, VR_RSP, (i32)(N->aos_area + at + 32), q[1]);
                    } else {
                        n2_y_store(N, VR_RSP, (i32)(N->aos_area + at), n2_y(N, in->b, n2_leaf_part(N, vt, vy2(N, in->b), li)));
                    }
                    at += ls->l[li].size * NL;
                }
            }
            MInst *i = n2_emit(N, M_AOS);
            i->u[0] = n2_parts(N, ea->a)[0];
            i->u[1] = n2_parts(N, ea->b)[0];
            i->nu = 2;
            if (il->size == 8) { i->u[2] = n2_parts(N, ea->b)[1]; i->nu = 3; i->w = 1; }
            i->sub = il->sg;
            if (mask) { i->u[i->nu++] = mask; i->aux2 = 1; }
            i->aux = (u32)type_size(N->G->c, type_get(N->G->t, ea->type)->elem);
            i->opc = load;
            i->imm = (i64)(uintptr_t)offs;
            i->node = in->node;
            // Contiguous elements of four 4-byte leaves (f32x4, i32x4): four moves and a transpose.
            bool quad = in->flags == ACC_CONTIGUOUS && ls->n == 4 && i->aux == 16 && !i->w;
            for (u32 li = 0; li < ls->n && quad; li++)
                quad = ls->l[li].size == 4 && ls->l[li].mem_size == 4 && ls->l[li].mem_off == 4 * li && ls->l[li].kind != LF_BOOL;
            // 2..8 consecutive 4-byte fields (f32x3: 12 bytes, a struct of two f32x3: 24): transposed 4 lanes at a time
            bool tr = !quad && in->flags == ACC_CONTIGUOUS && ls->n >= 2 && ls->n <= 8 && i->aux == 4 * ls->n && !i->w && !il->sg &&
                      N->lane0[ea->b];
            for (u32 li = 0; li < ls->n && tr; li++)
                tr = ls->l[li].size == 4 && ls->l[li].mem_size == 4 && ls->l[li].mem_off == 4 * li && ls->l[li].kind != LF_BOOL;
            if (tr) {
                i->pp = 2;
                i->u[i->nu++] = N->lane0[ea->b];   // (u[1] stays the index vector, for the lanes one by one)
                for (u32 t = 0; t < 4; t++) i->t[t] = n2_vreg(N, RC_Y);
                i->nt = 4;
            }
            if (quad) {
                i->pp = 1;
                if (N->lane0[ea->b]) { i->u[1] = N->lane0[ea->b]; i->l0 = 1; }
                for (u32 t = 0; t < 4; t++) i->t[t] = n2_vreg(N, RC_Y);
                i->nt = 4;
            }
            if (load) {
                u32 *d = n2_parts_new(N, v, n2_nparts(N, vt, true));
                u32 at = 0, k = 0;
                for (u32 li = 0; li < ls->n; li++) {
                    d[k++] = n2_y_load(N, VR_RSP, (i32)(N->aos_area + at));
                    if (ls->l[li].size == 8) d[k++] = n2_y_load(N, VR_RSP, (i32)(N->aos_area + at + 32));
                    at += ls->l[li].size * NL;
                }
            }
            return true;
        }
        if (in->flags == ACC_CONTIGUOUS && N->folded[in->a]) {
            if (ls->n != 1 || ls->l[0].size != 4 || ls->l[0].mem_size != 4) return n2_no(N, "a contiguous access of this type");
            u32 val = load ? 0 : n2_y(N, in->b, 0);   // first: selecting it may emit (a broadcast)
            // A load from a slice by a linear index: lane 0 + 7 below min(length, the index's range)
            // is every lane in bounds and none wrapped, so one compare and an unmasked load.
            u32 lenc = 0;
            NLeaf *xl = lf2(N, ea->b, 0);
            IrInst *sp = &f->insts[ea->a];   // slice_ptr of the slice
            if (load && N->lane0[ea->b] && xl->size == 4 && sp->op == IR_SLICE_PTR && !vy2(N, sp->a) &&
                type_get(N->G->t, vt2(N, sp->a))->kind == TY_SLICE) {
                u32 *ps = n2_parts(N, sp->a);
                u32 lim = n2_gp_imm(N, (i64)(1ull << (xl->bits - (xl->sg ? 1 : 0))));
                lenc = n2_vreg(N, RC_GP);
                MInst *mn = n2_emit(N, M_MINMAXI);   // unsigned min
                mn->d = lenc; mn->u[0] = ps[1]; mn->u[1] = lim; mn->nu = 2;
            }
            MInst *i = n2_emit(N, load ? M_CLOAD : M_CSTORE);
            i->u[0] = n2_parts(N, ea->a)[0];
            NLeaf *il = lf2(N, ea->b, 0);
            i->u[1] = n2_parts(N, ea->b)[0];
            i->nu = 2;
            if (N->lane0[ea->b]) { i->u[1] = N->lane0[ea->b]; i->l0 = 1; }
            else if (il->size == 8) { i->u[2] = n2_parts(N, ea->b)[1]; i->nu = 3; i->w = 1; }   // the low half: lane 0
            i->aux = il->size == 8 ? 64 : il->bits;
            i->sub = il->sg;
            i->aux2 = mask;
            if (mask) i->u[i->nu++] = mask;
            if (load) { i->d = n2_vreg(N, RC_Y); i->t[0] = n2_vreg(N, RC_Y); i->nt = 1; }
            else { i->u[i->nu++] = val; }
            if (lenc) { i->u[i->nu++] = lenc; i->pp = 1; i->imm = n2_parts(N, sp->a)[1]; }   // imm: the length
            if (load) { u32 *d = n2_parts_new(N, v, 1); d[0] = i->d; }
            return true;
        }
        if (in->flags == ACC_GATHER && gather8 && N->folded[in->a]) {
            // eight 8-byte elements: two vpgatherqq of four, qword masks
            NLeaf *il = lf2(N, ea->b, 0);
            if (!vy2(N, ea->b) || il->kind != LF_INT) return n2_no(N, "this gather index");
            if (type_size(N->G->c, type_get(N->G->t, ea->type)->elem) != 8) return n2_no(N, "a gather of this element size");
            MInst *i = n2_emit(N, M_GATHER);
            i->u[0] = n2_parts(N, ea->a)[0];
            i->u[1] = n2_parts(N, ea->b)[0];
            i->nu = 2;
            if (il->size == 8) { i->u[2] = n2_parts(N, ea->b)[1]; i->nu = 3; i->w = 1; }
            i->sub = il->sg;
            if (mask) { i->u[i->nu++] = mask; i->aux2 = 1; }
            i->imm8 = 8;
            i->d = n2_vreg(N, RC_Y);
            i->d2 = n2_vreg(N, RC_Y);
            for (u32 t = 0; t < 2; t++) i->t[t] = n2_vreg(N, RC_Y);
            i->nt = 2;
            u32 *d = n2_parts_new(N, v, 2);
            d[0] = i->d;
            d[1] = i->d2;
            return true;
        }
        if (in->flags == ACC_GATHER && load && N->folded[in->a]) {
            if (ls->n != 1 || ls->l[0].size != 4 || ls->l[0].mem_size != 4) return n2_no(N, "a gather of this type");
            NLeaf *il = lf2(N, ea->b, 0);
            if (!vy2(N, ea->b) || il->kind != LF_INT) return n2_no(N, "this gather index");
            u64 es = type_size(N->G->c, type_get(N->G->t, ea->type)->elem);
            if (es != 4) return n2_no(N, "a gather of this element size");
            // a slice's element: the length - 1 (shared with the bounds check's, hoisted with it),
            // so the choice of a 32-bit gather is one compare (every active index is below the length)
            IrInst *gsp = &f->insts[ea->a];
            u32 glm1 = 0;
            if (gsp->op == IR_SLICE_PTR && il->size == 4 && !il->sg) {
                glm1 = n2_vreg(N, RC_GP);
                MInst *m = n2_emit(N, M_ALUI);
                m->d = glm1; m->u[0] = n2_parts(N, gsp->a)[1]; m->nu = 1; m->sub = A_SUB; m->imm = 1;
            }
            MInst *i = n2_emit(N, M_GATHER);
            i->u[0] = n2_parts(N, ea->a)[0];
            i->u[1] = n2_parts(N, ea->b)[0];
            i->nu = 2;
            if (il->size == 8) { i->u[2] = n2_parts(N, ea->b)[1]; i->nu = 3; i->w = 1; }
            i->sub = il->sg;
            if (mask) { i->u[i->nu++] = mask; i->aux2 = 1; }
            if (glm1) { i->u[i->nu++] = glm1; i->pp = 3; }   // (last)
            i->d = n2_vreg(N, RC_Y);
            for (u32 t = 0; t < 3; t++) i->t[t] = n2_vreg(N, RC_Y);
            i->nt = 3;
            u32 *d = n2_parts_new(N, v, 1);
            d[0] = i->d;
            return true;
        }
        if (in->flags == ACC_SCALAR && !vy2(N, in->a)) {
            u32 guard_cont = 0, guard_from = 0;
            if (in->c && vy2(N, in->c)) {
                // Under a varying mask: only when a lane is on (else nothing is read or written).
                guard_from = N->cur;
                u32 body = n2_block(N), cont = n2_block(N);
                n2_lay_after(N, body, N->cur);
                n2_lay_after(N, cont, body);
                MInst *br = n2_emit(N, M_BRMASK);
                br->u[0] = n2_parts(N, in->c)[0];
                br->nu = 1;
                br->sub = 0;
                br->tgt[0] = body;
                br->tgt[1] = cont;
                N->b[N->cur].succ[0] = body;
                N->b[N->cur].succ[1] = cont;
                N->b[N->cur].nsucc = 2;
                N->cur = body;
                guard_cont = cont;
            }
            u32 addr = n2_parts(N, in->a)[0];
            if (load) {
                u32 *d = n2_parts_new(N, v, n2_nparts(N, in->type, in->varying));
                u32 k = 0;
                for (u32 li = 0; li < ls->n; li++) {
                    NLeaf *l = &ls->l[li];
                    u32 r;
                    if (l->kind == LF_FLOAT) {
                        r = n2_vreg(N, RC_Y);
                        MInst *x = n2_emit(N, M_SLOAD);
                        x->d = r; x->has_m = 1; x->m = (MMem){ addr, 0, 1, (i32)l->mem_off }; x->w = l->size == 8;
                    } else if (l->kind == LF_BOOL) {   // 0 or 1 in memory: 0 or -1
                        u32 b = n2_gp_load(N, addr, (i32)l->mem_off, (u8)l->mem_size, false);
                        r = n2_vreg(N, RC_GP);
                        u32 z = n2_gp_imm(N, 0);
                        MInst *ng = n2_emit(N, M_ALU);
                        ng->d = r; ng->u[0] = z; ng->u[1] = b; ng->nu = 2; ng->sub = A_SUB;
                    } else {
                        r = n2_gp_load(N, addr, (i32)l->mem_off, (u8)l->mem_size, l->sg);
                    }
                    if (in->varying) {   // a uniform address read for every lane
                        if (l->size == 8) return n2_no(N, "a broadcast 64-bit load");
                        d[k++] = l->kind == LF_FLOAT ? n2_y_op(N, VEX_0F38, VEX_66, 0x58, false, 0, r) : n2_y_bcast(N, r, false);
                    } else {
                        d[k++] = r;
                    }
                }
                if (guard_cont) {
                    // With no lane on, the value is 0 (as the interpreter's), not what a register
                    // held before: a loop bound or a count read this way must not be stale.
                    u32 skip = n2_block(N);
                    n2_lay_after(N, skip, N->cur);
                    for (u32 j = 0; j < k; j++) {
                        u32 f = n2_vreg(N, N->vclass[d[j]]);
                        MInst *m = n2_emit(N, N->vclass[f] == RC_GP ? M_MOV : M_VMOV);
                        m->d = f; m->u[0] = d[j]; m->nu = 1;
                        d[j] = f;
                    }
                    n2_jump(N, guard_cont);
                    N->cur = skip;
                    for (u32 j = 0; j < k; j++) {
                        if (N->vclass[d[j]] == RC_GP) {
                            MInst *m = n2_emit(N, M_MOVI);
                            m->d = d[j]; m->imm = 0;
                        } else {
                            MInst *m = n2_emit(N, M_VMOV);
                            m->d = d[j]; m->u[0] = n2_y_const(N, 0, false); m->nu = 1;
                        }
                    }
                    n2_jump(N, guard_cont);
                    MBlock *G0 = &N->b[guard_from];
                    G0->ins[G0->n - 1].tgt[1] = skip;
                    G0->succ[1] = skip;
                    N->cur = guard_cont;
                }
                return true;
            }
            if (vy2(N, in->b)) return n2_no(N, "storing a varying value to a uniform address");
            u32 *p = n2_parts(N, in->b);
            if (guard_cont) {   // after the stores: continue
                for (u32 li = 0; li < ls->n; li++) {
                    NLeaf *l = &ls->l[li];
                    if (l->kind == LF_FLOAT) {
                        MInst *x = n2_emit(N, M_SSTORE);
                        x->u[0] = p[li]; x->nu = 1; x->has_m = 1; x->m = (MMem){ addr, 0, 1, (i32)l->mem_off }; x->w = l->size == 8;
                    } else if (l->kind == LF_BOOL) {
                        u32 one = n2_vreg(N, RC_GP);
                        MInst *a1 = n2_emit(N, M_ALUI);
                        a1->d = one; a1->u[0] = p[li]; a1->nu = 1; a1->sub = A_AND; a1->imm = 1;
                        n2_gp_store(N, addr, (i32)l->mem_off, one, (u8)l->mem_size);
                    } else {
                        n2_gp_store(N, addr, (i32)l->mem_off, p[li], (u8)l->mem_size);
                    }
                }
                n2_jump(N, guard_cont);
                N->cur = guard_cont;
                return true;
            }
            for (u32 li = 0; li < ls->n; li++) {
                NLeaf *l = &ls->l[li];
                if (l->kind == LF_FLOAT) {
                    MInst *x = n2_emit(N, M_SSTORE);
                    x->u[0] = p[li]; x->nu = 1; x->has_m = 1; x->m = (MMem){ addr, 0, 1, (i32)l->mem_off }; x->w = l->size == 8;
                } else if (l->kind == LF_BOOL) {
                    u32 one = n2_vreg(N, RC_GP);
                    MInst *a1 = n2_emit(N, M_ALUI);
                    a1->d = one; a1->u[0] = p[li]; a1->nu = 1; a1->sub = A_AND; a1->imm = 1;
                    n2_gp_store(N, addr, (i32)l->mem_off, one, (u8)l->mem_size);
                } else {
                    n2_gp_store(N, addr, (i32)l->mem_off, p[li], (u8)l->mem_size);
                }
            }
            return true;
        }
        if (in->flags == ACC_GATHER && !load && N->folded[in->a]) {
            if (ls->n != 1 || ls->l[0].size != 4 || ls->l[0].mem_size != 4) return n2_no(N, "a scatter of this type");
            NLeaf *il = lf2(N, ea->b, 0);
            if (!vy2(N, ea->b) || il->kind != LF_INT || il->size != 4) return n2_no(N, "this scatter index");
            u32 val = n2_y(N, in->b, 0);   // first: selecting it may emit (a broadcast)
            MInst *i = n2_emit(N, M_SCATTER);
            i->u[0] = n2_parts(N, ea->a)[0];
            i->u[1] = n2_parts(N, ea->b)[0];
            i->u[2] = val;
            i->nu = 3;
            i->sub = il->sg;
            if (mask) { i->u[i->nu++] = mask; i->aux2 = 1; }
            i->aux = (u32)type_size(N->G->c, type_get(N->G->t, ea->type)->elem);
            return true;
        }
        // A scatter to one address every lane shares: also lane by lane, so the last active lane's value stays.
        bool one_addr = !load && in->flags == ACC_GATHER && !vy2(N, in->a);
        if (vy2(N, in->a) || one_addr) {
            // Through per-lane addresses (varying allocas, pointers in vectors): lane by lane.
            u32 *offs = n2_aos_leaves(N, ls);
            if (!offs) return n2_no(N, "an element with these leaves");
            if (!load) {
                u32 at = 0;
                for (u32 li = 0; li < ls->n; li++) {
                    if (ls->l[li].size == 8) {
                        u32 q[2];
                        n2_yq(N, in->b, n2_leaf_part(N, vt, vy2(N, in->b), li), q);
                        n2_y_store(N, VR_RSP, (i32)(N->aos_area + at), q[0]);
                        n2_y_store(N, VR_RSP, (i32)(N->aos_area + at + 32), q[1]);
                    } else {
                        n2_y_store(N, VR_RSP, (i32)(N->aos_area + at), n2_y(N, in->b, n2_leaf_part(N, vt, vy2(N, in->b), li)));
                    }
                    at += ls->l[li].size * NL;
                }
            }
            u32 *pa = n2_parts(N, in->a), same[2];
            if (one_addr) { same[0] = same[1] = n2_y_bcast(N, pa[0], true); pa = same; }
            MInst *i = n2_emit(N, M_AOS);
            i->map = 1;   // addresses, not base + index
            i->u[0] = pa[0];
            i->u[1] = pa[1];
            i->nu = 2;
            if (mask) { i->u[i->nu++] = mask; i->aux2 = 1; }
            i->opc = load;
            i->imm = (i64)(uintptr_t)offs;
            i->node = in->node;
            if (load) {
                u32 *d = n2_parts_new(N, v, n2_nparts(N, vt, true));
                u32 at = 0, k = 0;
                for (u32 li = 0; li < ls->n; li++) {
                    d[k++] = n2_y_load(N, VR_RSP, (i32)(N->aos_area + at));
                    if (ls->l[li].size == 8) d[k++] = n2_y_load(N, VR_RSP, (i32)(N->aos_area + at + 32));
                    at += ls->l[li].size * NL;
                }
                if (!in->varying) return n2_no(N, "a uniform load through per-lane addresses");
            }
            return true;
        }
        return n2_no(N, "this memory access");
    }
    case IR_BOUNDS: {
        if (in->c && n2_mask_proves(N, in->c, in->a, in->b, 0)) return true;
        // A varying 4-byte index checked lane by lane: what depends on the length alone made first,
        // as values (len - 1, and it broadcast), so a loop hoists them: two registers.
        u32 pre[2] = { 0, 0 };
        {
            NLeaf *pl = lf2(N, in->a, 0);
            bool lin = (in->flags & 1) && N->lane0[in->a];
            if (vy2(N, in->a) && pl->size == 4 && !lin && !vy2(N, in->b) && n2_leaf_ok(pl)) {
                u32 len = n2_parts(N, in->b)[0];
                pre[0] = n2_vreg(N, RC_GP);
                MInst *m = n2_emit(N, M_ALUI);
                m->d = pre[0]; m->u[0] = len; m->nu = 1; m->sub = A_SUB; m->imm = 1;
                pre[1] = n2_y_bcast(N, pre[0], false);
            }
        }
        // The fast checks here; the per-lane report in a cold block.
        u32 cold = n2_block(N), cont = n2_block(N);
        N->b[cold].cold = 1;
        n2_lay_after(N, cont, N->cur);
        MInst *i = n2_emit(N, M_BOUNDS_FAST);
        i->node = in->node;
        i->tgt[0] = cold;
        i->tgt[1] = cont;
        N->b[N->cur].succ[0] = cont;
        N->b[N->cur].succ[1] = cold;
        N->b[N->cur].nsucc = 2;
        i->t[0] = n2_vreg(N, RC_Y);
        i->t[1] = n2_vreg(N, RC_Y);
        i->nt = 2;
        NLeaf *il = lf2(N, in->a, 0);
        if (!n2_leaf_ok(il) || vy2(N, in->b)) return n2_no(N, "these bounds");
        u32 *pa = n2_parts(N, in->a);
        i->u[0] = pa[0];
        i->u[1] = n2_parts(N, in->b)[0];
        i->nu = 2;
        i->w = vy2(N, in->a) ? (il->size == 8 ? 2 : 1) : 0;   // 0 uniform, 1 four bytes, 2 eight
        u32 l0 = (in->flags & 1) && i->w ? N->lane0[in->a] : 0;
        if (l0) {   // linear: lane 0's index, lane k's is it + k
            i->u[0] = l0;
            i->w = 3;
            i->l0 = 1;
            i->imm8 = (u8)(il->size == 8 ? 64 : il->bits);
        }
        if (i->w == 2) i->u[i->nu++] = pa[1];
        i->sub = il->sg;
        i->aux = in->flags & 1;   // contiguous
        i->aux2 = 0;
        if (in->c) {
            if (vy2(N, in->c)) { i->u[i->nu++] = n2_parts(N, in->c)[0]; i->aux2 = 1; }
            else { i->u[i->nu++] = n2_parts(N, in->c)[0]; i->aux2 = 2; }   // a uniform mask
        }
        if (pre[0] && i->w == 1) {   // (last: len - 1, and it broadcast)
            i->u[i->nu++] = pre[0]; i->u[i->nu++] = pre[1];
            i->pp = 2;
        }
        MInst fast = *i;
        N->cur = cold;
        MInst *s2 = n2_emit(N, M_BOUNDS);
        *s2 = fast;
        s2->op = M_BOUNDS;
        s2->nt = 0;
        n2_jump(N, cont);
        N->cur = cont;
        return true;
    }
    case IR_ANY: case IR_ALL: case IR_NONE: {
        u32 *d = n2_parts_new(N, v, 1);
        u32 r = n2_vreg(N, RC_GP);
        // The operands first: selecting them may emit (a broadcast).
        u32 a = n2_y(N, in->a, 0);
        u32 c = !in->c ? 0 : vy2(N, in->c) ? n2_parts(N, in->c)[0] : n2_y_bcast(N, n2_parts(N, in->c)[0], false);
        MInst *i = n2_emit(N, M_MASKANY);
        i->d = r;
        i->sub = (u8)(in->op == IR_ANY ? 0 : in->op == IR_ALL ? 1 : 2);
        i->u[0] = a;
        i->nu = 1;
        if (c) i->u[i->nu++] = c;
        d[0] = r;
        return true;
    }
    case IR_EXPECT: {
        u32 a = vy2(N, in->a) ? n2_parts(N, in->a)[0] : n2_y_bcast(N, n2_parts(N, in->a)[0], false);
        u32 c = !in->c ? 0 : vy2(N, in->c) ? n2_parts(N, in->c)[0] : n2_y_bcast(N, n2_parts(N, in->c)[0], false);
        MInst *i = n2_emit(N, M_EXPECT);
        i->node = in->node;
        i->u[0] = a;
        i->nu = 1;
        if (c) i->u[i->nu++] = c;
        i->w = f->kind != FK_FN;
        return true;
    }
    case IR_SWIZZLE: {   // parts by index: imm is count | index << (4 + 2i)
        u32 count = in->imm & 15;
        if (!n2_type_ok(N, in->type)) return n2_no(N, "a swizzle of this type");
        if (leaves(N->G, in->type)->n != count) return n2_no(N, "a swizzle of this type");
        u32 *d = n2_parts_new(N, v, n2_nparts(N, in->type, in->varying));
        u32 *src = n2_parts(N, in->a);
        u32 at = 0;
        for (u32 k = 0; k < count; k++) {   // a component's parts: one, or two qword halves
            u32 li = (in->imm >> (4 + 2 * k)) & 3;
            u32 sp = n2_leaf_part(N, vt2(N, in->a), vy2(N, in->a), li);
            d[at++] = src[sp];
            if (in->varying && lf2(N, v, k)->size == 8) d[at++] = src[sp + 1];
        }
        return true;
    }
    case IR_MATH: return n2_math(N, v, in);
    case IR_BITS_GET: case IR_BITS_SET: return n2_bits(N, v, in);
    case IR_SAT_ADD: case IR_SAT_SUB: case IR_SAT_MUL: return n2_sat(N, v, in);
    case IR_CONCAT: return n2_concat(N, v, in);
    case IR_PREFIX_ADD: return n2_prefix(N, v, in);
    case IR_INTRINSIC: return n2_texture(N, v, in);
    case IR_BARRIER: n2_emit(N, M_BARRIER); return true;   // the workgroup's other gangs (fibers) catch up
    case IR_ATOMIC: return n2_atomic(N, v, in);
    case IR_SHARED_ADDR: {   // the workgroup's shared memory (ctx->shared) + the variable's offset
        u32 *d = n2_parts_new(N, v, 1);
        u32 base = n2_gp_load(N, N->ctxp, CTX_OFF(shared), 8, false);
        u32 r = n2_vreg(N, RC_GP);
        MInst *i = n2_emit(N, M_LEA);
        i->d = r; i->has_m = 1; i->m = (MMem){ base, 0, 1, (i32)in->imm };
        d[0] = r;
        return true;
    }
    case IR_EXTRACT_DYN: case IR_INSERT_DYN: return n2_dyn(N, v, in);
    case IR_DISPATCH: return n2_dispatch(N, v, in);
    case IR_GPU_SPIRV: return n2_gpu_spirv(N, v, in);
    case IR_BALLOT: {
        u32 *d = n2_parts_new(N, v, 1);
        d[0] = n2_lane_bits(N, in->a, in->c);
        return true;
    }
    case IR_ACTIVE_COUNT: case IR_FIRST_ACTIVE: {   // first_active: the lane count when none
        u32 *d = n2_parts_new(N, v, 1);
        d[0] = n2_bitcnt(N, n2_lane_bits(N, 0, in->c), in->op == IR_ACTIVE_COUNT ? 0 : 2, NL);
        return true;
    }
    case IR_BROADCAST_FIRST: case IR_EXTRACT_LANE: {
        u32 idx = 0;
        if (in->op == IR_BROADCAST_FIRST) {   // the first active lane, or lane 0
            u32 t = n2_bitcnt(N, n2_lane_bits(N, 0, in->c), 2, NL);
            idx = n2_vreg(N, RC_GP);
            MInst *i = n2_emit(N, M_ALUI);
            i->d = idx; i->u[0] = t; i->nu = 1; i->sub = A_AND; i->imm = NL - 1;
        } else {
            if (vy2(N, in->b)) return n2_no(N, "a varying lane index");
            idx = n2_vreg(N, RC_GP);
            MInst *i = n2_emit(N, M_ALUI);
            i->d = idx; i->u[0] = n2_parts(N, in->b)[0]; i->nu = 1; i->sub = A_AND; i->imm = NL - 1;
        }
        return n2_pick_lane(N, v, in->a, idx);
    }
    case IR_SHUFFLE: case IR_ROTATE: {   // lane k gets lane b_k (or k + b) mod the lane count: vpermd
        if (!n2_type_ok(N, in->type)) return n2_no(N, "a shuffle of this type");
        NLeaves *ls = leaves(N->G, in->type);
        for (u32 li = 0; li < ls->n; li++) if (ls->l[li].size != 4) return n2_no(N, "a shuffle of these leaves");
        if (lf2(N, in->b, 0)->size != 4) return n2_no(N, "a shuffle by a 64-bit lane");
        u32 b = n2_y(N, in->b, 0);
        if (in->op == IR_ROTATE) {
            u32 ids = n2_vreg(N, RC_Y);
            MInst *i = n2_emit(N, M_LANEIDS);
            i->d = ids;
            b = n2_y_op(N, VEX_0F, VEX_66, 0xFE, false, b, ids);
        }
        b = n2_y_op(N, VEX_0F, VEX_66, 0xDB, false, b, n2_y_const(N, NL - 1, false));
        u32 *d = n2_parts_new(N, v, ls->n);
        for (u32 li = 0; li < ls->n; li++) d[li] = n2_y_op(N, VEX_0F38, VEX_66, 0x36, false, b, n2_y(N, in->a, li));   // vpermd
        return true;
    }
    case IR_MATMUL: return n2_matmul(N, v, in);
    case IR_REDUCE: if (in->varying) return n2_no(N, "a varying reduction"); return n2_reduce(N, v, in);
    case IR_CALL: return n2_call(N, v, in);
    case IR_CALL_EXTERN: case IR_CALL_C: return n2_call_extern(N, v, in);
    case IR_CALL_PTR: return n2_call_ptr(N, v, in);
    case IR_ALLOCA: {
        if (in->varying) {   // one copy per lane: lane k's at off + k * size
            u32 *d = n2_parts_new(N, v, 2);
            MInst *i = n2_emit(N, M_VADDRS);
            i->d = n2_vreg(N, RC_Y);
            i->d2 = n2_vreg(N, RC_Y);
            i->aux = N->alloca_off[v];
            i->aux2 = (u32)type_size(N->G->c, type_get(N->G->t, in->type)->elem);
            d[0] = i->d;
            d[1] = i->d2;
            return true;
        }
        u32 *d = n2_parts_new(N, v, 1);
        u32 r = n2_vreg(N, RC_GP);
        MInst *i = n2_emit(N, M_LEA);
        i->d = r; i->has_m = 1; i->m = (MMem){ VR_RSP, 0, 1, (i32)N->alloca_off[v] };
        d[0] = r;
        return true;
    }
    case IR_GLOBAL_ADDR: {
        u32 *d = n2_parts_new(N, v, 1);
        u32 r = n2_vreg(N, RC_GP);
        MInst *i = n2_emit(N, M_GLOBAL);
        i->d = r; i->aux = in->imm;
        d[0] = r;
        return true;
    }
    case IR_DATA_ADDR: {
        u32 *d = n2_parts_new(N, v, 1);
        u32 r = n2_vreg(N, RC_GP);
        MInst *i = n2_emit(N, M_SYM);
        i->d = r;
        i->imm = in->imm;
        d[0] = r;
        return true;
    }
    case IR_FN_ADDR: case IR_EXTERN_ADDR: {   // a function's code: M_SYM with sub 1 (Lane) or 2 (extern "C")
        if (in->op == IR_EXTERN_ADDR && !N->G->obj) return n2_no(N, "an extern function's address in the JIT");
        u32 *d = n2_parts_new(N, v, 1);
        u32 r = n2_vreg(N, RC_GP);
        MInst *i = n2_emit(N, M_SYM);
        i->d = r;
        i->imm = in->imm;
        i->sub = in->op == IR_FN_ADDR ? 1 : 2;
        d[0] = r;
        return true;
    }
    default:
        return n2_no(N, ir_op_names[in->op]);
    }
}

// ---------------------------------------------------------------------------
// Functions: blocks, phis, the gang loop.

static void n2_jump(N2 *N, u32 to) {
    MInst *j = n2_emit(N, M_JMP);
    j->tgt[0] = to;
    N->b[N->cur].succ[0] = to;
    N->b[N->cur].nsucc = 1;
}

// Phi copies for the edge pred -> succ, through fresh registers (a parallel copy).
static bool n2_phi_copies(N2 *N, u32 ir_pred, u32 ir_succ) {
    IrFunc *f = N->f;
    IrBlock *sb = &f->blocks[ir_succ];
    if (!sb->phi_count) return true;
    u32 pi = 0;
    while (pi < sb->pred_count && sb->preds[pi] != ir_pred) pi++;
    // Every part of every phi (a large struct has many; they were capped at
    // 256 here, and the rest silently dropped).
    u32 total = 0;
    for (u32 j = 0; j < sb->phi_count; j++) {
        IrValue p = sb->insts[j];
        if (n2_big_value(N, p)) continue;
        total += n2_nparts(N, f->insts[p].type, f->insts[p].varying);
    }
    u32 small_tmp[256], small_dst[256];
    u32 *tmp = total <= 256 ? small_tmp : arena_array(N->G->arena, u32, total);
    u32 *dst = total <= 256 ? small_dst : arena_array(N->G->arena, u32, total);
    u32 n = 0;
    for (u32 j = 0; j < sb->phi_count; j++) {
        IrValue p = sb->insts[j];
        if (n2_big_value(N, p)) continue;   // (below)
        IrValue src = ir_list_items(f, f->insts[p].list)[pi];
        u32 *pd = n2_parts(N, p);
        u32 np = n2_nparts(N, f->insts[p].type, f->insts[p].varying);
        u32 *sp = !vy2(N, src) && f->insts[p].varying ? NULL : n2_parts(N, src);
        if (!sp && !N->pv[src] && !n2_in_mem(N, src)) return n2_no(N, "a phi of a value not yet selected");
        u32 *wide = NULL;   // a uniform value into a varying phi: its lanes, leaf by leaf (64-bit: two parts)
        if (!vy2(N, src) && f->insts[p].varying) {
            NLeaves *ls = leaves(N->G, f->insts[p].type);
            wide = arena_array(N->G->arena, u32, np + 1);
            u32 w = 0;
            for (u32 li = 0; li < ls->n && w < np; li++) {
                if (ls->l[li].size == 8) { u32 q[2]; n2_yq(N, src, li, q); wide[w++] = q[0]; if (w < np) wide[w++] = q[1]; }
                else wide[w++] = n2_y(N, src, li);
            }
        }
        for (u32 k = 0; k < np && n < total; k++) {
            u32 s;
            if (vy2(N, src) == f->insts[p].varying) s = sp[k];
            else if (wide) s = wide[k];
            else return n2_no(N, "a varying value into a uniform phi");
            u32 t = n2_vreg(N, N->vclass[pd[k]]);
            MInst *m = n2_emit(N, N->vclass[t] == RC_GP ? M_MOV : M_VMOV);
            m->d = t; m->u[0] = s; m->nu = 1;
            tmp[n] = t;
            dst[n++] = pd[k];
        }
    }
    if (N->mem) n2_mem_phi_copies(N, ir_pred, ir_succ);   // (before the registers change: they may address the sources)
    for (u32 k = 0; k < n; k++) {
        MInst *m = n2_emit(N, N->vclass[dst[k]] == RC_GP ? M_MOV : M_VMOV);
        m->d = dst[k]; m->u[0] = tmp[k]; m->nu = 1;
    }
    return true;
}

// The MXCSR an IR instruction's float arithmetic needs: f64 the default
// (denormals kept), f32 flush-to-zero; 0 when it has neither.
static u8 n2_csr_of(N2 *N, IrInst *in) {
    u8 mode = 0;
    IrValue vals[3] = { 0, in->a, in->b };
    for (u32 k = 0; k < 3; k++) {
        TypeId t = k == 0 ? in->type : vals[k] ? N->f->insts[vals[k]].type : 0;
        if (!t || t == N->G->t->t_void) continue;
        if (!(k == 0 ? in->varying : vy2(N, vals[k])) && ng_big(N->G, t)) continue;   // (bytes, moved)
        NLeaves *ls = leaves(N->G, t);
        if (!ls->ok) continue;
        for (u32 i = 0; i < ls->n; i++) {
            if (ls->l[i].kind != LF_FLOAT) continue;
            if (ls->l[i].bits == 64) { N->uses_f64 = true; return 1; }
            mode = 2;
        }
    }
    return mode;
}

static bool n2_side_effect(u8 op) {
    switch (op) {
    case IR_STORE: case IR_BOUNDS: case IR_EXPECT: case IR_CALL: case IR_CALL_EXTERN: case IR_DISPATCH: case IR_BARRIER:
    case IR_CALL_PTR: case IR_CALL_C: case IR_ATOMIC:
    case IR_JUMP: case IR_BRANCH: case IR_RETURN: case IR_UNREACHABLE: case IR_INTRINSIC: case IR_PHI:
        return true;
    default:
        return false;
    }
}

// --debug: a value's home (a large one in memory layout), and writing it.
static u32 n2_home_size(N2 *N, IrValue v) {
    return n2_big_value(N, v) ? (u32)type_size(N->G->c, vt2(N, v)) : slot_size(N->G, vt2(N, v), vy2(N, v));
}
static void n2_home_write(N2 *N, IrValue v) {
    if (n2_big_value(N, v)) { if (n2_in_mem(N, v)) n2_mem_put(N, v, VR_RSP, (i32)N->home[v]); }
    else if (N->pv[v] || n2_in_mem(N, v)) n2_slot_write(N, v, VR_RSP, (i32)N->home[v]);
}

static bool n2_select_function(N2 *N) {
    IrFunc *f = N->f;
    NGen *G = N->G;
    u32 nv = f->inst_count + 1;
    N->pv = arena_array(G->arena, u32 *, nv);
    N->hoisted = arena_array(G->arena, u32, nv);
    // The call and return areas: the largest argument block and result.
    for (IrValue w = 1; w < f->inst_count; w++) {
        IrInst *in = &f->insts[w];
        if (in->op != IR_CALL && in->op != IR_DISPATCH) continue;
        IrFunc *g = G->m->fns[in->imm];
        u32 sz = NL * 4;
        if (in->op == IR_DISPATCH) {
            for (u32 i = 0; i < g->param_count; i++) sz += arg_size(G, g->param_types[i], g->param_varying[i]);
            if (sz > N->call_size) N->call_size = sz;
            continue;
        }
        for (u32 i = 0; i < g->param_count; i++) sz += arg_size(G, g->param_types[i], g->kind != FK_FN && g->param_varying[i]);
        if (sz > N->call_size) N->call_size = sz;
        if (in->type && in->type != G->t->t_void && !n2_big_value(N, w) && leaves(G, in->type)->ok) {
            u32 rs = slot_size(G, in->type, in->varying);
            if (rs > N->ret_size) N->ret_size = rs;
        }
    }
    for (IrValue w = 1; w < f->inst_count; w++) {   // calls through function values: by their argument types
        IrInst *in = &f->insts[w];
        if (in->op != IR_CALL_PTR) continue;
        u32 sz = NL * 4;
        u32 *items = ir_list_items(f, in->list);
        for (u32 i = 0; i < ir_list_count(f, in->list); i++) sz += arg_size(G, f->insts[items[i]].type, false);
        if (sz > N->call_size) N->call_size = sz;
        if (in->type && in->type != G->t->t_void && !n2_big_value(N, w) && leaves(G, in->type)->ok) {
            u32 rs = slot_size(G, in->type, false);
            if (rs > N->ret_size) N->ret_size = rs;
        }
    }
    N->call_area = F_SCRATCH + SCRATCH_SIZE;
    N->ret_area = (N->call_area + N->call_size + 31) & ~31u;
    // Extern calls: a memory image per argument (8 bytes each, larger ones
    // after), then the result's. Allocas: frame memory, one copy per lane when varying.
    for (IrValue w = 1; w < f->inst_count; w++) {
        IrInst *in = &f->insts[w];
        if (in->op != IR_CALL_EXTERN && in->op != IR_CALL_C && in->op != IR_CALL_PTR) continue;
        u32 sz = 8 * 24;   // (slot 23 holds the target of a call through a value)
        u32 *items = ir_list_items(f, in->list);
        for (u32 i = 0; i < ir_list_count(f, in->list); i++) {
            u64 as = type_size(G->c, f->insts[items[i]].type);
            if (as != 1 && as != 2 && as != 4 && as != 8) sz += (u32)((as + 15) & ~15ull);
        }
        if (in->type && in->type != G->t->t_void) sz += (u32)((type_size(G->c, in->type) + 15) & ~15ull);
        if (sz > N->ext_size) N->ext_size = sz;
    }
    N->ext_area = (N->ret_area + N->ret_size + 31) & ~31u;
    for (IrValue w = 1; w < f->inst_count; w++) {
        IrInst *in = &f->insts[w];
        if (in->op != IR_LOAD && in->op != IR_STORE) continue;
        TypeId t = in->op == IR_LOAD ? in->type : f->insts[in->b].type;
        if (in->flags == ACC_SCALAR && !vy2(N, in->a) && n2_big_value(N, in->op == IR_LOAD ? w : in->b)) continue;
        NLeaves *ls = leaves(G, t);
        if (!ls->ok) continue;
        u32 sz = 0;
        for (u32 li = 0; li < ls->n; li++) sz += ls->l[li].size * NL;
        if (sz > N->aos_size) N->aos_size = sz;
    }
    for (IrValue w = 1; w < f->inst_count; w++) {
        IrInst *in = &f->insts[w];
        if (in->op != IR_EXTRACT_DYN && in->op != IR_INSERT_DYN) continue;
        TypeId agg = f->insts[in->a].type;
        if (n2_big_value(N, in->a) || !leaves(G, agg)->ok) continue;
        const Type *ty = type_get(G->t, agg);
        if (ty->kind != TY_ARRAY && ty->kind != TY_VECTOR) continue;
        u32 sz = (slot_size(G, agg, false) + 7) / 8 * 8 + slot_size(G, ty->elem, false) + 8;
        if (sz > N->dyn_size) N->dyn_size = sz;
    }
    for (IrValue w = 1; w < f->inst_count; w++) if (f->insts[w].op == IR_INTRINSIC) N->tex_size = 512;
    N->aos_area = (N->ext_area + N->ext_size + 31) & ~31u;
    N->dyn_area = (N->aos_area + N->aos_size + 31) & ~31u;
    N->tex_area = (N->dyn_area + N->dyn_size + 31) & ~31u;
    N->home_area = (N->tex_area + N->tex_size + 31) & ~31u;
    N->home = arena_array(G->arena, u32, nv);
    N->ir_mb = arena_array(G->arena, u32, nv);
    N->ir_n = arena_array(G->arena, u32, nv);
    N->lane0 = arena_array(G->arena, u32, nv);
    for (u32 w = 0; w < nv; w++) N->ir_mb[w] = UINT32_MAX;
    if (G->debug_locals && G->obj) {
        // --debug: each value a named local takes is also written to its own
        // slot (never reused), so the debugger sees every local everywhere.
        for (u32 i = 0; i < f->var_write_count; i++) {
            IrValue w = f->var_writes[i].value;
            if (!w || N->home[w] || f->insts[w].op == IR_UNDEF || (!n2_big_value(N, w) && !leaves(G, f->insts[w].type)->ok)) continue;
            N->home[w] = N->home_area + N->home_size;
            N->home_size += (n2_home_size(N, w) + 31) & ~31u;
        }
        for (IrValue w = 1; w < f->inst_count; w++) {
            IrInst *in = &f->insts[w];
            if (in->op != IR_PHI || in->removed || N->home[w] || in->imm >= f->var_count || !f->vars[in->imm].decl) continue;
            if (!n2_big_value(N, w) && !leaves(G, in->type)->ok) continue;
            N->home[w] = N->home_area + N->home_size;
            N->home_size += (n2_home_size(N, w) + 31) & ~31u;
        }
    }
    N->alloca_area = (N->home_area + N->home_size + 31) & ~31u;
    N->alloca_off = arena_array(G->arena, u32, nv);
    for (IrValue w = 1; w < f->inst_count; w++) {
        IrInst *in = &f->insts[w];
        if (in->op != IR_ALLOCA) continue;
        u64 es = type_size(G->c, type_get(G->t, in->type)->elem);
        N->alloca_off[w] = N->alloca_area + N->alloca_size;
        N->alloca_size += (u32)((es * (in->varying ? NL : 1) + 31) & ~31ull);
    }
    N->uses = arena_array(G->arena, u32, nv);
    N->folded = arena_array(G->arena, u8, nv);
    N->vcap = 256;
    N->vclass = arena_array(G->arena, u8, N->vcap);
    N->nvreg = VR_FIRST;
    N->vclass[VR_RSP] = RC_GP;

    // Uses, and the addresses only accesses read (they fold into them).
    u8 *other = arena_array(G->arena, u8, nv);
    for (u32 b = 0; b < f->block_count; b++) {
        IrBlock *bl = &f->blocks[b];
        for (u32 i = 0; i < bl->count; i++) {
            IrValue w = bl->insts[i];
            IrInst *in = &f->insts[w];
            for (const char *fp = ir_op_formats[in->op]; *fp; fp++) {
                if (*fp == 'l') {
                    u32 *items = ir_list_items(f, in->list);
                    for (u32 j = 0; j < ir_list_count(f, in->list); j++) { N->uses[items[j]]++; other[items[j]] = 1; }
                    continue;
                }
                IrValue o = *fp == 'a' ? in->a : *fp == 'b' ? in->b : *fp == 'c' ? in->c : 0;
                if (!o) continue;
                N->uses[o]++;
                bool fold = *fp == 'a' && (in->op == IR_LOAD || in->op == IR_STORE) && in->flags != ACC_SCALAR;
                if (!fold) other[o] = 1;
            }
        }
    }
    for (IrValue w = 1; w < f->inst_count; w++) if (N->home[w]) { N->uses[w]++; other[w] = 1; }   // read by its home write
    for (IrValue w = 1; w < f->inst_count; w++) {
        IrInst *in = &f->insts[w];
        N->folded[w] = in->op == IR_ELEM_ADDR && in->varying && !other[w] && !vy2(N, in->a) && N->uses[w];
    }

    // Blocks: an entry (pointers, the kernel's parameters), one per IR block,
    // and for kernels the latch that starts the workgroup's next gang.
    N->mb_of_ir = arena_array(G->arena, u32, f->block_count + 1);
    u32 entry = n2_block(N);
    N->entry_b = entry;
    N->entry_ok = true;   // (block 0: entry_b is 0)
    n2_lay_after(N, entry, UINT32_MAX);
    for (u32 b = 0; b < f->block_count; b++) { N->mb_of_ir[b] = n2_block(N); n2_lay_after(N, N->mb_of_ir[b], UINT32_MAX); }
    N->top = N->mb_of_ir[0];
    N->latch = N->kernel ? n2_block(N) : 0;
    if (N->kernel) n2_lay_after(N, N->latch, UINT32_MAX);
    N->cur = entry;
    N->argp = n2_gp_load(N, VR_RSP, F_ARGS, 8, false);
    N->retp = n2_gp_load(N, VR_RSP, F_RET, 8, false);
    N->ctxp = n2_gp_load(N, VR_RSP, F_CTX, 8, false);
    N->maskp = n2_gp_load(N, VR_RSP, F_MASK, 8, false);
    u32 prefix = gang_prefix(f);   // kernels: selected once, in the entry block

    // Phis first (their registers are written on the edges).
    for (u32 b = 0; b < f->block_count; b++) {
        IrBlock *bl = &f->blocks[b];
        for (u32 i = 0; i < bl->phi_count; i++) {
            IrValue p = bl->insts[i];
            if (n2_big_value(N, p)) continue;
            if (!n2_type_ok(N, f->insts[p].type)) return n2_no(N, "a phi of this type");
            n2_def(N, p);
        }
    }

    // Selection in reverse postorder: definitions before their uses.
    u32 *order = arena_array(G->arena, u32, f->block_count + 1), norder = 0;
    {
        u8 *seen = arena_array(G->arena, u8, f->block_count + 1);
        u32 *stack = arena_array(G->arena, u32, 2 * f->block_count + 2), *post = arena_array(G->arena, u32, f->block_count + 1);
        u32 sp = 0, np = 0;
        stack[sp++] = 0;
        seen[0] = 1;
        u32 *next = arena_array(G->arena, u32, f->block_count + 1);
        while (sp) {
            u32 b = stack[sp - 1];
            IrBlock *bl = &f->blocks[b];
            IrInst *term = bl->count ? &f->insts[bl->insts[bl->count - 1]] : NULL;
            u32 succ[2], ns = 0;
            if (term && term->op == IR_JUMP) succ[ns++] = term->imm;
            if (term && term->op == IR_BRANCH) { succ[ns++] = term->imm; succ[ns++] = term->imm2; }
            if (next[b] < ns) {
                u32 s2 = succ[next[b]++];
                if (!seen[s2]) { seen[s2] = 1; stack[sp++] = s2; }
                continue;
            }
            post[np++] = b;
            sp--;
        }
        for (u32 k = np; k-- > 0;) order[norder++] = post[k];
        for (u32 b = 0; b < f->block_count; b++) {
            if (seen[b]) continue;
            N->cur = N->mb_of_ir[b];
            n2_emit(N, M_EXIT);   // unreachable
        }
    }
    N->cur = entry;
    n2_mem_plan(N, order, norder);

    for (u32 oi = 0; oi < norder && !N->why; oi++) {
        u32 b = order[oi];
        IrBlock *bl = &f->blocks[b];
        N->cur = b == 0 ? entry : N->mb_of_ir[b];
        for (u32 i = 0; i < bl->phi_count; i++) {   // --debug: the phis' homes, as the block starts
            IrValue p = bl->insts[i];
            if (N->home[p]) n2_home_write(N, p);
            N->ir_mb[p] = N->cur;
            N->ir_n[p] = N->b[N->cur].n;
        }
        for (u32 i = bl->phi_count; i < bl->count && !N->why; i++) {
            IrValue v = bl->insts[i];
            IrInst *in = &f->insts[v];
            if (b == 0 && i == (N->kernel ? prefix : bl->phi_count) && N->cur == entry) N->cur = N->top;
            if (in->removed) continue;
            if (!n2_side_effect(in->op) && !N->uses[v] && in->op != IR_ENTRY_MASK) continue;   // dead
            u32 before = N->b[N->cur].n;
            u32 em_before = N->emitted;
            N->sel_v = v;
            N->csr_mode = n2_csr_of(N, in);
            switch (in->op) {
            case IR_JUMP:
                if (!n2_phi_copies(N, b, in->imm)) return false;
                n2_jump(N, N->mb_of_ir[in->imm]);
                break;
            case IR_BRANCH: {
                // Each edge gets its own block when the target has phis (no critical edges).
                u32 t[2] = { N->mb_of_ir[in->imm], N->mb_of_ir[in->imm2] };
                u32 irt[2] = { in->imm, in->imm2 };
                u32 here = N->cur;
                for (u32 s = 0; s < 2; s++) {
                    if (!f->blocks[irt[s]].phi_count) continue;
                    u32 e = n2_block(N);
                    n2_lay_after(N, e, here);
                    N->cur = e;
                    if (!n2_phi_copies(N, b, irt[s])) return false;
                    n2_jump(N, t[s]);
                    t[s] = e;
                }
                N->cur = here;
                if (vy2(N, in->a)) return n2_no(N, "a varying branch");
                IrInst *cond = &f->insts[in->a];
                MInst *br;
                if ((cond->op == IR_ANY || cond->op == IR_ALL || cond->op == IR_NONE) && N->uses[in->a] == 1) {
                    // any/all/none straight into the jump (the bool is not made)
                    u32 m = n2_y(N, cond->a, 0);
                    u32 c = cond->c ? (vy2(N, cond->c) ? n2_parts(N, cond->c)[0] : n2_y_bcast(N, n2_parts(N, cond->c)[0], false)) : 0;
                    br = n2_emit(N, M_BRMASK);
                    br->u[0] = m;
                    br->nu = 1;
                    if (c) br->u[br->nu++] = c;
                    br->sub = (u8)(cond->op == IR_ANY ? 0 : cond->op == IR_ALL ? 1 : 2);
                } else {
                    br = n2_emit(N, M_BR);
                    br->u[0] = n2_parts(N, in->a)[0];
                    br->nu = 1;
                }
                br->tgt[0] = t[0];
                br->tgt[1] = t[1];
                N->b[here].succ[0] = t[0];
                N->b[here].succ[1] = t[1];
                N->b[here].nsucc = 2;
                break;
            }
            case IR_RETURN:
                if (N->kernel) { n2_jump(N, N->latch); break; }
                if (in->a && n2_big_value(N, in->a) && !(f->kind != FK_FN && f->ret_varying)) n2_mem_put(N, in->a, N->retp, 0);
                else if (in->a) {
                    if (!n2_type_ok(N, vt2(N, in->a))) return n2_no(N, "returning this type");
                    // A uniform value returned as varying (an early return of a broadcast
                    // start value, say) goes to every lane, not only lane 0.
                    if (f->kind != FK_FN && f->ret_varying && !vy2(N, in->a)) n2_slot_write_bcast(N, in->a, N->retp, 0);
                    else n2_slot_write(N, in->a, N->retp, 0);
                }
                n2_emit(N, M_EXIT);
                break;
            case IR_UNREACHABLE: {
                MInst *u = n2_emit(N, M_FAIL);
                u->node = in->node;
                u->aux = 2;
                n2_emit(N, M_EXIT);
                break;
            }
            default:
                if (N->mem && n2_mem_inst(N, v, in)) break;
                if (N->why || !n2_inst(N, v, in)) return false;
                if (N->mem) n2_mem_result(N, v);
                break;
            }
            for (u32 k = before; k < N->b[N->cur].n; k++) if (!N->b[N->cur].ins[k].node) N->b[N->cur].ins[k].node = in->node;
            N->csr_mode = 0;
            if (!N->why) n2_note_lane0(N, v, in);
            u32 mid_hist = N->emitted;
            if (N->home[v] && !N->why) n2_home_write(N, v);
            static int mir_hist = -1;   // LANE_MIR_HIST=1: IR instructions that select to more than 200 machine instructions
            if (mir_hist < 0) mir_hist = getenv("LANE_MIR_HIST") != NULL;
            if (mir_hist && N->emitted - em_before > 200) fprintf(stderr, "H %s %u %u\n", ir_op_names[in->op], mid_hist - em_before, N->emitted - mid_hist);
            N->ir_mb[v] = N->cur;   // where its code ends (the debug info's ranges)
            N->ir_n[v] = N->b[N->cur].n;
        }
        if (b == 0 && N->cur == entry) N->cur = N->top;
    }
    if (N->why) return false;
    // The entry block ends last: constants and broadcasts were added to it along the way.
    N->cur = entry;
    n2_jump(N, N->top);

    if (N->kernel) {
        // The latch: the workgroup's next gang (the first backend's, in registers).
        N->cur = N->latch;
        MInst *l = n2_emit(N, M_LATCH);
        l->u[0] = N->ctxp;
        l->nu = 1;
        // The entry mask is reloaded when the group is not whole gangs; otherwise
        // every gang keeps it, so it is live around the gang loop (a use here).
        if ((f->group[0] * f->group[1] * f->group[2]) % NL) {
            l->u[l->nu++] = N->maskp;
            l->d = N->entry_mask;
        } else if (N->entry_mask) {
            l->u[l->nu++] = N->entry_mask;
        }
        l->tgt[0] = N->top;
        N->b[N->latch].succ[0] = N->top;
        N->b[N->latch].nsucc = 1;
    }
    // Layout: the hot blocks in order, then the cold ones.
    N->order = arena_array(G->arena, u32, N->nb + 1);
    N->norder = 0;
    u8 *placed = arena_array(G->arena, u8, N->nb + 1);
    for (u32 i = 0; i < N->nlay; i++) if (!N->b[N->lay[i]].cold && !placed[N->lay[i]]) { placed[N->lay[i]] = 1; N->order[N->norder++] = N->lay[i]; }
    for (u32 b = 0; b < N->nb; b++) if (!placed[b] && !N->b[b].cold) { placed[b] = 1; N->order[N->norder++] = b; }
    for (u32 b = 0; b < N->nb; b++) if (!placed[b]) { placed[b] = 1; N->order[N->norder++] = b; }
    return true;
}

// ---------------------------------------------------------------------------
// Dead code, liveness, intervals, linear scan.

static u32 n2_defs(MInst *i, u32 out[8]) {
    u32 n = 0;
    if (i->d) out[n++] = i->d;
    if (i->d2) out[n++] = i->d2;
    for (u32 k = 0; k < i->nt; k++) out[n++] = i->t[k];
    return n;
}

static u32 n2_uses(MInst *i, u32 out[8]) {
    u32 n = 0;
    for (u32 k = 0; k < i->nu; k++) if (i->u[k]) out[n++] = i->u[k];
    if (i->has_m) {
        if (i->m.base && i->m.base != VR_RSP) out[n++] = i->m.base;
        if (i->m.index) out[n++] = i->m.index;
    }
    return n;
}

static bool n2_pure(MInst *i) {
    switch (i->op) {
    case M_MOV: case M_MOVI: case M_ALU: case M_ALUI: case M_IMUL: case M_SHIFTI: case M_NORM: case M_SETCC: case M_SETCCI:
    case M_CMOV: case M_LEA: case M_LOAD: case M_DIVU: case M_SYM: case M_VOP: case M_VBLEND: case M_VCONST: case M_VBCAST:
    case M_VMOV: case M_VLOAD: case M_VMOVMSK: case M_VTOGP: case M_SLOAD: case M_VUDIV: case M_VCMPWIDE: case M_LANEIDS:
    case M_MASKANY: case M_U2F: case M_ZEXTQ: case M_CLOAD: case M_GATHER: case M_CVTI2F: case M_VMINMAX: case M_VF2I:
    case M_MINMAXI: case M_ABSI: case M_VSHIFTI: case M_PACKQ: case M_HI128: case M_JOIN128: case M_VADDRS: case M_VSHIFTQ:
    case M_GLOBAL: case M_BITS: case M_CVTT2SI: case M_SHIFTV: case M_U64F: case M_BITCNT: case M_F2I64: case M_DIVS:
    case M_LDIV: case M_FMA:
        return true;
    default:
        return false;
    }
}

// Local value numbering: a pure instruction that computes what an earlier one
// in the block computed (same kind, fields and operands) is dropped, and its
// result's uses read the earlier result. Loads are left alone (stores may come
// between), and so is anything defining or reading a register defined more
// than once (phis) once it is redefined.
static bool n2_lvn_ok(MInst *i) {
    if (!n2_pure(i) || i->op == M_NOP || !i->d || (i->d2 && i->op != M_LDIV)) return false;
    switch (i->op) {
    case M_LOAD: case M_VLOAD: case M_SLOAD: case M_CLOAD: case M_GATHER: case M_VADDRS: return false;
    default: return true;
    }
}

static bool n2_same(MInst *a, MInst *b) {
    if (a->op != b->op || a->sub != b->sub || a->w != b->w || a->map != b->map || a->pp != b->pp || a->opc != b->opc ||
        a->imm8 != b->imm8 || a->has_imm8 != b->has_imm8 || a->nu != b->nu || a->has_m != b->has_m ||
        (a->csr != b->csr && (a->op == M_VOP || a->op == M_VMINMAX || a->op == M_FMA || a->op == M_CVTI2F || a->op == M_VF2I || a->op == M_U2F ||
                              a->op == M_CVTT2SI || a->op == M_U64F)) ||
        a->imm != b->imm || a->aux != b->aux || a->aux2 != b->aux2 || a->l0 != b->l0 || a->nt != b->nt)
        return false;
    for (u32 k = 0; k < a->nu; k++) if (a->u[k] != b->u[k]) return false;
    if (a->has_m && (a->m.base != b->m.base || a->m.index != b->m.index || a->m.scale != b->m.scale || a->m.disp != b->m.disp)) return false;
    return true;
}

static u32 n2_lvn_hash(MInst *a) {
    u64 h = (u64)a->op * 0x9E3779B97F4A7C15ULL;
    h ^= ((u64)a->sub << 8) ^ ((u64)a->w << 16) ^ ((u64)a->map << 20) ^ ((u64)a->pp << 24) ^ ((u64)a->opc << 28);
    h ^= ((u64)a->imm8 << 36) ^ ((u64)a->has_imm8 << 44) ^ ((u64)a->nu << 46) ^ ((u64)a->has_m << 50) ^ ((u64)a->l0 << 51) ^ ((u64)a->nt << 52);
    if (a->op == M_VOP || a->op == M_VMINMAX || a->op == M_FMA || a->op == M_CVTI2F || a->op == M_VF2I || a->op == M_U2F ||
        a->op == M_CVTT2SI || a->op == M_U64F) h ^= (u64)a->csr << 56;
    h = (h ^ (u64)a->imm) * 0xBF58476D1CE4E5B9ULL;
    h = (h ^ ((u64)a->aux | ((u64)a->aux2 << 32))) * 0x94D049BB133111EBULL;
    for (u32 k = 0; k < a->nu; k++) h = (h ^ (u64)a->u[k]) * 0x9E3779B97F4A7C15ULL;
    if (a->has_m) {
        h = (h ^ ((u64)a->m.base | ((u64)a->m.index << 32))) * 0xBF58476D1CE4E5B9ULL;
        h = (h ^ ((u64)a->m.scale | ((u64)(u32)a->m.disp << 8))) * 0x94D049BB133111EBULL;
    }
    return (u32)(h ^ (h >> 32));
}

// Value numbering over the dominator tree: a block sees what the blocks that
// dominate it computed. Registers defined more than once are phis (and the
// entry mask): redefined only on the edges into their block, so a value made
// from one stays good in the blocks its own block dominates; a redefinition
// inside a block kills what used it for that block's subtree.
typedef struct N2Lvn {
    N2      *N;
    u32     *ndef, *ren;
    MInst  **ent;
    u8      *dead;
    u32     *ent_prev, *ent_bkt;
    u32     *ht_head, ht_mask;
    u32     *mhead, *m_ent, *m_prev, *m_v;
    u32      nm, mcap;
    u32      nent, cap;
    u32     *kill, nkill, kcap;
    u32     *kid_first, *kid_next;
} N2Lvn;

// Dominators (Cooper, Harvey and Kennedy) over the MIR blocks from the entry,
// in reverse postorder: N->idom, N->pcount and N->preds (each block's
// predecessors). Returns the reverse postorder's length.
static u32 n2_doms(N2 *N, u32 **rpo_out) {
    Arena *A = N->G->arena;
    u32 nb = N->nb;
    u32 *rpo = arena_array(A, u32, nb + 1), *num = arena_array(A, u32, nb + 1), *stk = arena_array(A, u32, nb + 1);
    u32 *it = arena_array(A, u32, nb + 1), nrpo = 0, sp = 0;
    for (u32 b = 0; b < nb; b++) num[b] = UINT32_MAX;
    u8 *vis = arena_array(A, u8, nb + 1);
    u32 *post = arena_array(A, u32, nb + 1), npost = 0;
    stk[sp++] = N->entry_b; vis[N->entry_b] = 1;
    while (sp) {
        u32 b = stk[sp - 1];
        if (it[b] < N->b[b].nsucc) {
            u32 c = N->b[b].succ[it[b]++];
            if (c < nb && !vis[c]) { vis[c] = 1; stk[sp++] = c; }
        } else {
            post[npost++] = b;
            sp--;
        }
    }
    for (u32 k = 0; k < npost; k++) { rpo[nrpo] = post[npost - 1 - k]; num[rpo[nrpo]] = nrpo; nrpo++; }
    u32 *pcount = arena_array(A, u32, nb + 2);
    for (u32 b = 0; b < nb; b++) if (vis[b]) for (u32 k = 0; k < N->b[b].nsucc; k++) if (N->b[b].succ[k] < nb) pcount[N->b[b].succ[k] + 1]++;
    for (u32 b = 0; b < nb; b++) pcount[b + 1] += pcount[b];
    u32 *preds = arena_array(A, u32, pcount[nb] + 1), *pfill = arena_array(A, u32, nb + 1);
    for (u32 b = 0; b < nb; b++) if (vis[b]) for (u32 k = 0; k < N->b[b].nsucc; k++) {
        u32 c = N->b[b].succ[k];
        if (c < nb) preds[pcount[c] + pfill[c]++] = b;
    }
    u32 *idom = arena_array(A, u32, nb + 1);
    for (u32 b = 0; b < nb; b++) idom[b] = UINT32_MAX;
    idom[N->entry_b] = N->entry_b;
    for (bool changed = true; changed;) {
        changed = false;
        for (u32 k = 1; k < nrpo; k++) {
            u32 b = rpo[k], nd = UINT32_MAX;
            for (u32 q = pcount[b]; q < pcount[b + 1]; q++) {
                u32 p = preds[q];
                if (idom[p] == UINT32_MAX) continue;
                if (nd == UINT32_MAX) { nd = p; continue; }
                u32 x = p, y = nd;
                while (x != y) {
                    while (num[x] > num[y]) x = idom[x];
                    while (num[y] > num[x]) y = idom[y];
                }
                nd = x;
            }
            if (nd != UINT32_MAX && idom[b] != nd) { idom[b] = nd; changed = true; }
        }
    }
    N->idom = idom;
    N->pcount = pcount;
    N->preds = preds;
    *rpo_out = rpo;
    return nrpo;
}

static void n2_lvn_madd(N2Lvn *L, u32 v, u32 ent_idx) {
    if (v > L->N->nvreg || L->ndef[v] <= 1) return;
    if (L->nm == L->mcap) {
        Arena *A = L->N->G->arena;
        u32 ncap = L->mcap * 2;
        u32 *ne = arena_array(A, u32, ncap), *np = arena_array(A, u32, ncap), *nv = arena_array(A, u32, ncap);
        memcpy(ne, L->m_ent, sizeof(u32) * L->nm);
        memcpy(np, L->m_prev, sizeof(u32) * L->nm);
        memcpy(nv, L->m_v, sizeof(u32) * L->nm);
        L->m_ent = ne; L->m_prev = np; L->m_v = nv; L->mcap = ncap;
    }
    u32 idx = L->nm++;
    L->m_ent[idx] = ent_idx;
    L->m_v[idx] = v;
    L->m_prev[idx] = L->mhead[v];
    L->mhead[v] = idx;
}

static void n2_lvn_block(N2Lvn *L, u32 b) {
    N2 *N = L->N;
    u32 ent0 = L->nent, kill0 = L->nkill, nm0 = L->nm;
    for (u32 i = 0; i < N->b[b].n; i++) {
        MInst *mi = &N->b[b].ins[i];
        if (mi->op == M_NOP) continue;
        for (u32 k = 0; k < mi->nu; k++) mi->u[k] = L->ren[mi->u[k]];   // operands by their kept names
        if (mi->has_m) { mi->m.base = L->ren[mi->m.base]; mi->m.index = L->ren[mi->m.index]; }
        bool ok = n2_lvn_ok(mi) && L->ndef[mi->d] == 1 && (!mi->d2 || L->ndef[mi->d2] == 1);
        u32 bkt = 0;
        if (ok) {
            bkt = n2_lvn_hash(mi) & L->ht_mask;
            bool dup = false;
            for (u32 j = L->ht_head[bkt]; j != UINT32_MAX; j = L->ent_prev[j]) {
                if (L->dead[j] || !n2_same(L->ent[j], mi)) continue;
                L->ren[mi->d] = L->ent[j]->d;
                if (mi->d2) L->ren[mi->d2] = L->ent[j]->d2;
                mi->op = M_NOP;
                mi->nu = 0; mi->nt = 0; mi->has_m = 0; mi->d = mi->d2 = 0;
                dup = true;
                break;
            }
            if (dup) continue;
        }
        u32 ds[8];
        u32 nd = n2_defs(mi, ds);
        for (u32 k = 0; k < nd; k++) {
            u32 dv = ds[k];
            if (L->ndef[dv] <= 1) continue;
            for (u32 p = L->mhead[dv]; p != UINT32_MAX; p = L->m_prev[p]) {
                u32 j = L->m_ent[p];
                if (L->dead[j]) continue;
                L->dead[j] = 1;
                if (L->nkill == L->kcap) {
                    u32 ncap = L->kcap * 2;
                    u32 *nk = arena_array(N->G->arena, u32, ncap);
                    memcpy(nk, L->kill, sizeof(u32) * L->nkill);
                    L->kill = nk; L->kcap = ncap;
                }
                L->kill[L->nkill++] = j;
            }
        }
        if (ok && L->nent < L->cap) {
            u32 idx = L->nent++;
            L->dead[idx] = 0;
            L->ent[idx] = mi;
            L->ent_bkt[idx] = bkt;
            L->ent_prev[idx] = L->ht_head[bkt];
            L->ht_head[bkt] = idx;
            for (u32 q = 0; q < mi->nu; q++) n2_lvn_madd(L, mi->u[q], idx);
            if (mi->has_m) {
                n2_lvn_madd(L, mi->m.base, idx);
                n2_lvn_madd(L, mi->m.index, idx);
            }
        }
    }
    for (u32 c = L->kid_first[b]; c != UINT32_MAX; c = L->kid_next[c]) n2_lvn_block(L, c);
    while (L->nkill > kill0) L->dead[L->kill[--L->nkill]] = 0;
    while (L->nm > nm0) {
        u32 p = --L->nm;
        L->mhead[L->m_v[p]] = L->m_prev[p];
    }
    while (L->nent > ent0) {
        u32 j = --L->nent;
        L->ht_head[L->ent_bkt[j]] = L->ent_prev[j];
    }
}

static void n2_lvn(N2 *N) {
    Arena *A = N->G->arena;
    u32 nv = N->nvreg, nb = N->nb;
    N2Lvn L = { .N = N };
    L.ndef = arena_array(A, u32, nv + 1);
    L.ren = arena_array(A, u32, nv + 1);
    u32 ninst = 0;
    for (u32 b = 0; b < nb; b++) {
        ninst += N->b[b].n;
        for (u32 i = 0; i < N->b[b].n; i++) {
            u32 ds[8];
            u32 nd = n2_defs(&N->b[b].ins[i], ds);
            for (u32 k = 0; k < nd; k++) L.ndef[ds[k]]++;
        }
    }
    for (u32 v = 0; v <= nv; v++) L.ren[v] = v;
    L.cap = ninst + 1;
    L.ent = arena_array(A, MInst *, L.cap);
    L.dead = arena_array(A, u8, L.cap);
    L.ent_prev = arena_array(A, u32, L.cap);
    L.ent_bkt = arena_array(A, u32, L.cap);
    u32 hts = 64;
    while (hts < ninst * 2 && hts < (1u << 24)) hts <<= 1;
    L.ht_mask = hts - 1;
    L.ht_head = arena_array(A, u32, hts);
    memset(L.ht_head, 0xFF, sizeof(u32) * hts);
    L.mhead = arena_array(A, u32, nv + 1);
    memset(L.mhead, 0xFF, sizeof(u32) * (nv + 1));
    L.mcap = ninst + 64;
    L.m_ent = arena_array(A, u32, L.mcap);
    L.m_prev = arena_array(A, u32, L.mcap);
    L.m_v = arena_array(A, u32, L.mcap);
    L.kcap = ninst * 2 + 64;
    L.kill = arena_array(A, u32, L.kcap);
    u32 *rpo, nrpo = n2_doms(N, &rpo);
    u32 *idom = N->idom;
    L.kid_first = arena_array(A, u32, nb + 1);
    L.kid_next = arena_array(A, u32, nb + 1);
    for (u32 b = 0; b < nb; b++) { L.kid_first[b] = UINT32_MAX; L.kid_next[b] = UINT32_MAX; }
    for (u32 k = nrpo; k-- > 1;) {   // children in reverse postorder
        u32 b = rpo[k];
        if (idom[b] == UINT32_MAX || idom[b] == b) continue;
        L.kid_next[b] = L.kid_first[idom[b]];
        L.kid_first[idom[b]] = b;
    }
    n2_lvn_block(&L, N->entry_b);
    // Uses everywhere (unreachable blocks too, phis, the latch's mask) by the kept names.
    for (u32 b = 0; b < nb; b++) {
        for (u32 i = 0; i < N->b[b].n; i++) {
            MInst *mi = &N->b[b].ins[i];
            for (u32 k = 0; k < mi->nu; k++) mi->u[k] = L.ren[mi->u[k]];
            if (mi->has_m) { mi->m.base = L.ren[mi->m.base]; mi->m.index = L.ren[mi->m.index]; }
        }
    }
    if (N->entry_mask) N->entry_mask = L.ren[N->entry_mask];
}

static bool n2_dominates(N2 *N, u32 a, u32 b) {
    for (u32 hops = 0; b != UINT32_MAX && hops <= N->nb; hops++) {
        if (b == a) return true;
        if (N->idom[b] == b) return false;
        b = N->idom[b];
    }
    return false;
}

// Natural loops (a branch to a block that dominates it): per block, how many
// it is in (N->loops). A loop's body: the blocks that reach such a branch
// without passing its header.
static u32 n2_loop_list(N2 *N, u32 **heads, u8 ***bodies);
// Identify blocks strictly inside a one-sided M_BRMASK(any) diamond inside a loop
// whose body contains an inner loop (e.g. blur's `if (any(!inside)) { for ... }`).
static bool n2_mark_rare(N2 *N, MInst **def, u8 *rare) {
    Arena *A = N->G->arena;
    u32 nb = N->nb, nv = N->nvreg;
    u32 *vis = arena_array(A, u32, nb + 1);
    u32 *que = arena_array(A, u32, nb + 1);
    u32 stamp = 0;
    bool any = false;
    for (u32 b = 0; b < nb; b++) {
        MBlock *B = &N->b[b];
        if (!B->n || B->cold || !N->loops[b]) continue;
        MInst *t = &B->ins[B->n - 1];
        if (t->op != M_BRMASK || t->sub != 0 || t->tgt[0] == t->tgt[1]) continue;
        u32 th = t->tgt[0], el = t->tgt[1];
        if (th == b || el == b || N->b[th].cold || N->loops[th] != N->loops[b]) continue;
        if (t->u[0] < nv && def[t->u[0]] && def[t->u[0]]->op == M_VCMPWIDE) continue;
        if (N->pcount[th + 1] - N->pcount[th] != 1) continue;
        u32 mg = el;
        if (N->pcount[el + 1] - N->pcount[el] == 1 && N->b[el].nsucc == 1 && N->b[el].n <= 6 &&
            N->b[el].n > 0 && N->b[el].ins[N->b[el].n - 1].op == M_JMP)
            mg = N->b[el].succ[0];
        if (th == mg) continue;
        stamp++;
        u32 qh = 0, qt = 0;
        vis[th] = stamp;
        que[qt++] = th;
        bool has_inner = false, ok = true;
        while (qh < qt && ok) {
            u32 x = que[qh++];
            if (N->loops[x] > N->loops[b]) has_inner = true;
            if (!N->b[x].nsucc) { ok = false; break; }
            for (u32 k = 0; k < N->b[x].nsucc; k++) {
                u32 s = N->b[x].succ[k];
                if (s == mg || N->b[s].cold) continue;
                if (vis[s] != stamp) {
                    if (s == b || N->loops[s] < N->loops[b]) { ok = false; break; }
                    vis[s] = stamp;
                    que[qt++] = s;
                }
            }
        }
        if (!ok || !has_inner) continue;
        for (u32 q = 1; q < qt && ok; q++) {
            u32 x = que[q];
            for (u32 p = N->pcount[x]; p < N->pcount[x + 1]; p++) {
                u32 pr = N->preds[p];
                if (!N->b[pr].cold && vis[pr] != stamp) { ok = false; break; }
            }
        }
        if (!ok) continue;
        for (u32 q = 0; q < qt; q++) { rare[que[q]] = 1; any = true; }
    }
    // Also mark multi-clause short-circuit fallback regions (>= 3 M_BR preds at the
    // same loop depth) whose dominator subtree contains a nested loop (e.g. scalar
    // blur's `if (x > 0 && x + 1 < w && y > 0 && y + 1 < h) ... else { for dy/dx }`).
    if (N->idom) {
        u8 *is_hdr = arena_array(A, u8, nb + 1);
        for (u32 b = 0; b < nb; b++) {
            if (N->b[b].cold || N->idom[b] == UINT32_MAX) continue;
            for (u32 k = 0; k < N->b[b].nsucc; k++) {
                u32 s = N->b[b].succ[k];
                if (s < nb && n2_dominates(N, s, b)) is_hdr[s] = 1;
            }
        }
        u32 *cfirst = arena_array(A, u32, nb + 1), *cnext = arena_array(A, u32, nb + 1);
        for (u32 b = 0; b <= nb; b++) cfirst[b] = cnext[b] = UINT32_MAX;
        for (u32 b = 0; b < nb; b++) {
            u32 p = N->idom[b];
            if (p < nb && p != b) { cnext[b] = cfirst[p]; cfirst[p] = b; }
        }
        for (u32 e = 0; e < nb; e++) {
            u32 d = N->loops[e];
            if (!d || N->b[e].cold || is_hdr[e] || rare[e]) continue;
            u32 n_br = 0;
            bool ok = true;
            for (u32 q = N->pcount[e]; q < N->pcount[e + 1]; q++) {
                u32 p = N->preds[q];
                if (N->b[p].cold) continue;
                for (u32 hop = 0; hop < 4 && N->b[p].nsucc == 1 && N->b[p].n > 0 &&
                     N->b[p].ins[N->b[p].n - 1].op == M_JMP &&
                     N->pcount[p + 1] - N->pcount[p] == 1; hop++) {
                    u32 live_n = 0;
                    for (u32 i = 0; i < N->b[p].n; i++) if (N->b[p].ins[i].op != M_NOP) live_n++;
                    if (live_n > 2) break;
                    p = N->preds[N->pcount[p]];
                }
                if (N->b[p].cold) continue;
                if (N->loops[p] != d || !N->b[p].n || N->b[p].nsucc != 2 ||
                    N->b[p].ins[N->b[p].n - 1].op != M_BR) { ok = false; break; }
                n_br++;
            }
            if (!ok || n_br < 3) continue;
            u32 qh = 0, qt = 0;
            que[qt++] = e;
            bool has_inner = false;
            while (qh < qt) {
                u32 x = que[qh++];
                if (N->loops[x] > d) has_inner = true;
                for (u32 ch = cfirst[x]; ch != UINT32_MAX; ch = cnext[ch])
                    if (!N->b[ch].cold && qt < nb) que[qt++] = ch;
            }
            if (!has_inner) continue;
            for (u32 q = 0; q < qt; q++) { rare[que[q]] = 1; any = true; }
        }
    }
    return any;
}

static void n2_loops(N2 *N) {
    u32 *head;
    u8 **body;
    u32 nl = n2_loop_list(N, &head, &body), nb = N->nb, nv = N->nvreg;
    N->loops = arena_array(N->G->arena, u32, nb + 1);
    N->lw = arena_array(N->G->arena, float, nb + 1);
    for (u32 b = 0; b < nb; b++) N->lw[b] = 1.0f;
    MInst **def = arena_array(N->G->arena, MInst *, nv + 1);
    for (u32 b = 0; b < nb; b++) for (u32 i = 0; i < N->b[b].n; i++) {
        u32 ds[8];
        u32 nd = n2_defs(&N->b[b].ins[i], ds);
        for (u32 k = 0; k < nd; k++) def[ds[k]] = &N->b[b].ins[i];
    }
    for (u32 li = 0; li < nl; li++) {
        // its weight: 10, or the trip count when a way out compares with a small constant (for (d in 0..3))
        float mult = 10.0f;
        for (u32 b = 0; b < nb; b++) {
            if (!body[li][b] || !N->b[b].n) continue;
            MInst *t = &N->b[b].ins[N->b[b].n - 1];
            if (t->op != M_BR || (body[li][t->tgt[0]] && body[li][t->tgt[1]])) continue;
            MInst *c = def[t->u[0]];
            if (!c || c->op != M_SETCC) continue;
            for (u32 k = 0; k < 2; k++) {
                MInst *m = def[c->u[k]];
                if (m && m->op == M_MOVI && m->imm >= 1 && m->imm < 10 && (float)m->imm < mult) mult = (float)m->imm;
            }
        }
        for (u32 b = 0; b < nb; b++) if (body[li][b]) { N->loops[b]++; N->lw[b] *= mult; }
    }
    for (u32 b = 0; b < nb; b++) if (N->b[b].cold || N->b[b].slow) N->lw[b] *= 0.001f;
    u8 *rare = arena_array(N->G->arena, u8, nb + 1);
    if (n2_mark_rare(N, def, rare))
        for (u32 b = 0; b < nb; b++) if (rare[b] && !N->b[b].cold && !N->b[b].slow) N->lw[b] *= 0.001f;
}

static void n2_sink_rare(N2 *N) {
    Arena *A = N->G->arena;
    n2_loops(N);
    u32 nb = N->nb, nv = N->nvreg;
    MInst **def = arena_array(A, MInst *, nv + 1);
    for (u32 b = 0; b < nb; b++) for (u32 i = 0; i < N->b[b].n; i++) {
        u32 ds[8];
        u32 nd = n2_defs(&N->b[b].ins[i], ds);
        for (u32 k = 0; k < nd; k++) def[ds[k]] = &N->b[b].ins[i];
    }
    u8 *rare = arena_array(A, u8, nb + 1);
    bool any = n2_mark_rare(N, def, rare);
    for (u32 b = 0; b < nb; b++) {
        if (rare[b]) N->b[b].slow = 1;
        if (N->b[b].slow) { rare[b] = 1; any = true; }
    }
    if (!any) return;
    u32 *order = arena_array(A, u32, N->norder + 1), at = 0;
    for (u32 oi = 0; oi < N->norder; oi++) { u32 b = N->order[oi]; if (!N->b[b].cold && !rare[b]) order[at++] = b; }
    for (u32 oi = 0; oi < N->norder; oi++) { u32 b = N->order[oi]; if (!N->b[b].cold && rare[b]) order[at++] = b; }
    for (u32 oi = 0; oi < N->norder; oi++) { u32 b = N->order[oi]; if (N->b[b].cold) order[at++] = b; }
    N->order = order;
    N->norder = at;
}

// The natural loops: each one's header and body (dominators computed again).
static u32 n2_loop_list(N2 *N, u32 **heads, u8 ***bodies) {
    Arena *A = N->G->arena;
    u32 nb = N->nb, *rpo;
    n2_doms(N, &rpo);
    u32 *head = arena_array(A, u32, nb + 1), nl = 0;
    u8 **body = arena_array(A, u8 *, nb + 1);
    u32 *stk = arena_array(A, u32, nb + 1);
    for (u32 b = 0; b < nb; b++) {
        if (N->idom[b] == UINT32_MAX) continue;
        for (u32 k = 0; k < N->b[b].nsucc; k++) {
            u32 h = N->b[b].succ[k];
            if (h >= nb || !n2_dominates(N, h, b)) continue;
            u32 li = 0;
            while (li < nl && head[li] != h) li++;
            if (li == nl) { head[nl] = h; body[nl] = arena_array(A, u8, nb + 1); body[nl][h] = 1; nl++; }
            u8 *in = body[li];
            u32 sp = 0;
            if (!in[b]) { in[b] = 1; stk[sp++] = b; }
            while (sp) {
                u32 x = stk[--sp];
                for (u32 q = N->pcount[x]; q < N->pcount[x + 1]; q++) if (!in[N->preds[q]]) { in[N->preds[q]] = 1; stk[sp++] = N->preds[q]; }
            }
        }
    }
    *heads = head;
    *bodies = body;
    return nl;
}

// Contiguous loads from one slice at constant offsets from one linear index
// (blur's src[a - 1], src[a], src[a + 1]): one guard, a + min >= 0 and
// a + max + 7 below the load's bound, made where the first is checked. Where
// it holds, each is an unmasked load at base + (a + offset) * 4, with no index
// to make and no check of its own but the guard's test; else (cold) the load's
// own index, bounds check and load, as before.
typedef struct N2Unit { u32 p, c, ci, ci2, root, base, lenc, len; i32 off; u32 node; u8 scalar, scale; u32 f, q2; } N2Unit;
// ci: the load's index in c (scalar: the lea's; ci2 the load's)

// After a group's guard has passed, the code between its loads runs in copies
// where it is known to hold: each later test is a jump, and a loaded value
// used only up to the next load is the hot load's own (so it can be folded
// into its use). The cold path (the guard failed) keeps the original blocks,
// with their tests, and rejoins at the block after the group's last load.
// Units in a chain: each one's continuation is the next one's block.
static void n2_clone_hot(N2 *N, N2Unit *u, u32 *grp, u32 ng, u32 lead, u32 gv) {
    Arena *A = N->G->arena;
    u32 chain[64], nc = 0, cur = lead;
    chain[nc++] = lead;
    for (bool more = true; more && nc < 64;) {
        more = false;
        for (u32 g = 0; g < ng; g++) if (u[grp[g]].p == u[cur].c && grp[g] != cur) { cur = grp[g]; chain[nc++] = cur; more = true; break; }
    }
    if (nc < 2) return;
    u32 nv = N->nvreg;
    u32 *nuse = arena_array(A, u32, nv + 1);
    u32 *npred = arena_array(A, u32, N->nb + 1);
    for (u32 b = 0; b < N->nb; b++) {
        for (u32 s = 0; s < N->b[b].nsucc; s++) if (N->b[b].succ[s] < N->nb) npred[N->b[b].succ[s]]++;
        for (u32 i = 0; i < N->b[b].n; i++) {
            u32 us[8];
            u32 nu = n2_uses(&N->b[b].ins[i], us);
            for (u32 k = 0; k < nu; k++) nuse[us[k]]++;
        }
    }
    u32 *hot = arena_array(A, u32, nc + 1);   // C_k' for k < nc - 1
    for (u32 k = 0; k + 1 < nc; k++) {
        N2Unit *t = &u[chain[k]], *nx = &u[chain[k + 1]];
        MBlock *C = &N->b[t->c];
        if (!C->n || C->ins[C->n - 1].op != M_BR || C->ins[C->n - 1].u[0] != gv || C->ins[C->n - 1].tgt[0] != nx->f) return;
        u32 c2 = n2_block(N);
        C = &N->b[t->c];   // (n2_block may move the blocks)
        MBlock *C2 = &N->b[c2];
        C2->ins = arena_array(A, MInst, C->n);
        memcpy(C2->ins, C->ins, sizeof(MInst) * C->n);
        C2->n = C2->cap = C->n;
        MInst *j = &C2->ins[C2->n - 1];   // the guard holds here
        memset(j, 0, sizeof *j);
        j->op = M_JMP; j->tgt[0] = nx->f;
        C2->succ[0] = nx->f; C2->nsucc = 1;
        // the hot load's value, its own name in the copy (when nothing after the copy reads it)
        MBlock *F = &N->b[t->f];
        u32 d = F->ins[0].d, inc = 0;
        for (u32 i = 0; i < C->n; i++) {
            u32 us[8];
            u32 nu = n2_uses(&C->ins[i], us);
            for (u32 q = 0; q < nu; q++) inc += us[q] == d;
        }
        if (d && inc == nuse[d]) {
            u32 d2 = n2_vreg(N, N->vclass[d]);
            F->ins[0].d = d2;
            for (u32 i = 0; i < C2->n; i++) {
                MInst *m = &C2->ins[i];
                for (u32 q = 0; q < m->nu; q++) if (m->u[q] == d) m->u[q] = d2;
                if (m->has_m && m->m.base == d) m->m.base = d2;
                if (m->has_m && m->m.index == d) m->m.index = d2;
            }
        }
        F->ins[F->n - 1].tgt[0] = c2;
        F->succ[0] = c2;
        // the original: the cold path's only, where the guard failed (its test: the next unit's cold load)
        C = &N->b[t->c];
        C->cold = 1;
        MInst *cb = &C->ins[C->n - 1];
        u32 qn = cb->tgt[1];
        memset(cb, 0, sizeof *cb);
        cb->op = M_JMP; cb->tgt[0] = qn;
        C->succ[0] = qn; C->nsucc = 1;
        hot[k] = c2;
    }
    // Clone the last unit's immediate single-use binary vector consumer (e.g. vaddps) into F_n and Q2_n
    // so n2_fold_loads can fold the final load of the group into its use too.
    {
        N2Unit *last = &u[chain[nc - 1]];
        MBlock *C = &N->b[last->c], *F = &N->b[last->f], *Q2 = &N->b[last->q2];
        u32 d = F->n ? F->ins[0].d : 0;
        if (d && d < nv && nuse[d] == 1 && last->c < N->nb && npred[last->c] == 2 &&
            F->n >= 2 && F->ins[F->n - 1].op == M_JMP && F->ins[F->n - 1].tgt[0] == last->c &&
            Q2->n >= 2 && Q2->ins[Q2->n - 1].op == M_JMP && Q2->ins[Q2->n - 1].tgt[0] == last->c) {
            u32 i0 = 0;
            while (i0 < C->n && C->ins[i0].op == M_NOP) i0++;
            if (i0 < C->n) {
                MInst *mi = &C->ins[i0];
                bool fold_ok = mi->op == M_VOP && !mi->has_m && !mi->nt && !mi->aux && mi->nu == 2 &&
                               mi->u[1] == d && mi->u[0] != d &&
                               (last->scalar ? (mi->pp == VEX_F3 || mi->pp == VEX_F2) : (mi->pp == VEX_NP || mi->pp == VEX_66));
                if (fold_ok) {
                    u32 d2 = n2_vreg(N, N->vclass[d]);
                    F->ins[0].d = d2;
                    MInst mf = *mi, mq = *mi;
                    mf.u[1] = d2;
                    MInst *fi = arena_array(A, MInst, F->n + 1);
                    memcpy(fi, F->ins, sizeof(MInst) * (F->n - 1));
                    fi[F->n - 1] = mf;
                    fi[F->n] = F->ins[F->n - 1];
                    F->ins = fi; F->n++; F->cap = F->n;
                    MInst *qi = arena_array(A, MInst, Q2->n + 1);
                    memcpy(qi, Q2->ins, sizeof(MInst) * (Q2->n - 1));
                    qi[Q2->n - 1] = mq;
                    qi[Q2->n] = Q2->ins[Q2->n - 1];
                    Q2->ins = qi; Q2->n++; Q2->cap = Q2->n;
                    memset(mi, 0, sizeof *mi);
                    mi->op = M_NOP;
                }
            }
        }
    }
    // layout: the lead's block, then F_1 C_1' F_2 C_2' ... F_n (then C_n, where it was); the originals last
    u8 *moved = arena_array(A, u8, N->nb + 1);
    for (u32 k = 0; k < nc; k++) moved[u[chain[k]].f] = 1;
    for (u32 k = 0; k + 1 < nc; k++) { moved[u[chain[k]].c] = 1; moved[hot[k]] = 1; }
    u32 *order = arena_array(A, u32, N->norder + 2 * nc + 2), at = 0;
    for (u32 oi = 0; oi < N->norder; oi++) {
        u32 b = N->order[oi];
        if (moved[b]) continue;
        order[at++] = b;
        if (b == u[lead].p) {
            for (u32 k = 0; k < nc; k++) {
                order[at++] = u[chain[k]].f;
                if (k + 1 < nc) order[at++] = hot[k];
            }
        }
    }
    for (u32 k = 0; k + 1 < nc; k++) order[at++] = u[chain[k]].c;
    N->order = order;
    N->norder = at;
}

static void n2_group_checks(N2 *N) {
    Arena *A = N->G->arena;
    u32 nv = N->nvreg, nb0 = N->nb;
    MInst **def = arena_array(A, MInst *, nv + 1);
    u32 *ndef = arena_array(A, u32, nv + 1), *defb = arena_array(A, u32, nv + 1);
    for (u32 b = 0; b < nb0; b++) for (u32 i = 0; i < N->b[b].n; i++) {
        u32 ds[8];
        u32 nd = n2_defs(&N->b[b].ins[i], ds);
        for (u32 k = 0; k < nd; k++) { ndef[ds[k]]++; def[ds[k]] = &N->b[b].ins[i]; defb[ds[k]] = b; }
    }
    N2Unit *u = arena_array(A, N2Unit, nb0 + 1);
    u32 nu = 0;
    for (u32 b = 0; b < nb0; b++) {
        MBlock *P = &N->b[b];
        if (!P->n || N->idom[b] == UINT32_MAX) continue;
        MInst *bf = &P->ins[P->n - 1];
        if (bf->op != M_BOUNDS_FAST) continue;
        u32 c = bf->tgt[1];
        MBlock *C = &N->b[c];
        u32 c0 = 0;
        while (c0 < C->n && C->ins[c0].op == M_NOP) c0++;
        if (c0 == C->n) continue;
        MInst *cl = &C->ins[c0];
        if (bf->w == 0 && !bf->aux2 && cl->op == M_LEA && cl->m.index == bf->u[0] && cl->m.disp == 0) {
            // a uniform index: lea base + i * size, then a scalar load through it
            u32 c1 = c0 + 1;
            while (c1 < C->n && C->ins[c1].op == M_NOP) c1++;
            if (c1 == C->n) continue;
            MInst *ld = &C->ins[c1];
            if ((ld->op != M_SLOAD && ld->op != M_LOAD) || !ld->has_m || ld->m.base != cl->d || ld->m.index) continue;
            u32 uses = 0;   // the address is the load's only
            for (u32 bb = 0; bb < nb0; bb++) for (u32 ii = 0; ii < N->b[bb].n; ii++) {
                u32 us[8];
                u32 nus = n2_uses(&N->b[bb].ins[ii], us);
                for (u32 k = 0; k < nus; k++) uses += us[k] == cl->d;
            }
            if (uses != 1) continue;
            u32 idx = bf->u[0], root = idx;
            i32 off = 0;
            MInst *ai = ndef[idx] == 1 ? def[idx] : NULL;
            if (ai && ai->op == M_ALUI && (ai->sub == A_ADD || ai->sub == A_SUB) && ai->imm >= -(1 << 20) && ai->imm <= (1 << 20)) {
                root = ai->u[0];
                off = (i32)(ai->sub == A_ADD ? ai->imm : -ai->imm);
            }
            u[nu++] = (N2Unit){ b, c, c0, c1, root, cl->m.base, bf->u[1], bf->u[1], off, bf->node, 1, cl->m.scale, 0, 0 };
            continue;
        }
        if (bf->w != 3 || bf->imm8 != 32 || bf->sub) continue;
        if (cl->op != M_CLOAD || cl->pp != 1 || cl->u[1] != bf->u[0] || (u32)cl->imm != bf->u[1] || cl->w || cl->sub || cl->aux != 32 || cl->imm8 == 8) continue;
        u32 idx = bf->u[0], root = idx;
        i32 off = 0;
        MInst *nm = ndef[idx] == 1 ? def[idx] : NULL;
        if (nm && nm->op == M_NORM && nm->imm8 == 32 && !nm->sub && ndef[nm->u[0]] == 1) {
            MInst *ai = def[nm->u[0]];
            if (ai->op == M_ALUI && (ai->sub == A_ADD || ai->sub == A_SUB) && ai->imm >= -(1 << 20) && ai->imm <= (1 << 20)) {
                root = ai->u[0];
                off = (i32)(ai->sub == A_ADD ? ai->imm : -ai->imm);
            }
        }
        u[nu++] = (N2Unit){ b, c, c0, 0, root, cl->u[0], cl->u[cl->nu - 1], bf->u[1], off, bf->node, 0, 4, 0, 0 };
    }
    u8 *used = arena_array(A, u8, nu + 1);
    u32 *grp = arena_array(A, u32, nu + 1);
    for (u32 a = 0; a < nu; a++) {
        if (used[a]) continue;
        // the group's first: its check dominates the others'
        u32 ng = 0, lead = UINT32_MAX;
        for (u32 x = a; x < nu; x++) {
            if (used[x] || u[x].root != u[a].root || u[x].base != u[a].base || u[x].lenc != u[a].lenc || u[x].len != u[a].len ||
                u[x].scalar != u[a].scalar || u[x].scale != u[a].scale) continue;
            grp[ng++] = x;
        }
        if (ng < 2) continue;
        for (u32 g = 0; g < ng && lead == UINT32_MAX; g++) {
            bool all = true;
            for (u32 h = 0; h < ng && all; h++) all = n2_dominates(N, u[grp[g]].p, u[grp[h]].p);
            if (all) lead = grp[g];
        }
        if (lead == UINT32_MAX) continue;
        i32 omin = 0, omax = 0;
        for (u32 g = 0; g < ng; g++) {
            if (!g || u[grp[g]].off < omin) omin = u[grp[g]].off;
            if (!g || u[grp[g]].off > omax) omax = u[grp[g]].off;
            used[grp[g]] = 1;
        }
        // the guard, before the first check: every load reads in [t, t + span], t = root + min(offset, 0);
        // t below max(bound, span) - span (unsigned) holds them all (a t that wrapped below 0 is huge).
        // The limit does not change in a loop (code motion takes it out): in it, lea; cmp; jb.
        u32 gv = n2_vreg(N, RC_GP);
        {
            i32 adj = omin < 0 ? omin : 0;
            i64 span = (i64)omax - adj + (u[lead].scalar ? 0 : (i64)NL - 1);
            MInst g[6], h[3];
            memset(g, 0, sizeof g);
            memset(h, 0, sizeof h);
            u32 ng2 = 0, nh = 0, tv = u[lead].root, sv = n2_vreg(N, RC_GP), mx = n2_vreg(N, RC_GP), lim = n2_vreg(N, RC_GP);
            if (adj) {
                tv = n2_vreg(N, RC_GP);
                g[ng2].op = M_ALUI; g[ng2].d = tv; g[ng2].u[0] = u[lead].root; g[ng2].nu = 1; g[ng2].sub = A_ADD; g[ng2].imm = adj; ng2++;
            }
            bool hoist_lim = N->kernel && u[lead].p != N->entry_b && !N->b[u[lead].p].cold &&
                             u[lead].lenc < nv && ndef[u[lead].lenc] == 1 && defb[u[lead].lenc] == N->entry_b;
            MInst *dst = hoist_lim ? h : g;
            u32 *ndst = hoist_lim ? &nh : &ng2;
            dst[*ndst].op = M_MOVI; dst[*ndst].d = sv; dst[*ndst].imm = span; (*ndst)++;
            dst[*ndst].op = M_MINMAXI; dst[*ndst].d = mx; dst[*ndst].u[0] = u[lead].lenc; dst[*ndst].u[1] = sv; dst[*ndst].nu = 2; dst[*ndst].sub = 1; (*ndst)++;   // unsigned max
            dst[*ndst].op = M_ALUI; dst[*ndst].d = lim; dst[*ndst].u[0] = mx; dst[*ndst].nu = 1; dst[*ndst].sub = A_SUB; dst[*ndst].imm = span; (*ndst)++;
            g[ng2].op = M_SETCC; g[ng2].d = gv; g[ng2].u[0] = tv; g[ng2].u[1] = lim; g[ng2].nu = 2; g[ng2].sub = CC_B; ng2++;
            for (u32 k = 0; k < nh; k++) h[k].node = u[lead].node;
            for (u32 k = 0; k < ng2; k++) g[k].node = u[lead].node;
            if (nh) {
                MBlock *E = &N->b[N->entry_b];
                u32 at = E->n ? E->n - 1 : 0;
                MInst *eins = arena_array(A, MInst, E->n + nh);
                memcpy(eins, E->ins, sizeof(MInst) * at);
                memcpy(eins + at, h, sizeof(MInst) * nh);
                if (E->n) eins[at + nh] = E->ins[at];
                E->ins = eins; E->n += nh; E->cap = E->n;
            }
            MBlock *P = &N->b[u[lead].p];
            MInst *ins = arena_array(A, MInst, P->n + ng2);
            memcpy(ins, P->ins, sizeof(MInst) * (P->n - 1));
            memcpy(ins + P->n - 1, g, sizeof(MInst) * ng2);
            ins[P->n - 1 + ng2] = P->ins[P->n - 1];
            P->ins = ins; P->n += ng2; P->cap = P->n;
        }
        for (u32 g = 0; g < ng; g++) {
            N2Unit *t = &u[grp[g]];
            MInst bf = N->b[t->p].ins[N->b[t->p].n - 1], cl = N->b[t->c].ins[t->ci];   // (arrays may have moved)
            MInst sl = t->scalar ? N->b[t->c].ins[t->ci2] : cl;
            u32 cold = bf.tgt[0];
            u32 f = n2_block(N), q = n2_block(N), q2 = n2_block(N);
            t->f = f; t->q2 = q2;
            // hot: the guard's test, the load at base + (root + off) * 4
            MInst *br = &N->b[t->p].ins[N->b[t->p].n - 1];
            memset(br, 0, sizeof *br);
            br->op = M_BR; br->u[0] = gv; br->nu = 1; br->tgt[0] = f; br->tgt[1] = q; br->node = bf.node;
            N->b[t->p].succ[0] = f; N->b[t->p].succ[1] = q; N->b[t->p].nsucc = 2;
            MInst *fi = arena_array(A, MInst, 2);
            memset(fi, 0, sizeof(MInst) * 2);
            if (t->scalar) {   // the load itself, at base + (root + off) * size
                fi[0] = sl;
                fi[0].m = (MMem){ t->base, t->root, t->scale, t->off * (i32)t->scale + sl.m.disp };
            } else {
                fi[0].op = M_VLOAD; fi[0].d = cl.d; fi[0].has_m = 1; fi[0].m = (MMem){ t->base, t->root, 4, t->off * 4 }; fi[0].node = cl.node;
            }
            fi[1].op = M_JMP; fi[1].tgt[0] = t->c;
            N->b[f].ins = fi; N->b[f].n = N->b[f].cap = 2; N->b[f].succ[0] = t->c; N->b[f].nsucc = 1;
            MInst *ci = &N->b[t->c].ins[t->ci];   // (in C: the load moves out)
            memset(ci, 0, sizeof *ci);
            ci->op = M_NOP;
            if (t->scalar) { ci = &N->b[t->c].ins[t->ci2]; memset(ci, 0, sizeof *ci); ci->op = M_NOP; }
            // cold: the index, the check and the load as they were
            u32 idx = bf.u[0], idx2 = t->root;
            MInst *qi = arena_array(A, MInst, 3);
            memset(qi, 0, sizeof(MInst) * 3);
            u32 nq = 0;
            if (t->off && t->scalar) {
                idx2 = n2_vreg(N, RC_GP);
                qi[nq].op = M_ALUI; qi[nq].d = idx2; qi[nq].u[0] = t->root; qi[nq].nu = 1; qi[nq].sub = A_ADD; qi[nq].imm = t->off; nq++;
            } else if (t->off) {
                u32 sum = n2_vreg(N, RC_GP);
                idx2 = n2_vreg(N, RC_GP);
                qi[nq].op = M_ALUI; qi[nq].d = sum; qi[nq].u[0] = t->root; qi[nq].nu = 1; qi[nq].sub = A_ADD; qi[nq].imm = t->off; nq++;
                qi[nq].op = M_NORM; qi[nq].d = idx2; qi[nq].u[0] = sum; qi[nq].nu = 1; qi[nq].imm8 = 32; nq++;
            }
            qi[nq] = bf; qi[nq].u[0] = idx2; qi[nq].tgt[1] = q2; nq++;
            N->b[q].ins = qi; N->b[q].n = N->b[q].cap = nq; N->b[q].cold = 1;
            N->b[q].succ[0] = q2; N->b[q].succ[1] = cold; N->b[q].nsucc = 2;
            MInst *q2i = arena_array(A, MInst, 3);
            memset(q2i, 0, sizeof(MInst) * 3);
            u32 n2q = 0;
            if (t->scalar) {   // the lea (a new address) and the load
                u32 a2 = n2_vreg(N, RC_GP);
                q2i[n2q] = cl; q2i[n2q].m.index = idx2; q2i[n2q].d = a2; n2q++;
                q2i[n2q] = sl; q2i[n2q].m.base = a2; n2q++;
            } else { q2i[n2q] = cl; q2i[n2q].u[1] = idx2; n2q++; }
            q2i[n2q].op = M_JMP; q2i[n2q].tgt[0] = t->c; n2q++;
            N->b[q2].ins = q2i; N->b[q2].n = N->b[q2].cap = n2q; N->b[q2].cold = 1; N->b[q2].succ[0] = t->c; N->b[q2].nsucc = 1;
            // the exact check returns to the cold load
            MBlock *B0 = &N->b[cold];
            for (u32 i = 0; i < B0->n; i++) {
                MInst *mi = &B0->ins[i];
                for (u32 k = 0; k < mi->nu; k++) if (mi->u[k] == idx) mi->u[k] = idx2;
                if (mi->op == M_JMP && mi->tgt[0] == t->c) mi->tgt[0] = q2;
            }
            for (u32 k = 0; k < B0->nsucc; k++) if (B0->succ[k] == t->c) B0->succ[k] = q2;
            // layout: f right after its check, the cold blocks last
            u32 *order = arena_array(A, u32, N->norder + 4), at = 0;
            for (u32 oi = 0; oi < N->norder; oi++) {
                order[at++] = N->order[oi];
                if (N->order[oi] == t->p) order[at++] = f;
            }
            order[at++] = q;
            order[at++] = q2;
            N->order = order;
            N->norder = at;
        }
        n2_clone_hot(N, u, grp, ng, lead, gv);
    }
    if (N->nb != nb0) { u32 *rpo; n2_doms(N, &rpo); }   // new blocks: dominators again (rotation reads them)
}

// i / w and i % w with i global_id.x (1-D workgroups): lane 0's quotient and
// remainder are carried from gang to gang (global_id.x goes up by 8 within a
// call), not made by a multiply each time. In the entry block, a division for
// the first gang; per gang, the lanes from them (M_LDIVS) and then a step:
// r += 8, past w: r -= w, q += 1 (M_STEPQR). Only where the division runs
// once in every gang (its block dominates the latch, in no loop inside the
// gang loop).
static void n2_step_div(N2 *N) {
    if (!N->kernel || N->f->group[1] != 1 || N->f->group[2] != 1 || !N->latch) return;
    Arena *A = N->G->arena;
    n2_loops(N);
    u32 nv = N->nvreg;
    MInst **def = arena_array(A, MInst *, nv + 1);
    u32 *ndef = arena_array(A, u32, nv + 1), *defb = arena_array(A, u32, nv + 1);
    for (u32 b = 0; b < N->nb; b++) for (u32 i = 0; i < N->b[b].n; i++) {
        u32 ds[8];
        u32 nd = n2_defs(&N->b[b].ins[i], ds);
        for (u32 k = 0; k < nd; k++) { ndef[ds[k]]++; def[ds[k]] = &N->b[b].ins[i]; defb[ds[k]] = b; }
    }
    u32 depth = N->loops[N->latch];
    for (u32 b = 0; b < N->nb; b++) {
        if (b == N->entry_b || N->loops[b] != depth || !n2_dominates(N, b, N->latch)) continue;
        for (u32 i = 0; i < N->b[b].n; i++) {
            MInst *li = &N->b[b].ins[i];
            if (li->op != M_LDIV) continue;
            u32 l0 = li->u[0], dv = li->u[1];
            MInst *ld = ndef[l0] == 1 ? def[l0] : NULL;
            if (!ld || ld->op != M_LOAD || !ld->has_m || ld->m.base != N->ctxp || ld->m.index || ld->m.disp != CTX_OFF(global_id)) continue;
            if (ndef[dv] != 1 || defb[dv] != N->entry_b) continue;   // w made before the gang loop
            // the entry block: the first gang's quotient and remainder, w in every lane
            u32 q = n2_vreg(N, RC_GP), r = n2_vreg(N, RC_GP), l0e = n2_vreg(N, RC_GP), dB = n2_vreg(N, RC_Y);
            MInst add[4];
            memset(add, 0, sizeof add);
            add[0] = *ld; add[0].d = l0e;
            add[1].op = M_DIVU; add[1].d = q; add[1].u[0] = l0e; add[1].u[1] = dv; add[1].nu = 2;
            add[2].op = M_DIVU; add[2].d = r; add[2].u[0] = l0e; add[2].u[1] = dv; add[2].nu = 2; add[2].sub = 1;
            add[3].op = M_VBCAST; add[3].d = dB; add[3].u[0] = dv; add[3].nu = 1;
            MBlock *e = &N->b[N->entry_b];
            MInst *ins = arena_array(A, MInst, e->n + 4);
            u32 n = 0;
            for (u32 k = 0; k + 1 < e->n; k++) ins[n++] = e->ins[k];
            for (u32 k = 0; k < 4; k++) ins[n++] = add[k];
            if (e->n) ins[n++] = e->ins[e->n - 1];
            e->ins = ins; e->n = n; e->cap = n;
            // in the gang: the lanes, then the next gang's q and r
            MBlock *B = &N->b[b];
            MInst *bi = arena_array(A, MInst, B->n + 1);
            memcpy(bi, B->ins, sizeof(MInst) * B->n);
            MInst lv = bi[i];
            MInst *a = &bi[i];
            memset(a, 0, sizeof *a);
            a->op = M_LDIVS; a->d = lv.d; a->d2 = lv.d2; a->u[0] = q; a->u[1] = r; a->u[2] = l0;
            a->u[3] = lv.u[3]; a->u[4] = dB; a->nu = 5; a->t[0] = lv.t[0]; a->nt = 1; a->node = lv.node;
            memmove(&bi[i + 2], &bi[i + 1], sizeof(MInst) * (B->n - i - 1));
            MInst *st = &bi[i + 1];
            memset(st, 0, sizeof *st);
            st->op = M_STEPQR; st->d = q; st->d2 = r; st->u[0] = q; st->u[1] = r; st->u[2] = dv; st->nu = 3; st->node = lv.node;
            B->ins = bi; B->n++; B->cap = B->n;
            return;   // (one: def[] and the arrays are stale now; a kernel rarely has more)
        }
    }
}

// A block on the edge from x to y (laid out right after x), jumping to y.
static u32 n2_split_edge(N2 *N, u32 x, u32 y) {
    u32 e = n2_block(N);
    MInst *j = arena_array(N->G->arena, MInst, 1);
    memset(j, 0, sizeof *j);
    j->op = M_JMP; j->tgt[0] = y;
    MBlock *E = &N->b[e], *X = &N->b[x];
    E->ins = j; E->n = 1; E->cap = 1;
    E->succ[0] = y; E->nsucc = 1;
    for (u32 k = 0; k < X->nsucc; k++) if (X->succ[k] == y) X->succ[k] = e;
    if (X->n) {
        MInst *t = &X->ins[X->n - 1];
        if (t->op == M_JMP || t->op == M_BR || t->op == M_BRMASK || t->op == M_BOUNDS_FAST)
            for (u32 k = 0; k < 2; k++) if (t->tgt[k] == y) t->tgt[k] = e;
    }
    u32 *order = arena_array(N->G->arena, u32, N->norder + 2), at = 0;
    for (u32 oi = 0; oi < N->norder; oi++) {
        order[at++] = N->order[oi];
        if (N->order[oi] == x) order[at++] = e;
    }
    N->order = order;
    N->norder = at;
    return e;
}

// Loop-invariant code motion, for every natural loop with one block entering
// it (that block's only way on is into the loop): pure instructions that are
// not loads, from blocks that run every iteration (they dominate each branch
// back to the header), whose operands are made outside the loop (or moved
// already), go to the end of that block. Inner loops first, so an outer loop
// takes them on.
static void n2_licm(N2 *N) {
    Arena *A = N->G->arena;
    u32 *head;
    u8 **body;
    u32 nl = n2_loop_list(N, &head, &body), nb = N->nb, nv = N->nvreg;
    if (!nl) return;
    u32 *size = arena_array(A, u32, nl + 1), *ord = arena_array(A, u32, nl + 1);
    for (u32 li = 0; li < nl; li++) { for (u32 b = 0; b < nb; b++) size[li] += body[li][b]; ord[li] = li; }
    for (u32 a = 1; a < nl; a++) { u32 t = ord[a], c = a; while (c > 0 && size[ord[c - 1]] > size[t]) { ord[c] = ord[c - 1]; c--; } ord[c] = t; }
    u32 *ndef = arena_array(A, u32, nv + 1);
    for (u32 b = 0; b < nb; b++) for (u32 i = 0; i < N->b[b].n; i++) {
        u32 ds[8];
        u32 nd = n2_defs(&N->b[b].ins[i], ds);
        for (u32 k = 0; k < nd; k++) ndef[ds[k]]++;
    }
    bool changed_cfg = false;
    for (u32 oi = 0; oi < nl; oi++) {
        u32 li = ord[oi], h = head[li];
        u8 *in = body[li];
        if (N->kernel && h == N->top) continue;   // the gang loop: n2_hoist
        u32 pre = UINT32_MAX, outside = 0;
        for (u32 q = N->pcount[h]; q < N->pcount[h + 1]; q++) if (!in[N->preds[q]]) { pre = N->preds[q]; outside++; }
        if (outside != 1) continue;
        bool split = N->b[pre].nsucc != 1;   // (a block for the loop's entry made when something moves)
        // blocks every iteration runs: they dominate each block branching back to the header
        u8 *every = arena_array(A, u8, nb + 1);
        for (u32 b = 0; b < nb; b++) {
            if (!in[b]) continue;
            bool all = true;
            for (u32 q = N->pcount[h]; q < N->pcount[h + 1] && all; q++) if (in[N->preds[q]]) all = n2_dominates(N, b, N->preds[q]);
            every[b] = all;
        }
        // what the loop defines (operands made by none of its instructions are invariant)
        u8 *inl = arena_array(A, u8, nv + 1);
        for (u32 b = 0; b < nb; b++) {
            if (!in[b]) continue;
            for (u32 i = 0; i < N->b[b].n; i++) {
                u32 ds[8];
                u32 nd = n2_defs(&N->b[b].ins[i], ds);
                for (u32 k = 0; k < nd; k++) inl[ds[k]] = 1;
            }
        }
        MInst *moved = NULL;
        u32 nm = 0, cap = 0;
        for (bool changed = true; changed;) {
            changed = false;
            for (u32 b = 0; b < nb; b++) {
                if (!in[b]) continue;
                for (u32 i = 0; i < N->b[b].n; i++) {
                    MInst *mi = &N->b[b].ins[i];
                    if (!n2_lvn_ok(mi) || ndef[mi->d] != 1 || mi->d2) continue;
                    // from blocks some iterations skip: only what costs a cycle and cannot trap (speculated, as clang does)
                    bool cheap = mi->op == M_MOVI || mi->op == M_ALU || mi->op == M_ALUI || mi->op == M_MINMAXI || mi->op == M_SHIFTI ||
                                 mi->op == M_NORM || mi->op == M_LEA || mi->op == M_MOV;
                    if (!every[b] && !cheap) continue;
                    u32 us[8];
                    u32 nu = n2_uses(mi, us);
                    bool ok = true;
                    for (u32 k = 0; k < nu && ok; k++) ok = us[k] == VR_RSP || (us[k] < nv && !inl[us[k]]);
                    if (!ok) continue;
                    if (nm == cap) { cap = cap ? cap * 2 : 16; MInst *m2 = arena_array(A, MInst, cap); if (nm) memcpy(m2, moved, sizeof(MInst) * nm); moved = m2; }
                    moved[nm++] = *mi;
                    inl[mi->d] = 0;
                    mi->op = M_NOP;
                    mi->nu = 0; mi->nt = 0; mi->has_m = 0; mi->d = mi->d2 = 0;
                    changed = true;
                }
            }
        }
        if (!nm) continue;
        if (split) { pre = n2_split_edge(N, pre, h); changed_cfg = true; }
        MBlock *P = &N->b[pre];
        u32 at = P->n;
        if (at && (P->ins[at - 1].op == M_JMP || P->ins[at - 1].op == M_BR || P->ins[at - 1].op == M_BRMASK || P->ins[at - 1].op == M_BOUNDS_FAST)) at--;
        MInst *ins = arena_array(A, MInst, P->n + nm);
        memcpy(ins, P->ins, sizeof(MInst) * at);
        memcpy(ins + at, moved, sizeof(MInst) * nm);
        memcpy(ins + at + nm, P->ins + at, sizeof(MInst) * (P->n - at));
        P->ins = ins; P->n += nm; P->cap = P->n;
    }
    if (changed_cfg) { u32 *rpo; n2_doms(N, &rpo); }   // blocks made: dominators again (rotation reads them)
}

static u64 n2_fact(const u32 *pa, const u32 *pb, u32 np, u32 x, u32 y) {
    u64 f = 0;
    for (u32 k = 0; k < np; k++) if (pa[k] == x && pb[k] == y) f |= 1ull << k;
    return f;
}

static u64 n2_fact_kill(const u32 *pa, const u32 *pb, u32 np, u32 v) {
    u64 f = 0;
    for (u32 k = 0; k < np; k++) if (pa[k] == v || pb[k] == v) f |= 1ull << k;
    return f;
}

// Bounds checks a comparison already made: facts "a < b" (unsigned) for the
// pairs uniform bounds checks test, holding on every way into a block. Made
// by a branch on a < b (or b > a) on its way for true, a bounds check on its
// way on (the exact check in its cold block stops the program else); a
// definition of either value ends one. A uniform check of a pair that holds
// is a jump to its continuation. (Loops: `for (i in 0..len(a)) a[i]`.)
static void n2_bounds_facts(N2 *N) {
    Arena *A = N->G->arena;
    u32 nb = N->nb, np = 0;
    u32 pa[64], pb[64];
    for (u32 b = 0; b < nb; b++) for (u32 i = 0; i < N->b[b].n; i++) {
        MInst *m = &N->b[b].ins[i];
        if ((m->op != M_BOUNDS_FAST && m->op != M_BOUNDS) || m->w != 0) continue;
        u32 k = 0;
        while (k < np && !(pa[k] == m->u[0] && pb[k] == m->u[1])) k++;
        if (k == np && np < 64) { pa[np] = m->u[0]; pb[np] = m->u[1]; np++; }
    }
    if (!np) return;
    u32 *rpo, nrpo = n2_doms(N, &rpo);
    u64 all = np == 64 ? ~0ull : (1ull << np) - 1;
    u64 *in = arena_array(A, u64, nb + 1);
    for (u32 b = 0; b < nb; b++) in[b] = all;
    in[N->entry_b] = 0;
    #define FACT(x, y) n2_fact(pa, pb, np, (x), (y))
    #define KILL(v) n2_fact_kill(pa, pb, np, (v))
    for (bool changed = true; changed;) {
        changed = false;
        for (u32 r = 0; r < nrpo; r++) {
            u32 b = rpo[r];
            if (b != N->entry_b) {
                u64 x = all;
                for (u32 q = N->pcount[b]; q < N->pcount[b + 1]; q++) {
                    u32 p = N->preds[q];
                    if (N->idom[p] == UINT32_MAX) continue;
                    // p's facts at its end, and those its branch to b adds
                    u64 f = in[p];
                    MBlock *P = &N->b[p];
                    MInst *cmp = NULL;
                    for (u32 i = 0; i < P->n; i++) {
                        MInst *m = &P->ins[i];
                        u32 ds[8];
                        u32 nd = n2_defs(m, ds);
                        for (u32 k = 0; k < nd; k++) f &= ~KILL(ds[k]);
                        if (m->op == M_BOUNDS && m->w == 0 && !m->aux2) f |= FACT(m->u[0], m->u[1]);
                        if (m->op == M_SETCC) cmp = m;
                        else if (nd && cmp && (ds[0] == cmp->u[0] || ds[0] == cmp->u[1] || ds[0] == cmp->d)) cmp = NULL;
                    }
                    MInst *t = P->n ? &P->ins[P->n - 1] : NULL;
                    if (t && t->op == M_BOUNDS_FAST && t->w == 0 && !t->aux2 && t->tgt[1] == b && t->tgt[0] != b) f |= FACT(t->u[0], t->u[1]);
                    if (t && t->op == M_BR && cmp && t->u[0] == cmp->d && t->tgt[0] != t->tgt[1]) {
                        bool yes = t->tgt[0] == b;
                        if (cmp->sub == CC_B && yes) f |= FACT(cmp->u[0], cmp->u[1]);
                        if (cmp->sub == CC_AE && !yes) f |= FACT(cmp->u[0], cmp->u[1]);
                        if (cmp->sub == CC_A && yes) f |= FACT(cmp->u[1], cmp->u[0]);
                        if (cmp->sub == CC_BE && !yes) f |= FACT(cmp->u[1], cmp->u[0]);
                    }
                    x &= f;
                }
                if (x != in[b]) { in[b] = x; changed = true; }
            }
        }
    }
    u32 gone = 0;
    for (u32 b = 0; b < nb; b++) {
        if (N->idom[b] == UINT32_MAX) continue;
        u64 f = in[b];
        MBlock *B = &N->b[b];
        for (u32 i = 0; i < B->n; i++) {
            MInst *m = &B->ins[i];
            if (m->op == M_BOUNDS_FAST && m->w == 0 && i + 1 == B->n && (f & FACT(m->u[0], m->u[1])) == FACT(m->u[0], m->u[1]) && FACT(m->u[0], m->u[1])) {
                u32 cont = m->tgt[1];
                memset(m, 0, sizeof *m);
                m->op = M_JMP; m->tgt[0] = cont;
                B->succ[0] = cont; B->nsucc = 1;
                gone++;
                break;
            }
            u32 ds[8];
            u32 nd = n2_defs(m, ds);
            for (u32 k = 0; k < nd; k++) f &= ~KILL(ds[k]);
            if (m->op == M_BOUNDS && m->w == 0 && !m->aux2) f |= FACT(m->u[0], m->u[1]);
        }
    }
    #undef FACT
    #undef KILL
    if (gone) n2_doms(N, &rpo);
}

// A bool made only to become an integer 0 or 1 (u32(u1(a != b)): 0 - b, b a compare's
// 0 or -1): the compare makes 0 or 1 itself, and the subtraction is a move.
static void n2_bool01(N2 *N) {
    Arena *A = N->G->arena;
    u32 nv = N->nvreg;
    u32 *nuse = arena_array(A, u32, nv + 1), *ndef = arena_array(A, u32, nv + 1);
    MInst **def = arena_array(A, MInst *, nv + 1);
    for (u32 b = 0; b < N->nb; b++) for (u32 i = 0; i < N->b[b].n; i++) {
        MInst *m = &N->b[b].ins[i];
        u32 us[8], ds[8];
        u32 nu = n2_uses(m, us), nd = n2_defs(m, ds);
        for (u32 k = 0; k < nu; k++) nuse[us[k]]++;
        for (u32 k = 0; k < nd; k++) { ndef[ds[k]]++; def[ds[k]] = m; }
    }
    for (u32 b = 0; b < N->nb; b++) for (u32 i = 0; i < N->b[b].n; i++) {
        MInst *m = &N->b[b].ins[i];
        if (m->op != M_ALU || m->sub != A_SUB || m->nu != 2 || m->u[0] >= nv || m->u[1] >= nv) continue;
        MInst *z = ndef[m->u[0]] == 1 ? def[m->u[0]] : NULL, *c = ndef[m->u[1]] == 1 ? def[m->u[1]] : NULL;
        if (!z || z->op != M_MOVI || z->imm != 0 || !c || c->op != M_SETCC || c->aux || nuse[m->u[1]] != 1) continue;
        c->aux = 1;
        u32 d = m->d, v = m->u[1];
        memset(m, 0, sizeof *m);
        m->op = M_MOV; m->d = d; m->u[0] = v; m->nu = 1;
    }
}

// Multiplications by 3, 5 or 9: lea [a + a*2/4/8]; a constant added to the
// result only (3n + 1): the lea's displacement.
static void n2_mul_lea(N2 *N) {
    Arena *A = N->G->arena;
    u32 nv = N->nvreg;
    u32 *nuse = arena_array(A, u32, nv + 1), *ndef = arena_array(A, u32, nv + 1);
    MInst **def = arena_array(A, MInst *, nv + 1);
    for (u32 b = 0; b < N->nb; b++) for (u32 i = 0; i < N->b[b].n; i++) {
        MInst *m = &N->b[b].ins[i];
        u32 us[8], ds[8];
        u32 nu = n2_uses(m, us), nd = n2_defs(m, ds);
        for (u32 k = 0; k < nu; k++) nuse[us[k]]++;
        for (u32 k = 0; k < nd; k++) { ndef[ds[k]]++; def[ds[k]] = m; }
    }
    for (u32 b = 0; b < N->nb; b++) for (u32 i = 0; i < N->b[b].n; i++) {
        MInst *m = &N->b[b].ins[i];
        if (m->op != M_IMUL || m->nu != 2 || m->nt) continue;
        for (u32 k = 0; k < 2; k++) {
            u32 c = m->u[k], a = m->u[1 - k];
            if (c >= nv || ndef[c] != 1 || def[c]->op != M_MOVI) continue;
            i64 f = def[c]->imm;
            if (f == 3 || f == 5 || f == 9) {
                u32 d = m->d;
                memset(m, 0, sizeof *m);
                m->op = M_LEA; m->d = d; m->has_m = 1; m->m = (MMem){ a, a, (u8)(f - 1), 0 };
                break;
            }
            if (f > 1 && !(f & (f - 1))) {
                u8 sh = 0;
                while ((1LL << sh) != f) sh++;
                u32 d = m->d;
                memset(m, 0, sizeof *m);
                m->op = M_SHIFTI; m->d = d; m->u[0] = a; m->nu = 1; m->sub = SH_SHL; m->imm8 = sh;
                break;
            }
        }
    }
    for (u32 b = 0; b < N->nb; b++) for (u32 i = 0; i < N->b[b].n; i++) {
        MInst *m = &N->b[b].ins[i];
        if (m->op != M_ALUI || (m->sub != A_ADD && m->sub != A_SUB) || m->u[0] >= nv) continue;
        u32 r = m->u[0];
        MInst *l = ndef[r] == 1 ? def[r] : NULL, *z = NULL;
        // through a zero-extension from 32 bits, when the sum is only zero-extended too
        // (zext(zext(3n) + 1) = zext(3n + 1))
        if (l && l->op == M_NORM && !l->sub && l->imm8 == 32 && nuse[r] == 1 && l->u[0] < nv && ndef[l->u[0]] == 1 &&
            ndef[m->d] == 1 && nuse[m->d] == 1) {
            bool only_zext = false;
            for (u32 b2 = 0; b2 < N->nb && !only_zext; b2++) for (u32 i2 = 0; i2 < N->b[b2].n; i2++) {
                MInst *q = &N->b[b2].ins[i2];
                if (q->op == M_NORM && q->u[0] == m->d) { only_zext = !q->sub && q->imm8 == 32; break; }
            }
            if (only_zext) { z = l; r = l->u[0]; l = def[r]; }
        }
        if (!l || l->op != M_LEA || nuse[r] != 1 || l->m.base == VR_RSP) continue;
        i64 disp = (i64)l->m.disp + (m->sub == A_ADD ? m->imm : -m->imm);
        if (disp != (i32)disp) continue;
        u32 d = m->d;
        MMem mm = l->m;
        mm.disp = (i32)disp;
        memset(m, 0, sizeof *m);
        m->op = M_LEA; m->d = d; m->has_m = 1; m->m = mm;
        memset(l, 0, sizeof *l);
        l->op = M_NOP;
        if (z) { memset(z, 0, sizeof *z); z->op = M_NOP; }
    }
}

// An address made by lea and only used, in its block, as the base of memory
// operands: they take its base, index and displacement (one instruction less,
// and no register for the address).
static void n2_fold_lea(N2 *N) {
    Arena *A = N->G->arena;
    u32 nv = N->nvreg;
    u32 *nuse = arena_array(A, u32, nv + 1), *ndef = arena_array(A, u32, nv + 1);
    for (u32 b = 0; b < N->nb; b++) for (u32 i = 0; i < N->b[b].n; i++) {
        u32 us[8], ds[8];
        u32 nu = n2_uses(&N->b[b].ins[i], us), nd = n2_defs(&N->b[b].ins[i], ds);
        for (u32 k = 0; k < nu; k++) nuse[us[k]]++;
        for (u32 k = 0; k < nd; k++) ndef[ds[k]]++;
    }
    for (u32 b = 0; b < N->nb; b++) {
        MBlock *B = &N->b[b];
        for (u32 i = 0; i < B->n; i++) {
            MInst *l = &B->ins[i];
            if (l->op != M_LEA || ndef[l->d] != 1 || !nuse[l->d]) continue;
            u32 r = l->d, found = 0;
            bool ok = true;
            for (u32 j = i + 1; j < B->n && ok && found < nuse[r]; j++) {
                MInst *m = &B->ins[j];
                for (u32 k = 0; k < m->nu; k++) if (m->u[k] == r) ok = false;   // not as an address
                if (m->has_m && m->m.index == r) ok = false;
                if (m->has_m && m->m.base == r) {
                    if (m->m.index || (i64)m->m.disp + l->m.disp != (i32)(m->m.disp + l->m.disp)) ok = false;
                    else found++;
                }
                u32 ds[8];
                u32 nd = n2_defs(m, ds);
                for (u32 k = 0; k < nd && ok; k++) if (ds[k] == l->m.base || (l->m.index && ds[k] == l->m.index)) ok = found == nuse[r];
            }
            if (!ok || found != nuse[r]) continue;
            for (u32 j = i + 1, seen = 0; j < B->n && seen < found; j++) {
                MInst *m = &B->ins[j];
                if (m->has_m && m->m.base == r) { m->m.base = l->m.base; m->m.index = l->m.index; m->m.scale = l->m.scale; m->m.disp += l->m.disp; seen++; }
            }
            memset(l, 0, sizeof *l);
            l->op = M_NOP;
        }
    }
}

// LANE_MIR_TRACE=name: the function's MIR (kinds by number) at this point.
static void n2_dump(N2 *N, const char *when) {
    const char *want = getenv("LANE_MIR_TRACE");
    if (!want || strlen(want) != (size_t)N->f->name.len || memcmp(want, N->f->name.ptr, (size_t)N->f->name.len)) return;
    fprintf(stderr, "== %s %s\n", want, when);
    for (u32 b = 0; b < N->nb; b++) {
        MBlock *B = &N->b[b];
        if (!B->n && !B->nsucc) continue;
        fprintf(stderr, "b%u%s succ", b, B->cold ? " cold" : "");
        for (u32 k = 0; k < B->nsucc; k++) fprintf(stderr, " b%u", B->succ[k]);
        fprintf(stderr, "\n");
        for (u32 i = 0; i < B->n; i++) {
            MInst *m = &B->ins[i];
            if (m->op == M_NOP) continue;
            fprintf(stderr, "   op%u d%u", m->op, m->d);
            for (u32 k = 0; k < m->nu; k++) fprintf(stderr, " u%u", m->u[k]);
            if (m->has_m) fprintf(stderr, " [v%u+v%u*%u+%d]", m->m.base, m->m.index, m->m.scale, m->m.disp);
            fprintf(stderr, " sub%u imm%lld t%u/%u\n", m->sub, (long long)m->imm, m->tgt[0], m->tgt[1]);
        }
    }
}

// Jump threading over a block that only branches on v (a && b and a || b
// lower to a bool set on each way in, then tested): a block that sets v by a
// compare and jumps there branches itself; a block that branched on v already
// goes where the test would send it. The compares are then right before
// their branches (cmp; jcc). Blocks left with no way in are emptied.
static bool n2_thread(N2 *N) {
    u32 nb = N->nb, nv = N->nvreg;
    bool any = false;
    // t = compare; v = t (t used only there): the compare makes v itself
    u32 *nuse = arena_array(N->G->arena, u32, nv + 1);
    for (u32 b = 0; b < nb; b++) for (u32 i = 0; i < N->b[b].n; i++) {
        u32 us[8];
        u32 nu = n2_uses(&N->b[b].ins[i], us);
        for (u32 k = 0; k < nu; k++) nuse[us[k]]++;
    }
    for (u32 b = 0; b < nb; b++) for (u32 i = 0; i + 1 < N->b[b].n; i++) {
        MInst *c = &N->b[b].ins[i];
        if (c->op != M_SETCC) continue;
        for (bool again = true; again;) {   // (a chain of copies: each in turn)
            again = false;
            u32 j = i + 1;
            while (j < N->b[b].n && N->b[b].ins[j].op == M_NOP) j++;   // (what value numbering dropped)
            if (j == N->b[b].n) break;
            MInst *m = &N->b[b].ins[j];
            if (m->op == M_MOV && m->u[0] == c->d && nuse[c->d] == 1 && m->d != c->u[0] && m->d != c->u[1]) {
                c->d = m->d;
                memset(m, 0, sizeof *m);
                m->op = M_NOP;
                again = true;
            }
        }
    }
    u8 *live = arena_array(N->G->arena, u8, nb + 1);
    u32 *lstk = arena_array(N->G->arena, u32, nb + 1);
    u32 *pcnt = arena_array(N->G->arena, u32, nb + 1);
    u32 *pone = arena_array(N->G->arena, u32, nb + 1);
    u8 *is_pbr = arena_array(N->G->arena, u8, nb + 1);
    MInst *pbr = arena_array(N->G->arena, MInst, nb + 1);
    for (bool changed = true; changed;) {
        changed = false;
        // what is reachable now (a block threaded around is not a way in)
        memset(live, 0, nb + 1);
        u32 lsp = 0;
        live[N->entry_b] = 1;
        lstk[lsp++] = N->entry_b;
        while (lsp) {
            u32 b = lstk[--lsp];
            for (u32 k = 0; k < N->b[b].nsucc; k++) { u32 c = N->b[b].succ[k]; if (c < nb && !live[c]) { live[c] = 1; lstk[lsp++] = c; } }
        }
        // a block of only copies and a jump: copied into a block that jumps to it (then that one may thread)
        for (u32 p = 0; p < nb; p++) {
            MBlock *P = &N->b[p];
            if (!P->n || P->ins[P->n - 1].op != M_JMP) continue;
            u32 j = P->ins[P->n - 1].tgt[0];
            MBlock *J = &N->b[j];
            if (j == p || j == N->entry_b || (N->kernel && (j == N->top || j == N->latch)) || !J->n || J->ins[J->n - 1].op != M_JMP) continue;
            u32 ncopy = 0;
            bool only = true;
            for (u32 i = 0; i + 1 < J->n && only; i++) { if (J->ins[i].op == M_MOV) ncopy++; else only = J->ins[i].op == M_NOP; }
            if (!only || !ncopy || ncopy > 4 || J->ins[J->n - 1].tgt[0] == j) continue;
            MInst *ins = arena_array(N->G->arena, MInst, P->n + ncopy);
            memcpy(ins, P->ins, sizeof(MInst) * (P->n - 1));
            u32 at = P->n - 1;
            for (u32 i = 0; i + 1 < J->n; i++) if (J->ins[i].op == M_MOV) ins[at++] = J->ins[i];
            ins[at++] = J->ins[J->n - 1];
            P->ins = ins; P->n = at; P->cap = at;
            P->succ[0] = J->ins[J->n - 1].tgt[0];
            changed = true;
        }
        // Precompute live predecessor counts and pure-branch blocks in O(nb).
        memset(pcnt, 0, sizeof(u32) * (nb + 1));
        for (u32 q = 0; q < nb; q++) if (live[q]) {
            for (u32 k = 0; k < N->b[q].nsucc; k++) {
                u32 s = N->b[q].succ[k];
                if (s < nb) { pcnt[s]++; pone[s] = q; }
            }
        }
        for (u32 j = 0; j < nb; j++) {
            is_pbr[j] = 0;
            if (j == N->entry_b) continue;
            MBlock *J = &N->b[j];
            u32 k0 = 0;
            while (k0 < J->n && J->ins[k0].op == M_NOP) k0++;
            if (k0 + 1 == J->n && J->ins[k0].op == M_BR && J->nsucc == 2) {
                is_pbr[j] = 1;
                pbr[j] = J->ins[k0];
            }
        }
        for (u32 p = 0; p < nb; p++) {
            MBlock *P = &N->b[p];
            if (!P->n) continue;
            MInst *t = &P->ins[P->n - 1];
            if (t->op == M_JMP) {
                u32 j = t->tgt[0];
                if (j == p || j >= nb || !is_pbr[j]) continue;
                MInst jb = pbr[j];
                u32 v = jb.u[0];
                u32 pi = P->n - 1;   // the instruction before the jump (past NOPs)
                while (pi > 0 && P->ins[pi - 1].op == M_NOP) pi--;
                MInst *pv = pi > 0 ? &P->ins[pi - 1] : NULL;
                if (pv && pv->op == M_SETCC && pv->d == v) {
                    *t = jb;   // the compare's own branch
                    P->succ[0] = jb.tgt[0]; P->succ[1] = jb.tgt[1]; P->nsucc = 2;
                    changed = true;
                } else if (pv && pv->op == M_MOVI && pv->d == v) {
                    t->tgt[0] = jb.tgt[pv->imm ? 0 : 1];   // v is a constant on this way
                    P->succ[0] = t->tgt[0]; P->nsucc = 1;
                    changed = true;
                } else if (pv && pv->op == M_MOV && pv->d == v && pcnt[p] == 1) {
                    // v = c, where P's only way in is a branch on c: c is known on it
                    MBlock *Q = &N->b[pone[p]];
                    MInst *qb = Q->n ? &Q->ins[Q->n - 1] : NULL;
                    u32 src = pv->u[0];   // through copies in P (v = d37 = d36)
                    for (u32 k = pi - 1; k-- > 0;) {
                        MInst *m = &P->ins[k];
                        if (m->op == M_MOV && m->d == src) src = m->u[0];
                        else if (m->op != M_NOP) break;
                    }
                    if (!qb || qb->op != M_BR || qb->u[0] != src || qb->tgt[0] == qb->tgt[1]) continue;
                    t->tgt[0] = jb.tgt[qb->tgt[0] == p ? 0 : 1];
                    P->succ[0] = t->tgt[0]; P->nsucc = 1;
                    changed = true;
                }
            } else if (t->op == M_BR && t->tgt[0] != t->tgt[1]) {
                bool mod = false;
                for (u32 k = 0; k < 2; k++) {
                    u32 j = t->tgt[k];
                    if (j != p && j < nb && is_pbr[j] && pbr[j].u[0] == t->u[0]) {
                        t->tgt[k] = pbr[j].tgt[k];   // v is known on this way
                        mod = true;
                    }
                }
                if (mod) { P->succ[0] = t->tgt[0]; P->succ[1] = t->tgt[1]; P->nsucc = 2; changed = true; }
            }
        }
        any |= changed;
    }
    if (!any) return false;
    // what no longer has a way in: emptied (its uses would keep values alive)
    u8 *reach = arena_array(N->G->arena, u8, nb + 1);
    u32 *stk = arena_array(N->G->arena, u32, nb + 1), sp = 0;
    reach[N->entry_b] = 1;
    stk[sp++] = N->entry_b;
    while (sp) {
        u32 b = stk[--sp];
        for (u32 k = 0; k < N->b[b].nsucc; k++) {
            u32 c = N->b[b].succ[k];
            if (c < nb && !reach[c]) { reach[c] = 1; stk[sp++] = c; }
        }
    }
    for (u32 b = 0; b < nb; b++) {   // (NOPs: debug info knows instructions by their place)
        if (reach[b] || (N->kernel && b == N->latch)) continue;
        for (u32 i = 0; i < N->b[b].n; i++) { memset(&N->b[b].ins[i], 0, sizeof(MInst)); N->b[b].ins[i].op = M_NOP; }
        N->b[b].nsucc = 0;
    }
    u32 *rpo;
    n2_doms(N, &rpo);
    return true;
}

// Whether a vector instruction may read its second source from memory of the
// size a load of that kind reads (scalar: 4 or 8 bytes; vector: 32).
static bool n2_foldable(MInst *op, bool scalar) {
    if (op->op != M_VOP || op->aux || op->nu != 2) return false;
    if (scalar) {
        if (op->map != VEX_0F || (op->pp != VEX_F3 && op->pp != VEX_F2)) return false;
        switch (op->opc) { case 0x58: case 0x59: case 0x5C: case 0x5E: case 0x5D: case 0x5F: case 0xC2: return true; default: return false; }
    }
    // (vector instructions here are 256-bit; w is VEX.W)
    if (op->map == VEX_0F38) return op->pp == VEX_66 && (op->opc == 0x40 || op->opc == 0x39 || op->opc == 0x3D || op->opc == 0x3B || op->opc == 0x3F);
    if (op->map != VEX_0F) return false;
    if (op->pp == VEX_NP) {
        switch (op->opc) { case 0x58: case 0x59: case 0x5C: case 0x5E: case 0x5D: case 0x5F: case 0x54: case 0x55: case 0x56: case 0x57: case 0xC2: return true; default: return false; }
    }
    if (op->pp == VEX_66) {
        switch (op->opc) {
        case 0x58: case 0x59: case 0x5C: case 0x5E: case 0x5D: case 0x5F: case 0x54: case 0x55: case 0x56: case 0x57: case 0xC2:
        case 0xFE: case 0xFA: case 0xD4: case 0xFB: case 0xDB: case 0xDF: case 0xEB: case 0xEF: case 0x76: case 0x66: return true;
        default: return false;
        }
    }
    return false;
}

// A load whose value only the next vector instruction reads, as its second
// source: that instruction reads memory (vaddss xmm, xmm, [m]), with no
// load instruction or register for it. Only with no store or call between.
static bool n2_sm_memwrite(MInst *m);

static void n2_fold_loads(N2 *N) {
    Arena *A = N->G->arena;
    u32 nv = N->nvreg;
    u32 *nuse = arena_array(A, u32, nv + 1), *ndef = arena_array(A, u32, nv + 1);
    for (u32 b = 0; b < N->nb; b++) for (u32 i = 0; i < N->b[b].n; i++) {
        u32 us[8], ds[8];
        u32 nu = n2_uses(&N->b[b].ins[i], us), nd = n2_defs(&N->b[b].ins[i], ds);
        for (u32 k = 0; k < nu; k++) nuse[us[k]]++;
        for (u32 k = 0; k < nd; k++) ndef[ds[k]]++;
    }
    for (u32 b = 0; b < N->nb; b++) {
        MBlock *B = &N->b[b];
        for (u32 i = 0; i < B->n; i++) {
            MInst *l = &B->ins[i];
            if ((l->op != M_VLOAD && l->op != M_SLOAD) || !l->has_m || ndef[l->d] != 1 || nuse[l->d] != 1) continue;
            u32 cur_v = l->d;
            MInst *mid = NULL;
            u32 end = i + 33 < B->n ? i + 33 : B->n;
            for (u32 j = i + 1; j < end; j++) {
                MInst *op = &B->ins[j];
                if (op->op == M_NOP) continue;
                u32 us[8], ds[8];
                u32 nu = n2_uses(op, us), nd = n2_defs(op, ds);
                bool uses_l = false;
                for (u32 k = 0; k < nu; k++) if (us[k] == cur_v) uses_l = true;
                if (uses_l) {
                    if (!mid && op->op == M_VMOV && op->nu == 1 && op->u[0] == cur_v && op->d < nv && ndef[op->d] == 1 && nuse[op->d] == 1) {
                        mid = op;
                        cur_v = op->d;
                        continue;
                    }
                    bool folded = false;
                    if (l->op == M_SLOAD && !l->w && op->op == M_VOP && op->aux == 1 && op->nu == 1 && op->u[0] == cur_v && !op->has_m &&
                        op->map == VEX_0F38 && op->pp == VEX_66 && op->opc == 0x58 && !op->w) {   // vpbroadcastd ymm, [m]
                        op->has_m = 1;
                        op->m = l->m;
                        op->nu = 0;
                        folded = true;
                    } else if (n2_foldable(op, l->op == M_SLOAD) && op->u[1] == cur_v && op->u[0] != cur_v && !op->has_m &&
                               (l->op != M_SLOAD || (op->pp == VEX_F2) == (l->w != 0))) {
                        op->has_m = 1;
                        op->m = l->m;
                        op->nu = 1;
                        folded = true;
                    } else if (op->op == M_FMA && !op->has_m && (l->op == M_SLOAD) == (op->sub != 0) &&
                               (l->op != M_SLOAD || (l->w != 0) == (op->w != 0))) {
                        if (op->u[2] == cur_v && op->u[0] != cur_v && op->u[1] != cur_v) {
                            op->has_m = 1;
                            op->m = l->m;
                            op->pp = 2;   // d = +-u0 * u1 +- [m] (213)
                            op->nu = 2;
                            folded = true;
                        } else if (op->u[1] == cur_v && op->u[0] != cur_v && op->u[2] != cur_v) {
                            op->has_m = 1;
                            op->m = l->m;
                            op->pp = 1;   // d = +-u0 * [m] +- u2 (231/132)
                            op->u[1] = op->u[2];
                            op->nu = 2;
                            folded = true;
                        }
                    }
                    if (folded) {
                        memset(l, 0, sizeof *l);
                        l->op = M_NOP;
                        if (mid) { memset(mid, 0, sizeof *mid); mid->op = M_NOP; }
                    }
                    break;
                }
                if (n2_sm_memwrite(op)) break;
                bool clobber = false;
                for (u32 k = 0; k < nd; k++) if ((l->m.base && ds[k] == l->m.base) || (l->m.index && ds[k] == l->m.index)) clobber = true;
                if (clobber) break;
            }
        }
    }
}

// 32-bit forms: an operation whose result is only zero-extended from 32 bits
// (a u32 add, its normalization after) is done in 32 bits, which zero-extends:
// the normalization is a move. Exact where the low 32 bits of the result
// depend only on those of the operands (add, sub, and, or, xor, imul, shl, lea).
static void n2_narrow32(N2 *N) {
    Arena *A = N->G->arena;
    u32 nv = N->nvreg;
    u32 *nuse = arena_array(A, u32, nv + 1), *ndef = arena_array(A, u32, nv + 1);
    MInst **def = arena_array(A, MInst *, nv + 1);
    for (u32 b = 0; b < N->nb; b++) for (u32 i = 0; i < N->b[b].n; i++) {
        MInst *m = &N->b[b].ins[i];
        u32 us[8], ds[8];
        u32 nu = n2_uses(m, us), nd = n2_defs(m, ds);
        for (u32 k = 0; k < nu; k++) nuse[us[k]]++;
        for (u32 k = 0; k < nd; k++) { ndef[ds[k]]++; def[ds[k]] = m; }
    }
    for (u32 b = 0; b < N->nb; b++) for (u32 i = 0; i < N->b[b].n; i++) {
        MInst *z = &N->b[b].ins[i];
        if (z->op != M_NORM || z->sub || z->imm8 != 32) continue;
        u32 v = z->u[0];
        if (v >= nv || ndef[v] != 1 || nuse[v] != 1) continue;
        MInst *x = def[v];
        if (x->d != v || x->d2 || x->nt) continue;
        bool ok;
        switch (x->op) {
        case M_ALU: case M_ALUI: ok = x->sub == A_ADD || x->sub == A_SUB || x->sub == A_AND || x->sub == A_OR || x->sub == A_XOR; break;
        case M_IMUL: case M_LEA: ok = true; break;
        case M_SHIFTI: ok = x->sub == SH_SHL && x->imm8 < 32; break;
        default: ok = false; break;
        }
        if (!ok) continue;
        x->n32 = 1;
        u32 d = z->d;
        memset(z, 0, sizeof *z);
        z->op = M_MOV; z->d = d; z->u[0] = v; z->nu = 1;
    }
}

// Straight-line blocks merged: a block that ends by jumping to a block only
// it leads to takes that block's instructions (one jump less, and code that
// was split across them, a load and its use, side by side).
static void n2_merge_blocks(N2 *N) {
    Arena *A = N->G->arena;
    u32 nb = N->nb, nir = N->f->inst_count;
    for (bool changed = true; changed;) {
        changed = false;
        u32 *npred = arena_array(A, u32, nb + 1);
        for (u32 b = 0; b < nb; b++) for (u32 k = 0; k < N->b[b].nsucc; k++) if (N->b[b].succ[k] < nb) npred[N->b[b].succ[k]]++;
        for (u32 oi = 0; oi < N->norder; oi++) {
            u32 a = N->order[oi];
            MBlock *Ab = &N->b[a];
            if (!Ab->n || Ab->nsucc != 1) continue;
            MInst *j = &Ab->ins[Ab->n - 1];
            u32 b = Ab->succ[0];
            if (j->op != M_JMP || j->tgt[0] != b || b == a || b >= nb || npred[b] != 1 || b == N->entry_b ||
                (N->kernel && (b == N->top || b == N->latch)) || N->b[b].cold != Ab->cold)
                continue;
            MBlock *Bb = &N->b[b];
            u32 keep = Ab->n - 1;
            MInst *ins = arena_array(A, MInst, keep + Bb->n + 1);
            memcpy(ins, Ab->ins, sizeof(MInst) * keep);
            memcpy(ins + keep, Bb->ins, sizeof(MInst) * Bb->n);
            for (u32 v = 0; v < nir; v++) if (N->ir_mb[v] == b) { N->ir_mb[v] = a; N->ir_n[v] += keep; }   // (debug info)
            Ab->ins = ins; Ab->n = keep + Bb->n; Ab->cap = Ab->n;
            Ab->nsucc = Bb->nsucc;
            for (u32 k = 0; k < Bb->nsucc; k++) Ab->succ[k] = Bb->succ[k];
            Bb->n = 0; Bb->nsucc = 0;
            changed = true;
        }
    }
    u32 *rpo;
    n2_doms(N, &rpo);
}

// Each block's live-in values (bitsets of `words` words), from the blocks
// reachable from the entry.
static u64 *n2_live_in(N2 *N, u32 words) {
    Arena *A = N->G->arena;
    u32 nb = N->nb;
    u64 *in = arena_array(A, u64, (size_t)nb * words + 1), *use = arena_array(A, u64, (size_t)nb * words + 1);
    u64 *def = arena_array(A, u64, (size_t)nb * words + 1), *out = arena_array(A, u64, words + 1);
    for (u32 b = 0; b < nb; b++) {
        u64 *U = use + (size_t)b * words, *D = def + (size_t)b * words;
        for (u32 i = N->b[b].n; i-- > 0;) {
            u32 us[8], ds[8];
            u32 nu = n2_uses(&N->b[b].ins[i], us), nd = n2_defs(&N->b[b].ins[i], ds);
            for (u32 k = 0; k < nd; k++) { U[ds[k] / 64] &= ~(1ull << (ds[k] % 64)); D[ds[k] / 64] |= 1ull << (ds[k] % 64); }
            for (u32 k = 0; k < nu; k++) U[us[k] / 64] |= 1ull << (us[k] % 64);
        }
    }
    // in postorder (successors first, loops aside): a backward problem settles in a pass or two
    u32 *rpo, nrpo = n2_doms(N, &rpo);
    for (bool changed = true; changed;) {
        changed = false;
        for (u32 r = nrpo; r-- > 0;) {
            u32 b = rpo[r];
            memset(out, 0, sizeof(u64) * words);
            for (u32 k = 0; k < N->b[b].nsucc; k++) {
                u32 c = N->b[b].succ[k];
                if (c < nb) for (u32 w = 0; w < words; w++) out[w] |= in[(size_t)c * words + w];
            }
            u64 *I = in + (size_t)b * words, *U = use + (size_t)b * words, *D = def + (size_t)b * words;
            for (u32 w = 0; w < words; w++) {
                u64 x = U[w] | (out[w] & ~D[w]);
                if (x != I[w]) { I[w] = x; changed = true; }
            }
        }
    }
    return in;
}

// Dead code by liveness: a pure instruction none of whose results is read
// later (on any way on) is dropped. (Use counts cannot see that for a value
// defined in several places, as the bools a && b is built from.)
static void n2_dce_live(N2 *N) {
    Arena *A = N->G->arena;
    u32 words = (N->nvreg + 63) / 64;
    u32 rounds = 0;
    for (bool changed = true; changed && rounds < 4; rounds++) {   // (each round: liveness again; a few settle it)
        changed = false;
        u64 *in = n2_live_in(N, words), *live = arena_array(A, u64, words + 1);
        for (u32 b = 0; b < N->nb; b++) {
            memset(live, 0, sizeof(u64) * words);
            for (u32 k = 0; k < N->b[b].nsucc; k++) {
                u32 c = N->b[b].succ[k];
                if (c < N->nb) for (u32 w = 0; w < words; w++) live[w] |= in[(size_t)c * words + w];
            }
            for (u32 i = N->b[b].n; i-- > 0;) {
                MInst *m = &N->b[b].ins[i];
                u32 us[8], ds[8];
                u32 nu = n2_uses(m, us), nd = n2_defs(m, ds);
                bool needed = !n2_pure(m) || !nd || m->op == M_LANEIDS;
                for (u32 k = 0; k < nd && !needed; k++) if (live[ds[k] / 64] >> (ds[k] % 64) & 1) needed = true;
                if (!needed && (m->op == M_MOV || m->op == M_MOVI || m->op == M_SETCC || m->op == M_VMOV || m->op == M_ALU || m->op == M_ALUI ||
                                m->op == M_NORM || m->op == M_VOP || m->op == M_VCONST || m->op == M_VBCAST)) {
                    memset(m, 0, sizeof *m);
                    m->op = M_NOP;
                    changed = true;
                    continue;
                }
                for (u32 k = 0; k < nd; k++) live[ds[k] / 64] &= ~(1ull << (ds[k] % 64));
                for (u32 k = 0; k < nu; k++) live[us[k] / 64] |= 1ull << (us[k] % 64);
            }
        }
    }
}

// If-conversion: a uniform if whose two ways are a few pure instructions each
// (no load, store, division or call), each entered only from the test and
// both going on to the same block, becomes both ways computed and a cmov per
// value they set: no branch to mispredict (collatz's n & 1). What a way sets
// that is set elsewhere too (a phi's copy) is renamed in it, and the cmov
// writes the name.
static bool n2_arm_ok(N2 *N, u32 x, u32 from, u32 *join) {
    MBlock *X = &N->b[x];
    if (X->cold || X->nsucc != 1 || N->pcount[x + 1] - N->pcount[x] != 1 || N->preds[N->pcount[x]] != from || !X->n) return false;
    if (X->ins[X->n - 1].op != M_JMP) return false;
    u32 count = 0, moves = 0;   // (moves: a phi's copies, the cmovs' inputs)
    for (u32 i = 0; i + 1 < X->n; i++) {
        MInst *m = &X->ins[i];
        if (m->op == M_MOV) { if (++moves > 4) return false; continue; }
        switch (m->op) {
        case M_NOP: continue;
        case M_MOVI: case M_ALU: case M_ALUI: case M_SHIFTI: case M_NORM: case M_SETCC: case M_SETCCI: case M_LEA: case M_IMUL: break;
        default: return false;
        }
        if (m->has_m && (m->m.base == VR_RSP)) return false;
        if (++count > 6) return false;
    }
    *join = X->succ[0];
    return true;
}

static void n2_if_convert(N2 *N) {
    Arena *A = N->G->arena;
    u32 *rpo;
    n2_doms(N, &rpo);
    u32 nv0 = N->nvreg;
    u32 *ndef = arena_array(A, u32, nv0 + 1);
    for (u32 b = 0; b < N->nb; b++) for (u32 i = 0; i < N->b[b].n; i++) {
        u32 ds[8];
        u32 nd = n2_defs(&N->b[b].ins[i], ds);
        for (u32 k = 0; k < nd; k++) ndef[ds[k]]++;
    }
    bool changed = false;
    for (u32 b = 0; b < N->nb; b++) {
        MBlock *B = &N->b[b];
        if (!B->n || B->cold || N->idom[b] == UINT32_MAX) continue;
        MInst *br = &B->ins[B->n - 1];
        if (br->op != M_BR) continue;
        u32 arm[2] = { br->tgt[0], br->tgt[1] }, j0, j1;
        if (arm[0] == arm[1] || arm[0] == b || arm[1] == b) continue;
        if (!n2_arm_ok(N, arm[0], b, &j0) || !n2_arm_ok(N, arm[1], b, &j1) || j0 != j1 || j0 == b) continue;
        // the ways, renamed, then a cmov per name set elsewhere too
        u32 cap = B->n + N->b[arm[0]].n + N->b[arm[1]].n + 16;
        MInst *ins = arena_array(A, MInst, cap);
        u32 at = B->n - 1;
        memcpy(ins, B->ins, sizeof(MInst) * at);
        u32 from[2][16], to[2][16], nmap[2] = { 0, 0 };
        bool ok = true;
        for (u32 s2 = 0; s2 < 2 && ok; s2++) {
            MBlock *X = &N->b[arm[s2]];
            for (u32 i = 0; i + 1 < X->n && ok; i++) {
                MInst m = X->ins[i];
                if (m.op == M_NOP) continue;
                for (u32 k = 0; k < m.nu; k++)
                    for (u32 q = 0; q < nmap[s2]; q++) if (m.u[k] == from[s2][q]) m.u[k] = to[s2][q];
                if (m.has_m)
                    for (u32 q = 0; q < nmap[s2]; q++) {
                        if (m.m.base == from[s2][q]) m.m.base = to[s2][q];
                        if (m.m.index == from[s2][q]) m.m.index = to[s2][q];
                    }
                u32 *dp[2] = { &m.d, &m.d2 };
                for (u32 k = 0; k < 2 && ok; k++) {
                    u32 d = *dp[k];
                    if (!d || d >= nv0 || ndef[d] <= 1) continue;
                    u32 q = 0;
                    while (q < nmap[s2] && from[s2][q] != d) q++;
                    if (q == nmap[s2]) { if (q == 16) { ok = false; break; } from[s2][q] = d; nmap[s2]++; }
                    to[s2][q] = n2_vreg(N, N->vclass[d]);
                    *dp[k] = to[s2][q];
                }
                ins[at++] = m;
            }
        }
        if (!ok) continue;
        u32 c = br->u[0];
        u32 names[32], nn = 0;
        for (u32 s2 = 0; s2 < 2; s2++)
            for (u32 q = 0; q < nmap[s2]; q++) {
                bool seen = false;
                for (u32 k = 0; k < nn && !seen; k++) seen = names[k] == from[s2][q];
                if (!seen) names[nn++] = from[s2][q];
            }
        bool gp = true;
        for (u32 k = 0; k < nn; k++) gp = gp && N->vclass[names[k]] == RC_GP && names[k] != c;   // (c: the cmovs read it)
        if (!gp) continue;   // (a cmov moves general registers)
        // the condition's compare, made again at each cmov (its flags), unless it reads what they set
        MInst *cmp = NULL;
        if (c < nv0 && ndef[c] == 1)
            for (u32 i = 0; i + 1 < B->n; i++) if (B->ins[i].op == M_SETCC && B->ins[i].d == c && B->ins[i].nu == 2) cmp = &B->ins[i];
        for (u32 k = 0; k < nn && cmp; k++) if (names[k] == cmp->u[0] || names[k] == cmp->u[1]) cmp = NULL;
        for (u32 k = 0; k < nn; k++) {
            u32 v[2];
            for (u32 s2 = 0; s2 < 2; s2++) {
                v[s2] = names[k];
                for (u32 q = 0; q < nmap[s2]; q++) if (from[s2][q] == names[k]) v[s2] = to[s2][q];
            }
            MInst *m = &ins[at++];
            memset(m, 0, sizeof *m);
            m->op = M_CMOV; m->d = names[k]; m->u[0] = c; m->u[1] = v[0]; m->u[2] = v[1]; m->nu = 3;
            if (cmp) { m->aux = 1; m->sub = cmp->sub; m->u[0] = cmp->u[0]; m->u[3] = cmp->u[1]; m->nu = 4; }
        }
        MInst *jm = &ins[at++];
        memset(jm, 0, sizeof *jm);
        jm->op = M_JMP; jm->tgt[0] = j0; jm->node = br->node;
        B->ins = ins; B->n = at; B->cap = cap;
        B->succ[0] = j0; B->nsucc = 1;
        for (u32 s2 = 0; s2 < 2; s2++) { N->b[arm[s2]].n = 0; N->b[arm[s2]].nsucc = 0; }
        changed = true;
        n2_doms(N, &rpo);   // (the arms' preds and the join's: this pass reads them)
    }
    (void)changed;
}

// A test whether any lane of a mask is on, in a block the same test's way on
// dominates (the block it jumps to when a lane is on, entered only from it):
// a jump. A uniform access in a varying if tests the if's mask again.
static void n2_known_any(N2 *N) {
    Arena *A = N->G->arena;
    u32 nb = N->nb, *rpo0;
    n2_doms(N, &rpo0);
    u32 *ndef = arena_array(A, u32, N->nvreg + 1);
    for (u32 b = 0; b < nb; b++) for (u32 i = 0; i < N->b[b].n; i++) {
        u32 ds[8];
        u32 nd = n2_defs(&N->b[b].ins[i], ds);
        for (u32 k = 0; k < nd; k++) ndef[ds[k]]++;
    }
    bool changed = false;
    for (u32 b = 0; b < nb; b++) {
        if (!N->b[b].n || N->idom[b] == UINT32_MAX) continue;
        MInst *t = &N->b[b].ins[N->b[b].n - 1];
        if (t->op != M_BRMASK || t->sub != 0 || t->nu != 1 || ndef[t->u[0]] != 1) continue;
        for (u32 c = b, d = N->idom[b]; d != UINT32_MAX && d != c; c = d, d = N->idom[d]) {
            if (!N->b[d].n) continue;
            MInst *e = &N->b[d].ins[N->b[d].n - 1];
            if (e->op == M_BRMASK && e->sub == 0 && e->nu == 1 && e->u[0] == t->u[0] && e->tgt[0] == c &&
                e->tgt[1] != c && N->pcount[c + 1] - N->pcount[c] == 1) {
                u32 on = t->tgt[0];
                memset(t, 0, sizeof *t);
                t->op = M_JMP; t->tgt[0] = on;
                N->b[b].succ[0] = on; N->b[b].nsucc = 1;
                changed = true;
                break;
            }
        }
    }
    if (changed) { u32 *rpo; n2_doms(N, &rpo); }
}

// Loop versioning: a loop whose way on tests i < n (i its counter, n not
// changed in it) and whose uniform bounds checks test i + a against a length
// (a, the length not changed in it either) where i < n holds, gets a copy
// without those checks, run when n + a <= length for each (tested once, before
// the loop); else the loop as it was (which reports the first index out of
// range, after the iterations before it, as always).
static void n2_version_loops(N2 *N) {
    Arena *A = N->G->arena;
    u32 *head;
    u8 **body;
    u32 nl = n2_loop_list(N, &head, &body), nb0 = N->nb, nv = N->nvreg;
    if (!nl) return;
    MInst **def = arena_array(A, MInst *, nv + 1);
    u32 *ndef = arena_array(A, u32, nv + 1);
    for (u32 b = 0; b < nb0; b++) for (u32 i = 0; i < N->b[b].n; i++) {
        u32 ds[8];
        u32 nd = n2_defs(&N->b[b].ins[i], ds);
        for (u32 k = 0; k < nd; k++) { ndef[ds[k]]++; def[ds[k]] = &N->b[b].ins[i]; }
    }
    bool changed = false;
    for (u32 li = 0; li < nl; li++) {
        u32 h = head[li];
        u8 *in = body[li];
        if (N->kernel && h == N->top) continue;   // the gang loop
        u32 size = 0;
        for (u32 b = 0; b < nb0; b++) if (in[b]) size += N->b[b].n;
        if (size > 400) continue;
        // what the loop defines
        u8 *inl = arena_array(A, u8, nv + 1);
        for (u32 b = 0; b < nb0; b++) if (in[b]) for (u32 i = 0; i < N->b[b].n; i++) {
            u32 ds[8];
            u32 nd = n2_defs(&N->b[b].ins[i], ds);
            for (u32 k = 0; k < nd; k++) inl[ds[k]] = 1;
        }
        // its test: i < n on its way on
        u32 x = UINT32_MAX, iv = 0, n = 0, tin = UINT32_MAX;
        for (u32 b = 0; b < nb0 && x == UINT32_MAX; b++) {
            if (!in[b] || !N->b[b].n) continue;
            MInst *t = &N->b[b].ins[N->b[b].n - 1];
            if (t->op != M_BR || t->tgt[0] >= nb0 || t->tgt[1] >= nb0 || !in[t->tgt[0]] || in[t->tgt[1]]) continue;
            for (u32 i = N->b[b].n - 1; i-- > 0;) {
                MInst *c = &N->b[b].ins[i];
                if (c->op == M_NOP) continue;
                if (c->op == M_SETCC && c->d == t->u[0] && c->sub == CC_B && inl[c->u[0]] && !inl[c->u[1]]) { x = b; iv = c->u[0]; n = c->u[1]; tin = t->tgt[0]; }
                break;
            }
        }
        if (x == UINT32_MAX) continue;
        // where i < n holds on the way in (killed by a definition of i or n)
        u8 *fact = arena_array(A, u8, nb0 + 1);
        for (u32 b = 0; b < nb0; b++) fact[b] = in[b] && b != h;
        for (bool more = true; more;) {
            more = false;
            for (u32 b = 0; b < nb0; b++) {
                if (!in[b] || b == h) continue;
                bool all = true;
                for (u32 q = N->pcount[b]; q < N->pcount[b + 1] && all; q++) {
                    u32 p = N->preds[q];
                    if (!in[p]) { all = false; break; }
                    bool f = fact[p];
                    for (u32 i = 0; i < N->b[p].n && f; i++) {
                        u32 ds[8];
                        u32 nd = n2_defs(&N->b[p].ins[i], ds);
                        for (u32 k = 0; k < nd; k++) if (ds[k] == iv || ds[k] == n) f = false;
                    }
                    if (p == x && b == tin) f = true;   // the test's way on
                    all = f;
                }
                if (fact[b] && !all) { fact[b] = 0; more = true; }
            }
        }
        // the checks it removes: uniform (w == 0) or linear lane-0 (w == 3, 32-bit), in a block where
        // i < n holds, of (i << S) + a (a, length not changed in the loop), optionally u32-normalized.
        u32 *cb = arena_array(A, u32, nb0 + 1), *ca = arena_array(A, u32, nb0 + 1), *cl = arena_array(A, u32, nb0 + 1), nc = 0;
        u32 *cl_blk = arena_array(A, u32, nb0 + 1), *cl_pos = arena_array(A, u32, nb0 + 1);
        u8 *cu32 = arena_array(A, u8, nb0 + 1), *cshift = arena_array(A, u8, nb0 + 1), *clin = arena_array(A, u8, nb0 + 1);
        i64 *ci = arena_array(A, i64, nb0 + 1);
        for (u32 b = 0; b < nb0; b++) {
            if (!in[b] || !fact[b] || !N->b[b].n) continue;
            MInst *t = &N->b[b].ins[N->b[b].n - 1];
            // (under a mask too: in the copy no index is out of range, whichever lanes are on)
            bool is_lin = t->op == M_BOUNDS_FAST && t->w == 3 && t->imm8 != 64 && !inl[t->u[1]];
            bool is_uni = t->op == M_BOUNDS_FAST && t->w == 0 && !inl[t->u[1]];
            if (!is_uni && !is_lin) continue;
            bool clean = true;   // i and n not redefined in the block before it
            for (u32 i = 0; i + 1 < N->b[b].n && clean; i++) {
                u32 ds[8];
                u32 nd = n2_defs(&N->b[b].ins[i], ds);
                for (u32 k = 0; k < nd; k++) if (ds[k] == iv || ds[k] == n) clean = false;
            }
            if (!clean) continue;
            u32 idx = t->u[0], a = 0;
            u8 u32w = is_lin ? 1 : 0, sh = 0;
            i64 imm = 0;
            u32 cur_idx = idx;
            if (cur_idx < nv && ndef[cur_idx] == 1 && def[cur_idx] &&
                def[cur_idx]->op == M_NORM && !def[cur_idx]->sub && def[cur_idx]->imm8 == 32) {
                cur_idx = def[cur_idx]->u[0];
                u32w = 1;
            }
            u32 iv_part = cur_idx;
            if (cur_idx != iv) {
                MInst *d = cur_idx < nv && ndef[cur_idx] == 1 ? def[cur_idx] : NULL;
                if (!d) continue;
                if (d->op == M_ALU && d->sub == A_ADD) {
                    if (!inl[d->u[1]]) { iv_part = d->u[0]; a = d->u[1]; }
                    else if (!inl[d->u[0]]) { iv_part = d->u[1]; a = d->u[0]; }
                    else continue;
                } else if (d->op == M_ALUI && d->sub == A_ADD && d->imm >= 0) {
                    iv_part = d->u[0]; imm = d->imm;
                } else {
                    iv_part = cur_idx;
                }
            }
            if (iv_part != iv) {
                if (iv_part < nv && ndef[iv_part] == 1 && def[iv_part] &&
                    def[iv_part]->op == M_NORM && !def[iv_part]->sub && def[iv_part]->imm8 == 32) {
                    iv_part = def[iv_part]->u[0];
                    u32w = 1;
                }
                MInst *sd = iv_part < nv && ndef[iv_part] == 1 ? def[iv_part] : NULL;
                if (sd && sd->op == M_SHIFTI && sd->sub == SH_SHL && sd->u[0] == iv && sd->imm8 >= 1 && sd->imm8 <= 20) {
                    sh = sd->imm8;
                } else if (sd && sd->op == M_IMUL && (sd->u[0] == iv || sd->u[1] == iv)) {
                    u32 cv = sd->u[0] == iv ? sd->u[1] : sd->u[0];
                    if (cv < nv && ndef[cv] == 1 && def[cv] && def[cv]->op == M_MOVI &&
                        def[cv]->imm > 1 && def[cv]->imm <= (1LL << 20) && !(def[cv]->imm & (def[cv]->imm - 1))) {
                        u64 mval = (u64)def[cv]->imm;
                        while ((1ull << sh) < mval) sh++;
                    } else continue;
                } else if (iv_part != iv) {
                    continue;
                }
            }
            if ((u32w || sh) && imm > 0xFFFFFFFFLL) continue;
            u32 bound_v = t->u[1];
            u32 mcb = UINT32_MAX, mcp = 0;
            if (is_lin && t->tgt[1] < nb0 && in[t->tgt[1]]) {
                MBlock *nb = &N->b[t->tgt[1]];
                u32 p0 = 0;
                while (p0 < nb->n && nb->ins[p0].op == M_NOP) p0++;
                if (p0 < nb->n) {
                    MInst *mc = &nb->ins[p0];
                    if (mc->op == M_CLOAD && mc->pp == 1 && mc->l0 && mc->imm8 != 8 && !mc->w && !mc->sub && mc->aux == 32 &&
                        mc->u[1] == idx && (u32)mc->imm == t->u[1] && !inl[mc->u[mc->nu - 1]]) {
                        mcb = t->tgt[1]; mcp = p0;
                        bound_v = mc->u[mc->nu - 1];   // lenc = min(len, 2^32)
                    }
                }
            }
            cb[nc] = b; ca[nc] = a; ci[nc] = imm; cl[nc] = bound_v;
            cu32[nc] = u32w; cshift[nc] = sh; clin[nc] = is_lin ? 1 : 0;
            cl_blk[nc] = mcb; cl_pos[nc] = mcp;
            nc++;
        }
        // and tests whether a lane of a mask made outside is on (a uniform access in a
        // varying if): the copy runs when one is, so in it they are jumps on
        u32 *mb = arena_array(A, u32, nb0 + 1), *mm = arena_array(A, u32, nb0 + 1), nm = 0, nmask = 0;
        for (u32 b = 0; b < nb0; b++) {
            if (!in[b] || !N->b[b].n) continue;
            MInst *t = &N->b[b].ins[N->b[b].n - 1];
            if (t->op != M_BRMASK || t->sub != 0 || t->nu != 1 || inl[t->u[0]]) continue;
            mb[nm++] = b;
            bool seen = false;
            for (u32 k = 0; k < nmask && !seen; k++) seen = mm[k] == t->u[0];
            if (!seen) mm[nmask++] = t->u[0];
        }
        if (!nc && !nm) continue;
        u32 pre = UINT32_MAX, outside = 0;
        for (u32 q = N->pcount[h]; q < N->pcount[h + 1]; q++) if (!in[N->preds[q]]) { pre = N->preds[q]; outside++; }
        if (outside != 1 || N->b[pre].nsucc != 1 || !N->b[pre].n || N->b[pre].ins[N->b[pre].n - 1].op != M_JMP) continue;
        // the copy
        u32 *map = arena_array(A, u32, nb0 + 1);
        for (u32 b = 0; b < nb0; b++) map[b] = UINT32_MAX;
        for (u32 b = 0; b < nb0; b++) if (in[b]) map[b] = n2_block(N);
        for (u32 b = 0; b < nb0; b++) {
            if (!in[b]) continue;
            MBlock *S = &N->b[b], *D = &N->b[map[b]];
            D->ins = arena_array(A, MInst, S->n + 1);
            memcpy(D->ins, S->ins, sizeof(MInst) * S->n);
            D->n = D->cap = S->n;
            D->cold = S->cold;
            D->nsucc = S->nsucc;
            for (u32 k = 0; k < S->nsucc; k++) D->succ[k] = S->succ[k] < nb0 && map[S->succ[k]] != UINT32_MAX ? map[S->succ[k]] : S->succ[k];
            if (D->n) {
                MInst *t = &D->ins[D->n - 1];
                if (t->op == M_JMP || t->op == M_BR || t->op == M_BRMASK || t->op == M_BOUNDS_FAST)
                    for (u32 k = 0; k < 2; k++) if (t->tgt[k] < nb0 && map[t->tgt[k]] != UINT32_MAX) t->tgt[k] = map[t->tgt[k]];
            }
        }
        // values made in the loop and read only in it: their own names in the copy
        u8 *outside_use = arena_array(A, u8, nv + 1);
        for (u32 b = 0; b < nb0; b++) {
            if (in[b]) continue;
            for (u32 i = 0; i < N->b[b].n; i++) {
                u32 us[8];
                u32 nus = n2_uses(&N->b[b].ins[i], us);
                for (u32 k = 0; k < nus; k++) outside_use[us[k]] = 1;
                u32 ds[8];
                u32 nd = n2_defs(&N->b[b].ins[i], ds);
                for (u32 k = 0; k < nd; k++) outside_use[ds[k]] = 1;   // (made outside too: one name)
            }
        }
        u32 *rn = arena_array(A, u32, nv + 1);
        for (u32 b = 0; b < nb0; b++) {
            if (!in[b]) continue;
            MBlock *D = &N->b[map[b]];
            for (u32 i = 0; i < D->n; i++) {
                MInst *m = &D->ins[i];
                if (m->d && m->d < nv && !outside_use[m->d] && !rn[m->d]) rn[m->d] = n2_vreg(N, N->vclass[m->d]);
                if (m->d2 && m->d2 < nv && !outside_use[m->d2] && !rn[m->d2]) rn[m->d2] = n2_vreg(N, N->vclass[m->d2]);
                for (u32 k = 0; k < m->nt; k++) if (m->t[k] < nv && !rn[m->t[k]]) rn[m->t[k]] = n2_vreg(N, N->vclass[m->t[k]]);
            }
        }
        for (u32 b = 0; b < nb0; b++) {
            if (!in[b]) continue;
            MBlock *D = &N->b[map[b]];
            for (u32 i = 0; i < D->n; i++) {
                MInst *m = &D->ins[i];
                if (m->d && m->d < nv && rn[m->d]) m->d = rn[m->d];
                if (m->d2 && m->d2 < nv && rn[m->d2]) m->d2 = rn[m->d2];
                for (u32 k = 0; k < m->nt; k++) if (m->t[k] < nv && rn[m->t[k]]) m->t[k] = rn[m->t[k]];
                for (u32 k = 0; k < m->nu; k++) if (m->u[k] < nv && rn[m->u[k]]) m->u[k] = rn[m->u[k]];
                if (m->has_m) {
                    if (m->m.base < nv && rn[m->m.base]) m->m.base = rn[m->m.base];
                    if (m->m.index < nv && rn[m->m.index]) m->m.index = rn[m->m.index];
                }
            }
        }
        for (u32 c = 0; c < nc; c++) {   // in the copy, the checks are jumps on (and matched linear loads become plain vloads)
            MBlock *D = &N->b[map[cb[c]]];
            MInst *t = &D->ins[D->n - 1];
            u32 cont = t->tgt[1];
            memset(t, 0, sizeof *t);
            t->op = M_JMP; t->tgt[0] = cont;
            D->succ[0] = cont; D->nsucc = 1;
            if (cl_blk[c] != UINT32_MAX) {
                MInst *mc = &N->b[map[cl_blk[c]]].ins[cl_pos[c]];
                u32 base = mc->u[0], lidx = mc->u[1], dst = mc->d, node = mc->node;
                memset(mc, 0, sizeof *mc);
                mc->op = M_VLOAD; mc->d = dst; mc->has_m = 1;
                mc->m = (MMem){ base, lidx, 4, 0 };
                mc->node = node;
            }
        }
        for (u32 c = 0; c < nm; c++) {
            MBlock *D = &N->b[map[mb[c]]];
            MInst *t = &D->ins[D->n - 1];
            u32 on = t->tgt[0];
            memset(t, 0, sizeof *t);
            t->op = M_JMP; t->tgt[0] = on;
            D->succ[0] = on; D->nsucc = 1;
        }
        // Check if the entire loop is a no-op when mm[0] == 0 (single loop-invariant mask,
        // single exit, and on the mm[0] == 0 path no side effects / memory reads and every
        // live-out vreg stays equal to itself): skip directly to the exit when none(mm[0]).
        u32 skip_exit = UINT32_MAX;
        if (nmask == 1) {
            u32 M = mm[0], ex = UINT32_MAX;
            bool one_exit = true;
            for (u32 b = 0; b < nb0 && one_exit; b++) {
                if (!in[b]) continue;
                for (u32 k = 0; k < N->b[b].nsucc; k++) {
                    u32 s = N->b[b].succ[k];
                    if (s < nb0 && in[s]) continue;
                    if (ex == UINT32_MAX) ex = s;
                    else if (ex != s) one_exit = false;
                }
            }
            if (one_exit && ex != UINT32_MAX) {
                // BFS over blocks in L reachable from h when M == 0.
                u8 *r0 = arena_array(A, u8, nb0 + 1);
                u32 *rq = arena_array(A, u32, nb0 + 1), rqh = 0, rqt = 0;
                r0[h] = 1; rq[rqt++] = h;
                while (rqh < rqt) {
                    u32 b = rq[rqh++];
                    MBlock *B = &N->b[b];
                    if (!B->n) continue;
                    MInst *t = &B->ins[B->n - 1];
                    if (t->op == M_BRMASK && t->sub == 0 && t->nu == 1 && t->u[0] == M) {
                        u32 s = t->tgt[1];
                        if (s < nb0 && in[s] && !r0[s]) { r0[s] = 1; rq[rqt++] = s; }
                        continue;
                    }
                    for (u32 k = 0; k < B->nsucc; k++) {
                        u32 s = B->succ[k];
                        if (s < nb0 && in[s] && !r0[s]) { r0[s] = 1; rq[rqt++] = s; }
                    }
                }
                bool ok_skip = true;
                // No live-out value may be defined only in the M != 0 part of L.
                u8 *def_r0 = arena_array(A, u8, nv + 1);
                u8 *def_nonr0 = arena_array(A, u8, nv + 1);
                u32 *ndef_r0 = arena_array(A, u32, nv + 1);
                for (u32 b = 0; b < nb0 && ok_skip; b++) {
                    if (!in[b]) continue;
                    for (u32 i = 0; i < N->b[b].n; i++) {
                        MInst *mi = &N->b[b].ins[i];
                        if (mi->op == M_NOP) continue;
                        u32 ds[8]; u32 nd = n2_defs(mi, ds);
                        if (r0[b]) {
                            if (n2_sm_memwrite(mi) || mi->op == M_BOUNDS_FAST || mi->op == M_LOAD || mi->op == M_VLOAD ||
                                mi->op == M_SLOAD || mi->op == M_CLOAD || mi->op == M_GATHER || mi->op == M_VADDRS) {
                                ok_skip = false; break;
                            }
                            for (u32 k = 0; k < nd; k++) if (ds[k] < nv) { def_r0[ds[k]] = 1; ndef_r0[ds[k]]++; }
                        } else {
                            for (u32 k = 0; k < nd; k++) if (ds[k] < nv) def_nonr0[ds[k]] = 1;
                        }
                    }
                }
                for (u32 v = 0; v < nv && ok_skip; v++) if (outside_use[v] && def_nonr0[v] && !def_r0[v]) ok_skip = false;
                if (ok_skip) {
                    // Propagate zero0 (guaranteed 0 when M == 0) and same_as (guaranteed equal to pre-loop value).
                    u8 *z0 = arena_array(A, u8, nv + 1);
                    u32 *same = arena_array(A, u32, nv + 1);
                    for (u32 v = 0; v < nv; v++) same[v] = def_r0[v] ? 0 : v;
                    for (u32 v = 0; v < nv; v++) if (outside_use[v] && def_r0[v]) same[v] = v;   // assume invariant, verify every def!
                    z0[M] = 1;
                    for (u32 pass = 0; pass < 4; pass++) {
                        for (u32 b = 0; b < nb0; b++) {
                            if (!r0[b]) continue;
                            for (u32 i = 0; i < N->b[b].n; i++) {
                                MInst *mi = &N->b[b].ins[i];
                                if (mi->op == M_NOP || !mi->d || mi->d >= nv) continue;
                                if (ndef_r0[mi->d] == 1 && mi->op == M_VOP && !mi->has_m && !mi->aux && !mi->w && mi->map == VEX_0F && mi->nu == 2) {
                                    if (((mi->pp == VEX_66 && mi->opc == 0xDB) || (mi->pp == VEX_NP && mi->opc == 0x54)) &&
                                        ((mi->u[0] < nv && z0[mi->u[0]]) || (mi->u[1] < nv && z0[mi->u[1]]))) z0[mi->d] = 1;
                                    else if (((mi->pp == VEX_66 && mi->opc == 0xDF) || (mi->pp == VEX_NP && mi->opc == 0x55)) &&
                                             mi->u[1] < nv && z0[mi->u[1]]) z0[mi->d] = 1;
                                }
                                if (ndef_r0[mi->d] == 1 && !outside_use[mi->d]) {
                                    if (mi->op == M_VBLEND && mi->u[0] < nv && z0[mi->u[0]] && mi->u[2] < nv) same[mi->d] = same[mi->u[2]];
                                    else if ((mi->op == M_VMOV || mi->op == M_MOV) && mi->u[0] < nv) same[mi->d] = same[mi->u[0]];
                                }
                            }
                        }
                    }
                    // Verify every def in r0 of every live-out value v preserves v (same_as == v).
                    for (u32 b = 0; b < nb0 && ok_skip; b++) {
                        if (!r0[b]) continue;
                        for (u32 i = 0; i < N->b[b].n && ok_skip; i++) {
                            MInst *mi = &N->b[b].ins[i];
                            if (mi->op == M_NOP) continue;
                            u32 ds[8]; u32 nd = n2_defs(mi, ds);
                            for (u32 k = 0; k < nd; k++) {
                                u32 v = ds[k];
                                if (v >= nv || !outside_use[v]) continue;
                                u32 s = 0;
                                if (mi->op == M_VBLEND && mi->u[0] < nv && z0[mi->u[0]] && mi->u[2] < nv) s = same[mi->u[2]];
                                else if ((mi->op == M_VMOV || mi->op == M_MOV) && mi->u[0] < nv) s = same[mi->u[0]];
                                if (s != v) { ok_skip = false; break; }
                            }
                        }
                    }
                    if (ok_skip) skip_exit = ex;
                }
            }
        }

        // before the loop: if skip_exit, branch directly to exit when none(mm[0]);
        // then check n + a <= length (and any remaining masks) for the versioned copy.
        u32 check_b = pre;
        u32 p_node = N->b[pre].ins[N->b[pre].n - 1].node;
        if (skip_exit != UINT32_MAX) {
            if (!nc) {
                MBlock *P = &N->b[pre];
                MInst *t = &P->ins[P->n - 1];
                memset(t, 0, sizeof *t);
                t->op = M_BRMASK; t->u[0] = mm[0]; t->nu = 1; t->sub = 0;
                t->tgt[0] = map[h]; t->tgt[1] = skip_exit; t->node = p_node;
                P->succ[0] = map[h]; P->succ[1] = skip_exit; P->nsucc = 2;
                u32 *order = arena_array(A, u32, N->norder + nb0 + 1), o = 0;
                for (u32 oi = 0; oi < N->norder; oi++) {
                    order[o++] = N->order[oi];
                    if (N->order[oi] == pre) for (u32 k = 0; k < N->norder; k++) { u32 b = N->order[k]; if (b < nb0 && in[b] && !N->b[b].cold) order[o++] = map[b]; }
                }
                for (u32 k = 0; k < N->norder; k++) { u32 b = N->order[k]; if (b < nb0 && in[b] && N->b[b].cold) order[o++] = map[b]; }
                N->order = order; N->norder = o;
                changed = true;
                break;
            }
            check_b = n2_block(N);
            MBlock *P = &N->b[pre];
            MInst *t = &P->ins[P->n - 1];
            memset(t, 0, sizeof *t);
            t->op = M_BRMASK; t->u[0] = mm[0]; t->nu = 1; t->sub = 0;
            t->tgt[0] = check_b; t->tgt[1] = skip_exit; t->node = p_node;
            P->succ[0] = check_b; P->succ[1] = skip_exit; P->nsucc = 2;
            nmask = 0;   // mm[0] is already known non-zero in check_b
        }
        MBlock *P = &N->b[check_b];
        u32 at = check_b == pre ? P->n - 1 : 0;
        MInst *ins = arena_array(A, MInst, at + 20 * nc + 2 * nmask + 4);
        if (at) memcpy(ins, P->ins, sizeof(MInst) * at);
        u32 all = 0;
        for (u32 k = 0; k < nmask; k++) {   // a lane on: 0 or -1
            u32 any = n2_vreg(N, RC_GP);
            MInst *m = &ins[at++]; memset(m, 0, sizeof *m);
            m->op = M_MASKANY; m->d = any; m->u[0] = mm[k]; m->nu = 1; m->sub = 0;
            if (!all) { all = any; continue; }
            u32 t2 = n2_vreg(N, RC_GP);
            m = &ins[at++]; memset(m, 0, sizeof *m);
            m->op = M_ALU; m->d = t2; m->u[0] = all; m->u[1] = any; m->nu = 2; m->sub = A_AND;
            all = t2;
        }
        #define VL_AND(cond_) do { \
            if (!all) all = (cond_); \
            else { \
                u32 t2_ = n2_vreg(N, RC_GP); \
                MInst *ma_ = &ins[at++]; memset(ma_, 0, sizeof *ma_); \
                ma_->op = M_ALU; ma_->d = t2_; ma_->u[0] = all; ma_->u[1] = (cond_); ma_->nu = 2; ma_->sub = A_AND; \
                all = t2_; \
            } \
        } while (0)
        for (u32 c = 0; c < nc; c++) {
            if (!cu32[c] && !cshift[c] && !clin[c]) {
                u32 sum = n, ok;
                if (ca[c] || ci[c]) {
                    sum = n2_vreg(N, RC_GP);
                    MInst *m = &ins[at++];
                    memset(m, 0, sizeof *m);
                    if (ca[c]) { m->op = M_ALU; m->d = sum; m->u[0] = n; m->u[1] = ca[c]; m->nu = 2; m->sub = A_ADD; }
                    else { m->op = M_ALUI; m->d = sum; m->u[0] = n; m->nu = 1; m->sub = A_ADD; m->imm = ci[c]; }
                    u32 nw = n2_vreg(N, RC_GP);   // no wrap: sum >= n
                    m = &ins[at++]; memset(m, 0, sizeof *m);
                    m->op = M_SETCC; m->d = nw; m->u[0] = sum; m->u[1] = n; m->nu = 2; m->sub = CC_AE;
                    VL_AND(nw);
                }
                ok = n2_vreg(N, RC_GP);
                MInst *m = &ins[at++]; memset(m, 0, sizeof *m);
                m->op = M_SETCC; m->d = ok; m->u[0] = sum; m->u[1] = cl[c]; m->nu = 2; m->sub = CC_BE;
                VL_AND(ok);
                continue;
            }
            // 32-bit / shifted / linear lane-0 guard:
            // n > 0 && (n - 1) <= (0xFFFFFFFF >> sh) && a <= 0xFFFFFFFF && ((n - 1) << sh) + a + pad < min(len, 2^32).
            u32 cz = n2_vreg(N, RC_GP), npos = n2_vreg(N, RC_GP), nm1 = n2_vreg(N, RC_GP);
            MInst *m = &ins[at++]; memset(m, 0, sizeof *m);
            m->op = M_MOVI; m->d = cz; m->imm = 0;
            m = &ins[at++]; memset(m, 0, sizeof *m);
            m->op = M_SETCC; m->d = npos; m->u[0] = n; m->u[1] = cz; m->nu = 2; m->sub = CC_A;
            VL_AND(npos);
            m = &ins[at++]; memset(m, 0, sizeof *m);
            m->op = M_ALUI; m->d = nm1; m->u[0] = n; m->nu = 1; m->sub = A_SUB; m->imm = 1;
            u32 slim = n2_vreg(N, RC_GP), sok = n2_vreg(N, RC_GP);
            m = &ins[at++]; memset(m, 0, sizeof *m);
            m->op = M_MOVI; m->d = slim; m->imm = (i64)(0xFFFFFFFFull >> cshift[c]);
            m = &ins[at++]; memset(m, 0, sizeof *m);
            m->op = M_SETCC; m->d = sok; m->u[0] = nm1; m->u[1] = slim; m->nu = 2; m->sub = CC_BE;
            VL_AND(sok);
            u32 top = nm1;
            if (cshift[c]) {
                top = n2_vreg(N, RC_GP);
                m = &ins[at++]; memset(m, 0, sizeof *m);
                m->op = M_SHIFTI; m->d = top; m->u[0] = nm1; m->nu = 1; m->sub = SH_SHL; m->imm8 = cshift[c];
            }
            u32 hi = top;
            if (ca[c]) {
                u32 u32m = n2_vreg(N, RC_GP), aok = n2_vreg(N, RC_GP);
                m = &ins[at++]; memset(m, 0, sizeof *m);
                m->op = M_MOVI; m->d = u32m; m->imm = (i64)0xFFFFFFFFull;
                m = &ins[at++]; memset(m, 0, sizeof *m);
                m->op = M_SETCC; m->d = aok; m->u[0] = ca[c]; m->u[1] = u32m; m->nu = 2; m->sub = CC_BE;
                VL_AND(aok);
                hi = n2_vreg(N, RC_GP);
                m = &ins[at++]; memset(m, 0, sizeof *m);
                m->op = M_ALU; m->d = hi; m->u[0] = top; m->u[1] = ca[c]; m->nu = 2; m->sub = A_ADD;
            } else if (ci[c]) {
                hi = n2_vreg(N, RC_GP);
                m = &ins[at++]; memset(m, 0, sizeof *m);
                m->op = M_ALUI; m->d = hi; m->u[0] = top; m->nu = 1; m->sub = A_ADD; m->imm = ci[c];
            }
            if (clin[c]) {
                u32 hi2 = n2_vreg(N, RC_GP);
                m = &ins[at++]; memset(m, 0, sizeof *m);
                m->op = M_ALUI; m->d = hi2; m->u[0] = hi; m->nu = 1; m->sub = A_ADD; m->imm = NL - 1;
                hi = hi2;
            }
            u32 bnd = cl[c];
            if (cl_blk[c] == UINT32_MAX) {
                u32 lim32 = n2_vreg(N, RC_GP), bnd2 = n2_vreg(N, RC_GP);
                m = &ins[at++]; memset(m, 0, sizeof *m);
                m->op = M_MOVI; m->d = lim32; m->imm = (i64)0x100000000ull;
                m = &ins[at++]; memset(m, 0, sizeof *m);
                m->op = M_MINMAXI; m->d = bnd2; m->u[0] = bnd; m->u[1] = lim32; m->nu = 2;   // unsigned min
                bnd = bnd2;
            }
            u32 ok = n2_vreg(N, RC_GP);
            m = &ins[at++]; memset(m, 0, sizeof *m);
            m->op = M_SETCC; m->d = ok; m->u[0] = hi; m->u[1] = bnd; m->nu = 2; m->sub = CC_B;
            VL_AND(ok);
        }
        #undef VL_AND
        MInst *br = &ins[at++];
        memset(br, 0, sizeof *br);
        br->op = M_BR; br->u[0] = all; br->nu = 1; br->tgt[0] = map[h]; br->tgt[1] = h; br->node = p_node;
        P = &N->b[check_b];
        P->ins = ins; P->n = at; P->cap = at; P->cold = N->b[pre].cold;
        P->succ[0] = map[h]; P->succ[1] = h; P->nsucc = 2;
        // layout: check_b (if split) and the copy right after pre, its cold blocks last
        u32 *order = arena_array(A, u32, N->norder + nb0 + 2), o = 0;
        for (u32 oi = 0; oi < N->norder; oi++) {
            order[o++] = N->order[oi];
            if (N->order[oi] == pre) {
                if (check_b != pre) order[o++] = check_b;
                for (u32 k = 0; k < N->norder; k++) { u32 b = N->order[k]; if (b < nb0 && in[b] && !N->b[b].cold) order[o++] = map[b]; }
            }
        }
        for (u32 k = 0; k < N->norder; k++) { u32 b = N->order[k]; if (b < nb0 && in[b] && N->b[b].cold) order[o++] = map[b]; }
        N->order = order;
        N->norder = o;
        changed = true;
        break;   // (one loop a pass: the lists are stale now)
    }
    if (changed) { u32 *rpo; n2_doms(N, &rpo); }
}

// Kernels: what the gang loop computes, in a block every gang runs (one that
// dominates the latch), from values made before it (pure, not a load) is made
// once, in the entry block, again and again until nothing more moves. Not
// from code only some gangs run: its values would hold registers all along.
static void n2_hoist(N2 *N) {
    if (!N->kernel) return;
    Arena *A = N->G->arena;
    u32 nv = N->nvreg;
    u32 *ndef = arena_array(A, u32, nv + 1);
    u8 *inv = arena_array(A, u8, nv + 1);
    for (u32 b = 0; b < N->nb; b++) {
        for (u32 i = 0; i < N->b[b].n; i++) {
            u32 ds[8];
            u32 nd = n2_defs(&N->b[b].ins[i], ds);
            for (u32 k = 0; k < nd; k++) ndef[ds[k]]++;
        }
    }
    MBlock *e = &N->b[N->entry_b];
    for (u32 i = 0; i < e->n; i++) if (e->ins[i].d && ndef[e->ins[i].d] == 1) inv[e->ins[i].d] = 1;
    inv[VR_RSP] = 1;
    u8 *every = arena_array(A, u8, N->nb + 1);   // the blocks every gang runs
    for (u32 b = N->latch, hops = 0; b != UINT32_MAX && hops <= N->nb; b = N->idom[b], hops++) {
        every[b] = 1;
        if (b == N->entry_b || N->idom[b] == b) break;
    }
    u32 cap = 64, nm = 0;
    MInst *moved = arena_array(A, MInst, cap);
    for (bool changed = true; changed;) {
        changed = false;
        for (u32 oi = 0; oi < N->norder; oi++) {
            u32 b = N->order[oi];
            if (b == N->entry_b || !every[b]) continue;
            for (u32 i = 0; i < N->b[b].n; i++) {
                MInst *mi = &N->b[b].ins[i];
                if (!n2_lvn_ok(mi) || ndef[mi->d] != 1) continue;
                u32 us[8];
                u32 nu = n2_uses(mi, us);
                bool all = true;
                for (u32 k = 0; k < nu && all; k++) all = us[k] < nv && inv[us[k]];
                if (!all) continue;
                if (nm == cap) { MInst *nmv = arena_array(A, MInst, cap * 2); memcpy(nmv, moved, sizeof(MInst) * nm); moved = nmv; cap *= 2; }
                moved[nm++] = *mi;
                inv[mi->d] = 1;
                mi->op = M_NOP;
                mi->nu = 0; mi->nt = 0; mi->has_m = 0; mi->d = mi->d2 = 0;
                changed = true;
            }
        }
    }
    if (!nm) return;
    // into the entry block, before its jump to the loop
    MInst *ins = arena_array(A, MInst, e->n + nm + 1);
    u32 n = 0;
    for (u32 i = 0; i + 1 < e->n; i++) ins[n++] = e->ins[i];
    for (u32 k = 0; k < nm; k++) ins[n++] = moved[k];
    if (e->n) ins[n++] = e->ins[e->n - 1];
    e->ins = ins;
    e->n = n;
    e->cap = n;
}

// Chains of one bitwise operation (and, or, xor: exactly associative) are
// rebuilt so the operand ready last is combined last: in Mandelbrot's loop,
// mask & (n < 256 & |z|^2 < 4) becomes (mask & n < 256) & |z|^2 < 4, one
// operation less after the float compare that ends the loop's critical path.
// Ready times are estimates within a block (float arithmetic and compares 3,
// division 13, loads 5, the rest 1; values from other blocks at 0).
// Vector mask and arithmetic peepholes (linear time):
// - vblend(m, x, x) -> x
// - vpand(a, vpxor(x, -1)) -> vpandn(x, a)
// - vpor(m & c, ~c & m) -> m
// - nested disjoint blends: blend(~c & m, f(v1), v1) where v1 = blend(c & m, x, base)
//   bypasses v1 -> base in f's single-use pure lane-wise chain, then collapses to
//   blend(m, blend(c, x, y), base)
// - blend(m, s + 1, s) -> vpsubd(s, m) (and s - 1 -> vpaddd(s, m)) for canonical 0/-1 masks
// - blend((x & (1 << k)) == 0, yes, no) -> blend(x << (31 - k), no, yes) (sign bit)
// - vpmulld by 0, 1, powers of 2, 3, 5, 9 -> const / mov / shift / adds
static bool n2_vp_is_vop(MInst *m, int map, int pp, u8 opc) {
    return m && m->op == M_VOP && !m->has_m && !m->aux && !m->w && !m->has_imm8 &&
           m->map == map && m->pp == pp && m->opc == opc && m->nu == 2;
}

static bool n2_vp_const32(MInst **def, u32 *ndef, u32 nv, u32 v, u32 *out) {
    if (v >= nv || ndef[v] != 1 || def[v]->op != M_VCONST || def[v]->w) return false;
    *out = (u32)def[v]->imm;
    return true;
}

static bool n2_vp_is_not(MInst **def, u32 *ndef, u32 nv, u32 v, u32 *x) {
    if (v >= nv || ndef[v] != 1) return false;
    MInst *d = def[v];
    if (!n2_vp_is_vop(d, VEX_0F, VEX_66, 0xEF)) return false;
    u32 c;
    if (n2_vp_const32(def, ndef, nv, d->u[1], &c) && c == 0xFFFFFFFFu && d->u[0] < nv && ndef[d->u[0]] == 1) { *x = d->u[0]; return true; }
    if (n2_vp_const32(def, ndef, nv, d->u[0], &c) && c == 0xFFFFFFFFu && d->u[1] < nv && ndef[d->u[1]] == 1) { *x = d->u[1]; return true; }
    return false;
}

static bool n2_vp_match_pair(MInst **def, u32 *ndef, u32 nv, u32 a, u32 b, u32 *m_out, u32 *c_out, bool *a_pos) {
    if (a >= nv || b >= nv || ndef[a] != 1 || ndef[b] != 1) return false;
    MInst *da = def[a], *db = def[b];
    if (n2_vp_is_vop(da, VEX_0F, VEX_66, 0xDB) && n2_vp_is_vop(db, VEX_0F, VEX_66, 0xDF)) {
        u32 c = db->u[0], m = db->u[1];
        if ((da->u[0] == m && da->u[1] == c) || (da->u[0] == c && da->u[1] == m)) {
            *m_out = m; *c_out = c; *a_pos = true; return true;
        }
    }
    if (n2_vp_is_vop(db, VEX_0F, VEX_66, 0xDB) && n2_vp_is_vop(da, VEX_0F, VEX_66, 0xDF)) {
        u32 c = da->u[0], m = da->u[1];
        if ((db->u[0] == m && db->u[1] == c) || (db->u[0] == c && db->u[1] == m)) {
            *m_out = m; *c_out = c; *a_pos = false; return true;
        }
    }
    return false;
}

static bool n2_vp_lanewise(MInst *m) {
    if (m->op == M_VSHIFTI || m->op == M_VMOV || m->op == M_VBLEND) return !m->has_m && !m->nt;
    if (m->op == M_FMA) return !m->has_m && !m->sub && !m->w && !m->nt;
    if (m->op != M_VOP || m->has_m || m->w || m->nt) return false;
    if (m->map == VEX_0F && m->pp == VEX_NP) {
        switch (m->opc) {
        case 0x51: case 0x54: case 0x55: case 0x56: case 0x57: case 0x58: case 0x59: case 0x5C: case 0x5D: case 0x5E: case 0x5F: case 0xC2: return true;
        default: return false;
        }
    }
    if (m->map == VEX_0F && m->pp == VEX_66) {
        switch (m->opc) {
        case 0x66: case 0x76: case 0xDB: case 0xDF: case 0xEB: case 0xEF: case 0xFA: case 0xFE: return true;
        default: return false;
        }
    }
    if (m->map == VEX_0F38 && m->pp == VEX_66) {
        switch (m->opc) {
        case 0x38: case 0x39: case 0x3A: case 0x3B: case 0x3C: case 0x3D: case 0x3E: case 0x3F: case 0x40: case 0x45: case 0x46: case 0x47: return true;
        default: return false;
        }
    }
    return false;
}

static u32 n2_vp_ren_find(u32 *ren, u32 nv, u32 v) {
    while (v < nv && ren[v] != v) {
        u32 nx = ren[v];
        if (nx < nv) ren[v] = ren[nx];
        v = nx;
    }
    return v;
}

static void n2_dce(N2 *N);

// Compute canonical 0/-1 vector mask proof across the function in O(N) time.
static u8 *n2_canon_masks(N2 *N) {
    Arena *A = N->G->arena;
    u32 nv = N->nvreg, nb = N->nb;
    u8 *is_mask = arena_array(A, u8, nv + 1);
    u32 *ecnt = arena_array(A, u32, nv + 1);
    u32 *ndef = arena_array(A, u32, nv + 1);
    for (u32 v = 0; v < nv; v++) if (N->vclass[v] == RC_Y) is_mask[v] = 1;
    for (u32 b = 0; b < nb; b++) for (u32 i = 0; i < N->b[b].n; i++) {
        MInst *m = &N->b[b].ins[i];
        if (m->op == M_NOP) continue;
        if (m->d2 && m->d2 < nv) { ndef[m->d2]++; is_mask[m->d2] = 0; }
        for (u32 k = 0; k < m->nt; k++) if (m->t[k] < nv) { ndef[m->t[k]]++; is_mask[m->t[k]] = 0; }
        if (!m->d || m->d >= nv) continue;
        ndef[m->d]++;
        if (N->vclass[m->d] != RC_Y) continue;
        if (m->d == N->entry_mask) continue;
        bool ok = false;
        if (m->op == M_VCONST && !m->w && ((u32)m->imm == 0u || (u32)m->imm == 0xFFFFFFFFu)) ok = true;
        else if (m->op == M_VCMPWIDE) ok = true;
        else if (m->op == M_VOP && !m->has_m && !m->aux && !m->w && m->map == VEX_0F) {
            if ((m->pp == VEX_66 && (m->opc == 0x76 || m->opc == 0x66)) || (m->pp == VEX_NP && m->opc == 0xC2)) ok = true;
            else if ((m->pp == VEX_66 && (m->opc == 0xDB || m->opc == 0xDF || m->opc == 0xEB || m->opc == 0xEF)) ||
                     (m->pp == VEX_NP && (m->opc == 0x54 || m->opc == 0x55 || m->opc == 0x56 || m->opc == 0x57))) {
                ok = true;
                if (m->u[0] < nv) ecnt[m->u[0]]++;
                if (m->u[1] < nv) ecnt[m->u[1]]++;
            }
        } else if (m->op == M_VMOV && m->nu == 1) {
            ok = true;
            if (m->u[0] < nv) ecnt[m->u[0]]++;
        } else if (m->op == M_VBLEND) {
            ok = true;
            if (m->u[1] < nv) ecnt[m->u[1]]++;
            if (m->u[2] < nv) ecnt[m->u[2]]++;
        }
        if (!ok) is_mask[m->d] = 0;
    }
    for (u32 v = 0; v < nv; v++) if (!ndef[v] && v != N->entry_mask) is_mask[v] = 0;
    u32 *eoff = arena_array(A, u32, nv + 2);
    for (u32 v = 0; v < nv; v++) eoff[v + 1] = eoff[v] + ecnt[v];
    u32 *eto = arena_array(A, u32, eoff[nv] + 1);
    u32 *ecur = arena_array(A, u32, nv + 1);
    memcpy(ecur, eoff, sizeof(u32) * (nv + 1));
    for (u32 b = 0; b < nb; b++) for (u32 i = 0; i < N->b[b].n; i++) {
        MInst *m = &N->b[b].ins[i];
        if (m->op == M_NOP || !m->d || m->d >= nv || N->vclass[m->d] != RC_Y || m->d == N->entry_mask) continue;
        if (m->op == M_VOP && !m->has_m && !m->aux && !m->w && m->map == VEX_0F &&
            ((m->pp == VEX_66 && (m->opc == 0xDB || m->opc == 0xDF || m->opc == 0xEB || m->opc == 0xEF)) ||
             (m->pp == VEX_NP && (m->opc == 0x54 || m->opc == 0x55 || m->opc == 0x56 || m->opc == 0x57)))) {
            if (m->u[0] < nv) eto[ecur[m->u[0]]++] = m->d;
            if (m->u[1] < nv) eto[ecur[m->u[1]]++] = m->d;
        } else if (m->op == M_VMOV && m->nu == 1) {
            if (m->u[0] < nv) eto[ecur[m->u[0]]++] = m->d;
        } else if (m->op == M_VBLEND) {
            if (m->u[1] < nv) eto[ecur[m->u[1]]++] = m->d;
            if (m->u[2] < nv) eto[ecur[m->u[2]]++] = m->d;
        }
    }
    u32 *que = arena_array(A, u32, nv + 1), qh = 0, qt = 0;
    for (u32 v = 0; v < nv; v++) if (!is_mask[v]) que[qt++] = v;
    while (qh < qt) {
        u32 v = que[qh++];
        for (u32 e = eoff[v]; e < eoff[v + 1]; e++) {
            u32 to = eto[e];
            if (is_mask[to]) { is_mask[to] = 0; que[qt++] = to; }
        }
    }
    return is_mask;
}

// For 2-block varying while loops (H -> B -> H) with a monotonically shrinking
// canonical loop mask M_phi (M_next = M_phi & ...; M_phi' = M_next):
//  1) Scalarize a monotonic loop counter guard (n < C where n starts at constant c0
//     and updates only via vpsubd(n, M_next)) into a scalar countdown at B's latch.
//  2) Drop M_VBLEND(M_next, new_x, x) for loop-carried vector phis dead at exit
//     whose uses inside (H, B) are pure lane-wise ops masked by M_phi/M_next.
static u32 n2_slc_follow_blk(MBlock *Blk, u32 v) {
    for (u32 hop = 0; hop < 8; hop++) {
        MInst *last = NULL;
        for (u32 i = Blk->n; i-- > 0;) {
            MInst *m = &Blk->ins[i];
            if (m->op == M_NOP) continue;
            if (m->d == v || m->d2 == v) { last = m; break; }
        }
        if (!last || last->op != M_VMOV || last->nu != 1) break;
        v = last->u[0];
    }
    return v;
}

static bool n2_slc_const_in_pred(N2 *N, MInst **sdef, u32 *ndef, u32 nv, u32 pb, u32 v, u32 *out) {
    v = n2_slc_follow_blk(&N->b[pb], v);
    for (u32 hop = 0; hop < 8 && v < nv && ndef[v] == 1 && sdef[v]; hop++) {
        MInst *d = sdef[v];
        if (d->op == M_VCONST && !d->w) { *out = (u32)d->imm; return true; }
        if (d->op == M_VMOV && d->nu == 1) { v = d->u[0]; continue; }
        break;
    }
    return false;
}

static void n2_scalar_loop_cnt(N2 *N) {
    Arena *A = N->G->arena;
    u32 nb = N->nb, nv = N->nvreg;
    bool has_brmask = false;
    for (u32 b = 0; b < nb && !has_brmask; b++)
        if (N->b[b].n && N->b[b].ins[N->b[b].n - 1].op == M_BRMASK) has_brmask = true;
    if (!has_brmask) return;

    // Precompute CSR predecessors, def/use counts, and up-to-2 use blocks per vreg in O(N).
    u32 *pcnt = arena_array(A, u32, nb + 2);
    for (u32 b = 0; b < nb; b++) for (u32 k = 0; k < N->b[b].nsucc; k++) if (N->b[b].succ[k] < nb) pcnt[N->b[b].succ[k] + 1]++;
    for (u32 b = 0; b < nb; b++) pcnt[b + 1] += pcnt[b];
    u32 *preds = arena_array(A, u32, pcnt[nb] + 1), *pfill = arena_array(A, u32, nb + 1);
    for (u32 b = 0; b < nb; b++) for (u32 k = 0; k < N->b[b].nsucc; k++) {
        u32 s = N->b[b].succ[k];
        if (s < nb) preds[pcnt[s] + pfill[s]++] = b;
    }
    const u32 UB_NONE = UINT32_MAX - 1, UB_MANY = UINT32_MAX;
    u32 *ub0 = arena_array(A, u32, nv + 1), *ub1 = arena_array(A, u32, nv + 1);
    u32 *nuse = arena_array(A, u32, nv + 1), *ndef = arena_array(A, u32, nv + 1);
    MInst **sdef = arena_array(A, MInst *, nv + 1);
    for (u32 v = 0; v <= nv; v++) { ub0[v] = UB_NONE; ub1[v] = UB_NONE; }
    for (u32 b = 0; b < nb; b++) for (u32 i = 0; i < N->b[b].n; i++) {
        MInst *m = &N->b[b].ins[i];
        if (m->op == M_NOP) continue;
        u32 us[8], ds[8];
        u32 nu = n2_uses(m, us), nd = n2_defs(m, ds);
        for (u32 k = 0; k < nu; k++) {
            u32 v = us[k];
            if (v >= nv) continue;
            nuse[v]++;
            if (ub0[v] == UB_NONE) ub0[v] = b;
            else if (ub0[v] != b && ub1[v] != b) {
                if (ub1[v] == UB_NONE) ub1[v] = b;
                else ub0[v] = UB_MANY;
            }
        }
        for (u32 k = 0; k < nd; k++) if (ds[k] < nv) { ndef[ds[k]]++; sdef[ds[k]] = m; }
    }
    u8 *is_mask = n2_canon_masks(N);

    // Scratch stamp arrays (zero O(nv) resets per loop).
    u32 *hs = arena_array(A, u32, nv + 1), *bs = arena_array(A, u32, nv + 1);
    MInst **hd = arena_array(A, MInst *, nv + 1), **bd = arena_array(A, MInst *, nv + 1);
    u32 *hcnt = arena_array(A, u32, nv + 1), *bcnt = arena_array(A, u32, nv + 1);
    u32 *taint = arena_array(A, u32, nv + 1), *in_S = arena_array(A, u32, nv + 1), *is_cbl = arena_array(A, u32, nv + 1);
    u32 *eq_M = arena_array(A, u32, nv + 1);
    u32 stamp = 0;
    bool changed = false;

    for (u32 H = 0; H < nb; H++) {
        MBlock *HB = &N->b[H];
        if (!HB->n) continue;
        MInst *br = &HB->ins[HB->n - 1];
        if (br->op != M_BRMASK || br->sub != 0 || br->nu != 1) continue;
        u32 M_next = br->u[0], B = br->tgt[0], Exit = br->tgt[1];
        if (M_next >= nv || !is_mask[M_next] || B >= nb || Exit >= nb || B == H || Exit == H || Exit == B) continue;
        MBlock *BB = &N->b[B];
        if (!BB->n || BB->nsucc != 1 || BB->succ[0] != H || BB->ins[BB->n - 1].op != M_JMP) continue;
        if (pcnt[B + 1] - pcnt[B] != 1 || preds[pcnt[B]] != H) continue;
        // Collect pre-loop predecessors of H (all must end with M_JMP H).
        u32 pre_list[32], npre = 0;
        bool pre_ok = true;
        for (u32 q = pcnt[H]; q < pcnt[H + 1]; q++) {
            u32 P = preds[q];
            if (P == B) continue;
            MBlock *PB = &N->b[P];
            if (npre >= 32 || !PB->n || PB->nsucc != 1 || PB->ins[PB->n - 1].op != M_JMP || PB->ins[PB->n - 1].tgt[0] != H) {
                pre_ok = false; break;
            }
            pre_list[npre++] = P;
        }
        if (!pre_ok || !npre) continue;

        stamp++;
        for (u32 i = 0; i < HB->n; i++) {
            MInst *m = &HB->ins[i];
            if (m->op == M_NOP) continue;
            u32 ds[8]; u32 nd = n2_defs(m, ds);
            for (u32 k = 0; k < nd; k++) if (ds[k] < nv) {
                if (hs[ds[k]] != stamp) { hs[ds[k]] = stamp; hcnt[ds[k]] = 0; }
                hcnt[ds[k]]++; hd[ds[k]] = m;
            }
        }
        for (u32 i = 0; i < BB->n; i++) {
            MInst *m = &BB->ins[i];
            if (m->op == M_NOP) continue;
            u32 ds[8]; u32 nd = n2_defs(m, ds);
            for (u32 k = 0; k < nd; k++) if (ds[k] < nv) {
                if (bs[ds[k]] != stamp) { bs[ds[k]] = stamp; bcnt[ds[k]] = 0; }
                bcnt[ds[k]]++; bd[ds[k]] = m;
            }
        }
        // Walk vpand tree rooted at M_next in H to find M_phi and leaves.
        u32 leaves[16], nleaf = 0;
        MInst *leaf_par[16];
        u8 leaf_side[16];
        {
            u32 wv[16], wn = 0;
            MInst *wp[16]; u8 ws[16];
            wv[wn] = M_next; wp[wn] = NULL; ws[wn] = 0; wn++;
            while (wn && nleaf < 16) {
                u32 v = wv[--wn]; MInst *par = wp[wn]; u8 side = ws[wn];
                if (v < nv && hs[v] == stamp && hcnt[v] == 1 && n2_vp_is_vop(hd[v], VEX_0F, VEX_66, 0xDB) && wn + 2 <= 16) {
                    MInst *andm = hd[v];
                    wv[wn] = andm->u[0]; wp[wn] = andm; ws[wn] = 0; wn++;
                    wv[wn] = andm->u[1]; wp[wn] = andm; ws[wn] = 1; wn++;
                } else if (v < nv && hs[v] == stamp && hcnt[v] == 1 && n2_vp_is_vop(hd[v], VEX_0F, VEX_66, 0xDF) && wn + 1 <= 16) {
                    // vpandn(a, b) = ~a & b: only b (u[1]) is a positive supermask.
                    wv[wn] = hd[v]->u[1]; wp[wn] = NULL; ws[wn] = 1; wn++;
                } else {
                    leaves[nleaf] = v; leaf_par[nleaf] = par; leaf_side[nleaf] = side; nleaf++;
                }
            }
        }
        u32 M_phi = 0;
        for (u32 k = 0; k < nleaf; k++) {
            u32 v = leaves[k];
            if (v >= nv || !is_mask[v] || hs[v] == stamp || bs[v] != stamp || bcnt[v] != 1) continue;
            if (n2_slc_follow_blk(BB, v) == M_next) { M_phi = v; break; }
        }
        if (!M_phi) continue;

        #define ONLY_HB(v_) ((ub0[(v_)] == UB_NONE || ub0[(v_)] == H || ub0[(v_)] == B) && (ub1[(v_)] == UB_NONE || ub1[(v_)] == H || ub1[(v_)] == B))

        // 1) Monotonic counter scalarization (n < C).
        bool h_pure_local = true;
        for (u32 i = 0; i + 1 < HB->n && h_pure_local; i++) {
            MInst *m = &HB->ins[i];
            if (m->op == M_NOP) continue;
            switch (m->op) {
            case M_VOP: case M_FMA: case M_VMINMAX: case M_VSHIFTI: case M_VBLEND: case M_VMOV: case M_VCONST: case M_VBCAST:
                if (m->has_m) h_pure_local = false;
                break;
            default:
                h_pure_local = false; break;
            }
            if (!h_pure_local) break;
            u32 ds[8]; u32 nd = n2_defs(m, ds);
            for (u32 k = 0; k < nd; k++) if (ds[k] >= nv || !ONLY_HB(ds[k])) { h_pure_local = false; break; }
        }
        if (h_pure_local) {
            for (u32 k = 0; k < nleaf; k++) {
                u32 lv = leaves[k];
                MInst *par = leaf_par[k];
                if (!par || lv == M_phi || lv >= nv || nuse[lv] != 1 || hs[lv] != stamp || hcnt[lv] != 1) continue;
                MInst *cm = hd[lv];
                if (!n2_vp_is_vop(cm, VEX_0F, VEX_66, 0x66)) continue;   // vpcmpgtd
                u32 n_phi = 0, C = 0;
                bool is_signed = false, matched = false;
                u32 c_hi = 0;
                if (n2_vp_const32(sdef, ndef, nv, cm->u[0], &c_hi)) {
                    u32 rhs = cm->u[1];
                    if (rhs < nv && hs[rhs] == stamp && hcnt[rhs] == 1 && n2_vp_is_vop(hd[rhs], VEX_0F, VEX_66, 0xEF)) {
                        MInst *xm = hd[rhs];
                        u32 s0 = 0, s1 = 0;
                        if (n2_vp_const32(sdef, ndef, nv, xm->u[1], &s1) && s1 == 0x80000000u) {
                            n_phi = xm->u[0]; C = c_hi ^ 0x80000000u; is_signed = false; matched = true;
                        } else if (n2_vp_const32(sdef, ndef, nv, xm->u[0], &s0) && s0 == 0x80000000u) {
                            n_phi = xm->u[1]; C = c_hi ^ 0x80000000u; is_signed = false; matched = true;
                        }
                    } else if (rhs < nv && hs[rhs] != stamp) {
                        n_phi = rhs; C = c_hi; is_signed = true; matched = true;
                    }
                }
                if (!matched || n_phi >= nv || hs[n_phi] == stamp || bs[n_phi] != stamp || bcnt[n_phi] != 1) continue;
                // Check n_phi updates in B strictly via vpsubd(n_phi, M_next).
                u32 n_src = n2_slc_follow_blk(BB, n_phi);
                if (n_src >= nv || bs[n_src] != stamp || bcnt[n_src] != 1) continue;
                MInst *inc = bd[n_src];
                if (!n2_vp_is_vop(inc, VEX_0F, VEX_66, 0xFA) || inc->u[0] != n_phi || inc->u[1] != M_next) continue;
                // Check n_phi is initialized to the same constant c0 on every pre-loop pred.
                u32 c0 = 0;
                bool init_ok = true;
                for (u32 p = 0; p < npre && init_ok; p++) {
                    u32 cp = 0;
                    if (!n2_slc_const_in_pred(N, sdef, ndef, nv, pre_list[p], n_phi, &cp)) init_ok = false;
                    else if (p == 0) c0 = cp;
                    else if (cp != c0) init_ok = false;
                }
                if (!init_ok) continue;
                u32 limit = 0;
                if (!is_signed) {
                    if (C <= c0) continue;
                    limit = C - c0;
                } else {
                    if ((i32)C <= (i32)c0) continue;
                    i64 diff = (i64)(i32)C - (i64)(i32)c0;
                    if (diff <= 0 || diff > 0x7FFFFFFFLL) continue;
                    limit = (u32)diff;
                }
                // Replace parent vpand(lv, other) with M_VMOV(parent->d, other).
                u32 other = par->u[leaf_side[k] ^ 1], pd = par->d, pnode = par->node;
                memset(par, 0, sizeof *par);
                par->op = M_VMOV; par->d = pd; par->u[0] = other; par->nu = 1; par->node = pnode;
                // Insert cnt = limit in each pre-loop pred P, and decrement/branch at B's latch.
                u32 cnt = n2_vreg(N, RC_GP);
                for (u32 p = 0; p < npre; p++) {
                    MBlock *PB = &N->b[pre_list[p]];
                    MInst *pins = arena_array(A, MInst, PB->n + 1);
                    memcpy(pins, PB->ins, sizeof(MInst) * (PB->n - 1));
                    memset(&pins[PB->n - 1], 0, sizeof(MInst));
                    pins[PB->n - 1].op = M_MOVI; pins[PB->n - 1].d = cnt; pins[PB->n - 1].imm = (i64)limit;
                    pins[PB->n] = PB->ins[PB->n - 1];
                    PB->ins = pins; PB->n++; PB->cap = PB->n;
                }
                MInst *bins = arena_array(A, MInst, BB->n + 2);
                memcpy(bins, BB->ins, sizeof(MInst) * (BB->n - 1));
                u32 bi = BB->n - 1;
                memset(&bins[bi], 0, sizeof(MInst) * 2);
                bins[bi].op = M_ALUI; bins[bi].d = cnt; bins[bi].u[0] = cnt; bins[bi].nu = 1; bins[bi].sub = A_SUB; bins[bi].imm = 1; bi++;
                bins[bi].op = M_BR; bins[bi].u[0] = cnt; bins[bi].nu = 1; bins[bi].tgt[0] = H; bins[bi].tgt[1] = Exit; bi++;
                BB->ins = bins; BB->n = bi; BB->cap = bi;
                BB->succ[0] = H; BB->succ[1] = Exit; BB->nsucc = 2;
                for (u32 j = 0; j < BB->n; j++) {
                    MInst *bm = &BB->ins[j];
                    if (bm->op == M_NOP) continue;
                    u32 ds[8]; u32 nd = n2_defs(bm, ds);
                    for (u32 q = 0; q < nd; q++) if (ds[q] < nv) bd[ds[q]] = bm;
                }
                changed = true;
                break;
            }
        }

        // 2) Dead-at-exit loop-mask blend elimination: x = blend(M_next, new_x, x) -> x = new_x
        // when x is dead outside (H, B) and every tainted op inside (H, B) is pure lane-wise and masked before escaping.
        u32 cands[16], ncand = 0;
        MInst *cbl[16];
        for (u32 i = 0; i < BB->n && ncand < 16; i++) {
            MInst *m = &BB->ins[i];
            if (m->op != M_VMOV || m->nu != 1) continue;
            u32 v = m->d;
            if (v >= nv || v == M_phi || N->vclass[v] != RC_Y || hs[v] == stamp || bs[v] != stamp || bcnt[v] != 1) continue;
            if (!ONLY_HB(v)) continue;
            // Ensure no instruction in B after m reads v.
            bool read_after = false;
            for (u32 j = i + 1; j < BB->n && !read_after; j++) {
                u32 us[8]; u32 nu = n2_uses(&BB->ins[j], us);
                for (u32 q = 0; q < nu; q++) if (us[q] == v) read_after = true;
            }
            if (read_after) continue;
            u32 src = n2_slc_follow_blk(BB, v);
            if (src >= nv || bs[src] != stamp || bcnt[src] != 1) continue;
            MInst *bl = bd[src];
            if (bl->op != M_VBLEND || bl->u[0] != M_next || bl->u[2] != v) continue;
            cands[ncand] = v; cbl[ncand] = bl; ncand++;
        }
        if (ncand) {
            u32 tstamp = stamp;
            eq_M[M_phi] = tstamp;
            eq_M[M_next] = tstamp;
            for (u32 c = 0; c < ncand; c++) {
                in_S[cands[c]] = tstamp;
                taint[cands[c]] = tstamp;
                is_cbl[cbl[c]->d] = tstamp;
            }
            bool b_ok = true;
            for (int pass = 0; pass < 2 && b_ok; pass++) {
                MBlock *blk = pass == 0 ? HB : BB;
                for (u32 i = 0; i < blk->n && b_ok; i++) {
                    MInst *m = &blk->ins[i];
                    if (m->op == M_NOP) continue;
                    // Track untainted values guaranteed 0 on inactive lanes (submasks of M_phi).
                    if (m->d && m->d < nv) {
                        if (m->op == M_VMOV && m->nu == 1 && m->u[0] < nv && eq_M[m->u[0]] == tstamp && taint[m->u[0]] != tstamp)
                            eq_M[m->d] = tstamp;
                        else if (n2_vp_is_vop(m, VEX_0F, VEX_66, 0xDB) &&
                                 ((m->u[0] < nv && eq_M[m->u[0]] == tstamp && taint[m->u[0]] != tstamp) ||
                                  (m->u[1] < nv && eq_M[m->u[1]] == tstamp && taint[m->u[1]] != tstamp)))
                            eq_M[m->d] = tstamp;
                        else if (n2_vp_is_vop(m, VEX_0F, VEX_66, 0xDF) &&
                                 m->u[1] < nv && eq_M[m->u[1]] == tstamp && taint[m->u[1]] != tstamp)
                            eq_M[m->d] = tstamp;
                    }
                    u32 us[8]; u32 nu = n2_uses(m, us);
                    bool any_t = false;
                    for (u32 q = 0; q < nu; q++) if (us[q] < nv && taint[us[q]] == tstamp) any_t = true;
                    if (!any_t) continue;
                    if (m->op == M_VBLEND && m->d < nv && is_cbl[m->d] == tstamp) {
                        if (m->u[0] < nv && taint[m->u[0]] == tstamp) { b_ok = false; break; }
                        taint[m->d] = tstamp;
                        continue;
                    }
                    if (n2_vp_is_vop(m, VEX_0F, VEX_66, 0xDB)) {   // vpand with a submask of M_phi sanitizes inactive lanes
                        u32 u0 = m->u[0], u1 = m->u[1];
                        if ((u0 < nv && eq_M[u0] == tstamp && taint[u0] != tstamp) ||
                            (u1 < nv && eq_M[u1] == tstamp && taint[u1] != tstamp)) continue;
                    }
                    if (n2_vp_is_vop(m, VEX_0F, VEX_66, 0xDF)) {   // vpandn(a, b) with b a submask of M_phi sanitizes inactive lanes
                        u32 u1 = m->u[1];
                        if (u1 < nv && eq_M[u1] == tstamp && taint[u1] != tstamp) continue;
                    }
                    if (m->op == M_VBLEND && m->u[0] < nv && eq_M[m->u[0]] == tstamp &&
                        taint[m->u[0]] != tstamp && (m->u[2] >= nv || taint[m->u[2]] != tstamp)) continue;
                    bool pure_lane = false;
                    switch (m->op) {
                    case M_FMA: case M_VMINMAX: case M_VSHIFTI: case M_VMOV: case M_VBLEND:
                        pure_lane = !m->has_m && !m->nt; break;
                    case M_VOP:
                        pure_lane = n2_vp_lanewise(m) && !(m->map == VEX_0F && (m->opc == 0x51 || m->opc == 0x5E));
                        if (!pure_lane && !m->has_m && !m->nt && m->map == VEX_0F && m->pp == VEX_66 && m->w) {
                            switch (m->opc) {
                            case 0x54: case 0x55: case 0x56: case 0x57: case 0x58: case 0x59: case 0x5C: case 0x5D: case 0x5F: case 0xC2: pure_lane = true; break;
                            default: break;
                            }
                        }
                        break;
                    default: break;
                    }
                    if (!pure_lane || !m->d || m->d >= nv || m->d2 || !ONLY_HB(m->d)) { b_ok = false; break; }
                    u32 local_defs = (hs[m->d] == stamp ? hcnt[m->d] : 0) + (bs[m->d] == stamp ? bcnt[m->d] : 0);
                    if (ndef[m->d] != local_defs && in_S[m->d] != tstamp) { b_ok = false; break; }
                    taint[m->d] = tstamp;
                }
            }
            if (b_ok && taint[M_next] != tstamp && taint[M_phi] != tstamp) {
                for (u32 c = 0; c < ncand; c++) {
                    MInst *bl = cbl[c];
                    u32 d = bl->d, nvx = bl->u[1], node = bl->node;
                    memset(bl, 0, sizeof *bl);
                    bl->op = M_VMOV; bl->d = d; bl->u[0] = nvx; bl->nu = 1; bl->node = node;
                }
                changed = true;
            }
        }
        #undef ONLY_HB
    }
    if (changed) {
        n2_dce(N);
        u32 *rpo;
        n2_doms(N, &rpo);
    }
}

static void n2_vpeep(N2 *N) {
    Arena *A = N->G->arena;
    u32 nv = N->nvreg, nb = N->nb;
    u32 *ndef = arena_array(A, u32, nv + 1);
    u32 *nuse = arena_array(A, u32, nv + 1);
    MInst **def = arena_array(A, MInst *, nv + 1);
    u32 *def_blk = arena_array(A, u32, nv + 1);
    u32 *def_idx = arena_array(A, u32, nv + 1);
    u32 *ren = arena_array(A, u32, nv + 1);
    for (u32 v = 0; v <= nv; v++) ren[v] = v;

    u32 total_insts = 0;
    for (u32 b = 0; b < nb; b++) {
        total_insts += N->b[b].n;
        for (u32 i = 0; i < N->b[b].n; i++) {
            MInst *m = &N->b[b].ins[i];
            if (m->op == M_NOP) continue;
            u32 us[8], ds[8];
            u32 nu = n2_uses(m, us), nd = n2_defs(m, ds);
            for (u32 k = 0; k < nu; k++) if (us[k] < nv) nuse[us[k]]++;
            for (u32 k = 0; k < nd; k++) if (ds[k] < nv) { ndef[ds[k]]++; def[ds[k]] = m; def_blk[ds[k]] = b; def_idx[ds[k]] = i; }
        }
    }

    // Sub-pass A: identity blends, flip negated blend mask, double-not, De Morgan (~x & ~y -> ~(x | y)),
    // vpandn, and rejoin mask (m & c) | (~c & m) -> m.
    bool renamed = false;
    u32 nv0 = nv;
    u32 *not_src = arena_array(A, u32, nv0 + 1);
    u32 *not_ones = arena_array(A, u32, nv0 + 1);
    for (u32 b = 0; b < nb; b++) {
        MBlock *B = &N->b[b];
        u32 cap = B->n + 8, out_n = 0;
        MInst *out = NULL;
        for (u32 i = 0; i < B->n; i++) {
            MInst cur = B->ins[i];
            MInst *m = out ? &cur : &B->ins[i];
            if (m->op == M_NOP) { if (out) out[out_n++] = *m; continue; }
            for (u32 k = 0; k < m->nu; k++) m->u[k] = n2_vp_ren_find(ren, nv0, m->u[k]);
            if (m->has_m) {
                m->m.base = n2_vp_ren_find(ren, nv0, m->m.base);
                m->m.index = n2_vp_ren_find(ren, nv0, m->m.index);
            }
            if (m->op == M_U2F && m->u[0] < nv0 && ndef[m->u[0]] == 1) {
                // u32 -> f32 when bit 31 is guaranteed 0: a single vcvtdq2ps is bit-exact.
                MInst *sd = def[m->u[0]];
                bool nonneg = false;
                if (sd->op == M_VSHIFTI && sd->sub == 2 && sd->imm8 >= 1) nonneg = true;
                else if (sd->op == M_VCONST && !sd->w && ((u32)sd->imm & 0x80000000u) == 0) nonneg = true;
                else if (sd->op == M_LANEIDS) nonneg = true;
                else if (n2_vp_is_vop(sd, VEX_0F, VEX_66, 0xDB) || n2_vp_is_vop(sd, VEX_0F, VEX_NP, 0x54)) {
                    u32 c;
                    if ((n2_vp_const32(def, ndef, nv0, sd->u[0], &c) && (c & 0x80000000u) == 0) ||
                        (n2_vp_const32(def, ndef, nv0, sd->u[1], &c) && (c & 0x80000000u) == 0)) nonneg = true;
                }
                if (nonneg) {
                    u32 d = m->d, src = m->u[0], node = m->node;
                    u8 csr = m->csr;
                    memset(m, 0, sizeof *m);
                    m->op = M_VOP; m->d = d; m->u[0] = src; m->nu = 1;
                    m->map = VEX_0F; m->pp = VEX_NP; m->opc = 0x5B; m->aux = 1;
                    m->csr = csr; m->node = node;
                    if (out) out[out_n++] = *m;
                    continue;
                }
            }
            if (m->op == M_VBLEND && m->u[1] == m->u[2]) {
                u32 d = m->d, src = m->u[1], node = m->node;
                if (d < nv0 && ndef[d] == 1 && (src >= nv0 || ndef[src] == 1)) {
                    ren[d] = n2_vp_ren_find(ren, nv0, src);
                    memset(m, 0, sizeof *m); m->op = M_NOP;
                    renamed = true;
                } else {
                    memset(m, 0, sizeof *m); m->op = M_VMOV; m->d = d; m->u[0] = src; m->nu = 1; m->node = node;
                }
                if (out) out[out_n++] = *m;
                continue;
            }
            if (m->op == M_VBLEND && m->u[0] < nv0) {
                u32 x = not_src[m->u[0]];
                if (!x) n2_vp_is_not(def, ndef, nv0, m->u[0], &x);
                if (x) {
                    m->u[0] = n2_vp_ren_find(ren, nv0, x);
                    u32 tmp = m->u[1]; m->u[1] = m->u[2]; m->u[2] = tmp;
                }
                if (out) out[out_n++] = *m;
                continue;
            }
            if (n2_vp_is_vop(m, VEX_0F, VEX_66, 0xEF)) {   // double-not: ~(~x) -> x
                u32 c0, c1, src = 0, ones = 0;
                if (n2_vp_const32(def, ndef, nv0, m->u[1], &c1) && c1 == 0xFFFFFFFFu) { src = m->u[0]; ones = m->u[1]; }
                else if (n2_vp_const32(def, ndef, nv0, m->u[0], &c0) && c0 == 0xFFFFFFFFu) { src = m->u[1]; ones = m->u[0]; }
                if (src && src < nv0) {
                    u32 inner = not_src[src];
                    if (!inner) n2_vp_is_not(def, ndef, nv0, src, &inner);
                    if (inner && (inner >= nv0 || ndef[inner] == 1)) {
                        u32 d = m->d, node = m->node;
                        inner = n2_vp_ren_find(ren, nv0, inner);
                        if (d < nv0 && ndef[d] == 1) {
                            ren[d] = inner;
                            memset(m, 0, sizeof *m); m->op = M_NOP;
                            renamed = true;
                        } else {
                            memset(m, 0, sizeof *m); m->op = M_VMOV; m->d = d; m->u[0] = inner; m->nu = 1; m->node = node;
                        }
                        if (out) out[out_n++] = *m;
                        continue;
                    }
                    if (m->d < nv0 && ndef[m->d] == 1) { not_src[m->d] = src; not_ones[m->d] = ones; }
                }
                if (out) out[out_n++] = *m;
                continue;
            }
            if (n2_vp_is_vop(m, VEX_0F, VEX_66, 0xDB)) {   // vpand: De Morgan (~x & ~y -> ~(x | y)) or vpandn
                u32 x0 = m->u[0] < nv0 ? not_src[m->u[0]] : 0, x1 = m->u[1] < nv0 ? not_src[m->u[1]] : 0;
                u32 ones = m->u[0] < nv0 ? not_ones[m->u[0]] : 0;
                if (!x0 && n2_vp_is_not(def, ndef, nv0, m->u[0], &x0)) {
                    MInst *d0 = def[m->u[0]];
                    u32 cc; ones = (n2_vp_const32(def, ndef, nv0, d0->u[1], &cc) && cc == 0xFFFFFFFFu) ? d0->u[1] : d0->u[0];
                }
                if (!x1) n2_vp_is_not(def, ndef, nv0, m->u[1], &x1);
                if (x0 && x1 && ones && m->d < nv0 && ndef[m->d] == 1) {
                    if (!out) {
                        out = arena_array(A, MInst, cap);
                        memcpy(out, B->ins, sizeof(MInst) * i);
                        out_n = i;
                    }
                    if (out_n + 2 > cap) {
                        cap = cap * 2 + 8;
                        MInst *no = arena_array(A, MInst, cap);
                        memcpy(no, out, sizeof(MInst) * out_n);
                        out = no;
                    }
                    u32 o = n2_vreg(N, RC_Y);
                    MInst mi_or = *m;
                    mi_or.d = o; mi_or.opc = 0xEB;   // vpor
                    mi_or.u[0] = n2_vp_ren_find(ren, nv0, x0);
                    mi_or.u[1] = n2_vp_ren_find(ren, nv0, x1);
                    MInst mi_not = *m;
                    mi_not.opc = 0xEF;               // vpxor(o, -1)
                    mi_not.u[0] = o;
                    mi_not.u[1] = n2_vp_ren_find(ren, nv0, ones);
                    out[out_n++] = mi_or;
                    out[out_n++] = mi_not;
                    not_src[m->d] = o;
                    not_ones[m->d] = ones;
                    continue;
                }
                if (x1) {
                    m->opc = 0xDF; m->u[1] = m->u[0]; m->u[0] = n2_vp_ren_find(ren, nv0, x1);
                } else if (x0) {
                    m->opc = 0xDF; m->u[0] = n2_vp_ren_find(ren, nv0, x0);
                }
                if (out) out[out_n++] = *m;
                continue;
            }
            if (n2_vp_is_vop(m, VEX_0F, VEX_66, 0xEB)) {   // vpor(m & c, ~c & m) -> m
                u32 bm, bc;
                bool pos;
                if (n2_vp_match_pair(def, ndef, nv0, m->u[0], m->u[1], &bm, &bc, &pos) && bm < nv0 && ndef[bm] == 1) {
                    u32 d = m->d, node = m->node;
                    bm = n2_vp_ren_find(ren, nv0, bm);
                    if (d < nv0 && ndef[d] == 1) {
                        ren[d] = bm;
                        memset(m, 0, sizeof *m); m->op = M_NOP;
                        renamed = true;
                    } else {
                        memset(m, 0, sizeof *m); m->op = M_VMOV; m->d = d; m->u[0] = bm; m->nu = 1; m->node = node;
                    }
                }
            }
            if (out) out[out_n++] = *m;
        }
        if (out) { B->ins = out; B->n = out_n; B->cap = cap; }
    }
    if (renamed) {
        for (u32 b = 0; b < nb; b++) for (u32 i = 0; i < N->b[b].n; i++) {
            MInst *m = &N->b[b].ins[i];
            if (m->op == M_NOP) continue;
            for (u32 k = 0; k < m->nu; k++) m->u[k] = n2_vp_ren_find(ren, nv0, m->u[k]);
            if (m->has_m) {
                m->m.base = n2_vp_ren_find(ren, nv0, m->m.base);
                m->m.index = n2_vp_ren_find(ren, nv0, m->m.index);
            }
        }
    }
    if (N->nvreg != nv) {
        nv = N->nvreg;
        ndef = arena_array(A, u32, nv + 1);
        nuse = arena_array(A, u32, nv + 1);
        def = arena_array(A, MInst *, nv + 1);
        def_blk = arena_array(A, u32, nv + 1);
        def_idx = arena_array(A, u32, nv + 1);
        ren = arena_array(A, u32, nv + 1);
        for (u32 v = 0; v <= nv; v++) ren[v] = v;
    } else {
        memset(ndef, 0, sizeof(u32) * (nv + 1));
        memset(def, 0, sizeof(MInst *) * (nv + 1));
        for (u32 v = 0; v <= nv; v++) ren[v] = v;
    }
    // Second check for vpor(m & c, ~c & m) -> m with fresh def[] pointers (catches vpandn created by De Morgan).
    for (u32 b = 0; b < nb; b++) for (u32 i = 0; i < N->b[b].n; i++) {
        MInst *m = &N->b[b].ins[i];
        if (m->op == M_NOP) continue;
        u32 ds[8];
        u32 nd = n2_defs(m, ds);
        for (u32 k = 0; k < nd; k++) if (ds[k] < nv) { ndef[ds[k]]++; def[ds[k]] = m; }
    }
    bool ren2 = false;
    for (u32 b = 0; b < nb; b++) for (u32 i = 0; i < N->b[b].n; i++) {
        MInst *m = &N->b[b].ins[i];
        if (!n2_vp_is_vop(m, VEX_0F, VEX_66, 0xEB)) continue;
        u32 bm, bc;
        bool pos;
        if (n2_vp_match_pair(def, ndef, nv, m->u[0], m->u[1], &bm, &bc, &pos) && bm < nv && ndef[bm] == 1) {
            u32 d = m->d, node = m->node;
            bm = n2_vp_ren_find(ren, nv, bm);
            if (d < nv && ndef[d] == 1) {
                ren[d] = bm;
                memset(m, 0, sizeof *m); m->op = M_NOP;
                ren2 = true;
            } else {
                memset(m, 0, sizeof *m); m->op = M_VMOV; m->d = d; m->u[0] = bm; m->nu = 1; m->node = node;
            }
        }
    }
    if (ren2) {
        for (u32 b = 0; b < nb; b++) for (u32 i = 0; i < N->b[b].n; i++) {
            MInst *m = &N->b[b].ins[i];
            if (m->op == M_NOP) continue;
            for (u32 k = 0; k < m->nu; k++) m->u[k] = n2_vp_ren_find(ren, nv, m->u[k]);
            if (m->has_m) {
                m->m.base = n2_vp_ren_find(ren, nv, m->m.base);
                m->m.index = n2_vp_ren_find(ren, nv, m->m.index);
            }
        }
    }
    n2_dce(N);   // drop dead vpxor(x, -1) / masks before counting uses for blend folding

    // Recompute exact def/use counts after Sub-pass A, and compute canonical 0/-1 mask proof (O(N) BFS).
    memset(ndef, 0, sizeof(u32) * (nv + 1));
    memset(nuse, 0, sizeof(u32) * (nv + 1));
    memset(def, 0, sizeof(MInst *) * (nv + 1));
    u8 *is_mask = arena_array(A, u8, nv + 1);
    u32 *ecnt = arena_array(A, u32, nv + 1);
    for (u32 v = 0; v < nv; v++) if (N->vclass[v] == RC_Y) is_mask[v] = 1;
    for (u32 b = 0; b < nb; b++) for (u32 i = 0; i < N->b[b].n; i++) {
        MInst *m = &N->b[b].ins[i];
        if (m->op == M_NOP) continue;
        u32 us[8], ds[8];
        u32 nu = n2_uses(m, us), nd = n2_defs(m, ds);
        for (u32 k = 0; k < nu; k++) if (us[k] < nv) nuse[us[k]]++;
        for (u32 k = 0; k < nd; k++) if (ds[k] < nv) { ndef[ds[k]]++; def[ds[k]] = m; def_blk[ds[k]] = b; def_idx[ds[k]] = i; }
        if (!m->d || m->d >= nv || N->vclass[m->d] != RC_Y) continue;
        if (m->d == N->entry_mask) continue;
        bool ok = false;
        if (m->op == M_VCONST && !m->w && ((u32)m->imm == 0u || (u32)m->imm == 0xFFFFFFFFu)) ok = true;
        else if (m->op == M_VCMPWIDE) ok = true;
        else if (m->op == M_VOP && !m->has_m && !m->aux && !m->w && m->map == VEX_0F) {
            if ((m->pp == VEX_66 && (m->opc == 0x76 || m->opc == 0x66)) || (m->pp == VEX_NP && m->opc == 0xC2)) ok = true;
            else if ((m->pp == VEX_66 && (m->opc == 0xDB || m->opc == 0xDF || m->opc == 0xEB || m->opc == 0xEF)) ||
                     (m->pp == VEX_NP && (m->opc == 0x54 || m->opc == 0x55 || m->opc == 0x56 || m->opc == 0x57))) {
                ok = true;
                if (m->u[0] < nv) ecnt[m->u[0]]++;
                if (m->u[1] < nv) ecnt[m->u[1]]++;
            }
        } else if (m->op == M_VMOV) {
            ok = true;
            if (m->u[0] < nv) ecnt[m->u[0]]++;
        } else if (m->op == M_VBLEND) {
            ok = true;
            if (m->u[1] < nv) ecnt[m->u[1]]++;
            if (m->u[2] < nv) ecnt[m->u[2]]++;
        }
        if (!ok) is_mask[m->d] = 0;
    }
    u32 *eoff = arena_array(A, u32, nv + 2);
    for (u32 v = 0; v < nv; v++) eoff[v + 1] = eoff[v] + ecnt[v];
    u32 *eto = arena_array(A, u32, eoff[nv] + 1);
    u32 *ecur = arena_array(A, u32, nv + 1);
    memcpy(ecur, eoff, sizeof(u32) * (nv + 1));
    for (u32 b = 0; b < nb; b++) for (u32 i = 0; i < N->b[b].n; i++) {
        MInst *m = &N->b[b].ins[i];
        if (m->op == M_NOP || !m->d || m->d >= nv || !is_mask[m->d] || m->d == N->entry_mask) continue;
        if (m->op == M_VMOV) { if (m->u[0] < nv) eto[ecur[m->u[0]]++] = m->d; }
        else if (m->op == M_VBLEND) {
            if (m->u[1] < nv) eto[ecur[m->u[1]]++] = m->d;
            if (m->u[2] < nv) eto[ecur[m->u[2]]++] = m->d;
        } else if (m->op == M_VOP && !m->has_m && !m->aux && !m->w && m->map == VEX_0F &&
                   ((m->pp == VEX_66 && (m->opc == 0xDB || m->opc == 0xDF || m->opc == 0xEB || m->opc == 0xEF)) ||
                    (m->pp == VEX_NP && (m->opc == 0x54 || m->opc == 0x55 || m->opc == 0x56 || m->opc == 0x57)))) {
            if (m->u[0] < nv) eto[ecur[m->u[0]]++] = m->d;
            if (m->u[1] < nv) eto[ecur[m->u[1]]++] = m->d;
        }
    }
    u32 *q = arena_array(A, u32, nv + 1), qh = 0, qt = 0;
    for (u32 v = 0; v < nv; v++) {
        if (!ndef[v] && v != N->entry_mask) is_mask[v] = 0;
        if (!is_mask[v]) q[qt++] = v;
    }
    while (qh < qt) {
        u32 u = q[qh++];
        for (u32 e = eoff[u]; e < eoff[u + 1]; e++) {
            u32 w = eto[e];
            if (is_mask[w]) { is_mask[w] = 0; q[qt++] = w; }
        }
    }

    // Sub-pass B + C per block (rebuilding blocks that insert helper instructions).
    u32 *last_def = arena_array(A, u32, nv + 1);   // 1-based index of last def in current block
    (void)total_insts;
    for (u32 b = 0; b < nb; b++) {
        MBlock *B = &N->b[b];
        if (!B->n) continue;
        // Pass B: disjoint nested blends (in-place operand rewrites + marking collapses).
        u32 *collapse = NULL;   // per instruction index: if non-zero, index+1 of v1 to collapse into i
        for (u32 i = 0; i < B->n; i++) {
            MInst *m = &B->ins[i];
            if (m->op == M_VBLEND) {
                u32 m2 = m->u[0], y = m->u[1], v1 = m->u[2];
                if (v1 < nv && ndef[v1] == 1 && def_blk[v1] == b && def[v1]->op == M_VBLEND) {
                    u32 i1 = def_idx[v1];
                    MInst *d1 = &B->ins[i1];
                    u32 m1 = d1->u[0], x = d1->u[1], base = d1->u[2];
                    u32 bm, bc;
                    bool first_pos;
                    if (base != v1 && base < nv && last_def[base] <= i1 + 1 &&
                        n2_vp_match_pair(def, ndef, nv, m1, m2, &bm, &bc, &first_pos) &&
                        bm < nv && bc < nv && ndef[bm] == 1 && ndef[bc] == 1 && is_mask[bm] && is_mask[bc]) {
                        // Bypass v1 -> base in single-use pure lane-wise chain computing y.
                        if (y == v1) {
                            m->u[1] = base; y = base; nuse[v1]--; nuse[base]++;
                        } else {
                            u32 stk[16], sp = 0;
                            if (y < nv && ndef[y] == 1 && def_blk[y] == b && def_idx[y] > i1 && nuse[y] == 1 && n2_vp_lanewise(def[y]))
                                stk[sp++] = y;
                            while (sp) {
                                u32 cur = stk[--sp];
                                MInst *ci = def[cur];
                                for (u32 k = 0; k < ci->nu; k++) {
                                    u32 u = ci->u[k];
                                    if (u == v1) {
                                        ci->u[k] = base;
                                        nuse[v1]--; nuse[base]++;
                                    } else if (u < nv && ndef[u] == 1 && def_blk[u] == b && def_idx[u] > i1 &&
                                               nuse[u] == 1 && n2_vp_lanewise(def[u]) && sp < 16) {
                                        stk[sp++] = u;
                                    }
                                }
                            }
                        }
                        // If v1 is now only used by this blend and x wasn't redefined, collapse v1+v2.
                        if (nuse[v1] == 1 && x < nv && last_def[x] <= i1 + 1 && last_def[bc] <= i1 + 1) {
                            if (!collapse) collapse = arena_array(A, u32, B->n);
                            collapse[i] = i1 + 1;
                        }
                    }
                }
            }
            u32 ds[8];
            u32 nd = n2_defs(m, ds);
            for (u32 k = 0; k < nd; k++) if (ds[k] < nv) last_def[ds[k]] = i + 1;
        }
        // Check if Sub-pass C has anything to do in this block, and emit into a fresh buffer if inserting.
        bool need_buf = collapse != NULL;
        for (u32 i = 0; i < B->n && !need_buf; i++) {
            MInst *m = &B->ins[i];
            if (m->op == M_VBLEND) need_buf = true;
            else if (n2_vp_is_vop(m, VEX_0F38, VEX_66, 0x40)) need_buf = true;
        }
        if (need_buf) {
            u32 cap = B->n * 2 + 8, outn = 0;
            MInst *out = arena_array(A, MInst, cap);
            // Reset last_def for a clean forward walk while emitting.
            for (u32 i = 0; i < B->n; i++) {
                u32 ds[8];
                u32 nd = n2_defs(&B->ins[i], ds);
                for (u32 k = 0; k < nd; k++) if (ds[k] < nv) last_def[ds[k]] = 0;
            }
            for (u32 i = 0; i < B->n; i++) {
                if (outn + 8 > cap) {
                    u32 ncap = cap * 2;
                    MInst *nbuf = arena_array(A, MInst, ncap);
                    memcpy(nbuf, out, sizeof(MInst) * outn);
                    out = nbuf; cap = ncap;
                }
                MInst m = B->ins[i];
                if (m.op == M_NOP) continue;
                // Collapse v1 + v2 into tmp = blend(c, x/y, y/x); v2 = blend(m, tmp, base).
                if (collapse && collapse[i]) {
                    u32 i1 = collapse[i] - 1;
                    MInst d1 = B->ins[i1];
                    u32 bm, bc;
                    bool first_pos;
                    if (n2_vp_match_pair(def, ndef, nv, d1.u[0], m.u[0], &bm, &bc, &first_pos)) {
                        // Kill the earlier copy of d1 already in out[] (find its def).
                        for (u32 j = outn; j-- > 0;) if (out[j].d == d1.d && out[j].op == M_VBLEND) { memset(&out[j], 0, sizeof out[j]); out[j].op = M_NOP; break; }
                        u32 tmp = n2_vreg(N, RC_Y);
                        MInst b1 = { 0 };
                        b1.op = M_VBLEND; b1.d = tmp; b1.nu = 3; b1.node = m.node;
                        b1.u[0] = bc;
                        b1.u[1] = first_pos ? d1.u[1] : m.u[1];
                        b1.u[2] = first_pos ? m.u[1] : d1.u[1];
                        // Check sign-bit blend on b1 right away!
                        if (bc < nv && ndef[bc] == 1 && nuse[bc] <= 2) {
                            // (bc's original uses were m1 and m2; after collapse, m1/m2 are dead if only used by d1/m)
                            MInst *dc = def[bc];
                            if (n2_vp_is_vop(dc, VEX_0F, VEX_66, 0x76)) {
                                u32 cz, t = 0;
                                bool is_eq0 = false;
                                if (n2_vp_const32(def, ndef, nv, dc->u[1], &cz) && cz == 0) { t = dc->u[0]; is_eq0 = true; }
                                else if (n2_vp_const32(def, ndef, nv, dc->u[0], &cz) && cz == 0) { t = dc->u[1]; is_eq0 = true; }
                                if (is_eq0 && t < nv && ndef[t] == 1 && n2_vp_is_vop(def[t], VEX_0F, VEX_66, 0xDB)) {
                                    MInst *dt = def[t];
                                    u32 cm = 0, x = 0;
                                    bool pow2 = false;
                                    if (n2_vp_const32(def, ndef, nv, dt->u[1], &cm) && cm && !(cm & (cm - 1))) { x = dt->u[0]; pow2 = true; }
                                    else if (n2_vp_const32(def, ndef, nv, dt->u[0], &cm) && cm && !(cm & (cm - 1))) { x = dt->u[1]; pow2 = true; }
                                    if (pow2 && x < nv && (ndef[x] == 1 || (def_blk[t] == b && last_def[x] <= def_idx[t] + 1))) {
                                        u8 bit = 0;
                                        while ((1u << bit) != cm) bit++;
                                        if (bit == 31) {
                                            b1.u[0] = x;
                                        } else {
                                            u32 sh = n2_vreg(N, RC_Y);
                                            MInst si = { 0 };
                                            si.op = M_VSHIFTI; si.d = sh; si.u[0] = x; si.nu = 1; si.sub = 6; si.imm8 = (u8)(31 - bit); si.node = m.node;
                                            out[outn++] = si;
                                            b1.u[0] = sh;
                                        }
                                        u32 sw = b1.u[1]; b1.u[1] = b1.u[2]; b1.u[2] = sw;
                                    }
                                }
                            }
                        }
                        out[outn++] = b1;
                        m.u[0] = bm; m.u[1] = tmp; m.u[2] = d1.u[2];
                    }
                }
                // Masked +1 / -1: blend(m, s + 1, s) -> vpsubd(s, m); blend(m, s - 1, s) -> vpaddd(s, m).
                if (m.op == M_VBLEND && m.u[0] < nv && is_mask[m.u[0]] && m.u[1] < nv && ndef[m.u[1]] == 1) {
                    MInst *dy = def[m.u[1]];
                    u32 no = m.u[2], one;
                    if (no < nv && (ndef[no] == 1 || (def_blk[m.u[1]] == b && last_def[no] <= def_idx[m.u[1]] + 1))) {
                        if (n2_vp_is_vop(dy, VEX_0F, VEX_66, 0xFE) &&
                            ((dy->u[0] == no && n2_vp_const32(def, ndef, nv, dy->u[1], &one) && one == 1) ||
                             (dy->u[1] == no && n2_vp_const32(def, ndef, nv, dy->u[0], &one) && one == 1))) {
                            u32 d = m.d, mask = m.u[0], node = m.node;
                            memset(&m, 0, sizeof m);
                            m.op = M_VOP; m.d = d; m.map = VEX_0F; m.pp = VEX_66; m.opc = 0xFA;
                            m.u[0] = no; m.u[1] = mask; m.nu = 2; m.node = node;
                        } else if (n2_vp_is_vop(dy, VEX_0F, VEX_66, 0xFA) &&
                                   dy->u[0] == no && n2_vp_const32(def, ndef, nv, dy->u[1], &one) && one == 1) {
                            u32 d = m.d, mask = m.u[0], node = m.node;
                            memset(&m, 0, sizeof m);
                            m.op = M_VOP; m.d = d; m.map = VEX_0F; m.pp = VEX_66; m.opc = 0xFE;
                            m.u[0] = no; m.u[1] = mask; m.nu = 2; m.node = node;
                        }
                    }
                }
                // Sign-bit blend on standalone blend((x & (1 << k)) == 0, yes, no).
                if (m.op == M_VBLEND && m.u[0] < nv && ndef[m.u[0]] == 1 && nuse[m.u[0]] == 1) {
                    MInst *dc = def[m.u[0]];
                    if (n2_vp_is_vop(dc, VEX_0F, VEX_66, 0x76)) {
                        u32 cz, t = 0;
                        bool is_eq0 = false;
                        if (n2_vp_const32(def, ndef, nv, dc->u[1], &cz) && cz == 0) { t = dc->u[0]; is_eq0 = true; }
                        else if (n2_vp_const32(def, ndef, nv, dc->u[0], &cz) && cz == 0) { t = dc->u[1]; is_eq0 = true; }
                        if (is_eq0 && t < nv && ndef[t] == 1 && n2_vp_is_vop(def[t], VEX_0F, VEX_66, 0xDB)) {
                            MInst *dt = def[t];
                            u32 cm = 0, x = 0;
                            bool pow2 = false;
                            if (n2_vp_const32(def, ndef, nv, dt->u[1], &cm) && cm && !(cm & (cm - 1))) { x = dt->u[0]; pow2 = true; }
                            else if (n2_vp_const32(def, ndef, nv, dt->u[0], &cm) && cm && !(cm & (cm - 1))) { x = dt->u[1]; pow2 = true; }
                            if (pow2 && x < nv && (ndef[x] == 1 || (def_blk[t] == b && last_def[x] <= def_idx[t] + 1))) {
                                u8 bit = 0;
                                while ((1u << bit) != cm) bit++;
                                if (bit == 31) {
                                    m.u[0] = x;
                                } else {
                                    u32 sh = n2_vreg(N, RC_Y);
                                    MInst si = { 0 };
                                    si.op = M_VSHIFTI; si.d = sh; si.u[0] = x; si.nu = 1; si.sub = 6; si.imm8 = (u8)(31 - bit); si.node = m.node;
                                    out[outn++] = si;
                                    m.u[0] = sh;
                                }
                                u32 sw = m.u[1]; m.u[1] = m.u[2]; m.u[2] = sw;
                            }
                        }
                    }
                }
                // Vector multiply by small constant: vpmulld(x, C) -> const/mov/shift/add.
                if (n2_vp_is_vop(&m, VEX_0F38, VEX_66, 0x40)) {
                    u32 c = 0, x = 0;
                    bool got = false;
                    if (n2_vp_const32(def, ndef, nv, m.u[1], &c)) { x = m.u[0]; got = true; }
                    else if (n2_vp_const32(def, ndef, nv, m.u[0], &c)) { x = m.u[1]; got = true; }
                    if (got) {
                        u32 d = m.d, node = m.node;
                        if (c == 0) {
                            memset(&m, 0, sizeof m); m.op = M_VCONST; m.d = d; m.imm = 0; m.node = node;
                        } else if (c == 1) {
                            memset(&m, 0, sizeof m); m.op = M_VMOV; m.d = d; m.u[0] = x; m.nu = 1; m.node = node;
                        } else if (!(c & (c - 1))) {
                            u8 sh = 0; while ((1u << sh) != c) sh++;
                            memset(&m, 0, sizeof m); m.op = M_VSHIFTI; m.d = d; m.u[0] = x; m.nu = 1; m.sub = 6; m.imm8 = sh; m.node = node;
                        } else if (c == 3 || c == 5 || c == 9) {
                            u32 t = n2_vreg(N, RC_Y);
                            MInst p = { 0 };
                            if (c == 3) {
                                p.op = M_VOP; p.d = t; p.map = VEX_0F; p.pp = VEX_66; p.opc = 0xFE;
                                p.u[0] = x; p.u[1] = x; p.nu = 2; p.node = node;
                            } else {
                                p.op = M_VSHIFTI; p.d = t; p.u[0] = x; p.nu = 1; p.sub = 6; p.imm8 = c == 5 ? 2 : 3; p.node = node;
                            }
                            out[outn++] = p;
                            memset(&m, 0, sizeof m);
                            m.op = M_VOP; m.d = d; m.map = VEX_0F; m.pp = VEX_66; m.opc = 0xFE;
                            m.u[0] = t; m.u[1] = x; m.nu = 2; m.node = node;
                        }
                    }
                }
                out[outn++] = m;
                u32 ds[8];
                u32 nd = n2_defs(&B->ins[i], ds);
                for (u32 k = 0; k < nd; k++) if (ds[k] < nv) last_def[ds[k]] = i + 1;
            }
            // Clear last_def from original B->ins before replacing B->ins with out.
            for (u32 i = 0; i < B->n; i++) {
                u32 ds[8];
                u32 nd = n2_defs(&B->ins[i], ds);
                for (u32 k = 0; k < nd; k++) if (ds[k] < nv) last_def[ds[k]] = 0;
            }
            B->ins = out;
            B->n = outn;
            B->cap = cap;
            for (u32 j = 0; j < outn; j++) {
                if (out[j].op == M_NOP) continue;
                u32 ds[8];
                u32 nd = n2_defs(&out[j], ds);
                for (u32 k = 0; k < nd; k++) if (ds[k] < nv && ndef[ds[k]] == 1) { def[ds[k]] = &out[j]; def_idx[ds[k]] = j; }
            }
        } else {
            for (u32 i = 0; i < B->n; i++) {
                u32 ds[8];
                u32 nd = n2_defs(&B->ins[i], ds);
                for (u32 k = 0; k < nd; k++) if (ds[k] < nv) last_def[ds[k]] = 0;
            }
        }
    }
}

// Coherent skip for expensive masked work (linear time per split, bounded splits):
// When a canonical mask M guards an expensive vector operation (vdivps/vsqrtps/vroundps/
// gather/mathcall) whose results only flow into M_VBLENDs controlled by M (or masks
// derived from M via vpand/vpandn), split the block so that when none(M) holds, the
// region is skipped straight through to the merge (with copy-coalesced fallback moves).
// Store-free scalar loads (e.g. sphere color/reflect) used only in the region sink in too.
static bool n2_sm_expensive(MInst *m) {
    if (m->op == M_VOP) {
        if (m->map == VEX_0F && (m->pp == VEX_NP || m->pp == VEX_66) && (m->opc == 0x5E || m->opc == 0x51)) return true;   // packed div, sqrt
        if (m->map == VEX_0F3A && m->pp == VEX_66 && (m->opc == 0x08 || m->opc == 0x09)) return true;   // packed round/floor/ceil
        return false;
    }
    switch (m->op) {
    case M_VUDIV: case M_VF2I: case M_F2I64V: case M_MATHCALL: case M_GATHER: case M_SCATTER:
        return true;
    default:
        return false;
    }
}

static bool n2_sm_pure(MInst *m) {
    if (!n2_pure(m) || m->op == M_NOP || !m->d || m->d2) return false;
    switch (m->op) {
    case M_LOAD: case M_VLOAD: case M_SLOAD: case M_CLOAD: case M_GATHER: case M_VADDRS:
        return false;
    default:
        return true;
    }
}

static bool n2_sm_memwrite(MInst *m) {
    switch (m->op) {
    case M_STORE: case M_VSTORE: case M_SSTORE: case M_CSTORE: case M_SCATTER: case M_AOS:
    case M_CALL: case M_CALLX: case M_MATHCALL: case M_BARRIER: case M_DISPATCH: case M_DYN: case M_COPY: case M_FILL:
    case M_TEX: case M_FAIL: case M_EXPECT: case M_BOUNDS:
        return true;
    default:
        return false;
    }
}

static void n2_skip_masked(N2 *N) {
    Arena *A = N->G->arena;
    u32 nv = N->nvreg;
    if (nv <= VR_FIRST) return;

    u32 *ndef = arena_array(A, u32, nv + 1);
    u32 *nuse = arena_array(A, u32, nv + 1);
    u8 *is_mask = arena_array(A, u8, nv + 1);
    u32 *ecnt = arena_array(A, u32, nv + 1);
    for (u32 v = 0; v < nv; v++) if (N->vclass[v] == RC_Y) is_mask[v] = 1;
    for (u32 b = 0; b < N->nb; b++) for (u32 i = 0; i < N->b[b].n; i++) {
        MInst *m = &N->b[b].ins[i];
        if (m->op == M_NOP) continue;
        u32 us[8], ds[8];
        u32 nu = n2_uses(m, us), nd = n2_defs(m, ds);
        for (u32 k = 0; k < nu; k++) if (us[k] < nv) nuse[us[k]]++;
        for (u32 k = 0; k < nd; k++) if (ds[k] < nv) ndef[ds[k]]++;
        if (!m->d || m->d >= nv || N->vclass[m->d] != RC_Y || m->d == N->entry_mask) continue;
        bool ok = false;
        if (m->op == M_VCONST && !m->w && ((u32)m->imm == 0u || (u32)m->imm == 0xFFFFFFFFu)) ok = true;
        else if (m->op == M_VCMPWIDE) ok = true;
        else if (m->op == M_VOP && !m->has_m && !m->aux && !m->w && m->map == VEX_0F) {
            if ((m->pp == VEX_66 && (m->opc == 0x76 || m->opc == 0x66)) || (m->pp == VEX_NP && m->opc == 0xC2)) ok = true;
            else if ((m->pp == VEX_66 && (m->opc == 0xDB || m->opc == 0xDF || m->opc == 0xEB || m->opc == 0xEF)) ||
                     (m->pp == VEX_NP && (m->opc == 0x54 || m->opc == 0x55 || m->opc == 0x56 || m->opc == 0x57))) {
                ok = true;
                if (m->u[0] < nv) ecnt[m->u[0]]++;
                if (m->u[1] < nv) ecnt[m->u[1]]++;
            }
        } else if (m->op == M_VMOV) {
            ok = true;
            if (m->u[0] < nv) ecnt[m->u[0]]++;
        } else if (m->op == M_VBLEND) {
            ok = true;
            if (m->u[1] < nv) ecnt[m->u[1]]++;
            if (m->u[2] < nv) ecnt[m->u[2]]++;
        }
        if (!ok) is_mask[m->d] = 0;
    }
    u32 *eoff = arena_array(A, u32, nv + 2);
    for (u32 v = 0; v < nv; v++) eoff[v + 1] = eoff[v] + ecnt[v];
    u32 *eto = arena_array(A, u32, eoff[nv] + 1);
    u32 *ecur = arena_array(A, u32, nv + 1);
    memcpy(ecur, eoff, sizeof(u32) * (nv + 1));
    for (u32 b = 0; b < N->nb; b++) for (u32 i = 0; i < N->b[b].n; i++) {
        MInst *m = &N->b[b].ins[i];
        if (m->op == M_NOP || !m->d || m->d >= nv || !is_mask[m->d] || m->d == N->entry_mask) continue;
        if (m->op == M_VMOV) { if (m->u[0] < nv) eto[ecur[m->u[0]]++] = m->d; }
        else if (m->op == M_VBLEND) {
            if (m->u[1] < nv) eto[ecur[m->u[1]]++] = m->d;
            if (m->u[2] < nv) eto[ecur[m->u[2]]++] = m->d;
        } else if (m->op == M_VOP && !m->has_m && !m->aux && !m->w && m->map == VEX_0F &&
                   ((m->pp == VEX_66 && (m->opc == 0xDB || m->opc == 0xDF || m->opc == 0xEB || m->opc == 0xEF)) ||
                    (m->pp == VEX_NP && (m->opc == 0x54 || m->opc == 0x55 || m->opc == 0x56 || m->opc == 0x57)))) {
            if (m->u[0] < nv) eto[ecur[m->u[0]]++] = m->d;
            if (m->u[1] < nv) eto[ecur[m->u[1]]++] = m->d;
        }
    }
    u32 *q = arena_array(A, u32, nv + 1), qh = 0, qt = 0;
    for (u32 v = 0; v < nv; v++) {
        if (!ndef[v] && v != N->entry_mask) is_mask[v] = 0;
        if (!is_mask[v]) q[qt++] = v;
    }
    while (qh < qt) {
        u32 u = q[qh++];
        for (u32 e = eoff[u]; e < eoff[u + 1]; e++) {
            u32 w = eto[e];
            if (is_mask[w]) { is_mask[w] = 0; q[qt++] = w; }
        }
    }

    // Per-vreg scratch arrays (cleared per attempt only for touched vregs -> O(B->n)).
    u8  *exported = arena_array(A, u8, nv + 1);
    u8  *zero0 = arena_array(A, u8, nv + 1);
    u32 *skip_old = arena_array(A, u32, nv + 1);
    u32 *def_pos = arena_array(A, u32, nv + 1);    // 1-based index of def in current block
    u32 *need_r = arena_array(A, u32, nv + 1);
    u8  *def_in_r = arena_array(A, u8, nv + 1);
    u32 *last_def = arena_array(A, u32, nv + 1);

    u32 qcap = N->norder + 256;
    u32 *work = arena_array(A, u32, qcap);
    u32 wh = 0, wt = 0;
    for (u32 oi = 0; oi < N->norder; oi++) work[wt++] = N->order[oi];
    u32 splits = 0;

    while (wh < wt && splits < 64) {
        u32 b = work[wh++];
        MBlock *B = &N->b[b];
        if (B->n < 4 || B->cold) continue;
        // Quick scan: need at least one expensive vector op and one M_VBLEND.
        bool has_exp = false;
        u32 last_blend_any = 0;
        for (u32 i = 0; i + 1 < B->n; i++) {
            if (n2_sm_expensive(&B->ins[i])) has_exp = true;
            if (B->ins[i].op == M_VBLEND) last_blend_any = i;
        }
        if (!has_exp || !last_blend_any) continue;

        // Collect candidate masks defined before last_blend_any.
        u32 cands[16], ncands = 0;
        for (u32 i = 0; i < last_blend_any && ncands < 16; i++) {
            MInst *m = &B->ins[i];
            if (m->op != M_VOP || !m->d || m->d >= nv || ndef[m->d] != 1 || !is_mask[m->d]) continue;
            bool is_cmp = m->map == VEX_0F && ((m->pp == VEX_NP && m->opc == 0xC2) || (m->pp == VEX_66 && (m->opc == 0x76 || m->opc == 0x66)));
            bool is_and = m->map == VEX_0F && ((m->pp == VEX_66 && (m->opc == 0xDB || m->opc == 0xDF)) || (m->pp == VEX_NP && (m->opc == 0x54 || m->opc == 0x55)));
            if (!is_cmp && !is_and) continue;
            // If this mask has 1 use and is immediately combined by an and/andn before any expensive op, prefer the tighter mask.
            if (nuse[m->d] == 1) {
                bool tighter_soon = false;
                for (u32 j = i + 1; j < last_blend_any; j++) {
                    MInst *mj = &B->ins[j];
                    if (n2_sm_expensive(mj)) break;
                    if (mj->op == M_VOP && mj->map == VEX_0F &&
                        ((mj->pp == VEX_66 && (mj->opc == 0xDB || mj->opc == 0xDF)) || (mj->pp == VEX_NP && (mj->opc == 0x54 || mj->opc == 0x55))) &&
                        (mj->u[0] == m->d || mj->u[1] == m->d) && mj->d < nv && ndef[mj->d] == 1 && is_mask[mj->d]) {
                        tighter_soon = true;
                        break;
                    }
                }
                if (tighter_soon) continue;
            }
            cands[ncands++] = i;
        }

        u8 *in_r = arena_array(A, u8, B->n);
        bool did_split = false;

        for (u32 ci = 0; ci < ncands && !did_split; ci++) {
            u32 m_pos = cands[ci];
            u32 M = B->ins[m_pos].d;

            // Record defs in [0 .. m_pos] so we know which values are defined before m_pos.
            bool has_write_pre = false;
            for (u32 i = 0; i <= m_pos; i++) {
                u32 ds[8];
                u32 nd = n2_defs(&B->ins[i], ds);
                for (u32 k = 0; k < nd; k++) if (ds[k] < nv) def_pos[ds[k]] = i + 1;
            }

            // Forward pass from m_pos + 1: propagate zero_if_0 and find guarded blends.
            // last_def[v] tracks whether v has been redefined strictly after m_pos (so latch
            // phi writes AFTER last_guarded don't disqualify old values!).
            zero0[M] = 1;
            u32 last_guarded = 0;
            for (u32 i = m_pos + 1; i + 1 < B->n; i++) {
                MInst *m = &B->ins[i];
                if (m->op == M_NOP) continue;
                if (m->d && m->d < nv) {
                    if (m->op == M_VOP && !m->has_m && !m->aux && !m->w && m->map == VEX_0F && m->nu == 2) {
                        if ((m->pp == VEX_66 && m->opc == 0xDB) || (m->pp == VEX_NP && m->opc == 0x54)) {
                            if ((m->u[0] < nv && zero0[m->u[0]]) || (m->u[1] < nv && zero0[m->u[1]])) zero0[m->d] = 1;
                        } else if ((m->pp == VEX_66 && m->opc == 0xDF) || (m->pp == VEX_NP && m->opc == 0x55)) {
                            if (m->u[1] < nv && zero0[m->u[1]]) zero0[m->d] = 1;
                        }
                    } else if (m->op == M_VBLEND && m->u[0] < nv && zero0[m->u[0]] && (ndef[m->d] == 1 || exported[m->d])) {
                        u32 no = m->u[2];
                        u32 old = 0;
                        if (no < nv) {
                            if (skip_old[no]) old = skip_old[no];
                            else if (!last_def[no]) old = no;
                        }
                        if (old && old != m->d && !last_def[old]) {
                            skip_old[m->d] = old;
                            last_guarded = i;
                        }
                    }
                }
                u32 ds[8];
                u32 nd = n2_defs(m, ds);
                for (u32 k = 0; k < nd; k++) if (ds[k] < nv) last_def[ds[k]] = i + 1;
            }

            if (last_guarded > m_pos) {
                // Recompute last_def strictly over [0 .. last_guarded] for M_SLOAD stability check.
                for (u32 i = m_pos + 1; i + 1 < B->n; i++) {
                    u32 ds[8]; u32 nd = n2_defs(&B->ins[i], ds);
                    for (u32 k = 0; k < nd; k++) if (ds[k] < nv) last_def[ds[k]] = 0;
                }
                for (u32 i = 0; i <= last_guarded; i++) {
                    if (n2_sm_memwrite(&B->ins[i])) has_write_pre = true;
                    u32 ds[8]; u32 nd = n2_defs(&B->ins[i], ds);
                    for (u32 k = 0; k < nd; k++) if (ds[k] < nv) last_def[ds[k]] = i + 1;
                }
                memset(in_r, 0, B->n);
                // Backward slice from last_guarded down to m_pos + 1.
                for (u32 i = last_guarded + 1; i-- > m_pos + 1;) {
                    MInst *m = &B->ins[i];
                    if (m->op == M_NOP || !m->d || m->d >= nv) continue;
                    bool take = false;
                    if (m->op == M_VBLEND && skip_old[m->d]) {
                        take = true;
                    } else if (n2_sm_pure(m) && ndef[m->d] == 1 && need_r[m->d] > 0 && need_r[m->d] == nuse[m->d]) {
                        take = true;
                    }
                    if (take) {
                        in_r[i] = 1;
                        u32 us[8];
                        u32 nu = n2_uses(m, us);
                        for (u32 k = 0; k < nu; k++) if (us[k] < nv) need_r[us[k]]++;
                    }
                }
                // Sink store-free scalar loads (and broadcasts of them) from [0 .. m_pos - 1] used only in R.
                if (!has_write_pre) {
                    for (u32 i = m_pos; i-- > 0;) {
                        MInst *m = &B->ins[i];
                        if (m->op != M_SLOAD && !(m->op == M_VOP && m->map == VEX_0F38 && m->pp == VEX_66 && m->opc == 0x58 && !m->has_m)) continue;
                        if (!m->d || m->d >= nv || ndef[m->d] != 1 || !need_r[m->d] || need_r[m->d] != nuse[m->d]) continue;
                        u32 us[8];
                        u32 nu = n2_uses(m, us);
                        bool stable = true;
                        for (u32 k = 0; k < nu; k++) if (us[k] < nv && last_def[us[k]] > i + 1) { stable = false; break; }
                        if (!stable) continue;
                        in_r[i] = 1;
                        for (u32 k = 0; k < nu; k++) if (us[k] < nv) need_r[us[k]]++;
                    }
                }

                // Verify R contains an expensive vector op, no non-R inst reads R's defs or clobbers R's inputs,
                // and every exported def has a valid pre-region fallback.
                bool r_has_exp = false, ok = true;
                u32 exp_d[64], exp_old[64], nexp = 0;
                for (u32 i = 0; i <= last_guarded && ok; i++) {
                    MInst *m = &B->ins[i];
                    if (in_r[i]) {
                        if (n2_sm_expensive(m)) r_has_exp = true;
                        if (m->d < nv) def_in_r[m->d] = 1;
                    } else if (i > m_pos) {
                        u32 us[8], ds[8];
                        u32 nu = n2_uses(m, us), nd = n2_defs(m, ds);
                        for (u32 k = 0; k < nu; k++) if (us[k] < nv && def_in_r[us[k]]) { ok = false; break; }
                        for (u32 k = 0; k < nd; k++) if (ds[k] < nv && need_r[ds[k]]) { ok = false; break; }
                    }
                }
                for (u32 i = 0; i <= last_guarded && ok && r_has_exp; i++) {
                    if (!in_r[i]) continue;
                    u32 d = B->ins[i].d;
                    if (need_r[d] < nuse[d]) {
                        u32 old = skip_old[d];
                        if (!old || def_in_r[old] || nexp >= 64) { ok = false; break; }
                        exp_d[nexp] = d;
                        exp_old[nexp] = old;
                        nexp++;
                    }
                }

                if (ok && r_has_exp && nexp > 0) {
                    // Snapshot counts before n2_block (which may realloc N->b).
                    u32 orig_n = B->n, orig_nsucc = B->nsucc;
                    u32 orig_succ[2] = { B->succ[0], B->succ[1] };
                    u8 orig_cold = B->cold;
                    u32 m_node = B->ins[m_pos].node;
                    MInst *orig_ins = B->ins;

                    // Check which exports only feed a self-updating phi copy (exp_old = exp_d,
                    // direct or 2-step parallel copy) in the tail [last_guarded+1 .. orig_n-1]:
                    // sink that copy into then_b so the skip path does ZERO moves!
                    u8 sunk[64] = { 0 };
                    u32 kill1[64], kill2[64];
                    u32 tail0 = last_guarded + 1;
                    for (u32 e = 0; e < nexp; e++) {
                        u32 d = exp_d[e], old = exp_old[e];
                        kill1[e] = kill2[e] = UINT32_MAX;
                        if (nuse[d] != 1) continue;
                        // Ensure old is distinct among exports and never read/written elsewhere in tail.
                        bool dup_old = false;
                        for (u32 e2 = 0; e2 < nexp; e2++) if (e2 != e && exp_old[e2] == old) { dup_old = true; break; }
                        if (dup_old) continue;
                        u32 p1 = UINT32_MAX, p2 = UINT32_MAX, old_reads = 0, old_writes = 0;
                        for (u32 i = tail0; i < orig_n; i++) {
                            MInst *mi = &orig_ins[i];
                            if (mi->op == M_NOP) continue;
                            u32 us[8], ds[8];
                            u32 nu = n2_uses(mi, us), nd = n2_defs(mi, ds);
                            for (u32 k = 0; k < nu; k++) if (us[k] == old) old_reads++;
                            for (u32 k = 0; k < nd; k++) if (ds[k] == old) old_writes++;
                            if (mi->op == M_VMOV && mi->u[0] == d) p1 = i;
                        }
                        if (old_reads != 0 || old_writes != 1 || p1 == UINT32_MAX) continue;
                        MInst *m1 = &orig_ins[p1];
                        if (m1->d == old) {
                            sunk[e] = 1; kill1[e] = p1;
                        } else if (m1->d < nv && ndef[m1->d] == 1 && nuse[m1->d] == 1) {
                            for (u32 i = p1 + 1; i < orig_n; i++) {
                                MInst *mi = &orig_ins[i];
                                if (mi->op == M_VMOV && mi->u[0] == m1->d && mi->d == old) { p2 = i; break; }
                            }
                            if (p2 != UINT32_MAX) { sunk[e] = 1; kill1[e] = p1; kill2[e] = p2; }
                        }
                    }
                    u32 nskip = 0, nsunk = 0;
                    for (u32 e = 0; e < nexp; e++) { if (sunk[e]) nsunk++; else nskip++; }

                    u32 skip_b = nskip ? n2_block(N) : UINT32_MAX;
                    u32 merge_b = n2_block(N), then_b = n2_block(N);
                    u32 *order = arena_array(A, u32, N->norder + 4), o = 0;
                    for (u32 oi = 0; oi < N->norder; oi++) {
                        order[o++] = N->order[oi];
                        if (N->order[oi] == b) {
                            if (nskip) order[o++] = skip_b;
                            order[o++] = merge_b;
                            order[o++] = then_b;
                        }
                    }
                    N->order = order;
                    N->norder = o;

                    // B: non-R instructions from [0 .. last_guarded], then M_BRMASK(M, then_b, false_tgt).
                    u32 false_tgt = nskip ? skip_b : merge_b;
                    u32 bn = 0, tn = 0;
                    for (u32 i = 0; i <= last_guarded; i++) { if (in_r[i]) tn++; else bn++; }
                    MInst *bins = arena_array(A, MInst, bn + 2);
                    MInst *tins = arena_array(A, MInst, tn + nsunk + 2);
                    u32 bi = 0, ti = 0;
                    for (u32 i = 0; i <= last_guarded; i++) {
                        if (in_r[i]) tins[ti++] = orig_ins[i];
                        else bins[bi++] = orig_ins[i];
                    }
                    MInst br = { 0 };
                    br.op = M_BRMASK; br.u[0] = M; br.nu = 1; br.sub = 0; br.node = m_node;
                    br.tgt[0] = then_b; br.tgt[1] = false_tgt;
                    bins[bi++] = br;
                    MBlock *BP = &N->b[b];
                    BP->ins = bins; BP->n = BP->cap = bi;
                    BP->succ[0] = then_b; BP->succ[1] = false_tgt; BP->nsucc = 2;

                    MInst jmp = { 0 };
                    jmp.op = M_JMP; jmp.tgt[0] = merge_b; jmp.node = m_node;
                    for (u32 e = 0; e < nexp; e++) {
                        if (!sunk[e]) continue;
                        MInst mv = { 0 };
                        mv.op = M_VMOV; mv.d = exp_old[e]; mv.u[0] = exp_d[e]; mv.nu = 1; mv.node = m_node;
                        tins[ti++] = mv;
                    }
                    tins[ti++] = jmp;
                    MBlock *TP = &N->b[then_b];
                    TP->ins = tins; TP->n = TP->cap = ti; TP->cold = orig_cold;
                    TP->succ[0] = merge_b; TP->nsucc = 1;

                    if (nskip) {
                        MInst *sins = arena_array(A, MInst, nskip + 2);
                        u32 si = 0;
                        for (u32 e = 0; e < nexp; e++) {
                            if (sunk[e]) continue;
                            MInst mv = { 0 };
                            mv.op = M_VMOV; mv.d = exp_d[e]; mv.u[0] = exp_old[e]; mv.nu = 1; mv.node = m_node;
                            sins[si++] = mv;
                            ndef[exp_d[e]]++;
                            nuse[exp_old[e]]++;
                            exported[exp_d[e]] = 1;
                        }
                        sins[si++] = jmp;
                        MBlock *SP = &N->b[skip_b];
                        SP->ins = sins; SP->n = SP->cap = si; SP->cold = orig_cold;
                        SP->succ[0] = merge_b; SP->nsucc = 1;
                    }

                    u32 mn = orig_n - tail0;
                    MInst *mins = arena_array(A, MInst, mn + 1);
                    memcpy(mins, &orig_ins[tail0], sizeof(MInst) * mn);
                    for (u32 e = 0; e < nexp; e++) {
                        if (!sunk[e]) continue;
                        if (kill1[e] != UINT32_MAX) { memset(&mins[kill1[e] - tail0], 0, sizeof(MInst)); mins[kill1[e] - tail0].op = M_NOP; }
                        if (kill2[e] != UINT32_MAX) { memset(&mins[kill2[e] - tail0], 0, sizeof(MInst)); mins[kill2[e] - tail0].op = M_NOP; }
                    }
                    MBlock *MP = &N->b[merge_b];
                    MP->ins = mins; MP->n = MP->cap = mn; MP->cold = orig_cold;
                    MP->succ[0] = orig_succ[0]; MP->succ[1] = orig_succ[1]; MP->nsucc = orig_nsucc;

                    nuse[M]++;
                    splits++;
                    did_split = true;
                    if (wt + 2 <= qcap) { work[wt++] = then_b; work[wt++] = merge_b; }

                    // Clean up scratch arrays using orig_ins before breaking.
                    for (u32 i = 0; i + 1 < orig_n; i++) {
                        u32 us[8], ds[8];
                        u32 nu = n2_uses(&orig_ins[i], us), nd = n2_defs(&orig_ins[i], ds);
                        for (u32 k = 0; k < nu; k++) if (us[k] < nv) need_r[us[k]] = 0;
                        for (u32 k = 0; k < nd; k++) if (ds[k] < nv) {
                            zero0[ds[k]] = 0; skip_old[ds[k]] = 0; def_pos[ds[k]] = 0;
                            def_in_r[ds[k]] = 0; last_def[ds[k]] = 0;
                        }
                    }
                    break;
                }
            }

            // Clean up scratch arrays for this candidate (O(B->n)).
            for (u32 i = 0; i + 1 < B->n; i++) {
                u32 us[8], ds[8];
                u32 nu = n2_uses(&B->ins[i], us), nd = n2_defs(&B->ins[i], ds);
                for (u32 k = 0; k < nu; k++) if (us[k] < nv) need_r[us[k]] = 0;
                for (u32 k = 0; k < nd; k++) if (ds[k] < nv) {
                    zero0[ds[k]] = 0; skip_old[ds[k]] = 0; def_pos[ds[k]] = 0;
                    def_in_r[ds[k]] = 0; last_def[ds[k]] = 0;
                }
            }
        }
    }
    if (splits) { u32 *rpo; n2_doms(N, &rpo); }
}

static bool n2_logic_op(MInst *i) {
    if (i->op != M_VOP || i->aux || i->w || i->has_imm8 || i->nu != 2 || i->has_m) return false;
    if (i->map == VEX_0F && i->pp == VEX_66) return i->opc == 0xDB || i->opc == 0xEB || i->opc == 0xEF;   // vpand vpor vpxor
    if (i->map == VEX_0F && i->pp == VEX_NP) return i->opc == VPS_AND || i->opc == VPS_OR || i->opc == VPS_XOR;
    return false;
}

static u32 n2_latency(MInst *i) {
    switch (i->op) {
    case M_VOP:
        if (i->map == VEX_0F && (i->opc == 0x5E || i->opc == 0x51)) return 13;   // division, sqrt
        if (i->map == VEX_0F && (i->opc == 0x58 || i->opc == 0x59 || i->opc == 0x5C || i->opc == 0xC2 || i->opc == 0x5A || i->opc == 0x5B || i->opc == 0xE6)) return 3;
        if (i->map == VEX_0F38 && i->opc == 0x40) return 4;   // vpmulld
        return 1;
    case M_VLOAD: case M_SLOAD: case M_LOAD: case M_CLOAD: case M_GATHER: return 5;
    case M_VMINMAX: return 3;
    case M_FMA: return 4;
    default: return 1;
    }
}

static void n2_reassoc(N2 *N) {
    Arena *A = N->G->arena;
    u32 nv = N->nvreg;
    u32 *nuse = arena_array(A, u32, nv + 1), *ready = arena_array(A, u32, nv + 1), *defat = arena_array(A, u32, nv + 1);
    MInst **defi = arena_array(A, MInst *, nv + 1);
    for (u32 b = 0; b < N->nb; b++) {
        for (u32 i = 0; i < N->b[b].n; i++) {
            u32 us[8];
            u32 n = n2_uses(&N->b[b].ins[i], us);
            for (u32 k = 0; k < n; k++) nuse[us[k]]++;
        }
    }
    for (u32 b = 0; b < N->nb; b++) {
        MBlock *B = &N->b[b];
        for (u32 i = 0; i < B->n; i++) {   // ready times and positions, within this block
            MInst *mi = &B->ins[i];
            u32 us[8];
            u32 n = n2_uses(mi, us), r = 0;
            for (u32 k = 0; k < n; k++) if (defi[us[k]] && defat[us[k]] < i + 1 && ready[us[k]] > r) r = ready[us[k]];
            if (mi->d) { ready[mi->d] = r + n2_latency(mi); defat[mi->d] = i + 1; defi[mi->d] = mi; }
        }
        for (u32 i = B->n; i-- > 0;) {
            MInst *root = &B->ins[i];
            if (!n2_logic_op(root)) continue;
            // The tree: same operation, inner nodes used once and made in this block.
            u32 leaves[16], nl = 0, inner[16], ni = 0, stack[16], sp = 0;
            stack[sp++] = root->u[0];
            stack[sp++] = root->u[1];
            bool ok = true;
            while (sp && ok) {
                u32 v = stack[--sp];
                MInst *d = v < nv ? defi[v] : NULL;
                bool here = d && d >= B->ins && d < B->ins + B->n;
                if (here && n2_logic_op(d) && d->opc == root->opc && d->map == root->map && d->pp == root->pp && nuse[v] == 1 && ni < 16 && sp + 2 <= 16) {
                    inner[ni++] = (u32)(d - B->ins);
                    stack[sp++] = d->u[0];
                    stack[sp++] = d->u[1];
                } else if (nl < 16) {
                    leaves[nl++] = v;
                } else {
                    ok = false;
                }
            }
            if (!ok || ni == 0) continue;
            // leaves by ready time (stable); the inner nodes by position, then the root
            for (u32 x = 1; x < nl; x++) {
                u32 key = leaves[x], j = x;
                u32 rk = defi[key] && defi[key] >= B->ins && defi[key] < B->ins + B->n ? ready[key] : 0;
                while (j > 0) {
                    u32 p = leaves[j - 1];
                    u32 rp = defi[p] && defi[p] >= B->ins && defi[p] < B->ins + B->n ? ready[p] : 0;
                    if (rp <= rk) break;
                    leaves[j] = p;
                    j--;
                }
                leaves[j] = key;
            }
            for (u32 x = 1; x < ni; x++) { u32 key = inner[x], j = x; while (j > 0 && inner[j - 1] > key) { inner[j] = inner[j - 1]; j--; } inner[j] = key; }
            // node k (inner ones, then the root) combines the chain so far with leaf k + 1;
            // each leaf must be made before the node that takes it
            u32 pos[17];
            for (u32 k = 0; k < ni; k++) pos[k] = inner[k];
            pos[ni] = i;
            bool fits = true;
            for (u32 k = 0; k <= ni && fits; k++) {
                u32 need = k == 0 ? 2 : 1;
                for (u32 q = 0; q < need; q++) {
                    u32 leaf = leaves[k == 0 ? q : k + 1];
                    MInst *d = defi[leaf];
                    bool here = d && d >= B->ins && d < B->ins + B->n;
                    if (here && (u32)(d - B->ins) >= pos[k]) fits = false;
                }
            }
            if (!fits) continue;
            u32 prev = 0;
            for (u32 k = 0; k <= ni; k++) {
                MInst *node = &B->ins[pos[k]];
                if (k == 0) { node->u[0] = leaves[0]; node->u[1] = leaves[1]; }
                else { node->u[0] = prev; node->u[1] = leaves[k + 1]; }
                prev = node->d;
            }
        }
        for (u32 i = 0; i < B->n; i++) if (B->ins[i].d) defi[B->ins[i].d] = NULL;   // positions are per block
    }
}

// Gang-level interior fast-path specialization for 1D whole-gang kernels with stepped
// 2D division (M_LDIVS/M_STEPQR): when scalar bounds on (l0, q, r) prove every lane
// agrees on the interior predicates (and entry_mask is full), emit a straight-line
// unmasked fast path that skips M_LDIVS, vector predicates, blends, rare M_BRMASK
// branches, redundant slice guards, and masked stores, falling back to the original
// gang body on boundary/tail gangs.
static bool n2_gf_match_row_root(MInst **def, u32 *ndef, u32 nv, u32 root, u32 l0, u32 w, int *wsign) {
    if (root == l0) { *wsign = 0; return true; }
    if (root >= nv || ndef[root] != 1) return false;
    MInst *m = def[root];
    if (m->op == M_NORM && !m->sub && m->imm8 == 32 && m->u[0] < nv && ndef[m->u[0]] == 1) m = def[m->u[0]];
    if (m->op == M_ALU && m->nu == 2) {
        if (m->sub == A_SUB && m->u[0] == l0 && m->u[1] == w) { *wsign = -1; return true; }
        if (m->sub == A_ADD && ((m->u[0] == l0 && m->u[1] == w) || (m->u[1] == l0 && m->u[0] == w))) { *wsign = 1; return true; }
    }
    return false;
}

static bool n2_gf_match_guard(MInst **def, u32 *ndef, u32 *defb, u32 nv, u32 entry_b, u32 gv, u32 l0, u32 w,
                              u32 *lenc_out, i32 *adj_out, i32 *omax_out, int *wsign_out) {
    if (gv >= nv || ndef[gv] != 1) return false;
    MInst *sc = def[gv];
    if (sc->op != M_SETCC || sc->sub != CC_B || sc->nu != 2) return false;
    u32 tv = sc->u[0], lim = sc->u[1];
    if (lim >= nv || ndef[lim] != 1 || defb[lim] != entry_b) return false;
    MInst *ml = def[lim];
    if (ml->op != M_ALUI || ml->sub != A_SUB || ml->imm < (i64)(NL - 1) || ml->imm > 1024) return false;
    i64 span = ml->imm;
    u32 mx = ml->u[0];
    if (mx >= nv || ndef[mx] != 1 || defb[mx] != entry_b) return false;
    MInst *mm = def[mx];
    if (mm->op != M_MINMAXI || mm->sub != 1 || mm->w != 0 || mm->nu != 2) return false;
    u32 lenc = mm->u[0], sv = mm->u[1];
    if (sv >= nv || ndef[sv] != 1 || def[sv]->op != M_MOVI || def[sv]->imm != span) return false;
    if (lenc >= nv || ndef[lenc] != 1 || defb[lenc] != entry_b) return false;
    u32 root = tv;
    i32 adj = 0;
    if (tv < nv && ndef[tv] == 1 && def[tv]->op == M_ALUI && (def[tv]->sub == A_ADD || def[tv]->sub == A_SUB) &&
        def[tv]->imm >= -1024 && def[tv]->imm <= 1024) {
        i32 a = (i32)(def[tv]->sub == A_ADD ? def[tv]->imm : -def[tv]->imm);
        if (a <= 0 && n2_gf_match_row_root(def, ndef, nv, def[tv]->u[0], l0, w, wsign_out)) {
            root = def[tv]->u[0];
            adj = a;
        }
    }
    if (root == tv && !n2_gf_match_row_root(def, ndef, nv, root, l0, w, wsign_out)) return false;
    *lenc_out = lenc;
    *adj_out = adj;
    *omax_out = (i32)(span + adj - (i64)(NL - 1));
    return true;
}

static void n2_gang_fast(N2 *N) {
    if (!N->kernel || !N->latch || N->f->group[1] != 1 || N->f->group[2] != 1 || N->f->group[0] % NL != 0) return;
    if (N->top == N->entry_b || N->entry_mask < VR_FIRST) return;
    Arena *A = N->G->arena;
    u32 nb0 = N->nb, nv0 = N->nvreg;
    MInst **def = arena_array(A, MInst *, nv0 + 1);
    u32 *ndef = arena_array(A, u32, nv0 + 1);
    u32 *defb = arena_array(A, u32, nv0 + 1);
    for (u32 b = 0; b < nb0; b++) for (u32 i = 0; i < N->b[b].n; i++) {
        MInst *m = &N->b[b].ins[i];
        if (m->op == M_NOP) continue;
        u32 ds[8];
        u32 nd = n2_defs(m, ds);
        for (u32 k = 0; k < nd; k++) if (ds[k] < nv0) { ndef[ds[k]]++; def[ds[k]] = m; defb[ds[k]] = b; }
    }
    // Find either M_LDIVS + M_STEPQR (2-D grid kernels) or a linear M_VCMPWIDE on l0 (1-D kernels) in N->top.
    MBlock *Top = &N->b[N->top];
    MInst *ldiv = NULL, *step = NULL;
    for (u32 i = 0; i < Top->n; i++) {
        if (Top->ins[i].op == M_LDIVS && !ldiv) ldiv = &Top->ins[i];
        else if (Top->ins[i].op == M_STEPQR && !step) step = &Top->ins[i];
    }
    if ((ldiv != NULL) != (step != NULL)) return;
    bool has_div = ldiv != NULL;
    u32 qv = 0, rv = 0, l0 = 0, wv = 0, yv = 0, xv = 0;
    if (has_div) {
        qv = ldiv->u[0]; rv = ldiv->u[1]; l0 = ldiv->u[2]; wv = step->u[2];
        if (step->u[0] != qv || step->u[1] != rv || wv >= nv0 || ndef[wv] != 1 || defb[wv] != N->entry_b) return;
        yv = ldiv->d; xv = ldiv->d2;
        if (yv >= nv0 || xv >= nv0 || ndef[yv] != 1 || ndef[xv] != 1) return;
    } else {
        for (u32 i = 0; i < Top->n; i++) {
            MInst *m = &Top->ins[i];
            if (m->op == M_VCMPWIDE && m->l0 && m->sub == IR_LT &&
                m->u[0] < nv0 && ndef[m->u[0]] == 1 && defb[m->u[0]] == N->top) {
                l0 = m->u[0];
                break;
            }
        }
        if (!l0) return;
    }
    if (l0 >= nv0 || ndef[l0] != 1 || defb[l0] != N->top) return;
    MInst *l0_def = def[l0];
    if (l0_def->op != M_LOAD || !l0_def->has_m || l0_def->w != 0 || l0_def->sub != 0 || l0_def->aux == 8 ||
        l0_def->m.base != N->ctxp || l0_def->m.index != 0 || l0_def->m.disp != CTX_OFF(global_id)) return;

    enum { GF_NONE = 0, GF_ALL1, GF_ALL0, GF_X, GF_Y, GF_UNIF, GF_CONST, GF_MX_X, GF_MX_Y, GF_LANEIDS, GF_L0BCAST, GF_GID };
    u8 *gk = arena_array(A, u8, nv0 + 1);
    u32 *ga = arena_array(A, u32, nv0 + 1);
    u32 *ga2 = arena_array(A, u32, nv0 + 1);
    MBlock *Eb = &N->b[N->entry_b];
    for (u32 i = 0; i < Eb->n; i++) {
        MInst *m = &Eb->ins[i];
        if (!m->d || m->d >= nv0 || ndef[m->d] != 1) continue;
        if (m->op == M_VCONST && !m->w) { gk[m->d] = GF_CONST; ga[m->d] = (u32)m->imm; }
        else if (m->op == M_LANEIDS) { gk[m->d] = GF_LANEIDS; }
        else if (m->op == M_VBCAST && !m->w && m->u[0] < nv0 && ndef[m->u[0]] == 1 && defb[m->u[0]] == N->entry_b) {
            gk[m->d] = GF_UNIF; ga[m->d] = m->u[0];
        }
    }
    gk[N->entry_mask] = GF_ALL1;
    if (has_div) {
        gk[xv] = GF_X; ga[xv] = 0;
        gk[yv] = GF_Y; ga[yv] = 0;
    }

    // Walk straight-line fast path from N->top to N->latch.
    u32 cap = 128, nfast = 0;
    MInst *fast = arena_array(A, MInst, cap);
    i32 *fast_cold = arena_array(A, i32, cap);   // >= 0: index into split_cold[] for an inline M_BOUNDS_FAST
    MInst split_cold[4];
    u32 nsplit = 0;
    u32 *fmap = arena_array(A, u32, nv0 + 1);
    u8 *fdef = arena_array(A, u8, nv0 + 1);   // defined in fast path (or entry_b)
    for (u32 v = 0; v < nv0; v++) if (ndef[v] == 1 && defb[v] == N->entry_b) fdef[v] = 1;
    fdef[VR_RSP] = 1;
    u32 fast_l0 = n2_vreg(N, RC_GP);
    fmap[l0] = fast_l0;
    fdef[l0] = 1;
    u32 all1_v = 0;

    u32 r_min = 0, r_hi_pad = NL - 1;
    u32 q_min = 0, q_ub_gp = 0, q_ub_pad = 0;
    u32 lim_lens[8], nlim_lens = 0;
    u32 src_lenc = 0;
    i32 src_adj_min = 0, src_omax = 0;
    bool src_has_subw = false, src_has_addw = false, has_src_guard = false;
    bool skipped_work = false;
    bool step_emitted = false;
    u32 step_idx = UINT32_MAX;

    u8 *vis = arena_array(A, u8, nb0 + 1);
    u32 cur = N->top, steps = 0;
    bool ok = true;
    while (cur != N->latch && ok && steps++ < 64) {
        if (cur >= nb0 || vis[cur] || N->b[cur].cold) { ok = false; break; }
        vis[cur] = 1;
        MBlock *B = &N->b[cur];
        u32 next = UINT32_MAX;
        for (u32 i = 0; i < B->n && ok; i++) {
            MInst *m = &B->ins[i];
            if (m->op == M_NOP) continue;
            if (m == l0_def) continue;
            if (cur == N->top && m->op == M_LOAD && m->has_m && !m->w && !m->sub && m->aux != 8 &&
                m->m.base == N->ctxp && !m->m.index && m->m.disp == CTX_OFF(global_id) && m->d < nv0 && ndef[m->d] == 1) {
                fmap[m->d] = fast_l0; fdef[m->d] = 1; continue;
            }
            if (!has_div && cur == N->top && m->op == M_LANEIDS && m->d < nv0 && ndef[m->d] == 1) {
                gk[m->d] = GF_LANEIDS; continue;
            }
            if (!has_div && cur == N->top && m->op == M_VBCAST && !m->w && m->d < nv0 && ndef[m->d] == 1 &&
                m->u[0] < nv0 && (m->u[0] == l0 || fmap[m->u[0]] == fast_l0)) {
                gk[m->d] = GF_L0BCAST; continue;
            }
            if (m == ldiv) continue;
            if (m == step) {
                if (nfast == cap) {
                    cap *= 2;
                    MInst *nf = arena_array(A, MInst, cap); memcpy(nf, fast, sizeof(MInst) * nfast); fast = nf;
                    i32 *nc = arena_array(A, i32, cap); memcpy(nc, fast_cold, sizeof(i32) * nfast); fast_cold = nc;
                }
                step_idx = nfast;
                fast_cold[nfast] = -1;
                fast[nfast++] = *m;   // patched to M_ALUI r + 8 if r_hi_pad >= 8
                step_emitted = true;
                continue;
            }
            if (m->op == M_VCMPWIDE && m->l0 && m->sub == IR_LT && m->u[0] == l0 &&
                m->u[1] < nv0 && ndef[m->u[1]] == 1 && defb[m->u[1]] == N->entry_b && m->d < nv0 && ndef[m->d] == 1) {
                bool found = false;
                for (u32 k = 0; k < nlim_lens; k++) if (lim_lens[k] == m->u[1]) { found = true; break; }
                if (!found) {
                    if (nlim_lens >= 8) { ok = false; break; }
                    lim_lens[nlim_lens++] = m->u[1];
                }
                gk[m->d] = GF_ALL1;
                skipped_work = true;
                continue;
            }
            if (n2_vp_is_vop(m, VEX_0F, VEX_66, 0xFE) && m->d < nv0 && ndef[m->d] == 1) {   // vpaddd
                u32 u0 = m->u[0], u1 = m->u[1];
                if (u0 < nv0 && u1 < nv0) {
                    if (!has_div && ((gk[u0] == GF_L0BCAST && gk[u1] == GF_LANEIDS) || (gk[u1] == GF_L0BCAST && gk[u0] == GF_LANEIDS))) {
                        gk[m->d] = GF_GID; continue;
                    }
                    if ((gk[u0] == GF_X || gk[u0] == GF_Y) && gk[u1] == GF_CONST && ga[u1] <= 1024 && ga[u0] + ga[u1] <= 1024) {
                        gk[m->d] = gk[u0]; ga[m->d] = ga[u0] + ga[u1]; continue;
                    }
                    if ((gk[u1] == GF_X || gk[u1] == GF_Y) && gk[u0] == GF_CONST && ga[u0] <= 1024 && ga[u1] + ga[u0] <= 1024) {
                        gk[m->d] = gk[u1]; ga[m->d] = ga[u1] + ga[u0]; continue;
                    }
                }
            }
            if (has_div && n2_vp_is_vop(m, VEX_0F38, VEX_66, 0x3F) && m->d < nv0 && ndef[m->d] == 1) {   // vpmaxud
                u32 u0 = m->u[0], u1 = m->u[1];
                if (u0 < nv0 && u1 < nv0) {
                    if ((gk[u0] == GF_X || gk[u0] == GF_Y) && gk[u1] == GF_UNIF) {
                        gk[m->d] = gk[u0] == GF_X ? GF_MX_X : GF_MX_Y; ga[m->d] = u0; ga2[m->d] = ga[u1]; continue;
                    }
                    if ((gk[u1] == GF_X || gk[u1] == GF_Y) && gk[u0] == GF_UNIF) {
                        gk[m->d] = gk[u1] == GF_X ? GF_MX_X : GF_MX_Y; ga[m->d] = u1; ga2[m->d] = ga[u0]; continue;
                    }
                }
            }
            if (has_div && n2_vp_is_vop(m, VEX_0F, VEX_66, 0x76) && m->d < nv0 && ndef[m->d] == 1) {   // vpcmpeqd
                u32 u0 = m->u[0], u1 = m->u[1];
                if (u0 < nv0 && u1 < nv0) {
                    // x == 0 / y == 0
                    if ((gk[u0] == GF_X && ga[u0] == 0 && gk[u1] == GF_CONST && ga[u1] == 0) ||
                        (gk[u1] == GF_X && ga[u1] == 0 && gk[u0] == GF_CONST && ga[u0] == 0)) {
                        if (r_min < 1) r_min = 1;
                        gk[m->d] = GF_ALL0; continue;
                    }
                    if ((gk[u0] == GF_Y && ga[u0] == 0 && gk[u1] == GF_CONST && ga[u1] == 0) ||
                        (gk[u1] == GF_Y && ga[u1] == 0 && gk[u0] == GF_CONST && ga[u0] == 0)) {
                        if (q_min < 1) q_min = 1;
                        gk[m->d] = GF_ALL0; continue;
                    }
                    // vpmaxud(x + c, u) == x + c  <=>  x + c >= u  (false when r + 7 + c < u)
                    u32 mx = 0, xv2 = 0;
                    if (gk[u0] == GF_MX_X && ga[u0] == u1) { mx = u0; xv2 = u1; }
                    else if (gk[u1] == GF_MX_X && ga[u1] == u0) { mx = u1; xv2 = u0; }
                    if (mx && ga2[mx] == wv) {
                        u32 pad = (NL - 1) + ga[xv2];
                        if (pad > r_hi_pad) r_hi_pad = pad;
                        gk[m->d] = GF_ALL0; continue;
                    }
                    // vpmaxud(y + c, u) == y + c  <=>  y + c >= u  (false when q + c < u)
                    mx = 0; u32 yv2 = 0;
                    if (gk[u0] == GF_MX_Y && ga[u0] == u1) { mx = u0; yv2 = u1; }
                    else if (gk[u1] == GF_MX_Y && ga[u1] == u0) { mx = u1; yv2 = u0; }
                    if (mx && (!q_ub_gp || q_ub_gp == ga2[mx])) {
                        q_ub_gp = ga2[mx];
                        if (ga[yv2] > q_ub_pad) q_ub_pad = ga[yv2];
                        gk[m->d] = GF_ALL0; continue;
                    }
                }
            }
            if (n2_vp_is_vop(m, VEX_0F, VEX_66, 0xEB) && m->d < nv0 && ndef[m->d] == 1) {   // vpor
                u32 u0 = m->u[0], u1 = m->u[1];
                if (u0 < nv0 && u1 < nv0) {
                    if (gk[u0] == GF_ALL0 && gk[u1] == GF_ALL0) { gk[m->d] = GF_ALL0; continue; }
                    if (gk[u0] == GF_ALL1 || gk[u1] == GF_ALL1) { gk[m->d] = GF_ALL1; continue; }
                    if (gk[u0] == GF_ALL0 && fdef[u1]) { fmap[m->d] = fmap[u1] ? fmap[u1] : u1; fdef[m->d] = 1; skipped_work = true; continue; }
                    if (gk[u1] == GF_ALL0 && fdef[u0]) { fmap[m->d] = fmap[u0] ? fmap[u0] : u0; fdef[m->d] = 1; skipped_work = true; continue; }
                }
            }
            if (n2_vp_is_vop(m, VEX_0F, VEX_66, 0xDB) && m->d < nv0 && ndef[m->d] == 1) {   // vpand
                u32 u0 = m->u[0], u1 = m->u[1];
                if (u0 < nv0 && u1 < nv0) {
                    if (gk[u0] == GF_ALL1 && gk[u1] == GF_ALL1) { gk[m->d] = GF_ALL1; continue; }
                    if (gk[u0] == GF_ALL0 || gk[u1] == GF_ALL0) { gk[m->d] = GF_ALL0; continue; }
                    if (gk[u0] == GF_ALL1 && fdef[u1]) { fmap[m->d] = fmap[u1] ? fmap[u1] : u1; fdef[m->d] = 1; skipped_work = true; continue; }
                    if (gk[u1] == GF_ALL1 && fdef[u0]) { fmap[m->d] = fmap[u0] ? fmap[u0] : u0; fdef[m->d] = 1; skipped_work = true; continue; }
                }
            }
            if (n2_vp_is_vop(m, VEX_0F, VEX_66, 0xDF) && m->d < nv0 && ndef[m->d] == 1) {   // vpandn (~u0 & u1)
                u32 u0 = m->u[0], u1 = m->u[1];
                if (u0 < nv0 && u1 < nv0) {
                    if (gk[u0] == GF_ALL0 && gk[u1] == GF_ALL1) { gk[m->d] = GF_ALL1; continue; }
                    if (gk[u0] == GF_ALL1 || gk[u1] == GF_ALL0) { gk[m->d] = GF_ALL0; continue; }
                    if (gk[u0] == GF_ALL0 && fdef[u1]) { fmap[m->d] = fmap[u1] ? fmap[u1] : u1; fdef[m->d] = 1; skipped_work = true; continue; }
                }
            }
            if (n2_vp_is_vop(m, VEX_0F, VEX_66, 0xEF) && m->d < nv0 && ndef[m->d] == 1) {   // vpxor
                u32 u0 = m->u[0], u1 = m->u[1];
                if (u0 < nv0 && u1 < nv0) {
                    if (gk[u0] == GF_ALL0 && gk[u1] == GF_CONST && ga[u1] == 0xFFFFFFFFu) { gk[m->d] = GF_ALL1; continue; }
                    if (gk[u1] == GF_ALL0 && gk[u0] == GF_CONST && ga[u0] == 0xFFFFFFFFu) { gk[m->d] = GF_ALL1; continue; }
                    if (gk[u0] == GF_ALL1 && gk[u1] == GF_CONST && ga[u1] == 0xFFFFFFFFu) { gk[m->d] = GF_ALL0; continue; }
                    if (gk[u1] == GF_ALL1 && gk[u0] == GF_CONST && ga[u0] == 0xFFFFFFFFu) { gk[m->d] = GF_ALL0; continue; }
                }
            }
            if (m->op == M_VBLEND && m->u[0] < nv0 && (gk[m->u[0]] == GF_ALL1 || gk[m->u[0]] == GF_ALL0)) {
                u32 pick = gk[m->u[0]] == GF_ALL1 ? m->u[1] : m->u[2];
                if (pick >= nv0 || !fdef[pick]) { ok = false; break; }
                u32 mapped = fmap[pick] ? fmap[pick] : pick;
                if (m->d < nv0) { fmap[m->d] = mapped; fdef[m->d] = 1; gk[m->d] = gk[pick]; ga[m->d] = ga[pick]; ga2[m->d] = ga2[pick]; }
                skipped_work = true;
                continue;
            }
            if ((m->op == M_VMOV || m->op == M_MOV) && m->nu == 1 && m->u[0] < nv0 && m->d < nv0) {
                if (gk[m->u[0]] == GF_ALL1 || gk[m->u[0]] == GF_ALL0) {
                    gk[m->d] = gk[m->u[0]]; continue;
                }
                if (!fdef[m->u[0]]) { ok = false; break; }
                fmap[m->d] = fmap[m->u[0]] ? fmap[m->u[0]] : m->u[0];
                fdef[m->d] = 1;
                continue;
            }
            if (m->op == M_CLOAD && m->l0 && !m->w && m->imm8 != 8 && !m->sub && m->aux == 32) {
                u32 base = m->u[0], idx = m->u[1];
                u32 mask = m->aux2 ? m->u[2] : 0;
                if (idx == l0 && base < nv0 && fdef[base] && (!mask || (mask < nv0 && gk[mask] == GF_ALL1))) {
                    if (m->pp == 1) {
                        u32 slen = (u32)m->imm;
                        if (slen >= nv0 || ndef[slen] != 1 || defb[slen] != N->entry_b) { ok = false; break; }
                        bool found = false;
                        for (u32 k = 0; k < nlim_lens; k++) if (lim_lens[k] == slen) { found = true; break; }
                        if (!found) {
                            if (nlim_lens >= 8) { ok = false; break; }
                            lim_lens[nlim_lens++] = slen;
                        }
                    } else if (!nlim_lens) { ok = false; break; }
                    if (nfast == cap) {
                        cap *= 2;
                        MInst *nf = arena_array(A, MInst, cap); memcpy(nf, fast, sizeof(MInst) * nfast); fast = nf;
                        i32 *nc = arena_array(A, i32, cap); memcpy(nc, fast_cold, sizeof(i32) * nfast); fast_cold = nc;
                    }
                    MInst ld = { 0 };
                    u32 ndv = n2_vreg(N, RC_Y);
                    ld.op = M_VLOAD; ld.d = ndv; ld.has_m = 1;
                    ld.m = (MMem){ fmap[base] ? fmap[base] : base, fast_l0, 4, 0 };
                    ld.node = m->node;
                    if (m->d < nv0) { fmap[m->d] = ndv; fdef[m->d] = 1; gk[m->d] = GF_NONE; }
                    fast_cold[nfast] = -1;
                    fast[nfast++] = ld;
                    skipped_work = true;
                    continue;
                }
                ok = false; break;
            }
            if (m->op == M_CSTORE && m->l0 && !m->w && m->imm8 != 8) {
                u32 base = m->u[0], idx = m->u[1], at = 2;
                u32 mask = m->aux2 ? m->u[at++] : 0;
                u32 val = m->u[at];
                if (idx == l0 && nlim_lens && (!mask || (mask < nv0 && gk[mask] == GF_ALL1)) &&
                    base < nv0 && fdef[base] && val < nv0 && fdef[val]) {
                    if (nfast == cap) {
                        cap *= 2;
                        MInst *nf = arena_array(A, MInst, cap); memcpy(nf, fast, sizeof(MInst) * nfast); fast = nf;
                        i32 *nc = arena_array(A, i32, cap); memcpy(nc, fast_cold, sizeof(i32) * nfast); fast_cold = nc;
                    }
                    MInst st = { 0 };
                    st.op = M_VSTORE; st.u[0] = fmap[val] ? fmap[val] : val; st.nu = 1;
                    st.has_m = 1; st.m = (MMem){ fmap[base] ? fmap[base] : base, fast_l0, 4, 0 }; st.node = m->node;
                    fast_cold[nfast] = -1;
                    fast[nfast++] = st;
                    skipped_work = true;
                    continue;
                }
                ok = false; break;
            }
            if (!has_div && m->op == M_AOS && m->pp == 2 && !m->w && !m->sub) {
                u32 base = m->u[0], idx_l0 = m->u[m->nu - 1];
                u32 mask = m->aux2 ? m->u[2] : 0;
                if (idx_l0 == l0 && nlim_lens && base < nv0 && fdef[base] &&
                    (!mask || (mask < nv0 && gk[mask] == GF_ALL1))) {
                    if (nfast == cap) {
                        cap *= 2;
                        MInst *nf = arena_array(A, MInst, cap); memcpy(nf, fast, sizeof(MInst) * nfast); fast = nf;
                        i32 *nc = arena_array(A, i32, cap); memcpy(nc, fast_cold, sizeof(i32) * nfast); fast_cold = nc;
                    }
                    MInst cp = *m;
                    cp.pp = 3;
                    cp.u[0] = fmap[base] ? fmap[base] : base;
                    cp.u[1] = fast_l0;
                    cp.nu = 2;
                    cp.aux2 = 0;
                    cp.l0 = 1;
                    for (u32 k = 0; k < cp.nt; k++) cp.t[k] = n2_vreg(N, N->vclass[cp.t[k]]);
                    fast_cold[nfast] = -1;
                    fast[nfast++] = cp;
                    skipped_work = true;
                    continue;
                }
                ok = false; break;
            }
            // Terminators
            if (m->op == M_JMP) { next = m->tgt[0]; break; }
            if (m->op == M_BRMASK) {
                if (m->sub == 0 && ((m->u[0] < nv0 && gk[m->u[0]] == GF_ALL0) || (m->nu > 1 && m->u[1] < nv0 && gk[m->u[1]] == GF_ALL0))) {
                    skipped_work = true;
                    next = m->tgt[1];
                    break;
                }
                ok = false; break;
            }
            if (m->op == M_BOUNDS_FAST) {
                if (m->w == 3 && m->imm8 == 32 && !m->sub && m->u[0] == l0 &&
                    m->u[1] < nv0 && ndef[m->u[1]] == 1 && defb[m->u[1]] == N->entry_b) {
                    bool found = false;
                    for (u32 k = 0; k < nlim_lens; k++) if (lim_lens[k] == m->u[1]) { found = true; break; }
                    if (!found) {
                        if (nlim_lens >= 8) { ok = false; break; }
                        lim_lens[nlim_lens++] = m->u[1];
                    }
                    skipped_work = true;
                    next = m->tgt[1];
                    break;
                }
                // Non-linear bounds check (e.g. gather index) with a cold M_BOUNDS-only trap block: keep inline.
                if (!has_div && m->w != 3 && nsplit < 4 && m->tgt[0] < nb0 && N->b[m->tgt[0]].cold) {
                    MBlock *CB = &N->b[m->tgt[0]];
                    MInst *cb_bnd = NULL, *cb_jmp = NULL;
                    bool cb_ok = true;
                    for (u32 j = 0; j < CB->n; j++) {
                        MInst *cm = &CB->ins[j];
                        if (cm->op == M_NOP) continue;
                        if (cm->op == M_BOUNDS && !cb_bnd) cb_bnd = cm;
                        else if (cm->op == M_JMP && !cb_jmp && cm->tgt[0] == m->tgt[1]) cb_jmp = cm;
                        else { cb_ok = false; break; }
                    }
                    if (cb_ok && cb_bnd && cb_jmp) {
                        MInst bf = *m, bd = *cb_bnd;
                        bool ops_ok = true;
                        for (u32 k = 0; k < bf.nu && ops_ok; k++) {
                            u32 u = bf.u[k];
                            if (u < nv0 && gk[u] == GF_ALL1) {
                                if (!all1_v) all1_v = n2_vreg(N, RC_Y);
                                bf.u[k] = all1_v;
                            } else if (u < nv0 && fdef[u]) {
                                if (fmap[u]) bf.u[k] = fmap[u];
                            } else ops_ok = false;
                        }
                        for (u32 k = 0; k < bd.nu && ops_ok; k++) {
                            u32 u = bd.u[k];
                            if (u < nv0 && gk[u] == GF_ALL1) {
                                if (!all1_v) all1_v = n2_vreg(N, RC_Y);
                                bd.u[k] = all1_v;
                            } else if (u < nv0 && fdef[u]) {
                                if (fmap[u]) bd.u[k] = fmap[u];
                            } else ops_ok = false;
                        }
                        if (ops_ok) {
                            for (u32 k = 0; k < bf.nt; k++) bf.t[k] = n2_vreg(N, N->vclass[bf.t[k]]);
                            for (u32 k = 0; k < bd.nt; k++) bd.t[k] = n2_vreg(N, N->vclass[bd.t[k]]);
                            if (nfast == cap) {
                                cap *= 2;
                                MInst *nf = arena_array(A, MInst, cap); memcpy(nf, fast, sizeof(MInst) * nfast); fast = nf;
                                i32 *nc = arena_array(A, i32, cap); memcpy(nc, fast_cold, sizeof(i32) * nfast); fast_cold = nc;
                            }
                            split_cold[nsplit] = bd;
                            fast_cold[nfast] = (i32)nsplit++;
                            fast[nfast++] = bf;
                            next = m->tgt[1];
                            break;
                        }
                    }
                }
                ok = false; break;
            }
            if (has_div && m->op == M_BR) {
                u32 lenc = 0; i32 adj = 0, omax = 0; int ws = 0;
                if (n2_gf_match_guard(def, ndef, defb, nv0, N->entry_b, m->u[0], l0, wv, &lenc, &adj, &omax, &ws) &&
                    (!has_src_guard || src_lenc == lenc)) {
                    if (!has_src_guard) { src_lenc = lenc; src_adj_min = adj; src_omax = omax; has_src_guard = true; }
                    else { if (adj < src_adj_min) src_adj_min = adj; if (omax > src_omax) src_omax = omax; }
                    if (ws < 0) src_has_subw = true;
                    if (ws > 0) src_has_addw = true;
                    next = m->tgt[0];
                    break;
                }
                ok = false; break;
            }
            // Only allow pure arithmetic/load ops in the fast path (plus aos_area stack stores and 1-D gathers).
            switch (m->op) {
            case M_VLOAD: case M_VOP: case M_FMA: case M_VMINMAX: case M_VSHIFTI: case M_CVTI2F: case M_VF2I:
            case M_ALU: case M_ALUI: case M_IMUL: case M_SHIFTI: case M_NORM: case M_LEA: case M_SETCC:
            case M_MOVI: case M_VCONST: case M_VBCAST: case M_MINMAXI: case M_ABSI:
            case M_VBLEND:
                break;
            case M_VSTORE:
                if (!m->has_m || m->m.base != VR_RSP || m->m.index != 0) ok = false;
                break;
            case M_GATHER:
                if (has_div) ok = false;
                break;
            default:
                ok = false; break;
            }
            if (!ok) break;
            // Verify all uses are available (never x_vec/y_vec or skipped values; M_GATHER may map GF_ALL1 -> all1_v).
            u32 us[8];
            u32 nu = n2_uses(m, us);
            for (u32 k = 0; k < nu && ok; k++) {
                if (us[k] >= nv0) { ok = false; break; }
                if (fdef[us[k]]) continue;
                if (m->op == M_GATHER && gk[us[k]] == GF_ALL1) continue;
                ok = false;
            }
            if (!ok) break;
            MInst cp = *m;
            for (u32 k = 0; k < cp.nu; k++) {
                u32 u = cp.u[k];
                if (u < nv0 && !fdef[u] && m->op == M_GATHER && gk[u] == GF_ALL1) {
                    if (!all1_v) all1_v = n2_vreg(N, RC_Y);
                    cp.u[k] = all1_v;
                } else if (u < nv0 && fmap[u]) cp.u[k] = fmap[u];
            }
            if (cp.has_m) {
                if (cp.m.base < nv0 && fmap[cp.m.base]) cp.m.base = fmap[cp.m.base];
                if (cp.m.index < nv0 && fmap[cp.m.index]) cp.m.index = fmap[cp.m.index];
            }
            if (cp.d) {
                u32 ndv = n2_vreg(N, N->vclass[cp.d]);
                if (cp.d < nv0) { fmap[cp.d] = ndv; fdef[cp.d] = 1; gk[cp.d] = GF_NONE; }
                cp.d = ndv;
            }
            if (cp.d2) {
                u32 ndv2 = n2_vreg(N, N->vclass[cp.d2]);
                if (cp.d2 < nv0) { fmap[cp.d2] = ndv2; fdef[cp.d2] = 1; gk[cp.d2] = GF_NONE; }
                cp.d2 = ndv2;
            }
            for (u32 k = 0; k < cp.nt; k++) cp.t[k] = n2_vreg(N, N->vclass[cp.t[k]]);
            if (nfast == cap) {
                cap *= 2;
                MInst *nf = arena_array(A, MInst, cap); memcpy(nf, fast, sizeof(MInst) * nfast); fast = nf;
                i32 *nc = arena_array(A, i32, cap); memcpy(nc, fast_cold, sizeof(i32) * nfast); fast_cold = nc;
            }
            fast_cold[nfast] = -1;
            fast[nfast++] = cp;
        }
        if (next == UINT32_MAX) { ok = false; break; }
        cur = next;
    }
    if (!ok || cur != N->latch || !skipped_work || (has_div && !step_emitted) || !nlim_lens) return;
    if (has_div && r_hi_pad >= NL && step_idx != UINT32_MAX) {
        // r + 8 < w is proven on the fast path, so M_STEPQR simplifies to r += 8 (q unchanged).
        MInst *st = &fast[step_idx];
        u32 node = st->node;
        memset(st, 0, sizeof *st);
        st->op = M_ALUI; st->d = rv; st->u[0] = rv; st->nu = 1; st->sub = A_ADD; st->imm = NL; st->node = node;
    }

    // Check burst eligibility before emitting entry_b code (nsplit requires can_burst).
    u32 wg_gangs = N->f->group[0] / NL;
    bool can_burst = (!has_div || (r_hi_pad >= NL && step_idx != UINT32_MAX)) && wg_gangs >= 1 && !(wg_gangs & (wg_gangs - 1));
    if (can_burst) {
        for (u32 b = 0; b < nb0 && can_burst; b++) for (u32 i = 0; i < N->b[b].n && can_burst; i++) {
            MInst *m = &N->b[b].ins[i];
            if (m->op == M_NOP) continue;
            if (m->op == M_CALL || m->op == M_CALLX || m->op == M_BARRIER || m->op == M_DISPATCH ||
                (m->op == M_MOV && m->u[0] == N->ctxp)) { can_burst = false; break; }
            if (m->has_m && m->m.base == N->ctxp) {
                if (!(m->op == M_LOAD && !m->sub && m->aux != 8 && !m->m.index && m->m.disp == CTX_OFF(global_id)))
                    can_burst = false;
            }
        }
        if (has_div) {
            for (u32 i = 0; i < nfast && can_burst; i++) {
                if (i == step_idx) continue;
                u32 us[8], ds[8];
                u32 nu = n2_uses(&fast[i], us), nd = n2_defs(&fast[i], ds);
                for (u32 k = 0; k < nu; k++) if (us[k] == qv || us[k] == rv) can_burst = false;
                for (u32 k = 0; k < nd; k++) if (ds[k] == qv || ds[k] == rv) can_burst = false;
            }
        }
    }
    if (nsplit && !can_burst) return;

    // Hoist fast-path invariant limits into N->entry_b (before its terminator jump).
    MInst ei[64];
    memset(ei, 0, sizeof ei);
    u32 nei = 0;
    if (all1_v) {
        ei[nei].op = M_VCONST; ei[nei].d = all1_v; ei[nei].imm = 0xFFFFFFFFu; nei++;
    }
    // em_ok = (vmovmskps(entry_mask) == 0xFF)
    u32 em_m = n2_vreg(N, RC_GP), cff = n2_vreg(N, RC_GP), em_ok = n2_vreg(N, RC_GP);
    ei[nei].op = M_VMOVMSK; ei[nei].d = em_m; ei[nei].u[0] = N->entry_mask; ei[nei].nu = 1; nei++;
    ei[nei].op = M_MOVI; ei[nei].d = cff; ei[nei].imm = 0xFF; nei++;
    ei[nei].op = M_SETCC; ei[nei].d = em_ok; ei[nei].u[0] = em_m; ei[nei].u[1] = cff; ei[nei].nu = 2; ei[nei].sub = CC_E; nei++;

    u32 r_lim = 0, q_lim = 0;
    if (has_div) {
        // w_ok = (w - 8 <= 0x7FFFFFE8)
        u32 wsub = n2_vreg(N, RC_GP), wmax = n2_vreg(N, RC_GP), w_ok = n2_vreg(N, RC_GP), both_ok = n2_vreg(N, RC_GP);
        ei[nei].op = M_ALUI; ei[nei].d = wsub; ei[nei].u[0] = wv; ei[nei].nu = 1; ei[nei].sub = A_SUB; ei[nei].imm = NL; nei++;
        ei[nei].op = M_MOVI; ei[nei].d = wmax; ei[nei].imm = 0x7FFFFFE8; nei++;
        ei[nei].op = M_SETCC; ei[nei].d = w_ok; ei[nei].u[0] = wsub; ei[nei].u[1] = wmax; ei[nei].nu = 2; ei[nei].sub = CC_BE; nei++;
        ei[nei].op = M_ALU; ei[nei].d = both_ok; ei[nei].u[0] = em_ok; ei[nei].u[1] = w_ok; ei[nei].nu = 2; ei[nei].sub = A_AND; nei++;
        // r_lim = both_ok ? (max_u(w, r_min + r_hi_pad) - (r_min + r_hi_pad)) : 0
        i64 r_span = (i64)r_min + (i64)r_hi_pad;
        u32 rsv = n2_vreg(N, RC_GP), rmx = n2_vreg(N, RC_GP), rraw = n2_vreg(N, RC_GP), czero = n2_vreg(N, RC_GP);
        r_lim = n2_vreg(N, RC_GP);
        ei[nei].op = M_MOVI; ei[nei].d = rsv; ei[nei].imm = r_span; nei++;
        ei[nei].op = M_MINMAXI; ei[nei].d = rmx; ei[nei].u[0] = wv; ei[nei].u[1] = rsv; ei[nei].nu = 2; ei[nei].sub = 1; nei++;
        ei[nei].op = M_ALUI; ei[nei].d = rraw; ei[nei].u[0] = rmx; ei[nei].nu = 1; ei[nei].sub = A_SUB; ei[nei].imm = r_span; nei++;
        ei[nei].op = M_MOVI; ei[nei].d = czero; ei[nei].imm = 0; nei++;
        ei[nei].op = M_CMOV; ei[nei].d = r_lim; ei[nei].u[0] = both_ok; ei[nei].u[1] = rraw; ei[nei].u[2] = czero; ei[nei].nu = 3; nei++;
        // q_lim (when q has an upper bound): max_u(q_ub_gp, q_min + q_ub_pad) - (q_min + q_ub_pad)
        if (q_ub_gp) {
            i64 q_span = (i64)q_min + (i64)q_ub_pad;
            u32 qsv = n2_vreg(N, RC_GP), qmx = n2_vreg(N, RC_GP);
            q_lim = n2_vreg(N, RC_GP);
            ei[nei].op = M_MOVI; ei[nei].d = qsv; ei[nei].imm = q_span; nei++;
            ei[nei].op = M_MINMAXI; ei[nei].d = qmx; ei[nei].u[0] = q_ub_gp; ei[nei].u[1] = qsv; ei[nei].nu = 2; ei[nei].sub = 1; nei++;
            ei[nei].op = M_ALUI; ei[nei].d = q_lim; ei[nei].u[0] = qmx; ei[nei].nu = 1; ei[nei].sub = A_SUB; ei[nei].imm = q_span; nei++;
        }
    }
    // out_lim = (has_div ? 1 : em_ok) ? (max_u(min_u(lim_lens..., 2^32), 7) - 7) : 0
    u32 c232 = n2_vreg(N, RC_GP);
    ei[nei].op = M_MOVI; ei[nei].d = c232; ei[nei].imm = 0x100000000LL; nei++;
    u32 oc = c232;
    for (u32 k = 0; k < nlim_lens; k++) {
        u32 oc2 = n2_vreg(N, RC_GP);
        ei[nei].op = M_MINMAXI; ei[nei].d = oc2; ei[nei].u[0] = lim_lens[k]; ei[nei].u[1] = oc; ei[nei].nu = 2; ei[nei].sub = 0; nei++;
        oc = oc2;
    }
    u32 c7 = n2_vreg(N, RC_GP), omx = n2_vreg(N, RC_GP), out_raw = n2_vreg(N, RC_GP);
    ei[nei].op = M_MOVI; ei[nei].d = c7; ei[nei].imm = NL - 1; nei++;
    ei[nei].op = M_MINMAXI; ei[nei].d = omx; ei[nei].u[0] = oc; ei[nei].u[1] = c7; ei[nei].nu = 2; ei[nei].sub = 1; nei++;
    ei[nei].op = M_ALUI; ei[nei].d = out_raw; ei[nei].u[0] = omx; ei[nei].nu = 1; ei[nei].sub = A_SUB; ei[nei].imm = NL - 1; nei++;
    u32 out_lim = out_raw;
    if (!has_div) {
        u32 cz0 = n2_vreg(N, RC_GP);
        out_lim = n2_vreg(N, RC_GP);
        ei[nei].op = M_MOVI; ei[nei].d = cz0; ei[nei].imm = 0; nei++;
        ei[nei].op = M_CMOV; ei[nei].d = out_lim; ei[nei].u[0] = em_ok; ei[nei].u[1] = out_raw; ei[nei].u[2] = cz0; ei[nei].nu = 3; nei++;
    }
    // src_lim = max_u(src_lenc, span_all) - span_all
    u32 src_lim = 0;
    if (has_div && has_src_guard) {
        u32 wm = (u32)src_has_subw + (u32)src_has_addw;
        i64 cspan = (i64)src_omax - (i64)src_adj_min + (i64)(NL - 1);
        u32 span_v = n2_vreg(N, RC_GP);
        if (wm == 0) {
            ei[nei].op = M_MOVI; ei[nei].d = span_v; ei[nei].imm = cspan; nei++;
        } else if (wm == 1) {
            ei[nei].op = M_ALUI; ei[nei].d = span_v; ei[nei].u[0] = wv; ei[nei].nu = 1; ei[nei].sub = A_ADD; ei[nei].imm = cspan; nei++;
        } else {
            u32 w2 = n2_vreg(N, RC_GP);
            ei[nei].op = M_SHIFTI; ei[nei].d = w2; ei[nei].u[0] = wv; ei[nei].nu = 1; ei[nei].sub = SH_SHL; ei[nei].imm8 = 1; nei++;
            ei[nei].op = M_ALUI; ei[nei].d = span_v; ei[nei].u[0] = w2; ei[nei].nu = 1; ei[nei].sub = A_ADD; ei[nei].imm = cspan; nei++;
        }
        u32 smx = n2_vreg(N, RC_GP);
        src_lim = n2_vreg(N, RC_GP);
        ei[nei].op = M_MINMAXI; ei[nei].d = smx; ei[nei].u[0] = src_lenc; ei[nei].u[1] = span_v; ei[nei].nu = 2; ei[nei].sub = 1; nei++;
        ei[nei].op = M_ALU; ei[nei].d = src_lim; ei[nei].u[0] = smx; ei[nei].u[1] = span_v; ei[nei].nu = 2; ei[nei].sub = A_SUB; nei++;
    }
    // Insert ei[] before N->entry_b's terminator.
    {
        MBlock *E = &N->b[N->entry_b];
        u32 at = E->n ? E->n - 1 : 0;
        MInst *eins = arena_array(A, MInst, E->n + nei);
        memcpy(eins, E->ins, sizeof(MInst) * at);
        memcpy(eins + at, ei, sizeof(MInst) * nei);
        if (E->n) eins[at + nei] = E->ins[at];
        E->ins = eins; E->n += nei; E->cap = E->n;
    }

    // Build guard blocks g[0..ng-1] -> fast path -> N->latch (failure jumps to old_top).
    u32 old_top = N->top;
    u32 fast_b = n2_block(N);
    u32 inner_b = can_burst ? n2_block(N) : UINT32_MAX;
    u32 post_b = can_burst ? n2_block(N) : UINT32_MAX;
    u32 inner_nexts[4], ninner_nexts = 0;
    u32 inner_colds[4], ninner_colds = 0;
    u32 gblks[5], ng = 0;
    if (has_div) {
        gblks[ng++] = n2_block(N);                           // load fast_l0 + r check
        if (q_ub_gp || q_min > 0) gblks[ng++] = n2_block(N); // q check
        gblks[ng++] = n2_block(N);                           // out_lim check
        if (has_src_guard) gblks[ng++] = n2_block(N);        // src guard
    } else {
        gblks[ng++] = n2_block(N);                           // load fast_l0 + out_lim check
    }

    u32 gi = 0, rchk_v = rv, tsrc_v = fast_l0;
    if (has_div) {
        // Populate g0: fast_l0 load + r check
        {
            MBlock *G = &N->b[gblks[gi]];
            u32 nxt = gi + 1 < ng ? gblks[gi + 1] : fast_b;
            MInst *ins = arena_array(A, MInst, 4);
            memset(ins, 0, sizeof(MInst) * 4);
            u32 n = 0;
            ins[n] = *l0_def; ins[n].d = fast_l0; n++;
            u32 rchk = rv;
            if (r_min) {
                rchk = n2_vreg(N, RC_GP);
                ins[n].op = M_ALUI; ins[n].d = rchk; ins[n].u[0] = rv; ins[n].nu = 1; ins[n].sub = A_SUB; ins[n].imm = (i64)r_min; n++;
            }
            rchk_v = rchk;
            u32 cc = n2_vreg(N, RC_GP);
            ins[n].op = M_SETCC; ins[n].d = cc; ins[n].u[0] = rchk; ins[n].u[1] = r_lim; ins[n].nu = 2; ins[n].sub = CC_B; n++;
            ins[n].op = M_BR; ins[n].u[0] = cc; ins[n].nu = 1; ins[n].tgt[0] = nxt; ins[n].tgt[1] = old_top; n++;
            G->ins = ins; G->n = G->cap = n; G->succ[0] = nxt; G->succ[1] = old_top; G->nsucc = 2;
            gi++;
        }
        // Populate q check
        if (q_ub_gp || q_min > 0) {
            MBlock *G = &N->b[gblks[gi]];
            u32 nxt = gi + 1 < ng ? gblks[gi + 1] : fast_b;
            MInst *ins = arena_array(A, MInst, 4);
            memset(ins, 0, sizeof(MInst) * 4);
            u32 n = 0;
            if (q_ub_gp) {
                u32 qchk = qv;
                if (q_min) {
                    qchk = n2_vreg(N, RC_GP);
                    ins[n].op = M_ALUI; ins[n].d = qchk; ins[n].u[0] = qv; ins[n].nu = 1; ins[n].sub = A_SUB; ins[n].imm = (i64)q_min; n++;
                }
                u32 cc = n2_vreg(N, RC_GP);
                ins[n].op = M_SETCC; ins[n].d = cc; ins[n].u[0] = qchk; ins[n].u[1] = q_lim; ins[n].nu = 2; ins[n].sub = CC_B; n++;
                ins[n].op = M_BR; ins[n].u[0] = cc; ins[n].nu = 1; ins[n].tgt[0] = nxt; ins[n].tgt[1] = old_top; n++;
            } else {
                u32 qm = n2_vreg(N, RC_GP), cc = n2_vreg(N, RC_GP);
                ins[n].op = M_MOVI; ins[n].d = qm; ins[n].imm = (i64)q_min; n++;
                ins[n].op = M_SETCC; ins[n].d = cc; ins[n].u[0] = qv; ins[n].u[1] = qm; ins[n].nu = 2; ins[n].sub = CC_AE; n++;
                ins[n].op = M_BR; ins[n].u[0] = cc; ins[n].nu = 1; ins[n].tgt[0] = nxt; ins[n].tgt[1] = old_top; n++;
            }
            G->ins = ins; G->n = G->cap = n; G->succ[0] = nxt; G->succ[1] = old_top; G->nsucc = 2;
            gi++;
        }
        // Populate out_lim check: fast_l0 < out_lim
        {
            MBlock *G = &N->b[gblks[gi]];
            u32 nxt = gi + 1 < ng ? gblks[gi + 1] : fast_b;
            MInst *ins = arena_array(A, MInst, 2);
            memset(ins, 0, sizeof(MInst) * 2);
            u32 cc = n2_vreg(N, RC_GP);
            ins[0].op = M_SETCC; ins[0].d = cc; ins[0].u[0] = fast_l0; ins[0].u[1] = out_lim; ins[0].nu = 2; ins[0].sub = CC_B;
            ins[1].op = M_BR; ins[1].u[0] = cc; ins[1].nu = 1; ins[1].tgt[0] = nxt; ins[1].tgt[1] = old_top;
            G->ins = ins; G->n = G->cap = 2; G->succ[0] = nxt; G->succ[1] = old_top; G->nsucc = 2;
            gi++;
        }
        // Populate src combined guard: (u64(fast_l0) - (subw ? w : 0) + src_adj_min) < src_lim
        if (has_src_guard) {
            MBlock *G = &N->b[gblks[gi]];
            MInst *ins = arena_array(A, MInst, 4);
            memset(ins, 0, sizeof(MInst) * 4);
            u32 n = 0, tv = fast_l0;
            if (src_has_subw) {
                u32 t1 = n2_vreg(N, RC_GP);
                ins[n].op = M_ALU; ins[n].d = t1; ins[n].u[0] = tv; ins[n].u[1] = wv; ins[n].nu = 2; ins[n].sub = A_SUB; n++;
                tv = t1;
            }
            if (src_adj_min) {
                u32 t2 = n2_vreg(N, RC_GP);
                ins[n].op = M_ALUI; ins[n].d = t2; ins[n].u[0] = tv; ins[n].nu = 1; ins[n].sub = A_ADD; ins[n].imm = src_adj_min; n++;
                tv = t2;
            }
            tsrc_v = tv;
            u32 cc = n2_vreg(N, RC_GP);
            ins[n].op = M_SETCC; ins[n].d = cc; ins[n].u[0] = tv; ins[n].u[1] = src_lim; ins[n].nu = 2; ins[n].sub = CC_B; n++;
            ins[n].op = M_BR; ins[n].u[0] = cc; ins[n].nu = 1; ins[n].tgt[0] = fast_b; ins[n].tgt[1] = old_top; n++;
            G->ins = ins; G->n = G->cap = n; G->succ[0] = fast_b; G->succ[1] = old_top; G->nsucc = 2;
            gi++;
        }
    } else {
        // 1-D fast guard: load fast_l0; if (fast_l0 < out_lim) goto fast_b else goto old_top
        MBlock *G = &N->b[gblks[0]];
        MInst *ins = arena_array(A, MInst, 3);
        memset(ins, 0, sizeof(MInst) * 3);
        ins[0] = *l0_def; ins[0].d = fast_l0;
        u32 cc = n2_vreg(N, RC_GP);
        ins[1].op = M_SETCC; ins[1].d = cc; ins[1].u[0] = fast_l0; ins[1].u[1] = out_lim; ins[1].nu = 2; ins[1].sub = CC_B;
        ins[2].op = M_BR; ins[2].u[0] = cc; ins[2].nu = 1; ins[2].tgt[0] = fast_b; ins[2].tgt[1] = old_top;
        G->ins = ins; G->n = G->cap = 3; G->succ[0] = fast_b; G->succ[1] = old_top; G->nsucc = 2;
    }

    if (can_burst) {
        u8 wg_sh = 0;
        while ((1u << wg_sh) < wg_gangs) wg_sh++;
        u8 wg_lanes_sh = (u8)(wg_sh + 3);
        // Build pre_b (fast_b): compute burst count k >= 1, l0_cur, l0_end, and strength-reduced/localized bases.
        MInst pre[96];
        memset(pre, 0, sizeof pre);
        u32 np = 0;
        u32 dout = n2_vreg(N, RC_GP);
        pre[np].op = M_ALU; pre[np].d = dout; pre[np].u[0] = out_lim; pre[np].u[1] = fast_l0; pre[np].nu = 2; pre[np].sub = A_SUB; np++;
        u32 dmin = dout;
        if (has_div) {
            u32 dr = n2_vreg(N, RC_GP), dmin1 = n2_vreg(N, RC_GP);
            pre[np].op = M_ALU; pre[np].d = dr; pre[np].u[0] = r_lim; pre[np].u[1] = rchk_v; pre[np].nu = 2; pre[np].sub = A_SUB; np++;
            pre[np].op = M_MINMAXI; pre[np].d = dmin1; pre[np].u[0] = dr; pre[np].u[1] = dout; pre[np].nu = 2; pre[np].sub = 0; np++;
            dmin = dmin1;
            if (has_src_guard) {
                u32 dsrc = n2_vreg(N, RC_GP), dmin2 = n2_vreg(N, RC_GP);
                pre[np].op = M_ALU; pre[np].d = dsrc; pre[np].u[0] = src_lim; pre[np].u[1] = tsrc_v; pre[np].nu = 2; pre[np].sub = A_SUB; np++;
                pre[np].op = M_MINMAXI; pre[np].d = dmin2; pre[np].u[0] = dmin; pre[np].u[1] = dsrc; pre[np].nu = 2; pre[np].sub = 0; np++;
                dmin = dmin2;
            }
        }
        // k_lim = ((d_min - 1) >> 3) + 1
        u32 dm1 = n2_vreg(N, RC_GP), dsh = n2_vreg(N, RC_GP), klim = n2_vreg(N, RC_GP);
        pre[np].op = M_ALUI; pre[np].d = dm1; pre[np].u[0] = dmin; pre[np].nu = 1; pre[np].sub = A_SUB; pre[np].imm = 1; np++;
        pre[np].op = M_SHIFTI; pre[np].d = dsh; pre[np].u[0] = dm1; pre[np].nu = 1; pre[np].sub = SH_SHR; pre[np].imm8 = 3; np++;
        pre[np].op = M_ALUI; pre[np].d = klim; pre[np].u[0] = dsh; pre[np].nu = 1; pre[np].sub = A_ADD; pre[np].imm = 1; np++;
        // rem_total = rem_wg + (ex << wg_sh)
        u32 s0 = n2_vreg(N, RC_GP), ge = n2_vreg(N, RC_GP), c1 = n2_vreg(N, RC_GP);
        u32 s_lt = n2_vreg(N, RC_GP), rwg_raw = n2_vreg(N, RC_GP), rem_wg = n2_vreg(N, RC_GP);
        pre[np].op = M_LOAD; pre[np].d = s0; pre[np].has_m = 1; pre[np].m = (MMem){ N->ctxp, 0, 1, CTX_OFF(subgroup) }; pre[np].aux = 4; np++;
        pre[np].op = M_LOAD; pre[np].d = ge; pre[np].has_m = 1; pre[np].m = (MMem){ N->ctxp, 0, 1, CTX_OFF(gang_end) }; pre[np].aux = 4; np++;
        pre[np].op = M_SETCC; pre[np].d = s_lt; pre[np].u[0] = s0; pre[np].u[1] = ge; pre[np].nu = 2; pre[np].sub = CC_B; np++;
        pre[np].op = M_ALU; pre[np].d = rwg_raw; pre[np].u[0] = ge; pre[np].u[1] = s0; pre[np].nu = 2; pre[np].sub = A_SUB; np++;
        pre[np].op = M_MOVI; pre[np].d = c1; pre[np].imm = 1; np++;
        pre[np].op = M_CMOV; pre[np].d = rem_wg; pre[np].u[0] = s_lt; pre[np].u[1] = rwg_raw; pre[np].u[2] = c1; pre[np].nu = 3; np++;
        u32 gid = n2_vreg(N, RC_GP), gend = n2_vreg(N, RC_GP), cwgg = n2_vreg(N, RC_GP);
        u32 g_lt = n2_vreg(N, RC_GP), ge_eq = n2_vreg(N, RC_GP), s_wlt = n2_vreg(N, RC_GP);
        u32 ok1 = n2_vreg(N, RC_GP), ok_ex = n2_vreg(N, RC_GP), gdif = n2_vreg(N, RC_GP), ex_raw = n2_vreg(N, RC_GP);
        u32 cz = n2_vreg(N, RC_GP), ex = n2_vreg(N, RC_GP), rem_tot = n2_vreg(N, RC_GP);
        pre[np].op = M_LOAD; pre[np].d = gid; pre[np].has_m = 1; pre[np].m = (MMem){ N->ctxp, 0, 1, CTX_OFF(group_id) }; pre[np].aux = 4; np++;
        pre[np].op = M_LOAD; pre[np].d = gend; pre[np].has_m = 1; pre[np].m = (MMem){ N->ctxp, 0, 1, CTX_OFF(group_end) }; pre[np].aux = 4; np++;
        pre[np].op = M_MOVI; pre[np].d = cwgg; pre[np].imm = wg_gangs; np++;
        pre[np].op = M_SETCC; pre[np].d = g_lt; pre[np].u[0] = gid; pre[np].u[1] = gend; pre[np].nu = 2; pre[np].sub = CC_B; np++;
        pre[np].op = M_SETCC; pre[np].d = ge_eq; pre[np].u[0] = ge; pre[np].u[1] = cwgg; pre[np].nu = 2; pre[np].sub = CC_E; np++;
        pre[np].op = M_SETCC; pre[np].d = s_wlt; pre[np].u[0] = s0; pre[np].u[1] = cwgg; pre[np].nu = 2; pre[np].sub = CC_B; np++;
        pre[np].op = M_ALU; pre[np].d = ok1; pre[np].u[0] = g_lt; pre[np].u[1] = ge_eq; pre[np].nu = 2; pre[np].sub = A_AND; np++;
        pre[np].op = M_ALU; pre[np].d = ok_ex; pre[np].u[0] = ok1; pre[np].u[1] = s_wlt; pre[np].nu = 2; pre[np].sub = A_AND; np++;
        pre[np].op = M_ALU; pre[np].d = gdif; pre[np].u[0] = gend; pre[np].u[1] = gid; pre[np].nu = 2; pre[np].sub = A_SUB; np++;
        pre[np].op = M_ALUI; pre[np].d = ex_raw; pre[np].u[0] = gdif; pre[np].nu = 1; pre[np].sub = A_SUB; pre[np].imm = 1; np++;
        pre[np].op = M_MOVI; pre[np].d = cz; pre[np].imm = 0; np++;
        pre[np].op = M_CMOV; pre[np].d = ex; pre[np].u[0] = ok_ex; pre[np].u[1] = ex_raw; pre[np].u[2] = cz; pre[np].nu = 3; np++;
        u32 ex_g = ex;
        if (wg_sh) {
            ex_g = n2_vreg(N, RC_GP);
            pre[np].op = M_SHIFTI; pre[np].d = ex_g; pre[np].u[0] = ex; pre[np].nu = 1; pre[np].sub = SH_SHL; pre[np].imm8 = wg_sh; np++;
        }
        pre[np].op = M_ALU; pre[np].d = rem_tot; pre[np].u[0] = rem_wg; pre[np].u[1] = ex_g; pre[np].nu = 2; pre[np].sub = A_ADD; np++;
        // k = min_u(klim, rem_tot); step_lanes = k << 3; l0_end = fast_l0 + step_lanes; l0_cur = fast_l0
        u32 kv = n2_vreg(N, RC_GP), step_l = n2_vreg(N, RC_GP), l0_end = n2_vreg(N, RC_GP), l0_cur = n2_vreg(N, RC_GP);
        pre[np].op = M_MINMAXI; pre[np].d = kv; pre[np].u[0] = klim; pre[np].u[1] = rem_tot; pre[np].nu = 2; pre[np].sub = 0; np++;
        pre[np].op = M_SHIFTI; pre[np].d = step_l; pre[np].u[0] = kv; pre[np].nu = 1; pre[np].sub = SH_SHL; pre[np].imm8 = 3; np++;
        pre[np].op = M_ALU; pre[np].d = l0_end; pre[np].u[0] = fast_l0; pre[np].u[1] = step_l; pre[np].nu = 2; pre[np].sub = A_ADD; np++;
        pre[np].op = M_MOV; pre[np].d = l0_cur; pre[np].u[0] = fast_l0; pre[np].nu = 1; np++;

        // Strength-reduce M_VLOAD [base + (fast_l0 +/- w)*4 + disp] -> [(base +/- w*4) + l0_cur*4 + disp],
        // strength-reduce M_AOS (pp == 3) bases into stepping byte pointers (ptr += 8 * es),
        // and localize invariant M_VLOAD/M_VSTORE/M_GATHER bases into pre_b so they stay in GP regs inside inner_b.
        u32 fmax = N->nvreg + 1;
        MInst **fdefi = arena_array(A, MInst *, fmax);
        for (u32 i = 0; i < nfast; i++) if (fast[i].d && fast[i].d < fmax) fdefi[fast[i].d] = &fast[i];
        u32 sr_base[8], sr_res[8], nsr = 0;
        int sr_sign[8];
        u32 loc_base[8], loc_res[8], nloc = 0;
        u32 aos_base[4], aos_es[4], aos_ptr[4], naos = 0;
        u32 w4v = 0;
        for (u32 i = 0; i < nfast; i++) {
            MInst *m = &fast[i];
            if (m->op == M_AOS && m->pp == 3 && m->nu == 2 && m->u[1] == fast_l0 &&
                m->u[0] < nv0 && ndef[m->u[0]] == 1 && defb[m->u[0]] == N->entry_b) {
                u32 ap = 0;
                for (u32 s = 0; s < naos; s++) if (aos_base[s] == m->u[0] && aos_es[s] == m->aux) { ap = aos_ptr[s]; break; }
                if (!ap && naos < 4 && np + 3 < 95) {
                    u32 esv = n2_vreg(N, RC_GP), offv = n2_vreg(N, RC_GP);
                    ap = n2_vreg(N, RC_GP);
                    pre[np].op = M_MOVI; pre[np].d = esv; pre[np].imm = (i64)m->aux; np++;
                    pre[np].op = M_IMUL; pre[np].d = offv; pre[np].u[0] = fast_l0; pre[np].u[1] = esv; pre[np].nu = 2; np++;
                    pre[np].op = M_ALU; pre[np].d = ap; pre[np].u[0] = m->u[0]; pre[np].u[1] = offv; pre[np].nu = 2; pre[np].sub = A_ADD; np++;
                    aos_base[naos] = m->u[0]; aos_es[naos] = m->aux; aos_ptr[naos] = ap; naos++;
                }
                if (ap) { m->u[0] = ap; m->nu = 1; }
                continue;
            }
            if (m->op == M_GATHER && m->u[0] < nv0 && ndef[m->u[0]] == 1 && defb[m->u[0]] == N->entry_b) {
                u32 lb = 0;
                for (u32 s = 0; s < nloc; s++) if (loc_base[s] == m->u[0]) { lb = loc_res[s]; break; }
                if (!lb && nloc < 8 && np + 1 < 95) {
                    lb = n2_vreg(N, RC_GP);
                    pre[np].op = M_MOV; pre[np].d = lb; pre[np].u[0] = m->u[0]; pre[np].nu = 1; np++;
                    loc_base[nloc] = m->u[0]; loc_res[nloc] = lb; nloc++;
                }
                if (lb) m->u[0] = lb;
                continue;
            }
            if ((m->op != M_VLOAD && m->op != M_VSTORE) || !m->has_m || !m->m.base) continue;
            if (m->m.base >= nv0 || ndef[m->m.base] != 1 || defb[m->m.base] != N->entry_b) continue;
            bool did_sr = false;
            if (has_div && m->op == M_VLOAD && m->m.scale == 4 && m->m.index && m->m.index < fmax && fdefi[m->m.index]) {
                MInst *di = fdefi[m->m.index];
                if (di->op == M_NORM && !di->sub && di->imm8 == 32 && di->u[0] < fmax && fdefi[di->u[0]]) di = fdefi[di->u[0]];
                int sign = 0;
                if (di->op == M_ALU && di->nu == 2) {
                    if (di->sub == A_SUB && di->u[0] == fast_l0 && di->u[1] == wv) sign = -1;
                    else if (di->sub == A_ADD && ((di->u[0] == fast_l0 && di->u[1] == wv) || (di->u[1] == fast_l0 && di->u[0] == wv))) sign = 1;
                }
                if (sign) {
                    u32 nb_reg = 0;
                    for (u32 s = 0; s < nsr; s++) if (sr_base[s] == m->m.base && sr_sign[s] == sign) { nb_reg = sr_res[s]; break; }
                    if (!nb_reg && nsr < 8) {
                        if (!w4v) {
                            w4v = n2_vreg(N, RC_GP);
                            pre[np].op = M_SHIFTI; pre[np].d = w4v; pre[np].u[0] = wv; pre[np].nu = 1; pre[np].sub = SH_SHL; pre[np].imm8 = 2; np++;
                        }
                        nb_reg = n2_vreg(N, RC_GP);
                        pre[np].op = M_ALU; pre[np].d = nb_reg; pre[np].u[0] = m->m.base; pre[np].u[1] = w4v; pre[np].nu = 2;
                        pre[np].sub = sign < 0 ? A_SUB : A_ADD; np++;
                        sr_base[nsr] = m->m.base; sr_sign[nsr] = sign; sr_res[nsr] = nb_reg; nsr++;
                    }
                    if (nb_reg) { m->m.base = nb_reg; m->m.index = fast_l0; did_sr = true; }
                }
            }
            if (!did_sr) {
                u32 lb = 0;
                for (u32 s = 0; s < nloc; s++) if (loc_base[s] == m->m.base) { lb = loc_res[s]; break; }
                if (!lb && nloc < 8 && np + 1 < 95) {
                    lb = n2_vreg(N, RC_GP);
                    pre[np].op = M_MOV; pre[np].d = lb; pre[np].u[0] = m->m.base; pre[np].nu = 1; np++;
                    loc_base[nloc] = m->m.base; loc_res[nloc] = lb; nloc++;
                }
                if (lb) m->m.base = lb;
            }
        }
        pre[np].op = M_JMP; pre[np].tgt[0] = inner_b; np++;
        {
            MBlock *P = &N->b[fast_b];
            MInst *pins = arena_array(A, MInst, np);
            memcpy(pins, pre, sizeof(MInst) * np);
            P->ins = pins; P->n = P->cap = np; P->succ[0] = inner_b; P->nsucc = 1;
        }
        // Build inner_b (splitting around any inline M_BOUNDS_FAST with cold M_BOUNDS blocks),
        // replacing fast_l0 -> l0_cur, stepping any AoS pointers and l0_cur += 8; if (l0_cur < l0_end) goto inner_b.
        {
            u32 cur_b = inner_b;
            MInst *iins = arena_array(A, MInst, nfast + naos + 4);
            u32 ni = 0;
            for (u32 i = 0; i < nfast; i++) {
                if (i == step_idx) continue;
                MInst m = fast[i];
                for (u32 k = 0; k < m.nu; k++) if (m.u[k] == fast_l0) m.u[k] = l0_cur;
                if (m.has_m) {
                    if (m.m.base == fast_l0) m.m.base = l0_cur;
                    if (m.m.index == fast_l0) m.m.index = l0_cur;
                }
                if (fast_cold[i] >= 0) {
                    u32 cold_b = n2_block(N), next_b = n2_block(N);
                    inner_colds[ninner_colds++] = cold_b;
                    inner_nexts[ninner_nexts++] = next_b;
                    m.tgt[0] = cold_b; m.tgt[1] = next_b;
                    iins[ni++] = m;
                    MBlock *CB = &N->b[cur_b];
                    MInst *cins = arena_array(A, MInst, ni);
                    memcpy(cins, iins, sizeof(MInst) * ni);
                    CB->ins = cins; CB->n = CB->cap = ni; CB->succ[0] = cold_b; CB->succ[1] = next_b; CB->nsucc = 2;

                    MInst cm = split_cold[fast_cold[i]];
                    for (u32 k = 0; k < cm.nu; k++) if (cm.u[k] == fast_l0) cm.u[k] = l0_cur;
                    MBlock *KB = &N->b[cold_b];
                    KB->cold = 1;
                    MInst *kins = arena_array(A, MInst, 2);
                    memset(kins, 0, sizeof(MInst) * 2);
                    kins[0] = cm;
                    kins[1].op = M_JMP; kins[1].tgt[0] = next_b;
                    KB->ins = kins; KB->n = KB->cap = 2; KB->succ[0] = next_b; KB->nsucc = 1;

                    cur_b = next_b;
                    ni = 0;
                } else {
                    iins[ni++] = m;
                }
            }
            for (u32 s = 0; s < naos; s++) {
                memset(&iins[ni], 0, sizeof(MInst));
                iins[ni].op = M_ALUI; iins[ni].d = aos_ptr[s]; iins[ni].u[0] = aos_ptr[s]; iins[ni].nu = 1;
                iins[ni].sub = A_ADD; iins[ni].imm = (i64)(NL * aos_es[s]); ni++;
            }
            memset(&iins[ni], 0, sizeof(MInst) * 3);
            u32 cc = n2_vreg(N, RC_GP);
            iins[ni].op = M_ALUI; iins[ni].d = l0_cur; iins[ni].u[0] = l0_cur; iins[ni].nu = 1; iins[ni].sub = A_ADD; iins[ni].imm = NL; ni++;
            iins[ni].op = M_SETCC; iins[ni].d = cc; iins[ni].u[0] = l0_cur; iins[ni].u[1] = l0_end; iins[ni].nu = 2; iins[ni].sub = CC_B; ni++;
            iins[ni].op = M_BR; iins[ni].u[0] = cc; iins[ni].nu = 1; iins[ni].tgt[0] = inner_b; iins[ni].tgt[1] = post_b; ni++;
            MBlock *IB = &N->b[cur_b];
            MInst *fins = arena_array(A, MInst, ni);
            memcpy(fins, iins, sizeof(MInst) * ni);
            IB->ins = fins; IB->n = IB->cap = ni; IB->succ[0] = inner_b; IB->succ[1] = post_b; IB->nsucc = 2;
        }
        // Build post_b: recover step_l = l0_end - fast_l0 and reload s0/gid from ctx so inner_b has minimal live-across regs.
        {
            MInst po[28];
            memset(po, 0, sizeof po);
            u32 npo = 0;
            u32 stp = n2_vreg(N, RC_GP), k2 = n2_vreg(N, RC_GP), adv = n2_vreg(N, RC_GP);
            u32 s0p = n2_vreg(N, RC_GP), gidp = n2_vreg(N, RC_GP);
            po[npo].op = M_ALU; po[npo].d = stp; po[npo].u[0] = l0_end; po[npo].u[1] = fast_l0; po[npo].nu = 2; po[npo].sub = A_SUB; npo++;
            if (has_div) {
                po[npo].op = M_ALU; po[npo].d = rv; po[npo].u[0] = rv; po[npo].u[1] = stp; po[npo].nu = 2; po[npo].sub = A_ADD; npo++;
            }
            po[npo].op = M_SHIFTI; po[npo].d = k2; po[npo].u[0] = stp; po[npo].nu = 1; po[npo].sub = SH_SHR; po[npo].imm8 = 3; npo++;
            po[npo].op = M_ALUI; po[npo].d = adv; po[npo].u[0] = k2; po[npo].nu = 1; po[npo].sub = A_SUB; po[npo].imm = 1; npo++;
            po[npo].op = M_LOAD; po[npo].d = s0p; po[npo].has_m = 1; po[npo].m = (MMem){ N->ctxp, 0, 1, CTX_OFF(subgroup) }; po[npo].aux = 4; npo++;
            u32 news = n2_vreg(N, RC_GP), dwg = news, saft = 0;
            po[npo].op = M_ALU; po[npo].d = news; po[npo].u[0] = s0p; po[npo].u[1] = adv; po[npo].nu = 2; po[npo].sub = A_ADD; npo++;
            if (wg_sh) {
                dwg = n2_vreg(N, RC_GP); saft = n2_vreg(N, RC_GP);
                po[npo].op = M_SHIFTI; po[npo].d = dwg; po[npo].u[0] = news; po[npo].nu = 1; po[npo].sub = SH_SHR; po[npo].imm8 = wg_sh; npo++;
                po[npo].op = M_ALUI; po[npo].d = saft; po[npo].u[0] = news; po[npo].nu = 1; po[npo].sub = A_AND; po[npo].imm = (i64)(wg_gangs - 1); npo++;
            } else {
                saft = n2_vreg(N, RC_GP);
                po[npo].op = M_MOVI; po[npo].d = saft; po[npo].imm = 0; npo++;
            }
            po[npo].op = M_STORE; po[npo].u[0] = saft; po[npo].nu = 1; po[npo].has_m = 1; po[npo].m = (MMem){ N->ctxp, 0, 1, CTX_OFF(subgroup) }; po[npo].aux = 4; npo++;
            po[npo].op = M_LOAD; po[npo].d = gidp; po[npo].has_m = 1; po[npo].m = (MMem){ N->ctxp, 0, 1, CTX_OFF(group_id) }; po[npo].aux = 4; npo++;
            u32 gid_n = n2_vreg(N, RC_GP);
            po[npo].op = M_ALU; po[npo].d = gid_n; po[npo].u[0] = gidp; po[npo].u[1] = dwg; po[npo].nu = 2; po[npo].sub = A_ADD; npo++;
            po[npo].op = M_STORE; po[npo].u[0] = gid_n; po[npo].nu = 1; po[npo].has_m = 1; po[npo].m = (MMem){ N->ctxp, 0, 1, CTX_OFF(group_id) }; po[npo].aux = 4; npo++;
            u32 gb = n2_vreg(N, RC_GP), dl = n2_vreg(N, RC_GP), gb_n = n2_vreg(N, RC_GP);
            po[npo].op = M_LOAD; po[npo].d = gb; po[npo].has_m = 1; po[npo].m = (MMem){ N->ctxp, 0, 1, CTX_OFF(group_base) }; po[npo].aux = 4; npo++;
            po[npo].op = M_SHIFTI; po[npo].d = dl; po[npo].u[0] = dwg; po[npo].nu = 1; po[npo].sub = SH_SHL; po[npo].imm8 = wg_lanes_sh; npo++;
            po[npo].op = M_ALU; po[npo].d = gb_n; po[npo].u[0] = gb; po[npo].u[1] = dl; po[npo].nu = 2; po[npo].sub = A_ADD; npo++;
            po[npo].op = M_STORE; po[npo].u[0] = gb_n; po[npo].nu = 1; po[npo].has_m = 1; po[npo].m = (MMem){ N->ctxp, 0, 1, CTX_OFF(group_base) }; po[npo].aux = 4; npo++;
            u32 g0_n = n2_vreg(N, RC_GP);
            po[npo].op = M_ALUI; po[npo].d = g0_n; po[npo].u[0] = l0_end; po[npo].nu = 1; po[npo].sub = A_SUB; po[npo].imm = NL; npo++;
            po[npo].op = M_STORE; po[npo].u[0] = g0_n; po[npo].nu = 1; po[npo].has_m = 1; po[npo].m = (MMem){ N->ctxp, 0, 1, CTX_OFF(global_id) }; po[npo].aux = 4; npo++;
            po[npo].op = M_JMP; po[npo].tgt[0] = N->latch; npo++;
            MBlock *PB = &N->b[post_b];
            MInst *poins = arena_array(A, MInst, npo);
            memcpy(poins, po, sizeof(MInst) * npo);
            PB->ins = poins; PB->n = PB->cap = npo; PB->succ[0] = N->latch; PB->nsucc = 1;
        }
    } else {
        // Single-gang fast_b: fast[] + M_JMP N->latch
        MBlock *F = &N->b[fast_b];
        MInst *fins = arena_array(A, MInst, nfast + 1);
        memcpy(fins, fast, sizeof(MInst) * nfast);
        memset(&fins[nfast], 0, sizeof(MInst));
        fins[nfast].op = M_JMP; fins[nfast].tgt[0] = N->latch;
        F->ins = fins; F->n = F->cap = nfast + 1; F->succ[0] = N->latch; F->nsucc = 1;
    }

    // Redirect entry_b and N->latch from old_top to gblks[0], and update N->top.
    u32 new_top = gblks[0];
    {
        MBlock *E = &N->b[N->entry_b];
        for (u32 k = 0; k < E->nsucc; k++) if (E->succ[k] == old_top) E->succ[k] = new_top;
        if (E->n) {
            MInst *t = &E->ins[E->n - 1];
            for (u32 k = 0; k < 2; k++) if (t->tgt[k] == old_top) t->tgt[k] = new_top;
        }
        MBlock *L = &N->b[N->latch];
        for (u32 k = 0; k < L->nsucc; k++) if (L->succ[k] == old_top) L->succ[k] = new_top;
        if (L->n) {
            MInst *t = &L->ins[L->n - 1];
            for (u32 k = 0; k < 2; k++) if (t->tgt[k] == old_top) t->tgt[k] = new_top;
        }
        N->top = new_top;
    }

    // Mark original non-cold gang-body blocks reachable from old_top (excluding N->latch) as slow.
    {
        u32 *que = arena_array(A, u32, nb0 + 1), qh = 0, qt = 0;
        u8 *seen = arena_array(A, u8, nb0 + 1);
        seen[old_top] = 1;
        que[qt++] = old_top;
        while (qh < qt) {
            u32 b = que[qh++];
            if (b == N->latch || N->b[b].cold) continue;
            N->b[b].slow = 1;
            for (u32 k = 0; k < N->b[b].nsucc; k++) {
                u32 s = N->b[b].succ[k];
                if (s < nb0 && s != N->latch && !seen[s] && !N->b[s].cold) { seen[s] = 1; que[qt++] = s; }
            }
        }
    }

    // Insert [gblks[0..ng-1], fast_b, (inner_b, inner_nexts..., post_b)] right after N->entry_b in N->order,
    // and append any cold split blocks at the end.
    {
        u32 *order = arena_array(A, u32, N->norder + ng + 4 + 2 * nsplit), at = 0;
        for (u32 oi = 0; oi < N->norder; oi++) {
            u32 b = N->order[oi];
            order[at++] = b;
            if (b == N->entry_b) {
                for (u32 k = 0; k < ng; k++) order[at++] = gblks[k];
                order[at++] = fast_b;
                if (can_burst) {
                    order[at++] = inner_b;
                    for (u32 k = 0; k < ninner_nexts; k++) order[at++] = inner_nexts[k];
                    order[at++] = post_b;
                }
            }
        }
        for (u32 k = 0; k < ninner_colds; k++) order[at++] = inner_colds[k];
        N->order = order;
        N->norder = at;
    }
    u32 *rpo;
    n2_doms(N, &rpo);
    n2_dce(N);
}

// Loop rotation: a block that ends by jumping to a small loop header (pure
// instructions and its branch) gets a copy of the header instead, so the loop
// takes one branch an iteration (back to itself), not a jump and a branch.
// After value numbering: the header's results are then defined twice.
static bool n2_rotatable(MInst *i) {
    switch (i->op) {
    case M_VOP: case M_VBLEND: case M_VMOV: case M_MOV: case M_MOVI: case M_VCONST: case M_ALU: case M_ALUI: case M_VMOVMSK:
    case M_SHIFTI: case M_NORM: case M_SETCC: case M_NOP:
        return i->nt == 0;
    default:
        return false;
    }
}

// Where a jump to block t really goes: through blocks that only jump.
static u32 n2_jump_dest(N2 *N, u32 t) {
    for (u32 hop = 0; hop < 8; hop++) {
        MBlock *T = &N->b[t];
        u32 q = 0;
        while (q < T->n && T->ins[q].op == M_NOP) q++;
        if (q + 1 != T->n || T->ins[q].op != M_JMP || T->ins[q].tgt[0] == t) break;
        t = T->ins[q].tgt[0];
    }
    return t;
}

static void n2_rotate(N2 *N) {
    Arena *A = N->G->arena;
    for (u32 b = 0; b < N->nb; b++) {
        MBlock *B = &N->b[b];
        if (!B->n || B->ins[B->n - 1].op != M_JMP) continue;
        u32 h = n2_jump_dest(N, B->ins[B->n - 1].tgt[0]);
        if (h == b) continue;
        MBlock *H = &N->b[h];
        if (!H->n || H->n > 40 || H->nsucc != 2) continue;
        MInst *br = &H->ins[H->n - 1];
        if (br->op != M_BRMASK && br->op != M_BR) continue;
        // a loop's back edge: the header dominates this block (then the copy branches back into the loop)
        bool back = false;
        for (u32 x = b, hops = 0; x != UINT32_MAX && hops <= N->nb; hops++) {
            if (x == h) { back = true; break; }
            if (N->idom[x] == x) break;
            x = N->idom[x];
        }
        if (!back) continue;
        bool ok = true;
        for (u32 i = 0; i + 1 < H->n && ok; i++) ok = n2_rotatable(&H->ins[i]);
        if (!ok) continue;
        MInst *ins = arena_array(A, MInst, B->n + H->n);
        memcpy(ins, B->ins, sizeof(MInst) * (B->n - 1));
        memcpy(ins + B->n - 1, H->ins, sizeof(MInst) * H->n);
        B->ins = ins;
        B->n = B->n - 1 + H->n;
        B->cap = B->n;
        B->succ[0] = H->succ[0];
        B->succ[1] = H->succ[1];
        B->nsucc = 2;
    }
}

// Constants a register is defined by and nothing else: if spilled, made again
// where used instead (no stack traffic).
static void n2_mark_remat(N2 *N) {
    Arena *A = N->G->arena;
    u32 nv = N->nvreg;
    u32 *ndef = arena_array(A, u32, nv + 1);
    N->remat = arena_array(A, MInst *, nv + 1);
    for (u32 b = 0; b < N->nb; b++) {
        for (u32 i = 0; i < N->b[b].n; i++) {
            MInst *mi = &N->b[b].ins[i];
            u32 ds[8];
            u32 nd = n2_defs(mi, ds);
            // one instruction to make again: a GPR's immediate, a vector of zeros or ones (others: a reload is cheaper)
            bool cheap = mi->op == M_MOVI || (mi->op == M_VCONST && (mi->imm == 0 || (u64)mi->imm == ~0ull || (!mi->w && (u32)mi->imm == 0xFFFFFFFFu)));
            for (u32 k = 0; k < nd; k++) { ndef[ds[k]]++; N->remat[ds[k]] = cheap ? mi : NULL; }
        }
    }
    for (u32 v = 0; v <= nv; v++) if (ndef[v] != 1) N->remat[v] = NULL;
    N->vconst = arena_array(A, MInst *, nv + 1);
    for (u32 b = 0; b < N->nb; b++)
        for (u32 i = 0; i < N->b[b].n; i++) if (N->b[b].ins[i].op == M_VCONST && ndef[N->b[b].ins[i].d] == 1) N->vconst[N->b[b].ins[i].d] = &N->b[b].ins[i];
}

static void n2_dce(N2 *N) {
    u32 *count = arena_array(N->G->arena, u32, N->nvreg + 1);
    for (bool changed = true; changed;) {
        changed = false;
        memset(count, 0, sizeof(u32) * (N->nvreg + 1));
        for (u32 b = 0; b < N->nb; b++) {
            for (u32 i = 0; i < N->b[b].n; i++) {
                u32 us[8];
                u32 n = n2_uses(&N->b[b].ins[i], us);
                for (u32 k = 0; k < n; k++) count[us[k]]++;
            }
        }
        if (N->kernel && N->entry_mask) count[N->entry_mask]++;   // the latch writes it
        for (u32 b = 0; b < N->nb; b++) {
            for (u32 i = 0; i < N->b[b].n; i++) {
                MInst *in = &N->b[b].ins[i];
                if (!n2_pure(in) || in->op == M_NOP) continue;
                if ((in->d && count[in->d]) || (in->d2 && count[in->d2])) continue;
                in->op = M_NOP;
                in->nu = 0; in->nt = 0; in->has_m = 0; in->d = in->d2 = 0;
                changed = true;
            }
        }
    }
}

// Positions: instruction k (in block order) uses at 2k and defines at 2k + 1;
// expansions define their result and temporaries at 2k (early: they must not
// share a register with an operand).
static bool n2_early(MInst *i) {
    switch (i->op) {
    case M_VUDIV: case M_VCMPWIDE: case M_GATHER: case M_CLOAD: case M_U2F: case M_DIVU: case M_SETCC:
    case M_MASKANY: case M_LATCH: case M_IMUL: case M_VMINMAX: case M_VF2I: case M_MINMAXI: case M_ABSI: case M_LDIV:
        return true;
    default:
        return false;
    }
}

static _Thread_local u32 *n2_calls, n2_ncalls, n2_total_pos;   // positions of calls (this function's, this thread's)

static inline u32 n2_ctz64(u64 x) {
#if defined(_MSC_VER) && !defined(__clang__)
    unsigned long idx;
    _BitScanForward64(&idx, x);
    return (u32)idx;
#else
    return (u32)__builtin_ctzll(x);
#endif
}

static void n2_intervals(N2 *N) {
    Arena *A = N->G->arena;
    u32 nv = N->nvreg, words = (nv + 63) / 64;
    u32 *bstart = arena_array(A, u32, N->nb + 1), *bend = arena_array(A, u32, N->nb + 1);
    u32 pos = 0;
    n2_ncalls = 0;
    u32 ninst = 0;
    for (u32 b = 0; b < N->nb; b++) ninst += N->b[b].n;
    n2_calls = arena_array(A, u32, ninst + 1);
    n2_loops(N);
    for (u32 oi = 0; oi < N->norder; oi++) {
        u32 b = N->order[oi];
        bstart[b] = pos;
        for (u32 i = 0; i < N->b[b].n; i++) {
            u16 op = N->b[b].ins[i].op;
            if (op == M_CALL || op == M_CALLX || op == M_MATHCALL || op == M_DISPATCH || op == M_TEX || op == M_BARRIER || (op == M_ILANES && N->b[b].ins[i].sub == IL_BITOP))
                n2_calls[n2_ncalls++] = pos + 2 * i;
        }
        pos += 2 * N->b[b].n;
        bend[b] = N->b[b].n ? pos - 1 : bstart[b];
        static int blk_trace = -1;
        if (blk_trace < 0) blk_trace = getenv("LANE_RA_TRACE") != NULL;
        if (blk_trace) fprintf(stderr, "blk %.*s b%u [%u,%u] depth %u w %.0f%s succ %u %u\n", (int)N->f->name.len, N->f->name.ptr, b, bstart[b], bend[b],
                                             N->loops ? N->loops[b] : 0, N->lw ? N->lw[b] : 0.0f, N->b[b].cold ? " cold" : "", N->b[b].nsucc > 0 ? N->b[b].succ[0] : 0, N->b[b].nsucc > 1 ? N->b[b].succ[1] : 0);
    }
    n2_total_pos = pos;
    u64 *use = arena_array(A, u64, (u64)N->nb * words + 1), *def = arena_array(A, u64, (u64)N->nb * words + 1);
    u64 *in = arena_array(A, u64, (u64)N->nb * words + 1), *out = arena_array(A, u64, (u64)N->nb * words + 1);
    #define BS(arr, b, v) ((arr)[(u64)(b) * words + (v) / 64] |= 1ull << ((v) % 64))
    #define BG(arr, b, v) (((arr)[(u64)(b) * words + (v) / 64] >> ((v) % 64)) & 1)
    for (u32 oi = 0; oi < N->norder; oi++) {
        u32 b = N->order[oi];
        for (u32 i = 0; i < N->b[b].n; i++) {
            MInst *mi = &N->b[b].ins[i];
            u32 us[8], ds[8];
            u32 nu = n2_uses(mi, us), nd = n2_defs(mi, ds);
            for (u32 k = 0; k < nu; k++) if (!BG(def, b, us[k])) BS(use, b, us[k]);
            for (u32 k = 0; k < nd; k++) BS(def, b, ds[k]);
        }
    }
    for (bool changed = true; changed;) {
        changed = false;
        for (u32 oi = N->norder; oi-- > 0;) {
            u32 b = N->order[oi];
            u64 *o = out + (u64)b * words;
            for (u32 s = 0; s < N->b[b].nsucc; s++) {
                u64 *si = in + (u64)N->b[b].succ[s] * words;
                for (u32 w = 0; w < words; w++) { u64 x = o[w] | si[w]; changed |= x != o[w]; o[w] = x; }
            }
            u64 *ii = in + (u64)b * words, *uu = use + (u64)b * words, *dd = def + (u64)b * words;
            for (u32 w = 0; w < words; w++) { u64 x = uu[w] | (o[w] & ~dd[w]); changed |= x != ii[w]; ii[w] = x; }
        }
    }
    N->lo = arena_array(A, u32, nv + 1);
    N->hi = arena_array(A, u32, nv + 1);
    for (u32 v = 0; v < nv; v++) { N->lo[v] = UINT32_MAX; N->hi[v] = 0; }
    for (u32 oi = 0; oi < N->norder; oi++) {
        u32 b = N->order[oi];
        pos = bstart[b];
        for (u32 i = 0; i < N->b[b].n; i++, pos += 2) {
            MInst *mi = &N->b[b].ins[i];
            u32 us[8], ds[8];
            u32 nu = n2_uses(mi, us), nd = n2_defs(mi, ds);
            for (u32 k = 0; k < nu; k++) { u32 v = us[k]; if (pos < N->lo[v]) N->lo[v] = pos; if (pos > N->hi[v]) N->hi[v] = pos; }
            u32 dp = n2_early(mi) ? pos : pos + 1;
            for (u32 k = 0; k < nd; k++) {
                u32 v = ds[k];
                // Temporaries are written before every operand is read: they
                // start at the uses (and so never share an operand's register).
                bool temp = k >= (u32)((mi->d ? 1 : 0) + (mi->d2 ? 1 : 0));
                u32 l = temp ? pos : dp;
                if (l < N->lo[v]) N->lo[v] = l;
                u32 h = temp ? pos + 1 : dp;
                if (h > N->hi[v]) N->hi[v] = h;
            }
        }
        u64 *bi = in + (u64)b * words, *bo = out + (u64)b * words;
        u32 bs = bstart[b], be = bend[b];
        for (u32 w = 0; w < words; w++) {
            u64 bits = bi[w];
            while (bits) {
                u32 v = w * 64 + n2_ctz64(bits);
                bits &= bits - 1;
                if (v >= VR_FIRST && v < nv) { if (bs < N->lo[v]) N->lo[v] = bs; if (bs > N->hi[v]) N->hi[v] = bs; }
            }
            bits = bo[w];
            while (bits) {
                u32 v = w * 64 + n2_ctz64(bits);
                bits &= bits - 1;
                if (v >= VR_FIRST && v < nv) { if (be > N->hi[v]) N->hi[v] = be; if (be < N->lo[v]) N->lo[v] = be; }
            }
        }
    }
    // Live ranges with holes: per block, backward from its live-out set, a
    // value is live from its definition (or the block's start) to its last
    // use (or the block's end). Sorted and merged per value.
    {
        u32 cap = 1024, cnt = 0;
        u32 *tv = arena_array(A, u32, cap * 3);
        u32 *endp = arena_array(A, u32, nv + 1);
        u32 *lstamp = arena_array(A, u32, nv + 1);
        u32 *llist = arena_array(A, u32, nv + 1);
        N->hot_len = arena_array(A, u32, nv + 1);
        bool is_hot = true;
        #define ADDSEG(v_, s_, e_) do { \
            if (cnt == cap) { u32 *nt = arena_array(A, u32, cap * 6); memcpy(nt, tv, sizeof(u32) * cap * 3); tv = nt; cap *= 2; } \
            if (is_hot && (v_) < nv) N->hot_len[(v_)] += (e_) - (s_) + 1; \
            tv[3 * cnt] = (v_); tv[3 * cnt + 1] = (s_); tv[3 * cnt + 2] = (e_); cnt++; } while (0)
        for (u32 oi = 0; oi < N->norder; oi++) {
            u32 b = N->order[oi];
            is_hot = !N->b[b].cold && !N->b[b].slow;
            u32 stamp = oi + 1, nlive = 0;
            u64 *bo = out + (u64)b * words;
            u32 be = bend[b];
            for (u32 w = 0; w < words; w++) {
                u64 bits = bo[w];
                while (bits) {
                    u32 v = w * 64 + n2_ctz64(bits);
                    bits &= bits - 1;
                    if (v >= VR_FIRST && v < nv) { lstamp[v] = stamp; endp[v] = be; llist[nlive++] = v; }
                }
            }
            for (u32 i = N->b[b].n; i-- > 0;) {
                MInst *mi = &N->b[b].ins[i];
                u32 p2 = bstart[b] + 2 * i;
                u32 us[8], ds[8];
                u32 nu = n2_uses(mi, us), nd = n2_defs(mi, ds);
                u32 dp = n2_early(mi) ? p2 : p2 + 1;
                for (u32 k = 0; k < nd; k++) {
                    u32 v = ds[k];
                    bool temp = k >= (u32)((mi->d ? 1 : 0) + (mi->d2 ? 1 : 0));
                    if (temp) { ADDSEG(v, p2, p2 + 1); continue; }
                    if (lstamp[v] == stamp) { ADDSEG(v, dp, endp[v]); lstamp[v] = 0; }
                    else ADDSEG(v, dp, dp);
                }
                for (u32 k = 0; k < nu; k++) {
                    u32 v = us[k];
                    if (v < VR_FIRST || lstamp[v] == stamp) continue;
                    lstamp[v] = stamp;
                    endp[v] = p2;
                    llist[nlive++] = v;
                }
            }
            for (u32 k = 0; k < nlive; k++) {
                u32 v = llist[k];
                if (lstamp[v] == stamp) ADDSEG(v, bstart[b], endp[v]);
            }
        }
        #undef ADDSEG
        // counting sort by value, then each value's by start, merged
        N->sg_first = arena_array(A, u32, nv + 1);
        N->sg_n = arena_array(A, u32, nv + 1);
        u32 *cntv = arena_array(A, u32, nv + 2);
        for (u32 k = 0; k < cnt; k++) cntv[tv[3 * k] + 1]++;
        for (u32 v = 0; v < nv; v++) cntv[v + 1] += cntv[v];
        u32 *ord = arena_array(A, u32, cnt + 1), *fill = arena_array(A, u32, nv + 1);
        for (u32 k = 0; k < cnt; k++) { u32 v = tv[3 * k]; ord[cntv[v] + fill[v]++] = k; }
        N->sg = arena_array(A, u32, 2 * cnt + 2);
        u32 at = 0;
        for (u32 v = 0; v < nv; v++) {
            u32 f0 = cntv[v], n0 = cntv[v + 1] - cntv[v];
            for (u32 x = 1; x < n0; x++) {   // insertion sort by start (few per value)
                u32 key = ord[f0 + x], j = x;
                while (j > 0 && tv[3 * ord[f0 + j - 1] + 1] > tv[3 * key + 1]) { ord[f0 + j] = ord[f0 + j - 1]; j--; }
                ord[f0 + j] = key;
            }
            N->sg_first[v] = at;
            for (u32 x = 0; x < n0; x++) {
                u32 k = ord[f0 + x], s0 = tv[3 * k + 1], e0 = tv[3 * k + 2];
                if (at > N->sg_first[v] && s0 <= N->sg[at - 1] + 1) { if (e0 > N->sg[at - 1]) N->sg[at - 1] = e0; continue; }
                N->sg[at++] = s0;
                N->sg[at++] = e0;
            }
            N->sg_n[v] = (at - N->sg_first[v]) / 2;
        }
    }
    // Spill weights: each use and definition, 10x for each natural loop around it
    // (not each branch back in the layout: cold blocks, laid out last, return to
    // the middle, and made everything between look a loop deeper).
    u32 *depth = N->loops;
    N->weight = arena_array(A, float, nv + 1);
    N->bw = arena_array(A, float, N->nb + 1);
    for (u32 b = 0; b < N->nb; b++) {
        float w = N->lw[b] > 1e6f ? 1e6f : N->lw[b];
        (void)depth;
        N->bw[b] = w;
        for (u32 i = 0; i < N->b[b].n; i++) {
            u32 us[8], ds[8];
            u32 nu = n2_uses(&N->b[b].ins[i], us), nd = n2_defs(&N->b[b].ins[i], ds);
            for (u32 k = 0; k < nu; k++) N->weight[us[k]] += w;
            for (u32 k = 0; k < nd; k++) N->weight[ds[k]] += w;
        }
    }
    #undef BS
    #undef BG
}

// How much keeping v in a register is worth per position it occupies.
static float n2_density(N2 *N, u32 v) {
    // Use hot-block live length so cold/rare blocks do not penalize hot values.
    u32 len = N->hot_len && v < N->nvreg ? N->hot_len[v] : 0;
    if (!len) {
        for (u32 q = 0; q < N->sg_n[v]; q++) len += N->sg[N->sg_first[v] + 2 * q + 1] - N->sg[N->sg_first[v] + 2 * q] + 1;
        if (!N->sg_n[v]) len = N->hi[v] - N->lo[v] + 1;
    }
    float d = N->weight[v] / (float)(len + 1);
    return N->remat && N->remat[v] ? d * 0.05f : d;   // a constant spilled is only made again at its uses
}

static const int n2_gp_pool[] = { RBX, RSI, RDI, R8, R9, R12, R13, R14, R15, RBP };   // rbp: pushed in every prologue

typedef struct N2Iv { u32 v, lo, hi; bool temp; } N2Iv;

static int n2_iv_cmp(const void *a, const void *b) {
    const N2Iv *x = a, *y = b;
    return x->lo != y->lo ? (x->lo < y->lo ? -1 : 1) : (x->v < y->v ? -1 : x->v > y->v);
}

static u32 n2_find(u32 *grp, u32 x) {   // union-find with path halving
    while (grp[x] != x) x = grp[x] = grp[grp[x]];
    return x;
}

// Whether two values are live at a common position (starting from segment ia of a).
static bool n2_seg_overlap_from(N2 *N, u32 a, u32 ia, u32 b) {
    if (N->hi[a] < N->lo[b] || N->hi[b] < N->lo[a]) return false;
    const u32 *x = N->sg + N->sg_first[a], *y = N->sg + N->sg_first[b];
    u32 nx = N->sg_n[a], ny = N->sg_n[b], i = ia, j = 0;
    while (i < nx && j < ny) {
        u32 xs = x[2 * i], xe = x[2 * i + 1], ys = y[2 * j], ye = y[2 * j + 1];
        if (xe < ys) i++;
        else if (ye < xs) j++;
        else return true;
    }
    return false;
}

static void n2_heap_push(Arena *A, u32 **hv, u32 **hs, u32 *hn, u32 *hcap, u32 v, u32 key) {
    if (*hn == *hcap) {
        u32 nc = *hcap * 2;
        u32 *nv = arena_array(A, u32, nc), *ns = arena_array(A, u32, nc);
        memcpy(nv, *hv, sizeof(u32) * (*hn));
        memcpy(ns, *hs, sizeof(u32) * (*hn));
        *hv = nv; *hs = ns; *hcap = nc;
    }
    u32 *V = *hv, *S = *hs, i = (*hn)++;
    while (i > 0) {
        u32 p = (i - 1) >> 1;
        if (S[p] <= key) break;
        V[i] = V[p]; S[i] = S[p]; i = p;
    }
    V[i] = v; S[i] = key;
}

static void n2_heap_pop(u32 *V, u32 *S, u32 *hn) {
    u32 n = --(*hn);
    if (!n) return;
    u32 v = V[n], s = S[n], i = 0;
    for (;;) {
        u32 l = 2 * i + 1, r = l + 1;
        if (l >= n) break;
        u32 c = (r < n && S[r] < S[l]) ? r : l;
        if (S[c] >= s) break;
        V[i] = V[c]; S[i] = S[c]; i = c;
    }
    V[i] = v; S[i] = s;
}

static void n2_allocate(N2 *N) {
    Arena *A = N->G->arena;
    u32 nv = N->nvreg;
    N->phys = arena_array(A, i8, nv + 1);
    N->spill = arena_array(A, i32, nv + 1);
    u8 *is_temp = arena_array(A, u8, nv + 1);
    for (u32 b = 0; b < N->nb; b++) for (u32 i = 0; i < N->b[b].n; i++) for (u32 k = 0; k < N->b[b].ins[i].nt; k++) is_temp[N->b[b].ins[i].t[k]] = 1;
    // Reserve just enough ymm spill registers for the widest instruction in this
    // function (3..5 -> 13..11 allocatable ymms) and 4 GPR spill registers; if
    // an instruction still needs more, pin its values as temporaries.
    u32 y_tmp_need = 3;
    for (u32 b = 0; b < N->nb; b++) {
        for (u32 i = 0; i < N->b[b].n; i++) {
            MInst *mi = &N->b[b].ins[i];
            u32 us[8], ds[8];
            u32 nu = n2_uses(mi, us), nd = (mi->d ? 1 : 0) + (mi->d2 ? 1 : 0);
            if (mi->d) ds[0] = mi->d;
            if (mi->d2) ds[nd - 1] = mi->d2;
            u32 cu = 0, cd = 0;
            for (u32 k = 0; k < nu; k++) {
                bool dup = false;
                for (u32 j = 0; j < k; j++) dup |= us[j] == us[k];
                if (!dup && us[k] != VR_RSP && N->vclass[us[k]] == RC_Y) cu++;
            }
            for (u32 k = 0; k < nd; k++) if (N->vclass[ds[k]] == RC_Y) cd++;
            u32 need = n2_early(mi) ? cu + cd : (cu > cd ? cu : cd);
            // M_AOS transpose/quad paths use ymm13-15 as scratch; reserve below 13 for any spilled YMM operands.
            if (mi->op == M_AOS && mi->pp >= 1 && cu > 0 && 3 + cu > need) need = 3 + cu;
            if (need > y_tmp_need) y_tmp_need = need;
        }
    }
    if (y_tmp_need > 5) y_tmp_need = 5;
    N->y_pool = 16 - y_tmp_need;
    for (u32 b = 0; b < N->nb; b++) {
        for (u32 i = 0; i < N->b[b].n; i++) {
            MInst *mi = &N->b[b].ins[i];
            u32 us[8], ds[8];
            u32 nu = n2_uses(mi, us), nd = (mi->d ? 1 : 0) + (mi->d2 ? 1 : 0);
            if (mi->d) ds[0] = mi->d;
            if (mi->d2) ds[nd - 1] = mi->d2;
            for (int cls = 0; cls < 2; cls++) {
                u32 cu = 0, cd = 0;
                for (u32 k = 0; k < nu; k++) {
                    bool dup = false;
                    for (u32 j = 0; j < k; j++) dup |= us[j] == us[k];
                    if (!dup && us[k] != VR_RSP && N->vclass[us[k]] == cls) cu++;
                }
                for (u32 k = 0; k < nd; k++) if (N->vclass[ds[k]] == cls) cd++;
                u32 need = n2_early(mi) ? cu + cd : (cu > cd ? cu : cd);
                if (need <= (cls == RC_Y ? y_tmp_need : 4u)) continue;
                for (u32 k = 0; k < nu; k++) if (us[k] != VR_RSP && N->vclass[us[k]] == cls) is_temp[us[k]] = 1;
                for (u32 k = 0; k < nd; k++) if (N->vclass[ds[k]] == cls) is_temp[ds[k]] = 1;
            }
        }
    }
    // Prefix sum of call positions: call_pref[p] = count of calls with pos < p (O(1) per segment).
    u32 cplen = n2_total_pos + 2;
    u32 *call_pref = n2_ncalls ? arena_array(A, u32, cplen) : NULL;
    if (call_pref) {
        for (u32 c = 0; c < n2_ncalls; c++) if (n2_calls[c] + 1 < cplen) call_pref[n2_calls[c] + 1]++;
        for (u32 p = 1; p < cplen; p++) call_pref[p] += call_pref[p - 1];
    }
    // Precompute spill densities once.
    float *dens = arena_array(A, float, nv + 1);
    for (u32 v = VR_FIRST; v < nv; v++) if (N->lo[v] != UINT32_MAX) dens[v] = n2_density(N, v);
    // Copies link values that should share a register (a phi, the values
    // copied into it, the copy's temporaries): a graph, searched from each
    // value for a register an allocated partner has (copies in loops first).
    u32 *cdeg = arena_array(A, u32, nv + 2), ncopy = 0;
    for (u32 b = 0; b < N->nb; b++) {
        for (u32 i = 0; i < N->b[b].n; i++) {
            MInst *mi = &N->b[b].ins[i];
            if ((mi->op != M_MOV && mi->op != M_VMOV) || !mi->d || mi->u[0] < VR_FIRST || N->vclass[mi->d] != N->vclass[mi->u[0]]) continue;
            cdeg[mi->d + 1]++; cdeg[mi->u[0] + 1]++; ncopy++;
        }
    }
    for (u32 v = 0; v < nv; v++) cdeg[v + 1] += cdeg[v];
    u32 *cadj = arena_array(A, u32, 2 * ncopy + 1), *cfill = arena_array(A, u32, nv + 1);
    float *cw = arena_array(A, float, 2 * ncopy + 1);
    for (u32 b = 0; b < N->nb; b++) {
        for (u32 i = 0; i < N->b[b].n; i++) {
            MInst *mi = &N->b[b].ins[i];
            if ((mi->op != M_MOV && mi->op != M_VMOV) || !mi->d || mi->u[0] < VR_FIRST || N->vclass[mi->d] != N->vclass[mi->u[0]]) continue;
            u32 x = cdeg[mi->d] + cfill[mi->d]++, y = cdeg[mi->u[0]] + cfill[mi->u[0]]++;
            cadj[x] = mi->u[0]; cw[x] = N->bw[b];
            cadj[y] = mi->d; cw[y] = N->bw[b];
        }
    }
    // Sort small adjacency lists once by descending copy weight; huge hub nodes (e.g. zero init
    // copied to thousands of struct fields) don't need full sorting or quadratic scans.
    for (u32 v = 0; v < nv; v++) {
        u32 a0 = cdeg[v], a1 = cdeg[v + 1];
        if (a1 - a0 > 1 && a1 - a0 <= 64) {
            for (u32 x = a0 + 1; x < a1; x++) {
                u32 kv = cadj[x]; float kw = cw[x];
                u32 j = x;
                while (j > a0 && cw[j - 1] < kw) { cadj[j] = cadj[j - 1]; cw[j] = cw[j - 1]; j--; }
                cadj[j] = kv; cw[j] = kw;
            }
        }
    }
    u32 *bfs = arena_array(A, u32, nv + 1), *seen = arena_array(A, u32, nv + 1);
    u32 *seg_cur = arena_array(A, u32, nv + 1);
    u32 *hstk = arena_array(A, u32, nv + 1);
    u32 stamp = 0;
    N2Iv *iv = arena_array(A, N2Iv, nv + 1);
    u32 n = 0;
    for (u32 v = VR_FIRST; v < nv; v++) {
        N->phys[v] = -1;
        if (N->lo[v] == UINT32_MAX) continue;   // never used
        iv[n++] = (N2Iv){ v, N->lo[v], N->hi[v], is_temp[v] != 0 };
    }
    N->phys[VR_RSP] = RSP;
    qsort(iv, n, sizeof *iv, n2_iv_cmp);
    N->spill_size = 0;
    static int ra_trace = -1;   // LANE_RA_TRACE=1: each value's segments and register, spills, evictions
    if (ra_trace < 0) ra_trace = getenv("LANE_RA_TRACE") != NULL;
    static int spill_all = -1;   // LANE_NO_REGALLOC=1: every value in its spill slot (the spill paths, tested)
    if (spill_all < 0) spill_all = getenv("LANE_NO_REGALLOC") != NULL;
    for (int cls = 0; cls < 2; cls++) {
        u32 nregs = cls == RC_GP ? (u32)ARRAY_COUNT(n2_gp_pool) : N->y_pool;
        // Per register: at most one active value covering it->lo, plus a min-heap of inactive
        // values (in a live-range hole) keyed by their next segment's start.
        u32 act[16] = { 0 };
        u32 *h_v[16], *h_s[16], h_n[16] = { 0 }, h_cap[16];
        for (u32 r = 0; r < nregs; r++) {
            h_cap[r] = 64;
            h_v[r] = arena_array(A, u32, 64);
            h_s[r] = arena_array(A, u32, 64);
        }
        for (u32 i = 0; i < n; i++) {
            N2Iv *it = &iv[i];
            if (N->vclass[it->v] != cls) continue;
            if (spill_all && !it->temp) continue;
            u32 v = it->v, P = it->lo;
            // Across a call (live on both sides of one): callee-saved GP registers only; ymm registers are not kept.
            bool across = false;
            if (call_pref) {
                const u32 *sg = N->sg + N->sg_first[v];
                for (u32 q = 0; q < N->sg_n[v]; q++) {
                    u32 s0 = sg[2 * q], e0 = sg[2 * q + 1];
                    if (s0 < e0 && e0 < cplen && call_pref[e0] > call_pref[s0]) { across = true; break; }
                }
            }
            if (across && cls == RC_Y && !it->temp) continue;
            // Advance each register's active/inactive state to P and check whether it is busy for v.
            bool busy[16] = { false };
            bool pinned[16] = { false };
            for (u32 r = 0; r < nregs; r++) {
                if (act[r]) {
                    u32 j = act[r];
                    if (N->phys[j] < 0) act[r] = 0;
                    else {
                        const u32 *sg = N->sg + N->sg_first[j];
                        u32 sn = N->sg_n[j], sc = seg_cur[j];
                        while (sc < sn && sg[2 * sc + 1] < P) sc++;
                        seg_cur[j] = sc;
                        if (sc >= sn) act[r] = 0;
                        else if (sg[2 * sc] > P) { n2_heap_push(A, &h_v[r], &h_s[r], &h_n[r], &h_cap[r], j, sg[2 * sc]); act[r] = 0; }
                    }
                }
                while (h_n[r] > 0) {
                    u32 j = h_v[r][0];
                    if (N->phys[j] < 0) { n2_heap_pop(h_v[r], h_s[r], &h_n[r]); continue; }
                    if (h_s[r][0] > P) break;
                    n2_heap_pop(h_v[r], h_s[r], &h_n[r]);
                    const u32 *sg = N->sg + N->sg_first[j];
                    u32 sn = N->sg_n[j], sc = seg_cur[j];
                    while (sc < sn && sg[2 * sc + 1] < P) sc++;
                    seg_cur[j] = sc;
                    if (sc >= sn) continue;
                    if (sg[2 * sc] <= P) act[r] = j;
                    else n2_heap_push(A, &h_v[r], &h_s[r], &h_n[r], &h_cap[r], j, sg[2 * sc]);
                }
                if (across && cls == RC_GP && (n2_gp_pool[r] == R8 || n2_gp_pool[r] == R9)) { busy[r] = true; pinned[r] = true; continue; }
                if (act[r] && n2_seg_overlap_from(N, act[r], seg_cur[act[r]], v)) { busy[r] = true; continue; }
                if (h_n[r] > 0 && h_s[r][0] <= it->hi) {
                    if (N->sg_n[v] == 1 && N->sg[N->sg_first[v]] <= P && N->sg[N->sg_first[v] + 1] == it->hi) {
                        busy[r] = true;
                    } else {
                        u32 sp = 0;
                        hstk[sp++] = 0;
                        while (sp) {
                            u32 idx = hstk[--sp];
                            u32 j = h_v[r][idx];
                            if (N->phys[j] >= 0 && n2_seg_overlap_from(N, j, seg_cur[j], v)) { busy[r] = true; break; }
                            u32 l = 2 * idx + 1, rr = l + 1;
                            if (l < h_n[r] && h_s[r][l] <= it->hi) hstk[sp++] = l;
                            if (rr < h_n[r] && h_s[r][rr] <= it->hi) hstk[sp++] = rr;
                        }
                    }
                }
            }
            int pick = -1;
            int pr = -1;
            {   // a register a value copied to or from has (up to 3 copies away, by breadth; heavier copies first, bounded)
                u32 head = 0, tail = 0, budget = 64;
                stamp++;
                bfs[tail++] = v;
                seen[v] = stamp;
                for (u32 depth = 0; depth < 3 && pick < 0 && head < tail && budget; depth++) {
                    u32 level_end = tail;
                    while (head < level_end && pick < 0 && budget) {
                        u32 x = bfs[head++];
                        u32 a0 = cdeg[x], a1 = cdeg[x + 1];
                        if (a1 - a0 > 64) continue;   // huge copy hub (e.g. zero-init): skip
                        for (u32 q = a0; q < a1 && pick < 0 && budget; q++) {
                            u32 y = cadj[q];
                            if (seen[y] == stamp) continue;
                            budget--;
                            seen[y] = stamp;
                            bfs[tail++] = y;
                            if (N->phys[y] < 0) continue;
                            u32 r = cls == RC_Y ? (u32)N->phys[y] : 0;
                            if (cls == RC_GP) while (r < nregs && n2_gp_pool[r] != N->phys[y]) r++;
                            if (pr < 0) pr = N->phys[y];
                            if (r < nregs && !busy[r]) pick = (int)r;
                        }
                    }
                }
            }
            for (u32 r = 0; r < nregs && pick < 0; r++) if (!busy[r]) pick = (int)r;
            if (pick < 0) {
                // All registers are busy: compute eviction cost and pinned flags per register.
                float cost[16] = { 0 };
                for (u32 r = 0; r < nregs; r++) {
                    if (pinned[r]) continue;
                    if (act[r] && n2_seg_overlap_from(N, act[r], seg_cur[act[r]], v)) {
                        u32 j = act[r];
                        if (is_temp[j]) { pinned[r] = true; continue; }
                        if (dens[j] > cost[r]) cost[r] = dens[j];
                    }
                    if (h_n[r] > 0 && h_s[r][0] <= it->hi) {
                        u32 sp = 0;
                        hstk[sp++] = 0;
                        while (sp) {
                            u32 idx = hstk[--sp];
                            u32 j = h_v[r][idx];
                            if (N->phys[j] >= 0 && n2_seg_overlap_from(N, j, seg_cur[j], v)) {
                                if (is_temp[j]) { pinned[r] = true; break; }
                                if (dens[j] > cost[r]) cost[r] = dens[j];
                            }
                            u32 l = 2 * idx + 1, rr = l + 1;
                            if (l < h_n[r] && h_s[r][l] <= it->hi) hstk[sp++] = l;
                            if (rr < h_n[r] && h_s[r][rr] <= it->hi) hstk[sp++] = rr;
                        }
                    }
                }
                // Evict from the register whose overlapping values are worth least per position (never a temporary).
                int best = -1;
                for (u32 r = 0; r < nregs; r++) if (!pinned[r] && (best < 0 || cost[r] < cost[best])) best = (int)r;
                if (!it->temp && (best < 0 || cost[best] >= dens[v])) {   // it is spilled
                    if (ra_trace) {
                        fprintf(stderr, "ra %.*s v%u cls%d SPILL dens %.3f best %d cost %.3f segs", (int)N->f->name.len, N->f->name.ptr, v, cls, dens[v], best, best >= 0 ? cost[best] : -1.0f);
                        for (u32 q = 0; q < N->sg_n[v]; q++) fprintf(stderr, " [%u,%u]", N->sg[N->sg_first[v] + 2 * q], N->sg[N->sg_first[v] + 2 * q + 1]);
                        fprintf(stderr, "\n");
                    }
                    continue;
                }
                if (best < 0) { N->why = "too many temporaries"; return; }
                if (act[best] && n2_seg_overlap_from(N, act[best], seg_cur[act[best]], v)) {
                    u32 j = act[best];
                    if (ra_trace) fprintf(stderr, "ra %.*s v%u EVICTED by v%u dens %.3f\n", (int)N->f->name.len, N->f->name.ptr, j, v, dens[j]);
                    N->phys[j] = -1;
                    act[best] = 0;
                }
                if (h_n[best] > 0 && h_s[best][0] <= it->hi) {
                    u32 sp = 0;
                    hstk[sp++] = 0;
                    while (sp) {
                        u32 idx = hstk[--sp];
                        u32 j = h_v[best][idx];
                        if (N->phys[j] >= 0 && n2_seg_overlap_from(N, j, seg_cur[j], v)) {
                            if (ra_trace) fprintf(stderr, "ra %.*s v%u EVICTED by v%u dens %.3f\n", (int)N->f->name.len, N->f->name.ptr, j, v, dens[j]);
                            N->phys[j] = -1;
                        }
                        u32 l = 2 * idx + 1, rr = l + 1;
                        if (l < h_n[best] && h_s[best][l] <= it->hi) hstk[sp++] = l;
                        if (rr < h_n[best] && h_s[best][rr] <= it->hi) hstk[sp++] = rr;
                    }
                }
                pick = best;
            }
            int reg = cls == RC_Y ? pick : n2_gp_pool[pick];
            if (ra_trace) {
                fprintf(stderr, "ra %.*s v%u cls%d pref%d -> %d dens %.1f w %.0f segs", (int)N->f->name.len, N->f->name.ptr, v, cls, pr, reg, dens[v], N->weight[v]);
                for (u32 q = 0; q < N->sg_n[v]; q++) fprintf(stderr, " [%u,%u]", N->sg[N->sg_first[v] + 2 * q], N->sg[N->sg_first[v] + 2 * q + 1]);
                if (pr >= 0) for (u32 r = 0; r < nregs; r++) if (busy[r]) fprintf(stderr, " busy%u", r);
                fprintf(stderr, "\n");
            }
            N->phys[v] = (i8)reg;
            seg_cur[v] = 0;
            if (N->sg_n[v] > 0) {
                u32 s0 = N->sg[N->sg_first[v]], e0 = N->sg[N->sg_first[v] + 1];
                if (s0 <= P && P <= e0) act[pick] = v;
                else if (s0 > P) n2_heap_push(A, &h_v[pick], &h_s[pick], &h_n[pick], &h_cap[pick], v, s0);
            }
        }
    }
    for (u32 v = VR_FIRST; v < nv; v++) {
        if (N->phys[v] >= 0 || N->lo[v] == UINT32_MAX || N->remat[v]) continue;
        u32 size = N->vclass[v] == RC_Y ? 32 : 8;
        N->spill_size = (N->spill_size + size - 1) & ~(size - 1);
        N->spill[v] = (i32)N->spill_size;
        N->spill_size += size;
    }
}

// ---------------------------------------------------------------------------
// Emission

typedef struct N2Emit {
    N2  *N;
    int  csr;                   // the MXCSR now: 2 flush-to-zero (as at entry), 1 default
    u32  spill_base;            // frame offset of the spill area
    u32  vr[16];                // this instruction's spilled registers ...
    int  pr[16];                // ... and where they are for it
    u32  nmap;
    int  next_gp, next_y;
    u16  op;                    // the instruction being emitted
    u32  fold;                  // M_VOP: its spilled source read from its slot (no reload)
    u32  held[16], held_y[16];  // after the previous instruction: the spilled result a GPR / ymm holds
    MInst *fused;               // a contiguous load whose fast path its bounds check emitted ...
    u32  fused_done;            // ... and the label after it
    MInst *next;                // the next instruction of the block (NULL: the last)
    MInst *br;                  // a branch whose condition the compare before it left in the flags ...
    int  br_cc;                 // ... as this condition code
    bool gid_vec, lid;          // kernels: the latch updates global_id.x's lanes, local_id.x (something may read them)
    u32 *nuse;                  // per virtual register: its uses, ...
    u32 *nbr;                   // ... and those by a branch right after a compare making it
} N2Emit;

static const int n2_gp_tmp[] = { R10, R11, RDX, RAX };

static XMem n2_slot(N2Emit *E, u32 v) { return xm(RSP, (i32)(E->spill_base + (u32)E->N->spill[v])); }

static int n2_r(N2Emit *E, u32 v) {
    if (v == VR_RSP) return RSP;
    int p = E->N->phys[v];
    if (p >= 0) return p;
    for (u32 i = 0; i < E->nmap; i++) if (E->vr[i] == v) return E->pr[i];
    return -1;
}

static void n2_x_vconst(X86 *x, int d, i64 imm, bool q) {
    if (imm == 0) { x_vop_rrr(x, VEX_0F, VEX_66, 0xEF, d, d, d); return; }
    if ((u32)imm == 0xFFFFFFFFu && (!q || (u64)imm == ~0ull)) { x_vop_rrr(x, VEX_0F, VEX_66, 0x76, d, d, d); return; }
    x_mov_imm64(x, RAX, (u64)imm);
    if (q) { x_vmovq_xr(x, d, RAX); x_vpbroadcastq_rr(x, d, d); }
    else { x_vmovd_xr(x, d, RAX); x_vpbroadcastd_rr(x, d, d); }
}

// Whether v is a vector constant none of whose lanes is a NaN (f32 lanes, or f64 when dbl).
static bool n2_not_nan(N2 *N, u32 v, bool dbl) {
    MInst *c = N->vconst ? N->vconst[v] : NULL;
    if (!c) return false;
    u64 bits = (u64)c->imm;
    if (dbl) { if (!c->w) return false; return ((bits >> 52) & 0x7FF) != 0x7FF || !(bits & 0xFFFFFFFFFFFFFull); }
    if (c->w) return false;
    u32 f = (u32)bits;
    return ((f >> 23) & 0xFF) != 0xFF || !(f & 0x7FFFFF);
}

static int n2_spilled(N2Emit *E, u32 v, bool load) {
    for (u32 i = 0; i < E->nmap; i++) if (E->vr[i] == v) return E->pr[i];
    X86 *x = &E->N->G->x;
    int r;
    MInst *rm = load ? E->N->remat[v] : NULL;
    u32 *held = E->N->vclass[v] == RC_GP ? E->held : E->held_y;
    bool gp = E->N->vclass[v] == RC_GP;
    u32 y_tmp_cnt = 16 - E->N->y_pool;
    if ((u32)(gp ? E->next_gp : E->next_y) >= (u32)(gp ? ARRAY_COUNT(n2_gp_tmp) : y_tmp_cnt)) {
        // n2_allocate keeps the values of such instructions in registers
        ng_fail(E->N->G, 0, "internal: an instruction (kind %u) with more spilled values than spill registers", (unsigned)E->op);
        if (gp) E->next_gp = 0; else E->next_y = 0;
    }
    if (gp) {
        r = n2_gp_tmp[E->next_gp++];
        if (rm) x_mov_imm64(x, r, (u64)rm->imm);
        else if (load && held[r] != v) x_mov_load64(x, r, n2_slot(E, v));   // just stored from r: still there
    } else {
        r = (int)(E->N->y_pool + (u32)E->next_y++);
        if (rm) { n2_x_vconst(x, r, rm->imm, rm->w); E->held[RAX] = 0; }   // uses rax: before any GP operand is loaded
        else if (load && held[r] != v) x_vmovdqu_load(x, r, n2_slot(E, v));
    }
    E->vr[E->nmap] = v;
    E->pr[E->nmap++] = r;
    return r;
}

static XMem n2_mem(N2Emit *E, MMem m) {
    int b = n2_r(E, m.base);
    if (!m.index) return xm(b, m.disp);
    return xmis(b, n2_r(E, m.index), m.scale ? m.scale : 1, m.disp);
}

static void n2_fail_bounds_lane(NGen *G, int idx_reg, int len_reg, u32 node, u32 lane) {
    X86 *x = &G->x;
    ctx_reg(G, R11);
    x_mov_store64(x, xm(R11, CTX_OFF(fail_a)), idx_reg);
    x_mov_store64(x, xm(R11, CTX_OFF(fail_b)), len_reg);
    fail_exit(G, 1, node, lane);
}

// f64 (in xmm a) -> i64 / u64 in GP d, as the interpreter: NaN 0, saturating,
// else toward zero. Uses t and rax.
static void n2_x_f2i64(X86 *x, int d, int a, int t, bool sg) {
    // f64 -> i64 / u64 as the interpreter: NaN 0, saturating, else toward zero.
    u32 zero = x_label(x), top = x_label(x), done = x_label(x), high = x_label(x);
    x_ucomis(x, true, a, a);
    x_jcc(x, CC_P, zero);
    if (sg) {
        x_mov_imm64(x, RAX, 0x43E0000000000000ull);   // 2^63
        x_movq_x_r(x, t, RAX);
        x_ucomis(x, true, a, t);
        x_jcc(x, CC_AE, top);
        x_cvtts2si(x, true, d, a);   // at or below -2^63: 0x8000... = the minimum
        x_jmp(x, done);
        x_place(x, top);
        x_mov_imm64(x, d, (u64)INT64_MAX);
        x_jmp(x, done);
    } else {
        x_vop_rrr(x, VEX_0F, VEX_NP, VPS_XOR, t, t, t);
        x_ucomis(x, true, a, t);
        x_jcc(x, CC_BE, zero);
        x_mov_imm64(x, RAX, 0x43F0000000000000ull);   // 2^64
        x_movq_x_r(x, t, RAX);
        x_ucomis(x, true, a, t);
        x_jcc(x, CC_AE, top);
        x_mov_imm64(x, RAX, 0x43E0000000000000ull);   // 2^63
        x_movq_x_r(x, t, RAX);
        x_ucomis(x, true, a, t);
        x_jcc(x, CC_AE, high);
        x_cvtts2si(x, true, d, a);
        x_jmp(x, done);
        x_place(x, high);
        x_vop_rrr(x, VEX_0F, VEX_F2, 0x5C, t, a, t);   // exact: doubles here are multiples of 2^11
        x_cvtts2si(x, true, d, t);
        x_mov_imm64(x, RAX, 0x8000000000000000ull);
        x_alu_rr(x, ALU_XOR, d, RAX);
        x_jmp(x, done);
        x_place(x, top);
        x_mov_imm64(x, d, ~0ull);
        x_jmp(x, done);
    }
    x_place(x, zero);
    x_alu_rr(x, ALU_XOR, d, d);
    x_place(x, done);
}

// M_AOS lane by lane: each active lane's element (at base + index * stride,
// or at the lane's own address), between it and the element area.
static void n2_x_aos_lanes(N2Emit *E, MInst *i) {
    N2 *N = E->N;
    X86 *x = &N->G->x;
        // Each active lane's element (at base + index * stride, or at the lane's
        // own address): leaves between it and the element area (aos_area +
        // the leaves before * lanes), which the code around fills or reads.
        bool addrs = i->map == 1;
        int base = addrs ? -1 : n2_r(E, i->u[0]);
        int idx = n2_r(E, i->u[addrs ? 0 : 1]);
        int idx_hi = addrs ? n2_r(E, i->u[1]) : (i->w ? n2_r(E, i->u[2]) : -1);
        int mask = i->aux2 ? n2_r(E, i->u[addrs ? 2 : (i->w ? 3 : 2)]) : -1;
        bool load = i->opc != 0;
        const u32 *offs = (const u32 *)(uintptr_t)i->imm;   // n2_aos_leaves
        u32 leaves = *offs++;
        x_vmovdqu_store(x, xm(RSP, F_SCRATCH), idx);
        if (idx_hi >= 0) x_vmovdqu_store(x, xm(RSP, F_SCRATCH + 32), idx_hi);
        if (mask >= 0) x_vmovdqu_store(x, xm(RSP, F_SCRATCH + 64), mask);
        for (u32 k = 0; k < NL; k++) {
            u32 skip = x_label(x);
            if (mask >= 0) { x_cmp_mem32_imm(x, xm(RSP, F_SCRATCH + 64 + (i32)(4 * k)), 0); x_jcc(x, CC_E, skip); }
            if (addrs || i->w) x_mov_load64(x, RAX, xm(RSP, F_SCRATCH + (i32)(8 * k)));
            else if (i->sub) x_movsxd_load(x, RAX, xm(RSP, F_SCRATCH + (i32)(4 * k)));
            else x_mov_load32(x, RAX, xm(RSP, F_SCRATCH + (i32)(4 * k)));
            if (!addrs) {
                x_mov_imm64(x, RCX, i->aux);
                x_imul_rr(x, RAX, RCX);
                x_alu_rr(x, ALU_ADD, RAX, base);
            }
            u32 at = 0;
            for (u32 j = 0; j < leaves; j++) {
                bool wide = (offs[4 * j + 2] & 2) != 0, sg = (offs[4 * j + 2] & 1) != 0, bo = offs[4 * j + 3] != 0;
                u32 lsz = wide ? 8 : 4;
                XMem lane = xm(RSP, (i32)(N->aos_area + at + lsz * k));
                XMem mem = xm(RAX, (i32)offs[4 * j]);
                u32 size = offs[4 * j + 1];
                if (load) {
                    if (size == 8) x_mov_load64(x, RCX, mem);
                    else if (size == 1) { if (sg) x_movsx8_load(x, RCX, mem); else x_movzx8_load(x, RCX, mem); }
                    else if (size == 2) { if (sg) x_movsx16_load(x, RCX, mem); else x_movzx16_load(x, RCX, mem); }
                    else x_mov_load32(x, RCX, mem);
                    if (bo) x_neg(x, RCX);   // a stored bool is 0 or 1; in lanes, 0 or -1
                    if (wide) x_mov_store64(x, lane, RCX); else x_mov_store32(x, lane, RCX);
                } else {
                    if (wide) x_mov_load64(x, RCX, lane); else x_mov_load32(x, RCX, lane);
                    if (bo) x_alu_imm(x, ALU_AND, RCX, 1);
                    if (size == 8) x_mov_store64(x, mem, RCX);
                    else if (size == 1) x_mov_store8(x, mem, RCX);
                    else if (size == 2) x_mov_store16(x, mem, RCX);
                    else x_mov_store32(x, mem, RCX);
                }
                at += lsz * NL;
            }
            x_place(x, skip);
        }
}

static void x_v128_rrr(X86 *x, int map, int pp, u8 op, int dst, int a, int b) {
    x_vex(x, map, pp, false, false, dst, a, -1, b);
    x_byte(x, op);
    x_modrm_reg(x, dst, b);
}

static void x_v128_rrm(X86 *x, int map, int pp, u8 op, int reg, int a, XMem m) {
    x_vex(x, map, pp, false, false, reg, a, m.index, m.base);
    x_byte(x, op);
    x_modrm_mem(x, reg, m);
}

// Two parallel 4 x 4 transposes in 256-bit YMM lanes (lanes 0..3 in low 128, lanes 4..7 in high 128).
static void n2_x_tr4_256(X86 *x, const int r[4], const int sc[3]) {
    x_vop_rrr(x, VEX_0F, VEX_NP, 0x14, sc[0], r[0], r[1]);   // vunpcklps ymm
    x_vop_rrr(x, VEX_0F, VEX_NP, 0x15, sc[1], r[0], r[1]);   // vunpckhps ymm
    x_vop_rrr(x, VEX_0F, VEX_NP, 0x14, sc[2], r[2], r[3]);
    x_vop_rrr(x, VEX_0F, VEX_NP, 0x15, r[3],  r[2], r[3]);
    x_vshufps(x, r[0], sc[0], sc[2], 0x44);
    x_vshufps(x, r[1], sc[0], sc[2], 0xEE);
    x_vshufps(x, r[2], sc[1], r[3],  0x44);
    x_vshufps(x, r[3], sc[1], r[3],  0xEE);
}

// M_AOS for contiguous elements of k (2..8, not 4) 4-byte fields when every
// lane is on and lane 0's index + 7 does not wrap (else to `slow`; slow == UINT32_MAX
// when already proven on the fast path): both half-gangs transposed in parallel in
// 256-bit YMMs with full 32-byte stores/loads to/from aos_area (avoiding STLF stalls).
static void n2_x_aos_tr(N2Emit *E, MInst *i, u32 slow) {
    N2 *N = E->N;
    X86 *x = &N->G->x;
    int base = n2_r(E, i->u[0]);
    bool load = i->opc != 0;
    u32 k = *(const u32 *)(uintptr_t)i->imm, es = i->aux;
    int r[4] = { n2_r(E, i->t[0]), n2_r(E, i->t[1]), n2_r(E, i->t[2]), n2_r(E, i->t[3]) }, sc[3] = { 13, 14, 15 };
    i32 area = (i32)N->aos_area;
    if (i->nu == 1) {
        x_mov_rr(x, RAX, base);   // strength-reduced byte pointer to lane 0's element
    } else {
        int l0 = n2_r(E, i->u[i->nu - 1]);
        int mask = i->aux2 ? n2_r(E, i->u[2]) : -1;
        if (slow != UINT32_MAX) {
            x_alu_imm32(x, ALU_CMP, l0, 0xFFFFFFF8u);
            x_jcc(x, CC_A, slow);
            if (mask >= 0) {
                x_vmovmskps(x, RCX, mask);
                x_alu_imm(x, ALU_CMP, RCX, 0xFF);
                x_jcc(x, CC_NE, slow);
            }
        }
        x_mov_rr(x, RAX, l0);   // rax: lane 0's element
        x_mov_imm64(x, RCX, es);
        x_imul_rr(x, RAX, RCX);
        x_alu_rr(x, ALU_ADD, RAX, base);
    }
    for (u32 g = 0; 4 * g < k; g++) {
        u32 c = k - 4 * g < 4 ? k - 4 * g : 4;
        if (load) {
            for (u32 l = 0; l < 4; l++) {
                XMem m0 = xm(RAX, (i32)(l * es + 16 * g));
                XMem m1 = xm(RAX, (i32)((4 + l) * es + 16 * g));
                if (c == 4) {
                    x_movdqu_load128(x, r[l], m0);
                    x_vop_wm(x, VEX_0F3A, VEX_66, false, 0x38, r[l], r[l], m1); x_byte(x, 1);   // vinserti128 ymm, ymm, [m1], 1
                } else if (c == 1) {
                    x_movss_load(x, r[l], m0);
                    x_movss_load(x, sc[0], m1);
                    x_vinserti128(x, r[l], r[l], sc[0], 1);
                } else {
                    x_movsd_load(x, r[l], m0);
                    if (c == 3) { x_v128_rrm(x, VEX_0F3A, VEX_66, 0x21, r[l], r[l], xm(RAX, m0.disp + 8)); x_byte(x, 0x20); }
                    x_movsd_load(x, sc[0], m1);
                    if (c == 3) { x_v128_rrm(x, VEX_0F3A, VEX_66, 0x21, sc[0], sc[0], xm(RAX, m1.disp + 8)); x_byte(x, 0x20); }
                    x_vinserti128(x, r[l], r[l], sc[0], 1);
                }
            }
            n2_x_tr4_256(x, r, sc);
            for (u32 f = 0; f < c; f++) x_vmovdqu_store(x, xm(RSP, area + (i32)(32 * (4 * g + f))), r[f]);
        } else {
            for (u32 f = 0; f < 4; f++) {
                if (f < c) x_vmovdqu_load(x, r[f], xm(RSP, area + (i32)(32 * (4 * g + f))));
                else x_vop_rrr(x, VEX_0F, VEX_66, 0xEF, r[f], r[f], r[f]);
            }
            n2_x_tr4_256(x, r, sc);
            for (u32 l = 0; l < 4; l++) {
                XMem m0 = xm(RAX, (i32)(l * es + 16 * g));
                XMem m1 = xm(RAX, (i32)((4 + l) * es + 16 * g));
                if (c == 4) {
                    x_movdqu_store128(x, m0, r[l]);
                    x_vop_wm(x, VEX_0F3A, VEX_66, false, 0x39, r[l], 0, m1); x_byte(x, 1);   // vextracti128 [m1], ymm, 1
                } else if (c == 1) {
                    x_movss_store(x, m0, r[l]);
                    x_vextracti128(x, sc[0], r[l], 1);
                    x_movss_store(x, m1, sc[0]);
                } else {
                    x_movsd_store(x, m0, r[l]);
                    if (c == 3) { x_v128_rrm(x, VEX_0F3A, VEX_66, 0x17, r[l], 0, xm(RAX, m0.disp + 8)); x_byte(x, 2); }
                    x_vextracti128(x, sc[0], r[l], 1);
                    x_movsd_store(x, m1, sc[0]);
                    if (c == 3) { x_v128_rrm(x, VEX_0F3A, VEX_66, 0x17, sc[0], 0, xm(RAX, m1.disp + 8)); x_byte(x, 2); }
                }
            }
        }
    }
}

// AoS rows of 16-byte elements (e0 e1 | e2 e3 | e4 e5 | e6 e7) in a0..a3 to
// four vectors of 8 lanes (x, y, z, w) in o[0..3]; s0..s2 scratch.
static void n2_x_aos_to_soa(X86 *x, int a0, int a1, int a2, int a3, int s0, int s1, int s2, int o[4]) {
    x_vop_rrr(x, VEX_0F3A, VEX_66, 0x06, s0, a0, a2); x_byte(x, 0x20);   // e0 | e4
    x_vop_rrr(x, VEX_0F3A, VEX_66, 0x06, s1, a0, a2); x_byte(x, 0x31);   // e1 | e5
    x_vop_rrr(x, VEX_0F3A, VEX_66, 0x06, s2, a1, a3); x_byte(x, 0x20);   // e2 | e6
    x_vop_rrr(x, VEX_0F3A, VEX_66, 0x06, a0, a1, a3); x_byte(x, 0x31);   // e3 | e7
    x_vop_rrr(x, VEX_0F, VEX_NP, 0x14, a1, s0, s1);                       // x0 x1 y0 y1 | x4 x5 y4 y5
    x_vop_rrr(x, VEX_0F, VEX_NP, 0x15, a2, s0, s1);                       // z0 z1 w0 w1 | ...
    x_vop_rrr(x, VEX_0F, VEX_NP, 0x14, a3, s2, a0);                       // x2 x3 y2 y3 | ...
    x_vop_rrr(x, VEX_0F, VEX_NP, 0x15, s0, s2, a0);                       // z2 z3 w2 w3 | ...
    x_vshufps(x, s1, a1, a3, 0x44);   // x
    x_vshufps(x, s2, a1, a3, 0xEE);   // y
    x_vshufps(x, a0, a2, s0, 0x44);   // z
    x_vshufps(x, a1, a2, s0, 0xEE);   // w
    o[0] = s1; o[1] = s2; o[2] = a0; o[3] = a1;
}

// Four vectors (x, y, z, w) in a0..a3 to AoS rows (e0 e1 | e2 e3 | e4 e5 | e6 e7) in o[0..3].
static void n2_x_soa_to_aos(X86 *x, int a0, int a1, int a2, int a3, int s0, int s1, int s2, int o[4]) {
    x_vop_rrr(x, VEX_0F, VEX_NP, 0x14, s0, a0, a1);   // x0 y0 x1 y1 | x4 y4 x5 y5
    x_vop_rrr(x, VEX_0F, VEX_NP, 0x15, s1, a0, a1);   // x2 y2 x3 y3 | ...
    x_vop_rrr(x, VEX_0F, VEX_NP, 0x14, s2, a2, a3);   // z0 w0 z1 w1 | ...
    x_vop_rrr(x, VEX_0F, VEX_NP, 0x15, a0, a2, a3);   // z2 w2 z3 w3 | ...
    x_vshufps(x, a1, s0, s2, 0x44);   // e0 | e4
    x_vshufps(x, a2, s0, s2, 0xEE);   // e1 | e5
    x_vshufps(x, a3, s1, a0, 0x44);   // e2 | e6
    x_vshufps(x, s0, s1, a0, 0xEE);   // e3 | e7
    x_vop_rrr(x, VEX_0F3A, VEX_66, 0x06, s1, a1, a2); x_byte(x, 0x20);   // e0 e1
    x_vop_rrr(x, VEX_0F3A, VEX_66, 0x06, s2, a1, a2); x_byte(x, 0x31);   // e4 e5
    x_vop_rrr(x, VEX_0F3A, VEX_66, 0x06, a0, a3, s0); x_byte(x, 0x20);   // e2 e3
    x_vop_rrr(x, VEX_0F3A, VEX_66, 0x06, a1, a3, s0); x_byte(x, 0x31);   // e6 e7
    o[0] = s1; o[1] = a0; o[2] = s2; o[3] = a1;
}

// M_AOS for contiguous 16-byte elements of four 4-byte leaves: when every
// lane is on and lane 0's index + 7 does not wrap, four 32-byte moves and a
// transpose; else each active lane's 16 bytes through the scratch area (lane
// k's index is lane 0's + k), and the same transpose. The leaves' lanes are
// in the element area (aos_area + 32 per leaf), as for M_AOS.
static void n2_x_quad(N2Emit *E, MInst *i) {
    N2 *N = E->N;
    X86 *x = &N->G->x;
    int base = n2_r(E, i->u[0]), idx = n2_r(E, i->u[1]);
    int mask = i->aux2 ? n2_r(E, i->u[2]) : -1;
    int a0 = n2_r(E, i->t[0]), a1 = n2_r(E, i->t[1]), a2 = n2_r(E, i->t[2]), a3 = n2_r(E, i->t[3]);
    int s0 = 13, s1 = 14, s2 = 15;   // spill registers this instruction does not need (two operands at most are vectors)
    bool load = i->opc != 0;
    i32 area = (i32)N->aos_area, rows = F_SCRATCH + 128;
    u32 slow = x_label(x), done = x_label(x);
    if (i->l0) x_mov_rr(x, RAX, idx);
    else { x_vmovd_rx(x, RAX, idx); if (i->sub) { x_shift_imm(x, SH_SHL, RAX, 32); x_shift_imm(x, SH_SAR, RAX, 32); } }
    x_mov_store64(x, xm(RSP, F_SCRATCH + 120), RAX);
    if (mask >= 0) x_vmovdqu_store(x, xm(RSP, F_SCRATCH + 64), mask);
    if (!i->sub) {   // a u32 index: lanes past 2^32 - 1 wrap
        x_mov_imm64(x, RCX, 0xFFFFFFF8u);
        x_alu_rr(x, ALU_CMP, RAX, RCX);
        x_jcc(x, CC_A, slow);
    }
    if (mask >= 0) {
        x_vmovmskps(x, RCX, mask);
        x_alu_imm(x, ALU_CMP, RCX, 0xFF);
        x_jcc(x, CC_NE, slow);
    }
    x_mov_rr(x, RCX, RAX);
    x_shift_imm(x, SH_SHL, RCX, 4);
    int o[4];
    if (load) {
        for (int r = 0; r < 4; r++) x_vmovdqu_load(x, r == 0 ? a0 : r == 1 ? a1 : r == 2 ? a2 : a3, xmis(base, RCX, 1, 32 * r));
        n2_x_aos_to_soa(x, a0, a1, a2, a3, s0, s1, s2, o);
        for (int l = 0; l < 4; l++) x_vmovdqu_store(x, xm(RSP, area + 32 * l), o[l]);
    } else {
        x_vmovdqu_load(x, a0, xm(RSP, area)); x_vmovdqu_load(x, a1, xm(RSP, area + 32));
        x_vmovdqu_load(x, a2, xm(RSP, area + 64)); x_vmovdqu_load(x, a3, xm(RSP, area + 96));
        n2_x_soa_to_aos(x, a0, a1, a2, a3, s0, s1, s2, o);
        for (int r = 0; r < 4; r++) x_vmovdqu_store(x, xmis(base, RCX, 1, 32 * r), o[r]);
    }
    x_jmp(x, done);
    u32 cs = x_cold_begin(x, done);
    x_place(x, slow);
    if (!load) {   // the rows first, in the scratch area
        x_vmovdqu_load(x, a0, xm(RSP, area)); x_vmovdqu_load(x, a1, xm(RSP, area + 32));
        x_vmovdqu_load(x, a2, xm(RSP, area + 64)); x_vmovdqu_load(x, a3, xm(RSP, area + 96));
        n2_x_soa_to_aos(x, a0, a1, a2, a3, s0, s1, s2, o);
        for (int r = 0; r < 4; r++) x_vmovdqu_store(x, xm(RSP, rows + 32 * r), o[r]);
    }
    for (u32 k = 0; k < NL; k++) {
        u32 skip = x_label(x);
        if (mask >= 0) { x_cmp_mem32_imm(x, xm(RSP, F_SCRATCH + 64 + (i32)(4 * k)), 0); x_jcc(x, CC_E, skip); }
        x_mov_load64(x, RAX, xm(RSP, F_SCRATCH + 120));
        x_alu_imm(x, ALU_ADD, RAX, (i32)k);
        x_shift_imm(x, SH_SHL, RAX, 32);   // lane k's 32-bit index, wrapped as lane 0's type does
        x_shift_imm(x, i->sub ? SH_SAR : SH_SHR, RAX, 32);
        x_shift_imm(x, SH_SHL, RAX, 4);
        if (load) { x_movdqu_load128(x, s0, xmis(base, RAX, 1, 0)); x_movdqu_store128(x, xm(RSP, rows + 16 * (i32)k), s0); }
        else { x_movdqu_load128(x, s0, xm(RSP, rows + 16 * (i32)k)); x_movdqu_store128(x, xmis(base, RAX, 1, 0), s0); }
        x_place(x, skip);
    }
    if (load) {
        for (int r = 0; r < 4; r++) x_vmovdqu_load(x, r == 0 ? a0 : r == 1 ? a1 : r == 2 ? a2 : a3, xm(RSP, rows + 32 * r));
        n2_x_aos_to_soa(x, a0, a1, a2, a3, s0, s1, s2, o);
        for (int l = 0; l < 4; l++) x_vmovdqu_store(x, xm(RSP, area + 32 * l), o[l]);
    }
    x_cold_end(x, cs, done);
    x_place(x, done);
}

static void n2_emit_inst(N2Emit *E, MInst *i, u32 next_block) {
    N2 *N = E->N;
    NGen *G = N->G;
    X86 *x = &G->x;
    if (i->op == M_NOP) return;
    if (i->node) ng_mark_line(G, i->node);
    // MXCSR: switched when an instruction's floating point needs the other
    // mode, and back to flush-to-zero before anything leaves the block.
    {
        bool arith = i->op == M_VOP || i->op == M_FMA || i->op == M_CVTT2SI || i->op == M_U64F || i->op == M_F2I64 || i->op == M_F2I64V || i->op == M_PREFIX || i->op == M_VMINMAX || i->op == M_CVTI2F || i->op == M_VF2I || i->op == M_U2F;
        bool leaves_block = i->op == M_JMP || i->op == M_BR || i->op == M_BRMASK || i->op == M_EXIT || i->op == M_LATCH ||
                            i->op == M_BOUNDS_FAST || i->op == M_CALL || i->op == M_CALLX || i->op == M_MATHCALL || i->op == M_ILANES || i->op == M_DISPATCH || i->op == M_TEX || i->op == M_BARRIER || i->op == M_FAIL || i->op == M_BOUNDS ||
                            i->op == M_EXPECT || i->op == M_CLOAD || i->op == M_CSTORE;
        int want = arith && i->csr ? i->csr : (leaves_block ? 2 : 0);
        if (want && want != E->csr) {
            ctx_reg(G, R11);
            x_ldmxcsr(x, xm(R11, want == 2 ? CTX_OFF(csr_ftz) : CTX_OFF(csr_default)));
            E->held[R11] = 0;
            E->csr = want;
        }
    }
    // Spilled operands into the reserved registers; spilled results after.
    E->op = i->op;
    E->nmap = 0;
    E->next_gp = 0;
    E->next_y = 0;
    u32 us[8], ds[8];
    u32 nu = n2_uses(i, us), nd = n2_defs(i, ds);
    if ((i->op == M_MOVI || i->op == M_VCONST) && N->phys[i->d] < 0 && N->remat[i->d]) return;   // made at its uses
    // Direct spill load/store for copies (no roundtrip through a spill temp register).
    if (i->op == M_VMOV && i->u[0] != VR_RSP && !N->remat[i->u[0]]) {
        int pd = N->phys[i->d], pu = N->phys[i->u[0]];
        if (pd < 0 && pu >= 0) {
            x_vmovdqu_store(x, n2_slot(E, i->d), pu);
            for (int r = 0; r < 16; r++) if (E->held_y[r] == i->d) E->held_y[r] = 0;
            return;
        }
        if (pd >= 0 && pu < 0) {
            int hit = -1;
            for (u32 k = N->y_pool; k < 16; k++) if (E->held_y[k] == i->u[0]) { hit = (int)k; break; }
            if (hit >= 0) x_vmov_yy(x, pd, hit);
            else x_vmovdqu_load(x, pd, n2_slot(E, i->u[0]));
            return;
        }
    }
    if (i->op == M_MOV && i->u[0] != VR_RSP && !N->remat[i->u[0]]) {
        int pd = N->phys[i->d], pu = N->phys[i->u[0]];
        if (pd < 0 && pu >= 0) {
            x_mov_store64(x, n2_slot(E, i->d), pu);
            for (int r = 0; r < 16; r++) if (E->held[r] == i->d) E->held[r] = 0;
            return;
        }
        if (pd >= 0 && pu < 0) {
            int hit = -1;
            for (u32 k = 0; k < ARRAY_COUNT(n2_gp_tmp); k++) if (E->held[n2_gp_tmp[k]] == i->u[0]) { hit = n2_gp_tmp[k]; break; }
            if (hit >= 0) x_mov_rr(x, pd, hit);
            else x_mov_load64(x, pd, n2_slot(E, i->u[0]));
            return;
        }
    }
    // A vector instruction's spilled source (its r/m operand) is read from its slot, when nothing else reads it.
    E->fold = 0;
    if (i->op == M_VOP && !i->aux && i->nu == 2 && !i->has_imm8 && i->map == VEX_0F && N->phys[i->u[0]] < 0 && N->phys[i->u[1]] >= 0 &&
        i->u[0] != VR_RSP && !N->remat[i->u[0]] &&
        (i->pp == VEX_NP ? (i->opc == 0x54 || i->opc == 0x56 || i->opc == 0x57 || ((i->opc == 0x58 || i->opc == 0x59) && n2_not_nan(N, i->u[0], false)))
         : i->pp == VEX_66 && (i->opc == 0xFE || i->opc == 0xD4 || i->opc == 0xDB || i->opc == 0xEB || i->opc == 0xEF ||
                               ((i->opc == 0x58 || i->opc == 0x59) && n2_not_nan(N, i->u[0], true))))) {
        // float add and multiply return the first operand's NaN when both are: swapped only for a constant that is not one
        u32 t = i->u[0]; i->u[0] = i->u[1]; i->u[1] = t;   // commutative: the spilled one as the source read from memory
    }
    if (i->op == M_VOP) {
        u32 rmv = i->aux ? i->u[0] : (i->nu > 1 ? i->u[1] : 0);
        if (rmv && rmv != VR_RSP && N->phys[rmv] < 0 && !N->remat[rmv] && (i->aux || i->u[0] != rmv)) E->fold = rmv;
    }
    if (i->op == M_FMA && !i->has_m && N->phys[i->d] >= 0) {
        int pd = N->phys[i->d];
        u32 a = i->u[0], b = i->u[1], c = i->u[2];
        if (N->phys[c] == pd && N->phys[b] < 0 && b != VR_RSP && !N->remat[b] && b != a && b != c) E->fold = b;
        else if (N->phys[c] == pd && N->phys[a] < 0 && a != VR_RSP && !N->remat[a] && a != b && a != c && n2_not_nan(N, a, i->w)) {
            i->u[0] = b; i->u[1] = a; E->fold = a;
        } else if ((N->phys[a] == pd || N->phys[b] == pd) && N->phys[c] < 0 && c != VR_RSP && !N->remat[c] && c != a && c != b) {
            E->fold = c;
        }
    }
    for (u32 k = 0; k < nu; k++)   // constants made again first: a vector one uses rax
        if (N->phys[us[k]] < 0 && us[k] != VR_RSP && N->remat[us[k]] && N->vclass[us[k]] == RC_Y) n2_spilled(E, us[k], true);
    u32 skip = E->fused == i ? i->u[i->nu - 1] : 0;   // a fused load's bound: its bounds check read it
    // a constant the instruction takes as an immediate (not made in a register first)
    i64 immv = 0;
    bool imm = false;
    if ((i->op == M_ALU || i->op == M_SETCC) && i->nu == 2 && N->phys[i->u[1]] < 0 && N->remat[i->u[1]] && N->remat[i->u[1]]->op == M_MOVI &&
        N->remat[i->u[1]]->imm >= INT32_MIN && N->remat[i->u[1]]->imm <= INT32_MAX && i->u[1] != i->u[0]) {
        imm = true;
        immv = N->remat[i->u[1]]->imm;
        skip = i->u[1];
    }
    // a spilled second operand of a compare or an ALU operation: read from its slot (cmp r, [slot])
    u32 memv = 0;
    if (!imm && (i->op == M_ALU || i->op == M_SETCC) && i->nu == 2 && i->u[1] != VR_RSP && N->phys[i->u[1]] < 0 && !N->remat[i->u[1]] &&
        i->u[1] != i->u[0] && (i->op == M_SETCC || i->sub == A_ADD || i->sub == A_SUB || i->sub == A_AND || i->sub == A_OR || i->sub == A_XOR)) {
        memv = i->u[1];
        skip = memv;
    }
    for (u32 k = 0; k < nu; k++) if (N->phys[us[k]] < 0 && us[k] != VR_RSP && us[k] != E->fold && us[k] != skip) n2_spilled(E, us[k], true);
    if (!n2_early(i)) { E->next_gp = 0; E->next_y = 0; }   // operands are read before results are written
    for (u32 k = 0; k < nd; k++) if (N->phys[ds[k]] < 0) n2_spilled(E, ds[k], false);
    #define P(v) n2_r(E, (v))
    x->narrow = i->n32;   // (the instruction itself: not the spills around it)
    switch ((MKind)i->op) {
    case M_MOV: if (P(i->d) != P(i->u[0])) x_mov_rr(x, P(i->d), P(i->u[0])); break;
    case M_MOVI: x_mov_imm64(x, P(i->d), (u64)i->imm); break;
    case M_ALU: {
        if (memv) {   // op d, [slot]  (opcodes 03 0B 23 2B 33: the r, r/m forms)
            int d = P(i->d), a = P(i->u[0]);
            if (d != a) x_mov_rr(x, d, a);
            x_op_mem(x, true, (u32)(i->sub * 8 + 3), d, n2_slot(E, memv), 0);
            break;
        }
        if (imm) {
            int d = P(i->d), a = P(i->u[0]);
            if (d != a) x_mov_rr(x, d, a);
            x_alu_imm(x, i->sub, d, (i32)immv);
            break;
        }
        int d = P(i->d), a = P(i->u[0]), b = P(i->u[1]);
        if (d == a) { x_alu_rr(x, i->sub, d, b); break; }
        if (d == b) {
            if (i->sub != A_SUB) { x_alu_rr(x, i->sub, d, a); break; }   // commutative
            x_mov_rr(x, RAX, a);
            x_alu_rr(x, i->sub, RAX, b);
            x_mov_rr(x, d, RAX);
            break;
        }
        x_mov_rr(x, d, a);
        x_alu_rr(x, i->sub, d, b);
        break;
    }
    case M_ALUI: {
        int d = P(i->d), a = P(i->u[0]);
        if (d != a && (i->sub == A_ADD || i->sub == A_SUB) && i->imm > INT32_MIN) {   // d = a + imm: one lea
            x_lea(x, d, xm(a, (i32)(i->sub == A_ADD ? i->imm : -i->imm)));
            break;
        }
        if (d != a) x_mov_rr(x, d, a);
        if (i->imm == -1 && i->sub == A_XOR) x_not(x, d);
        else if (i->imm == 0 && i->sub == A_AND) x_alu_rr(x, ALU_XOR, d, d);
        else if (i->imm || i->sub == A_AND) {
            x_alu_imm(x, i->sub, d, (i32)i->imm);   // (+0, -0, |0, ^0: nothing)
            if (E->next && E->next->op == M_BR && E->next->u[0] == i->d && N->phys[i->d] >= 0 &&
                (i->sub == A_ADD || i->sub == A_SUB || i->sub == A_AND || i->sub == A_OR || i->sub == A_XOR)) {
                E->br = E->next;
                E->br_cc = CC_NE;
            }
        }
        break;
    }
    case M_IMUL: {
        int d = P(i->d);
        x_mov_rr(x, RAX, P(i->u[0]));
        x_imul_rr(x, RAX, P(i->u[1]));
        x_mov_rr(x, d, RAX);
        break;
    }
    case M_SHIFTI: {
        int d = P(i->d), a = P(i->u[0]);
        if (d != a) x_mov_rr(x, d, a);
        x_shift_imm(x, i->sub, d, i->imm8);
        break;
    }
    case M_NORM: {
        int d = P(i->d), a = P(i->u[0]);
        if (i->imm8 == 32) {   // to 32 bits: one move
            if (i->sub) x_op_reg(x, true, 0x63, d, a, 0);   // movsxd
            else x_op_reg(x, false, 0x89, a, d, 0);         // mov r32, r32 (zero-extends)
            break;
        }
        if (d != a) x_mov_rr(x, d, a);
        x_shift_imm(x, SH_SHL, d, i->imm8);
        x_shift_imm(x, i->sub ? SH_SAR : SH_SHR, d, i->imm8);
        break;
    }
    case M_VSHIFTI: {
        int d = P(i->d), a = P(i->u[0]);
        x_vex(x, VEX_0F, VEX_66, false, true, i->sub, d, -1, a);
        x_byte(x, 0x72);
        x_modrm_reg(x, i->sub, a);
        x_byte(x, i->imm8);
        break;
    }
    case M_HI128: x_vextracti128(x, P(i->d), P(i->u[0]), 1); break;
    case M_JOIN128: x_vinserti128(x, P(i->d), P(i->u[0]), P(i->u[1]), 1); break;
    case M_PACKQ: {   // the low dword of each qword: lanes 0-3 from u0, 4-7 from u1
        int d = P(i->d);
        x_vshufps(x, d, P(i->u[0]), P(i->u[1]), 0x88);
        x_vpermq(x, d, d, 0xD8);
        break;
    }
    case M_SETCC: {
        if (memv) x_op_mem(x, true, 0x3B, P(i->u[0]), n2_slot(E, memv), 0);   // cmp r, [slot]
        else if (imm) x_alu_imm(x, ALU_CMP, P(i->u[0]), (i32)immv);
        else x_alu_rr(x, ALU_CMP, P(i->u[0]), P(i->u[1]));
        if (E->next && E->next->op == M_BR && E->next->u[0] == i->d && E->nuse[i->d] == E->nbr[i->d] && N->phys[i->d] >= 0) {
            E->br = E->next;   // the branch after it, its only use: on the flags (cmp; jcc)
            E->br_cc = i->sub;
            break;
        }
        x_setcc(x, i->sub, RAX);
        x_movzx8_rr(x, RAX, RAX);
        if (!i->aux) x_neg(x, RAX);   // a bool is 0 or -1; aux: 0 or 1 (it became an integer: n2_bool01)
        x_mov_rr(x, P(i->d), RAX);
        break;
    }
    case M_CMOV: {
        // d = u0 ? u1 : u2, or with the condition's compare (aux 1: cmp u0, u3; cc sub). The
        // flags first, then d: d may share a register with any operand (no scratch register).
        int cd = P(i->d), cc = i->aux == 1 ? i->sub : CC_NE, a = P(i->u[1]), b = P(i->u[2]);
        if (i->aux == 1) x_alu_rr(x, ALU_CMP, P(i->u[0]), P(i->u[3]));
        else x_test_rr(x, P(i->u[0]), P(i->u[0]));
        if (cd == b) { if (a != b) x_cmov(x, cc, cd, a); }
        else if (cd == a) x_cmov(x, cc ^ 1, cd, b);
        else { x_mov_rr(x, cd, b); x_cmov(x, cc, cd, a); }
        break;
    }
    case M_LEA: x_lea(x, P(i->d), n2_mem(E, i->m)); break;
    case M_LOAD: {
        int d = P(i->d);
        XMem m = n2_mem(E, i->m);
        if (i->aux == 8) x_mov_load64(x, d, m);
        else if (i->aux == 2) { if (i->sub) x_movsx16_load(x, d, m); else x_movzx16_load(x, d, m); }
        else if (i->aux == 1) { if (i->sub) x_movsx8_load(x, d, m); else x_movzx8_load(x, d, m); }
        else if (i->sub) x_movsxd_load(x, d, m);
        else x_mov_load32(x, d, m);
        break;
    }
    case M_STORE: {
        XMem m = n2_mem(E, i->m);
        if (i->aux == 8) x_mov_store64(x, m, P(i->u[0]));
        else if (i->aux == 2) x_mov_store16(x, m, P(i->u[0]));
        else if (i->aux == 1) x_mov_store8(x, m, P(i->u[0]));
        else x_mov_store32(x, m, P(i->u[0]));
        break;
    }
    case M_STEPQR: {
        // the next gang's lane 0 (+ 8): r += 8; at w or past it, r -= w and q += 1 (w >= 8; else unused)
        int qi = P(i->u[0]), ri = P(i->u[1]), dv = P(i->u[2]), qo = P(i->d), ro = P(i->d2);
        u32 wrap = x_label(x), end = x_label(x);
        x_mov_rr(x, RCX, ri);
        x_alu_imm(x, ALU_ADD, RCX, NL);
        x_alu_rr(x, ALU_CMP, RCX, dv);
        x_jcc(x, CC_AE, wrap);
        if (qo != qi) x_mov_rr(x, qo, qi);
        x_mov_rr(x, ro, RCX);
        x_jmp(x, end);
        u32 cs = x_cold_begin(x, end);
        x_place(x, wrap);   // once every w / 8 gangs
        x_alu_rr(x, ALU_SUB, RCX, dv);
        if (qo != qi) x_mov_rr(x, qo, qi);
        x_alu_imm(x, ALU_ADD, qo, 1);
        x_mov_rr(x, ro, RCX);
        x_cold_end(x, cs, end);
        x_place(x, end);
        break;
    }
    case M_LDIVS: {
        // As M_LDIV, from lane 0's quotient and remainder (carried): q, r, lane0, lane ids, d in every lane.
        int qs = P(i->u[0]), rs = P(i->u[1]), l0 = P(i->u[2]), ids = P(i->u[3]), dB = P(i->u[4]);
        int oq = P(i->d), orr = P(i->d2), t = P(i->t[0]);
        u32 slow = x_label(x), done = x_label(x);
        x_vmovd_rx(x, RCX, dB);   // d (zero-extended)
        x_alu_imm(x, ALU_SUB, RCX, 8);
        x_alu_imm(x, ALU_CMP, RCX, 0x7FFFFFE8);
        x_jcc(x, CC_A, slow);
        x_alu_imm32(x, ALU_CMP, l0, 0xFFFFFFF8u);
        x_jcc(x, CC_A, slow);
        x_vmovd_xr(x, t, rs);
        x_vpbroadcastd_rr(x, t, t);
        x_vop_rrr(x, VEX_0F, VEX_66, 0xFE, t, t, ids);      // remainders before correcting
        if (oq == dB) {
            x_vop_rrr(x, VEX_0F, VEX_66, 0x66, orr, dB, t);      // d > r: -1 (in orr, preserving dB)
            x_vop_rrr(x, VEX_0F, VEX_66, 0xDF, oq, orr, dB);     // d where r >= d (dB dead after)
            x_vop_rrr(x, VEX_0F, VEX_66, 0xFA, oq, t, oq);       // final remainder in oq
            x_mov_rr(x, RCX, qs);
            x_alu_imm(x, ALU_ADD, RCX, 1);
            x_vmovd_xr(x, t, RCX);
            x_vpbroadcastd_rr(x, t, t);
            x_vop_rrr(x, VEX_0F, VEX_66, 0xFE, orr, t, orr);     // final quotient in orr
            x_vmov_yy(x, t, oq); x_vmov_yy(x, oq, orr); x_vmov_yy(x, orr, t);
        } else {
            x_vop_rrr(x, VEX_0F, VEX_66, 0x66, oq, dB, t);      // d > r: -1
            x_vop_rrr(x, VEX_0F, VEX_66, 0xDF, orr, oq, dB);    // d where r >= d
            x_vop_rrr(x, VEX_0F, VEX_66, 0xFA, orr, t, orr);
            x_mov_rr(x, RCX, qs);
            x_alu_imm(x, ALU_ADD, RCX, 1);
            x_vmovd_xr(x, t, RCX);
            x_vpbroadcastd_rr(x, t, t);
            x_vop_rrr(x, VEX_0F, VEX_66, 0xFE, oq, t, oq);      // q + 1, less one where r < d
        }
        x_jmp(x, done);
        u32 cs = x_cold_begin(x, done);
        x_place(x, slow);
        x_mov_store64(x, xm(RSP, F_SCRATCH + 32), l0);
        x_vmovd_rx(x, RCX, dB);
        for (u32 k = 0; k < NL; k++) {
            u32 zero = x_label(x), next = x_label(x);
            x_mov_load64(x, RAX, xm(RSP, F_SCRATCH + 32));
            x_alu_imm(x, ALU_ADD, RAX, (i32)k);
            x_shift_imm(x, SH_SHL, RAX, 32);
            x_shift_imm(x, SH_SHR, RAX, 32);
            x_test_rr(x, RCX, RCX);
            x_jcc(x, CC_E, zero);
            x_alu_rr(x, ALU_XOR, RDX, RDX);
            x_f7(x, 6, RCX);   // div
            x_mov_store32(x, xm(RSP, F_SCRATCH + (i32)(4 * k)), RAX);
            x_mov_store32(x, xm(RSP, F_SCRATCH + 64 + (i32)(4 * k)), RDX);
            x_jmp(x, next);
            x_place(x, zero);   // a / 0 is 0, a % 0 is a
            x_mov_store32(x, xm(RSP, F_SCRATCH + 64 + (i32)(4 * k)), RAX);
            x_alu_rr(x, ALU_XOR, RAX, RAX);
            x_mov_store32(x, xm(RSP, F_SCRATCH + (i32)(4 * k)), RAX);
            x_place(x, next);
        }
        x_vmovdqu_load(x, oq, xm(RSP, F_SCRATCH));
        x_vmovdqu_load(x, orr, xm(RSP, F_SCRATCH + 64));
        x_cold_end(x, cs, done);
        x_place(x, done);
        break;
    }
    case M_LDIV: {
        // u32 (lane0 + k) / d or % d, k = 0..7: lane 0's by a multiply (Lemire, Kaser
        // and Kurz: exact for 32-bit operands with M = (2^64 - 1) / d + 1), the lanes
        // past a multiple of d corrected. When d < 8 (more than one multiple) or is
        // 2^31 or more, or the lanes wrap, each lane by div.
        int l0 = P(i->u[0]), dv = P(i->u[1]), m = P(i->u[2]), ids = P(i->u[3]), oq = P(i->d), orr = P(i->d2);
        int t0 = P(i->t[0]), t1 = P(i->t[1]);
        u32 slow = x_label(x), done = x_label(x);
        x_mov_rr(x, RCX, dv);
        x_alu_imm(x, ALU_SUB, RCX, 8);
        x_alu_imm(x, ALU_CMP, RCX, 0x7FFFFFE8);
        x_jcc(x, CC_A, slow);
        x_mov_imm64(x, RCX, 0xFFFFFFF8u);
        x_alu_rr(x, ALU_CMP, l0, RCX);
        x_jcc(x, CC_A, slow);
        x_vmovd_xr(x, t0, dv);
        x_vpbroadcastd_rr(x, t0, t0);   // d in every lane
        x_mov_store64(x, xm(RSP, F_SCRATCH), dv);
        x_mov_rr(x, RCX, l0);
        if (m != RAX) x_mov_rr(x, RAX, m);
        x_f7(x, 4, RCX);   // mul: rdx = lane 0's quotient
        x_mov_rr(x, RAX, RDX);
        x_op_mem(x, true, 0x0FAF, RAX, xm(RSP, F_SCRATCH), 0);   // imul
        x_alu_rr(x, ALU_SUB, RCX, RAX);   // lane 0's remainder
        x_vmovd_xr(x, t1, RCX);
        x_vpbroadcastd_rr(x, t1, t1);
        x_vop_rrr(x, VEX_0F, VEX_66, 0xFE, t1, t1, ids);   // remainders before correcting (below 2^31)
        x_vop_rrr(x, VEX_0F, VEX_66, 0x66, oq, t0, t1);     // d > r: -1
        x_vop_rrr(x, VEX_0F, VEX_66, 0xDF, orr, oq, t0);    // d where r >= d
        x_vop_rrr(x, VEX_0F, VEX_66, 0xFA, orr, t1, orr);
        x_alu_imm(x, ALU_ADD, RDX, 1);
        x_vmovd_xr(x, t0, RDX);
        x_vpbroadcastd_rr(x, t0, t0);
        x_vop_rrr(x, VEX_0F, VEX_66, 0xFE, oq, t0, oq);     // q + 1, less one where r < d
        x_jmp(x, done);
        u32 cs = x_cold_begin(x, done);
        x_place(x, slow);
        x_mov_store64(x, xm(RSP, F_SCRATCH + 32), l0);
        x_mov_rr(x, RCX, dv);
        for (u32 k = 0; k < NL; k++) {
            u32 zero = x_label(x), next = x_label(x);
            x_mov_load64(x, RAX, xm(RSP, F_SCRATCH + 32));
            x_alu_imm(x, ALU_ADD, RAX, (i32)k);
            x_shift_imm(x, SH_SHL, RAX, 32);
            x_shift_imm(x, SH_SHR, RAX, 32);
            x_test_rr(x, RCX, RCX);
            x_jcc(x, CC_E, zero);
            x_alu_rr(x, ALU_XOR, RDX, RDX);
            x_f7(x, 6, RCX);   // div
            x_mov_store32(x, xm(RSP, F_SCRATCH + (i32)(4 * k)), RAX);
            x_mov_store32(x, xm(RSP, F_SCRATCH + 64 + (i32)(4 * k)), RDX);
            x_jmp(x, next);
            x_place(x, zero);   // a / 0 is 0, a % 0 is a
            x_mov_store32(x, xm(RSP, F_SCRATCH + 64 + (i32)(4 * k)), RAX);
            x_alu_rr(x, ALU_XOR, RAX, RAX);
            x_mov_store32(x, xm(RSP, F_SCRATCH + (i32)(4 * k)), RAX);
            x_place(x, next);
        }
        x_vmovdqu_load(x, oq, xm(RSP, F_SCRATCH));
        x_vmovdqu_load(x, orr, xm(RSP, F_SCRATCH + 64));
        x_cold_end(x, cs, done);
        x_place(x, done);
        break;
    }
    case M_DIVU: {
        // Unsigned: a / 0 is 0 and a % 0 is a, as the interpreter.
        u32 zero = x_label(x), done = x_label(x);
        int a = P(i->u[0]), b = P(i->u[1]), d = P(i->d);
        x_mov_rr(x, RAX, a);
        x_test_rr(x, b, b);
        x_jcc(x, CC_E, zero);
        x_alu_rr(x, ALU_XOR, RDX, RDX);
        if (i->w) x_f7(x, 6, b); else { x_op_reg(x, false, 0xF7, 6, b, 0); }
        if (i->sub) x_mov_rr(x, d, RDX); else x_mov_rr(x, d, RAX);
        x_jmp(x, done);
        x_place(x, zero);
        if (i->sub) x_mov_rr(x, d, a); else x_alu_rr(x, ALU_XOR, d, d);
        x_place(x, done);
        break;
    }
    case M_SYM:
        if (i->sub == 1) { x_lea_label(x, P(i->d), native_fn_label(G, (u32)i->imm)); break; }
        if (i->sub == 3 || i->sub == 4) {   // a kernel's SPIR-V words (3) and their count (4): n2_gpu_spirv
            if (G->worker) { ng_addr(G, P(i->d), ng_sym(G, i->sub == 3 ? NSYM_SPIRV_REF : NSYM_SPIRV_COUNT, NULL), i->imm); break; }
            IrFunc *k = G->m->fns[(u32)i->imm];
            if (i->sub == 3) ng_addr(G, P(i->d), ng_sym(G, NSYM_DATA, G->m->data), k->spv_data_at ? (i64)(k->spv_data_at - 1) : 0);
            else {   // (the 10-byte form a worker's placeholder has)
                x_rex(x, true, 0, -1, P(i->d), false);
                x_byte(x, (u8)(0xB8 + (P(i->d) & 7)));
                x_u64(x, k->spv_data_at ? k->spv_count : 0);
            }
            break;
        }
        if (i->sub == 2) {
            Symbol *sym = G->c->syms[i->imm];
            char *name = arena_array(G->arena, char, (u64)sym->name.len + 1);
            memcpy(name, sym->name.ptr, (size_t)sym->name.len);
            ng_addr(G, P(i->d), ng_sym(G, name, NULL), 0);
            ng_record_extern(G, (u32)i->imm);
            break;
        }
        ng_addr(G, P(i->d), ng_sym(G, NSYM_DATA, G->m->data), i->imm);
        break;
    case M_VOP: {
        int d = P(i->d);
        if (i->has_m) {   // the second source from memory (a load folded in)
            XMem m = n2_mem(E, i->m);
            int a = i->aux ? 0 : P(i->u[0]);
            if (i->w) x_vop_wm(x, i->map, i->pp, true, i->opc, d, a, m);
            else x_vop_rrm(x, i->map, i->pp, i->opc, d, a, m);
            if (i->has_imm8) x_byte(x, i->imm8);
            break;
        }
        if (E->fold) {   // the source from its slot
            XMem m = n2_slot(E, E->fold);
            int a = i->aux ? 0 : P(i->u[0]);
            if (i->w) x_vop_wm(x, i->map, i->pp, true, i->opc, d, a, m);
            else x_vop_rrm(x, i->map, i->pp, i->opc, d, a, m);
            if (i->has_imm8) x_byte(x, i->imm8);
            break;
        }
        if (i->aux) {   // one operand: no first source
            if (i->w) x_vop_w(x, i->map, i->pp, true, i->opc, d, 0, P(i->u[0]));
            else x_vop_rrr(x, i->map, i->pp, i->opc, d, 0, P(i->u[0]));
        } else if (i->w) {
            x_vop_w(x, i->map, i->pp, true, i->opc, d, P(i->u[0]), P(i->u[1]));
        } else {
            x_vop_rrr(x, i->map, i->pp, i->opc, d, P(i->u[0]), P(i->u[1]));
        }
        if (i->has_imm8) x_byte(x, i->imm8);
        break;
    }
    case M_VBLEND: x_vblendvps(x, P(i->d), P(i->u[2]), P(i->u[1]), P(i->u[0])); break;
    case M_VCONST: n2_x_vconst(x, P(i->d), i->imm, i->w); break;
    case M_VBCAST: {
        int d = P(i->d);
        if (i->w) { x_vmovq_xr(x, d, P(i->u[0])); x_vpbroadcastq_rr(x, d, d); }
        else { x_vmovd_xr(x, d, P(i->u[0])); x_vpbroadcastd_rr(x, d, d); }
        break;
    }
    case M_VMOV: if (P(i->d) != P(i->u[0])) x_vmov_yy(x, P(i->d), P(i->u[0])); break;
    case M_VLOAD: x_vmovdqu_load(x, P(i->d), n2_mem(E, i->m)); break;
    case M_VSTORE: x_vmovdqu_store(x, n2_mem(E, i->m), P(i->u[0])); break;
    case M_SLOAD: if (i->w) x_movsd_load(x, P(i->d), n2_mem(E, i->m)); else x_movss_load(x, P(i->d), n2_mem(E, i->m)); break;
    case M_SSTORE: if (i->w) x_movsd_store(x, n2_mem(E, i->m), P(i->u[0])); else x_movss_store(x, n2_mem(E, i->m), P(i->u[0])); break;
    case M_VMOVMSK: x_vmovmskps(x, P(i->d), P(i->u[0])); break;
    case M_VTOGP: {
        int d = P(i->d);
        if (i->w) x_movq_r_x(x, d, P(i->u[0]));   // a qword mask is -1 or 0 already
        else { x_vmovd_rx(x, d, P(i->u[0])); if (i->sub) { x_shift_imm(x, SH_SHL, d, 32); x_shift_imm(x, SH_SAR, d, 32); } }
        break;
    }
    case M_ZEXTQ: {   // lanes 4-7 widened to qwords (sign- or zero-)
        int d = P(i->d);
        x_vextracti128(x, d, P(i->u[0]), 1);
        if (i->sub) x_vpmovsxdq(x, d, d); else x_vpmovzxdq(x, d, d);
        break;
    }
    case M_LANEIDS: {   // 0, 1, ..., 7: the bytes in a register, widened (no store and reload through memory)
        int d = P(i->d);
        x_mov_imm64(x, RAX, 0x0706050403020100ull);
        x_vmovq_xr(x, d, RAX);
        x_vop_rrr(x, VEX_0F38, VEX_66, 0x31, d, 0, d);   // vpmovzxbd ymm, xmm
        break;
    }
    case M_U2F: {   // u32 -> f32 correctly rounded: hi * 65536 + lo, each exact
        int d = P(i->d), a = P(i->u[0]), t = P(i->t[0]), c = P(i->t[1]);
        // t = a >> 16 (vpsrld ymm, ymm, imm), d = a & 0xFFFF
        x_vex(x, VEX_0F, VEX_66, false, true, 2, t, -1, a); x_byte(x, 0x72); x_modrm_reg(x, 2, a); x_byte(x, 16);
        x_mov_imm64(x, RAX, 0xFFFF);
        x_vmovd_xr(x, d, RAX);
        x_vpbroadcastd_rr(x, d, d);
        x_vop_rrr(x, VEX_0F, VEX_66, 0xDB, d, d, a);
        x_vcvtdq2ps(x, t, t);
        x_vcvtdq2ps(x, d, d);
        x_mov_imm64(x, RAX, 0x47800000);   // 65536.0f
        x_vmovd_xr(x, c, RAX);
        x_vpbroadcastd_rr(x, c, c);
        x_vps(x, VPS_MUL, t, t, c);
        x_vps(x, VPS_ADD, d, t, d);
        break;
    }
    case M_VCMPWIDE: {
        // a (u32) against a uniform u64 length: in 32 bits, unless the length is 2^32 or more.
        int d = P(i->d), a = P(i->u[0]), len = P(i->u[1]), t = P(i->t[0]);
        bool below = i->sub == IR_LT || i->sub == IR_GE, negate = i->sub == IR_GE || i->sub == IR_LE;
        if (i->l0) {
            // Linear lanes u32(l0 + 0..7): when no wrap and l0 + 7 < len (or <= len), every lane agrees.
            u32 slow = x_label(x), big = x_label(x), done = x_label(x);
            x_op_reg(x, false, 0x89, a, RAX, 0);               // mov eax, l0d (zero-extends to 64-bit)
            x_alu_imm32(x, ALU_CMP, RAX, 0xFFFFFFF8u);
            x_jcc(x, CC_A, slow);
            x_alu_imm(x, ALU_ADD, RAX, 7);
            x_alu_rr(x, ALU_CMP, RAX, len);
            x_jcc(x, below ? CC_AE : CC_A, slow);
            if (i->sub == IR_LT || i->sub == IR_LE) x_vop_rrr(x, VEX_0F, VEX_66, 0x76, d, d, d);
            else x_vop_rrr(x, VEX_0F, VEX_66, 0xEF, d, d, d);
            x_jmp(x, done);
            u32 cs = x_cold_begin(x, done);
            x_place(x, slow);
            x_mov_imm64(x, RAX, 0xFFFFFFFFull);
            x_alu_rr(x, ALU_CMP, len, RAX);
            x_jcc(x, CC_A, big);
            x_mov_imm64(x, RAX, 0x0706050403020100ull);
            x_vmovq_xr(x, t, RAX);
            x_vop_rrr(x, VEX_0F38, VEX_66, 0x31, t, 0, t);       // vpmovzxbd ymm, xmm
            x_vmovd_xr(x, d, a);
            x_vpbroadcastd_rr(x, d, d);
            x_vop_rrr(x, VEX_0F, VEX_66, 0xFE, d, d, t);       // d = u32(l0 + 0..7)
            x_mov_imm64(x, RAX, 0x80000000u);
            x_vmovd_xr(x, t, RAX);
            x_vpbroadcastd_rr(x, t, t);
            x_vop_rrr(x, VEX_0F, VEX_66, 0xEF, d, d, t);       // a ^ sign
            x_mov_rr(x, RAX, len);
            x_alu_imm(x, ALU_XOR, RAX, (i32)0x80000000);
            x_vmovd_xr(x, t, RAX);
            x_vpbroadcastd_rr(x, t, t);                        // len ^ sign
            if (below) x_vop_rrr(x, VEX_0F, VEX_66, 0x66, d, t, d); else x_vop_rrr(x, VEX_0F, VEX_66, 0x66, d, d, t);
            if (negate) { x_vop_rrr(x, VEX_0F, VEX_66, 0x76, t, t, t); x_vop_rrr(x, VEX_0F, VEX_66, 0xEF, d, d, t); }
            x_jmp(x, done);
            x_place(x, big);
            if (i->sub == IR_LT || i->sub == IR_LE) x_vop_rrr(x, VEX_0F, VEX_66, 0x76, d, d, d);
            else x_vop_rrr(x, VEX_0F, VEX_66, 0xEF, d, d, d);
            x_cold_end(x, cs, done);
            x_place(x, done);
            break;
        }
        u32 big = x_label(x), done = x_label(x);
        x_mov_imm64(x, RAX, 0xFFFFFFFFull);
        x_alu_rr(x, ALU_CMP, len, RAX);
        x_jcc(x, CC_A, big);
        x_mov_rr(x, RAX, len);
        x_alu_imm(x, ALU_XOR, RAX, (i32)0x80000000);
        x_vmovd_xr(x, t, RAX);
        x_vpbroadcastd_rr(x, t, t);                       // len ^ sign
        x_mov_imm64(x, RAX, 0x80000000u);
        x_vmovd_xr(x, d, RAX);
        x_vpbroadcastd_rr(x, d, d);
        x_vop_rrr(x, VEX_0F, VEX_66, 0xEF, d, d, a);      // a ^ sign
        if (below) x_vop_rrr(x, VEX_0F, VEX_66, 0x66, d, t, d); else x_vop_rrr(x, VEX_0F, VEX_66, 0x66, d, d, t);
        if (negate) { x_vop_rrr(x, VEX_0F, VEX_66, 0x76, t, t, t); x_vop_rrr(x, VEX_0F, VEX_66, 0xEF, d, d, t); }
        x_jmp(x, done);
        x_place(x, big);
        if (i->sub == IR_LT || i->sub == IR_LE) x_vop_rrr(x, VEX_0F, VEX_66, 0x76, d, d, d);
        else x_vop_rrr(x, VEX_0F, VEX_66, 0xEF, d, d, d);
        x_place(x, done);
        break;
    }
    case M_VUDIV: {
        // vec_udiv32 on allocated registers: d, t0-t3 are this instruction's own.
        int d = P(i->d), a = P(i->u[0]), b = P(i->u[1]);
        int t0 = P(i->t[0]), t1 = P(i->t[1]), t2 = P(i->t[2]), t3 = P(i->t[3]);
        x_mov_imm64(x, RAX, 0x80000000u);
        x_vmovd_xr(x, t2, RAX);
        x_vpbroadcastd_rr(x, t2, t2);
        x_vop_rrr(x, VEX_0F, VEX_66, 0xEF, t0, a, t2);   // a - 2^31 as i32
        x_vop_rrr(x, VEX_0F, VEX_66, 0xEF, t1, b, t2);   // b - 2^31
        x_mov_imm64(x, RAX, 0x41E0000000000000ull);
        x_vmovq_xr(x, t3, RAX);
        x_vpbroadcastq_rr(x, t3, t3);                    // 2^31 as f64
        x_vcvtdq2pd(x, d, t0);
        x_vpd(x, VPD_ADD, d, d, t3);
        x_vcvtdq2pd(x, t2, t1);
        x_vpd(x, VPD_ADD, t2, t2, t3);
        x_vpd(x, VPD_DIV, d, d, t2);
        x_vroundpd(x, d, d, 0x09);
        x_vpd(x, VPD_SUB, d, d, t3);
        x_vcvttpd2dq(x, d, d);                           // lanes 0-3 (xmm)
        x_vextracti128(x, t0, t0, 1);
        x_vcvtdq2pd(x, t0, t0);
        x_vpd(x, VPD_ADD, t0, t0, t3);
        x_vextracti128(x, t1, t1, 1);
        x_vcvtdq2pd(x, t1, t1);
        x_vpd(x, VPD_ADD, t1, t1, t3);
        x_vpd(x, VPD_DIV, t0, t0, t1);
        x_vroundpd(x, t0, t0, 0x09);
        x_vpd(x, VPD_SUB, t0, t0, t3);
        x_vcvttpd2dq(x, t0, t0);
        x_vinserti128(x, d, d, t0, 1);
        x_mov_imm64(x, RAX, 0x80000000u);
        x_vmovd_xr(x, t2, RAX);
        x_vpbroadcastd_rr(x, t2, t2);
        x_vop_rrr(x, VEX_0F, VEX_66, 0xEF, d, d, t2);    // q
        x_vop_rrr(x, VEX_0F, VEX_66, 0xEF, t3, t3, t3);
        x_vop_rrr(x, VEX_0F, VEX_66, 0x76, t3, b, t3);   // b == 0
        x_vop_rrr(x, VEX_0F, VEX_66, 0xDF, d, t3, d);    // q = 0 there
        if (i->sub) {
            x_vop_rrr(x, VEX_0F38, VEX_66, 0x40, t1, d, b);   // q * b
            x_vop_rrr(x, VEX_0F, VEX_66, 0xFA, d, a, t1);     // a - q * b
        }
        break;
    }
    case M_MASKANY: {
        int d = P(i->d);
        int a = P(i->u[0]);
        x_vmovmskps(x, RAX, a);
        if (i->nu > 1) { x_vmovmskps(x, RCX, P(i->u[1])); x_alu_rr(x, ALU_AND, RAX, RCX); }
        if (i->sub == 1) {   // all: every active lane
            if (i->nu > 1) { x_alu_rr(x, ALU_XOR, RAX, RCX); }   // active and false
            else { x_alu_imm(x, ALU_XOR, RAX, 0xFF); }
            x_test_rr(x, RAX, RAX);
            x_setcc(x, CC_E, RAX);
        } else {
            x_test_rr(x, RAX, RAX);
            x_setcc(x, i->sub == 0 ? CC_NE : CC_E, RAX);
        }
        x_movzx8_rr(x, RAX, RAX);
        x_neg(x, RAX);
        x_mov_rr(x, d, RAX);
        break;
    }
    case M_CLOAD: case M_CSTORE: {
        // A contiguous vector access at base + lane0(index) * size: 4-byte
        // elements in one move, 8-byte ones in two (lanes 0-3, 4-7).
        bool load = i->op == M_CLOAD;
        u32 es = i->imm8 == 8 ? 8 : 4;
        int base = P(i->u[0]), idx = P(i->u[1]);
        u32 at = i->w ? 3 : 2;
        int mask = i->aux2 ? P(i->u[at++]) : -1;
        int val = load ? -1 : P(i->u[at]);
        int val_hi = load || es == 4 ? -1 : P(i->u[at + 1]);
        int d = load ? P(i->d) : -1, d_hi = load && es == 8 ? P(i->d2) : -1;
        u32 slow = x_label(x), done = x_label(x), masked = x_label(x);
        u32 cs = UINT32_MAX;
        if (E->fused == i) {   // its bounds check made the fast path: the rest after the function
            done = E->fused_done;
            E->fused = NULL;
            if (x_ends_with_jmp(x, done)) cs = x_cold_begin(x, done);   // else reloads here: kept in line
        } else if (i->pp == 1) {   // every lane in bounds and none wrapped: one compare, an unmasked load
            u32 general = x_label(x);
            x_lea(x, RAX, xm(idx, NL - 1));
            x_alu_rr(x, ALU_CMP, RAX, P(i->u[i->nu - 1]));
            x_jcc(x, CC_AE, general);
            x_vmovdqu_load(x, d, xmis(base, idx, (u8)es, 0));
            x_jmp(x, done);
            cs = x_cold_begin(x, done);   // the rest after the function
            x_place(x, general);
        }
        if (i->l0) x_mov_rr(x, RAX, idx);   // lane 0's index, normalized
        else {
            x_vmovd_rx(x, RAX, idx);
            if (i->w) x_movq_r_x(x, RAX, idx);
            else if (i->sub) { x_shift_imm(x, SH_SHL, RAX, 32); x_shift_imm(x, SH_SAR, RAX, 32); }
        }
        bool wrap = !i->sub && i->aux < 64;
        if (wrap) {
            u64 lim = ((1ull << i->aux) - 1) - (NL - 1);
            if (lim <= 0x7FFFFFFF) x_alu_imm(x, ALU_CMP, RAX, (i32)lim);
            else if (i->aux == 32) x_alu_imm32(x, ALU_CMP, RAX, (u32)lim);   // the index is zero-extended
            else { x_mov_imm64(x, RCX, lim); x_alu_rr(x, ALU_CMP, RAX, RCX); }
            x_jcc(x, CC_A, slow);
        }
        XMem m = xmis(base, RAX, (u8)es, 0), m_hi = xmis(base, RAX, (u8)es, 32);
        if (mask >= 0) {
            x_vmovmskps(x, RCX, mask);
            x_alu_imm(x, ALU_CMP, RCX, 0xFF);
            x_jcc(x, CC_NE, masked);
        }
        if (load) { x_vmovdqu_load(x, d, m); if (es == 8) x_vmovdqu_load(x, d_hi, m_hi); }
        else { x_vmovdqu_store(x, m, val); if (es == 8) x_vmovdqu_store(x, m_hi, val_hi); }
        x_jmp(x, done);
        if (cs == UINT32_MAX) cs = x_cold_begin(x, done);   // partial gangs and the wrapping case, after the function
        x_place(x, masked);
        if (mask >= 0) {
            if (es == 4) {
                if (load) x_vpmaskmov_load(x, false, d, mask, m); else x_vpmaskmov_store(x, false, m, mask, val);
            } else {   // qword masks from the lane mask
                int q0 = P(i->t[0]), q1 = P(i->t[1]);
                x_vpmovsxdq(x, q0, mask);
                x_vextracti128(x, q1, mask, 1);
                x_vpmovsxdq(x, q1, q1);
                if (load) { x_vpmaskmov_load(x, true, d, q0, m); x_vpmaskmov_load(x, true, d_hi, q1, m_hi); }
                else { x_vpmaskmov_store(x, true, m, q0, val); x_vpmaskmov_store(x, true, m_hi, q1, val_hi); }
            }
            x_jmp(x, done);
        }
        x_place(x, slow);
        if (wrap) {
            // Lane by lane: lane 0's index wrapped (it is off), the others are small.
            if (i->l0) x_mov_store64(x, xm(RSP, F_SCRATCH + 128), idx);
            else x_vmovdqu_store(x, xm(RSP, F_SCRATCH), idx);
            if (mask >= 0) x_vmovdqu_store(x, xm(RSP, F_SCRATCH + 32), mask);
            if (!load) { x_vmovdqu_store(x, xm(RSP, F_SCRATCH + 64), val); if (es == 8) x_vmovdqu_store(x, xm(RSP, F_SCRATCH + 96), val_hi); }
            for (u32 k = 0; k < NL; k++) {
                u32 skip = x_label(x);
                XMem lane = xm(RSP, F_SCRATCH + 64 + (i32)(es * k));
                if (mask >= 0) { x_cmp_mem32_imm(x, xm(RSP, F_SCRATCH + 32 + (i32)(4 * k)), 0); x_jcc(x, CC_E, skip); }
                if (i->l0) {   // lane k: lane 0's index + k, wrapped to 32 bits
                    x_mov_load64(x, RAX, xm(RSP, F_SCRATCH + 128));
                    x_alu_imm(x, ALU_ADD, RAX, (i32)k);
                    x_shift_imm(x, SH_SHL, RAX, 32);
                    x_shift_imm(x, SH_SHR, RAX, 32);
                } else {
                    x_mov_load32(x, RAX, xm(RSP, F_SCRATCH + (i32)(4 * k)));
                }
                XMem e = xmis(base, RAX, (u8)es, 0);
                if (es == 8) {
                    if (load) { x_mov_load64(x, RCX, e); x_mov_store64(x, lane, RCX); }
                    else { x_mov_load64(x, RCX, lane); x_mov_store64(x, e, RCX); }
                } else {
                    if (load) { x_mov_load32(x, RCX, e); x_mov_store32(x, lane, RCX); }
                    else { x_mov_load32(x, RCX, lane); x_mov_store32(x, e, RCX); }
                }
                x_place(x, skip);
            }
            if (load) { x_vmovdqu_load(x, d, xm(RSP, F_SCRATCH + 64)); if (es == 8) x_vmovdqu_load(x, d_hi, xm(RSP, F_SCRATCH + 96)); }
        }
        x_cold_end(x, cs, done);
        x_place(x, done);
        break;
    }
    case M_GATHER: {
        // Four lanes at a time with 64-bit indices (exact for every u32).
        int d = P(i->d), base = P(i->u[0]), idx = P(i->u[1]);
        u32 at = i->w ? 3 : 2;
        int idx_hi = i->w ? P(i->u[2]) : -1;
        int mask = i->aux2 ? P(i->u[at]) : -1;
        if (i->imm8 == 8) {   // vpgatherqq: qword elements, qword masks
            int d2 = P(i->d2), t0 = P(i->t[0]), t1 = P(i->t[1]);
            for (u32 h = 0; h < 2; h++) {
                int dst = h ? d2 : d;
                if (i->w) x_vmov_yy(x, t0, h ? idx_hi : idx);
                else {
                    if (h) { x_vextracti128(x, t0, idx, 1); if (i->sub) x_vpmovsxdq(x, t0, t0); else x_vpmovzxdq(x, t0, t0); }
                    else if (i->sub) x_vpmovsxdq(x, t0, idx); else x_vpmovzxdq(x, t0, idx);
                }
                if (mask >= 0) {
                    if (h) { x_vextracti128(x, t1, mask, 1); x_vpmovsxdq(x, t1, t1); }
                    else x_vpmovsxdq(x, t1, mask);
                } else {
                    x_vop_rrr(x, VEX_0F, VEX_66, 0x76, t1, t1, t1);
                }
                x_vop_rrr(x, VEX_0F, VEX_66, 0xEF, dst, dst, dst);
                x_vex(x, VEX_0F38, VEX_66, true, true, dst, t1, t0, base);
                x_byte(x, 0x91);
                x_byte(x, (u8)(0x80 | (dst & 7) << 3 | 4));
                x_byte(x, (u8)(x_scale_bits(8) << 6 | (t0 & 7) << 3 | (base & 7)));
                x_u32(x, 0);
            }
            break;
        }
        int t0 = P(i->t[0]), t1 = P(i->t[1]), t2 = P(i->t[2]);
        u32 slow = x_label(x), done = x_label(x);
        if (!i->w) {
            // One vpgatherdd when every active lane's index is below 2^31 (its indices are signed):
            // always for i32 indices; for u32 when no active lane has the top bit (else 64-bit indices, below).
            if (mask >= 0) x_vmov_yy(x, t1, mask); else x_vop_rrr(x, VEX_0F, VEX_66, 0x76, t1, t1, t1);
            if (!i->sub && i->pp == 3) {   // a slice below 2^31 elements: its checked indices are too
                x_alu_imm(x, ALU_CMP, P(i->u[i->nu - 1]), 0x7FFFFFFE);
                x_jcc(x, CC_A, slow);
            } else if (!i->sub) {
                x_vop_rrr(x, VEX_0F, VEX_66, 0xDB, t0, idx, t1);
                x_vmovmskps(x, RAX, t0);
                x_test_rr(x, RAX, RAX);
                x_jcc(x, CC_NE, slow);
            }
            x_vop_rrr(x, VEX_0F, VEX_66, 0xEF, d, d, d);
            x_vex(x, VEX_0F38, VEX_66, false, true, d, t1, idx, base);   // vpgatherdd d, [base + idx * 4], t1
            x_byte(x, 0x90);
            x_byte(x, (u8)(0x80 | (d & 7) << 3 | 4));
            x_byte(x, (u8)(x_scale_bits(4) << 6 | (idx & 7) << 3 | (base & 7)));
            x_u32(x, 0);
            if (i->sub) break;
            x_jmp(x, done);
            x_place(x, slow);
        }
        // lanes 0-3
        if (i->w) x_vmov_yy(x, t0, idx);
        else if (i->sub) x_vpmovsxdq(x, t0, idx); else x_vpmovzxdq(x, t0, idx);
        if (mask >= 0) x_vmov_yy(x, t1, mask); else x_vop_rrr(x, VEX_0F, VEX_66, 0x76, t1, t1, t1);
        x_vop_rrr(x, VEX_0F, VEX_66, 0xEF, t2, t2, t2);
        x_vpgatherqd(x, t2, t1, base, t0, 4);
        // lanes 4-7
        if (i->w) x_vmov_yy(x, t0, idx_hi);
        else { x_vextracti128(x, t0, idx, 1); if (i->sub) x_vpmovsxdq(x, t0, t0); else x_vpmovzxdq(x, t0, t0); }
        if (mask >= 0) x_vextracti128(x, t1, mask, 1); else x_vop_rrr(x, VEX_0F, VEX_66, 0x76, t1, t1, t1);
        x_vop_rrr(x, VEX_0F, VEX_66, 0xEF, d, d, d);
        x_vpgatherqd(x, d, t1, base, t0, 4);
        x_vinserti128(x, d, t2, d, 1);
        x_place(x, done);
        break;
    }
    case M_SCATTER: {
        int base = P(i->u[0]), idx = P(i->u[1]), val = P(i->u[2]);
        int mask = i->aux2 ? P(i->u[3]) : -1;
        x_vmovdqu_store(x, xm(RSP, F_SCRATCH), idx);
        x_vmovdqu_store(x, xm(RSP, F_SCRATCH + 32), val);
        if (mask >= 0) x_vmovdqu_store(x, xm(RSP, F_SCRATCH + 64), mask);
        for (u32 k = 0; k < NL; k++) {
            u32 skip = x_label(x);
            if (mask >= 0) { x_cmp_mem32_imm(x, xm(RSP, F_SCRATCH + 64 + (i32)(4 * k)), 0); x_jcc(x, CC_E, skip); }
            if (i->sub) x_movsxd_load(x, RAX, xm(RSP, F_SCRATCH + (i32)(4 * k))); else x_mov_load32(x, RAX, xm(RSP, F_SCRATCH + (i32)(4 * k)));
            x_mov_load32(x, RCX, xm(RSP, F_SCRATCH + 32 + (i32)(4 * k)));
            x_mov_store32(x, xmis(base, RAX, 4, 0), RCX);
            x_place(x, skip);
        }
        break;
    }
    case M_BOUNDS_FAST: {
        // The checks that pass without leaving the hot path; else the cold block.
        int len = P(i->u[1]);
        u32 cold = N->b[i->tgt[0]].label, cont = N->b[i->tgt[1]].label;
        if (i->w == 0) {   // a uniform index
            int idx = P(i->u[0]);
            if (i->aux2 == 1) {   // checked when lane 0 is on, as the first backend
                x_vmovmskps(x, RAX, P(i->u[2]));
                x_alu_imm(x, ALU_AND, RAX, 1);
                x_jcc(x, CC_E, cont);
            } else if (i->aux2 == 2) {
                x_test_rr(x, P(i->u[2]), P(i->u[2]));
                x_jcc(x, CC_E, cont);
            }
            x_alu_rr(x, ALU_CMP, idx, len);
            x_jcc(x, CC_AE, cold);
            if (i->tgt[1] != next_block) x_jmp(x, cont);
            break;
        }
        int idx = P(i->u[0]);
        int mask = i->aux2 ? P(i->u[i->w == 2 ? 3 : 2]) : -1;
        MBlock *cb = &N->b[i->tgt[1]];
        u32 c0 = 0;
        while (c0 < cb->n && cb->ins[c0].op == M_NOP) c0++;   // (what value numbering dropped)
        MInst *cl = i->w == 3 && i->imm8 != 64 && i->tgt[1] == next_block && c0 < cb->n ? &cb->ins[c0] : NULL;
        if (cl && cl->op == M_CLOAD && cl->pp == 1 && cl->u[1] == i->u[0] && (u32)cl->imm == i->u[1] &&
            N->phys[cl->u[0]] >= 0 && N->phys[cl->u[1]] >= 0 && N->phys[cl->d] >= 0) {
            // The load right after: lane 0 + NL - 1 below min(length, the index's range) passes
            // both, and the load is unmasked. The exact check returns to the load's general path.
            u32 lv = cl->u[cl->nu - 1];
            x_lea(x, RAX, xm(idx, NL - 1));
            if (N->phys[lv] >= 0) x_alu_rr(x, ALU_CMP, RAX, n2_r(E, lv));
            else if (N->remat[lv]) { x_mov_imm64(x, RCX, (u64)N->remat[lv]->imm); x_alu_rr(x, ALU_CMP, RAX, RCX); }
            else x_op_mem(x, true, 0x3B, RAX, n2_slot(E, lv), 0);   // cmp rax, [its slot]
            x_jcc(x, CC_AE, cold);
            E->fused = cl;
            E->fused_done = x_label(x);
            x_vmovdqu_load(x, n2_r(E, cl->d), xmis(n2_r(E, cl->u[0]), idx, cl->imm8 == 8 ? 8 : 4, 0));
            x_jmp(x, E->fused_done);
            break;
        }
        if (i->w == 3) {   // linear, lane 0's index: lane 0 + NL - 1 below the length, else the exact check
            if (i->imm8 == 64) { x_mov_rr(x, RAX, idx); x_alu_imm(x, ALU_ADD, RAX, NL - 1); x_jcc(x, CC_B, cold); }
            else x_lea(x, RAX, xm(idx, NL - 1));
            x_alu_rr(x, ALU_CMP, RAX, len);
            if (i->tgt[1] == next_block) { x_jcc(x, CC_AE, cold); break; }
            x_jcc(x, CC_B, cont);
            x_jmp(x, cold);
            break;
        }
        (void)mask;
        if (i->aux) {   // contiguous: lane 0's index + NL - 1 below the length
            if (i->w == 2) x_movq_r_x(x, RAX, idx);
            else { x_vmovd_rx(x, RAX, idx); if (i->sub) { x_shift_imm(x, SH_SHL, RAX, 32); x_shift_imm(x, SH_SAR, RAX, 32); } }
            x_alu_imm(x, ALU_ADD, RAX, NL - 1);
            if (i->w == 2) x_jcc(x, CC_B, cold);
            x_alu_rr(x, ALU_CMP, RAX, len);
            x_jcc(x, CC_B, cont);
        }
        if (i->w == 1 && i->pp == 2) {
            // As below, with what depends on the length alone made before (hoisted from loops):
            // len - 1 above 2^31 - 2 (a length of 0 or past 2^31 - 1) takes the exact check.
            // In range: idx <= len - 1 unsigned, max(idx, lim) == lim (no sign-bit constant).
            int t0 = P(i->t[0]), lm1 = P(i->u[i->nu - 2]), lim = P(i->u[i->nu - 1]);
            x_alu_imm(x, ALU_CMP, lm1, 0x7FFFFFFE);
            x_jcc(x, CC_A, cold);
            x_vop_rrr(x, VEX_0F38, VEX_66, 0x3F, t0, idx, lim);   // vpmaxud
            x_vop_rrr(x, VEX_0F, VEX_66, 0x76, t0, t0, lim);      // vpcmpeqd: in range
            if (mask >= 0) {
                x_vop_rrr(x, VEX_0F, VEX_66, 0xDF, t0, t0, mask);  // vpandn: active and out of range
                x_vmovmskps(x, RAX, t0);
                x_test_rr(x, RAX, RAX);
                x_jcc(x, CC_NE, cold);
            } else {
                x_vmovmskps(x, RAX, t0);
                x_alu_imm(x, ALU_CMP, RAX, 0xFF);
                x_jcc(x, CC_NE, cold);
            }
            if (i->tgt[1] != next_block) x_jmp(x, cont);
            break;
        }
        if (i->w == 1) {
            // Every active lane at once: unsigned idx > len - 1 (lengths below 2^31).
            int t0 = P(i->t[0]), t1 = P(i->t[1]);
            x_mov_imm64(x, RAX, 0x7FFFFFFF);
            x_alu_rr(x, ALU_CMP, len, RAX);
            x_jcc(x, CC_A, cold);
            x_test_rr(x, len, len);
            x_jcc(x, CC_E, cold);
            x_mov_rr(x, RAX, len);
            x_alu_imm(x, ALU_SUB, RAX, 1);
            x_alu_imm(x, ALU_XOR, RAX, (i32)0x80000000);
            x_vmovd_xr(x, t1, RAX);
            x_vpbroadcastd_rr(x, t1, t1);
            x_mov_imm64(x, RAX, 0x80000000u);
            x_vmovd_xr(x, t0, RAX);
            x_vpbroadcastd_rr(x, t0, t0);
            x_vop_rrr(x, VEX_0F, VEX_66, 0xEF, t0, t0, idx);
            x_vop_rrr(x, VEX_0F, VEX_66, 0x66, t0, t0, t1);   // idx > len - 1
            if (mask >= 0) x_vop_rrr(x, VEX_0F, VEX_66, 0xDB, t0, t0, mask);
            x_vmovmskps(x, RAX, t0);
            x_test_rr(x, RAX, RAX);
            x_jcc(x, CC_NE, cold);
            if (i->tgt[1] != next_block) x_jmp(x, cont);
            break;
        }
        x_jmp(x, cold);
        break;
    }
    case M_BOUNDS: {
        // Cold: find the first lane out of range and report it (or go back, when
        // the fast check was only conservative).
        int len = P(i->u[1]);
        u32 node = i->node;
        if (i->w == 0) {
            x_mov_rr(x, RAX, P(i->u[0]));
            x_mov_rr(x, RCX, len);
            n2_fail_bounds_lane(G, RAX, RCX, node, 0);
            break;
        }
        int idx = P(i->u[0]);
        int idx_hi = i->w == 2 ? P(i->u[2]) : -1;
        int mask = i->aux2 ? P(i->u[i->w == 2 ? 3 : 2]) : -1;
        if (i->w == 3) {   // lane k's index: lane 0's + k, wrapped to the index type
            if (mask >= 0) x_vmovdqu_store(x, xm(RSP, F_SCRATCH + 64), mask);
            for (u32 k = 0; k < NL; k++) {
                u32 ok = x_label(x);
                if (mask >= 0) { x_cmp_mem32_imm(x, xm(RSP, F_SCRATCH + 64 + (i32)(4 * k)), 0); x_jcc(x, CC_E, ok); }
                x_mov_rr(x, RAX, idx);
                x_alu_imm(x, ALU_ADD, RAX, (i32)k);
                if (i->imm8 < 64) {
                    x_shift_imm(x, SH_SHL, RAX, (u8)(64 - i->imm8));
                    x_shift_imm(x, i->sub ? SH_SAR : SH_SHR, RAX, (u8)(64 - i->imm8));
                }
                x_alu_rr(x, ALU_CMP, RAX, len);
                x_jcc(x, CC_B, ok);
                x_mov_rr(x, RCX, len);
                n2_fail_bounds_lane(G, RAX, RCX, node, k);
                x_place(x, ok);
            }
            break;
        }
        x_vmovdqu_store(x, xm(RSP, F_SCRATCH), idx);
        if (idx_hi >= 0) x_vmovdqu_store(x, xm(RSP, F_SCRATCH + 32), idx_hi);
        if (mask >= 0) x_vmovdqu_store(x, xm(RSP, F_SCRATCH + 64), mask);
        for (u32 k = 0; k < NL; k++) {
            u32 ok = x_label(x);
            if (mask >= 0) { x_cmp_mem32_imm(x, xm(RSP, F_SCRATCH + 64 + (i32)(4 * k)), 0); x_jcc(x, CC_E, ok); }
            if (i->w == 2) x_mov_load64(x, RAX, xm(RSP, F_SCRATCH + (i32)(8 * k)));
            else if (i->sub) x_movsxd_load(x, RAX, xm(RSP, F_SCRATCH + (i32)(4 * k)));
            else x_mov_load32(x, RAX, xm(RSP, F_SCRATCH + (i32)(4 * k)));
            x_alu_rr(x, ALU_CMP, RAX, len);
            x_jcc(x, CC_B, ok);
            x_mov_rr(x, RCX, len);
            n2_fail_bounds_lane(G, RAX, RCX, node, k);
            x_place(x, ok);
        }
        break;
    }
    case M_FMA: {
        // d = +-u0 * u1 +- u2, rounded once (FMA3): 231 when d is the addend, 213 when it is a
        // factor, else the addend copied in first (d is none of the operands then).
        // sub: scalar (ss/sd), else packed (ps/pd); w: f64; aux: 0 fmadd, 1 fmsub, 2 fnmadd, 3 fnmsub.
        int d = P(i->d);
        u8 o132 = (u8)((0x98 + 2 * i->aux) | (i->sub ? 1 : 0));
        u8 o213 = (u8)((0xA8 + 2 * i->aux) | (i->sub ? 1 : 0));
        u8 o231 = (u8)((0xB8 + 2 * i->aux) | (i->sub ? 1 : 0));
        if (i->has_m) {
            XMem m = n2_mem(E, i->m);
            int a = P(i->u[0]), b = P(i->u[1]);
            if (i->pp == 1) {   // d = +-a * [m] +- b  (b is addend)
                if (d == b) x_vop_wm(x, VEX_0F38, VEX_66, i->w, o231, d, a, m);
                else if (d == a) x_vop_wm(x, VEX_0F38, VEX_66, i->w, o132, d, b, m);
                else { x_vop_rrr(x, VEX_0F, VEX_NP, 0x28, d, 0, b); x_vop_wm(x, VEX_0F38, VEX_66, i->w, o231, d, a, m); }
            } else {            // pp == 2: d = +-a * b +- [m]
                if (d == a) x_vop_wm(x, VEX_0F38, VEX_66, i->w, o213, d, b, m);
                else if (d == b) x_vop_wm(x, VEX_0F38, VEX_66, i->w, o213, d, a, m);
                else { x_vop_rrr(x, VEX_0F, VEX_NP, 0x28, d, 0, a); x_vop_wm(x, VEX_0F38, VEX_66, i->w, o213, d, b, m); }
            }
            break;
        }
        if (E->fold) {
            XMem m = n2_slot(E, E->fold);
            if (E->fold == i->u[1]) x_vop_wm(x, VEX_0F38, VEX_66, i->w, o231, d, P(i->u[0]), m);
            else x_vop_wm(x, VEX_0F38, VEX_66, i->w, o213, d, d == P(i->u[0]) ? P(i->u[1]) : P(i->u[0]), m);
            break;
        }
        int a = P(i->u[0]), b = P(i->u[1]), c = P(i->u[2]);
        if (d == c) x_vop_w(x, VEX_0F38, VEX_66, i->w, o231, d, a, b);
        else if (d == a) x_vop_w(x, VEX_0F38, VEX_66, i->w, o213, d, b, c);
        else if (d == b) x_vop_w(x, VEX_0F38, VEX_66, i->w, o213, d, a, c);
        else {
            x_vop_rrr(x, VEX_0F, VEX_NP, 0x28, d, 0, c);   // vmovaps
            x_vop_w(x, VEX_0F38, VEX_66, i->w, o231, d, a, b);
        }
        break;
    }
    case M_VMINMAX: {   // t = (b < a ? b : a); where a is NaN, b
        int d = P(i->d), a = P(i->u[0]), b = P(i->u[1]), t = P(i->t[0]);
        if (i->w) {   // f64: vminpd / vmaxpd, vcmppd, vblendvpd
            x_vop_rrr(x, VEX_0F, VEX_66, i->sub ? 0x5F : 0x5D, t, b, a);
            x_vop_rrr(x, VEX_0F, VEX_66, 0xC2, d, a, a); x_byte(x, 0x03);
            x_vex(x, VEX_0F3A, VEX_66, false, true, d, t, -1, b); x_byte(x, 0x4B); x_modrm_reg(x, d, b); x_byte(x, (u8)(d << 4));
            break;
        }
        x_vps(x, i->sub ? VPS_MAX : VPS_MIN, t, b, a);
        x_vcmpps(x, d, a, a, 0x03);   // a is NaN
        x_vblendvps(x, d, t, b, d);
        break;
    }
    case M_AOS: {
        if (i->pp == 1) { n2_x_quad(E, i); break; }   // contiguous f32x4 and the like
        if (i->pp == 3) { n2_x_aos_tr(E, i, UINT32_MAX); break; }
        if (i->pp == 2) {   // contiguous elements of 2..8 4-byte fields: transposed; else (cold) lane by lane
            u32 slow = x_label(x), done = x_label(x);
            n2_x_aos_tr(E, i, slow);
            x_jmp(x, done);
            u32 cs = x_cold_begin(x, done);
            x_place(x, slow);
            n2_x_aos_lanes(E, i);
            x_cold_end(x, cs, done);
            x_place(x, done);
            break;
        }
        n2_x_aos_lanes(E, i);
        break;
    }
    case M_ATOMIC: {
        // Each lane that is on, in lane order: rcx its address, r10 its value
        // (cas: rax the expected value, r10 the desired one); the old value
        // from rax to the scratch area. min, max, and, or, xor: a lock cmpxchg loop.
        bool w = i->w;
        u32 es = w ? 8 : 4;
        x_mov_load32(x, R11, xm(RSP, F_SCRATCH + 256));
        for (u32 k = 0; k < NL; k++) {
            u32 skip = x_label(x);
            x_bt_imm(x, R11, (u8)k);
            x_jcc(x, CC_AE, skip);
            x_mov_load64(x, RCX, xm(RSP, F_SCRATCH + (i32)(8 * k)));
            XMem val = xm(RSP, F_SCRATCH + 64 + (i32)(es * k)), val2 = xm(RSP, F_SCRATCH + 128 + (i32)(es * k));
            XMem at = xm(RCX, 0);
            if (w) x_mov_load64(x, R10, val); else x_mov_load32(x, R10, val);
            switch (i->sub) {
            case ATOM_ADD:
                x_mov_rr(x, RAX, R10);
                x_byte(x, 0xF0);
                x_op_mem(x, w, 0x0FC1, RAX, at, 0);   // lock xadd [rcx], rax
                break;
            case ATOM_EXCHANGE:
                x_mov_rr(x, RAX, R10);
                x_op_mem(x, w, 0x87, RAX, at, 0);     // xchg [rcx], rax (locked)
                break;
            case ATOM_CAS:
                x_mov_rr(x, RAX, R10);
                if (w) x_mov_load64(x, R10, val2); else x_mov_load32(x, R10, val2);
                x_byte(x, 0xF0);
                x_op_mem(x, w, 0x0FB1, R10, at, 0);   // lock cmpxchg [rcx], r10
                break;
            default: {
                u32 again = x_label(x);
                if (w) x_mov_load64(x, RAX, at); else x_mov_load32(x, RAX, at);
                x_place(x, again);
                x_mov_rr(x, RDX, RAX);
                if (i->sub == ATOM_AND) x_alu_rr(x, ALU_AND, RDX, R10);
                else if (i->sub == ATOM_OR) x_alu_rr(x, ALU_OR, RDX, R10);
                else if (i->sub == ATOM_XOR) x_alu_rr(x, ALU_XOR, RDX, R10);
                else {
                    x_op_reg(x, w, 0x39, R10, RDX, 0);   // cmp rdx, r10 (the operation's width)
                    int cc = i->sub == ATOM_MIN ? (i->aux ? CC_G : CC_A) : (i->aux ? CC_L : CC_B);
                    x_cmov(x, cc, RDX, R10);
                }
                x_byte(x, 0xF0);
                x_op_mem(x, w, 0x0FB1, RDX, at, 0);   // lock cmpxchg [rcx], rdx
                x_jcc(x, CC_NE, again);
                break;
            }
            }
            if (w) x_mov_store64(x, xm(RSP, F_SCRATCH + 192 + (i32)(es * k)), RAX);
            else x_mov_store32(x, xm(RSP, F_SCRATCH + 192 + (i32)(es * k)), RAX);
            x_place(x, skip);
        }
        break;
    }
    case M_MATHCALL: {
        u32 es = i->w ? 8 : 4;
        for (u32 k = 0; k < i->aux; k++) {
            for (u32 j = 0; j < i->aux2; j++) {
                XMem m = xm(RSP, F_SCRATCH + 64 * (i32)j + (i32)(es * k));
                if (i->w) x_movsd_load(x, (int)j, m); else x_movss_load(x, (int)j, m);
            }
            call_c(G, (const void *)(uintptr_t)i->imm);
            XMem r = xm(RSP, F_SCRATCH + 192 + (i32)(es * k));
            if (i->w) x_movsd_store(x, r, 0); else x_movss_store(x, r, 0);
        }
        break;
    }
    case M_SHIFTV: {
        int d = P(i->d);
        u32 big = x_label(x), done = x_label(x);
        x_mov_rr(x, RCX, P(i->u[1]));
        x_mov_rr(x, d, P(i->u[0]));
        x_alu_imm(x, ALU_CMP, RCX, i->imm8);
        x_jcc(x, CC_AE, big);
        x_shift_cl(x, i->sub, d);
        x_jmp(x, done);
        x_place(x, big);
        if (i->sub == SH_SAR) x_shift_imm(x, SH_SAR, d, 63); else x_alu_rr(x, ALU_XOR, d, d);
        x_place(x, done);
        break;
    }
    case M_U64F: {   // u64 -> f64 correctly rounded: halved (keeping the low bit) when the top bit is set
        int d = P(i->d);
        u32 big = x_label(x), done = x_label(x);
        x_vop_rrr(x, VEX_0F, VEX_NP, VPS_XOR, d, d, d);
        x_mov_rr(x, RAX, P(i->u[0]));
        x_test_rr(x, RAX, RAX);
        x_jcc(x, CC_S, big);
        x_cvtsi2s(x, true, d, RAX);
        x_jmp(x, done);
        x_place(x, big);
        x_mov_rr(x, RCX, RAX);
        x_shift_imm(x, SH_SHR, RAX, 1);
        x_alu_imm(x, ALU_AND, RCX, 1);
        x_alu_rr(x, ALU_OR, RAX, RCX);
        x_cvtsi2s(x, true, d, RAX);
        x_vop_rrr(x, VEX_0F, VEX_F2, 0x58, d, d, d);
        x_place(x, done);
        break;
    }
    case M_BITCNT: {   // popcount, clz, ctz of the low `bits`
        u32 bits = i->imm8;
        x_mov_rr(x, RAX, P(i->u[0]));
        if (bits < 64) { x_mov_imm64(x, RCX, (1ull << bits) - 1); x_alu_rr(x, ALU_AND, RAX, RCX); }
        if (i->sub == 0) x_popcnt(x, RAX, RAX);
        else if (i->sub == 1) { x_lzcnt(x, RAX, RAX); x_alu_imm(x, ALU_SUB, RAX, (i32)(64 - bits)); }
        else { x_tzcnt(x, RAX, RAX); x_mov_imm64(x, RCX, bits); x_alu_rr(x, ALU_CMP, RAX, RCX); x_cmov(x, CC_A, RAX, RCX); }
        x_mov_rr(x, P(i->d), RAX);
        break;
    }
    case M_F2I64: n2_x_f2i64(x, P(i->d), P(i->u[0]), P(i->t[0]), i->sub != 0); break;
    case M_F2I64V: {   // eight lanes: f64s at F_SCRATCH, the integers to F_SCRATCH + 64
        int t0 = P(i->t[0]), t1 = P(i->t[1]);
        for (u32 k = 0; k < NL; k++) {
            x_movsd_load(x, t0, xm(RSP, F_SCRATCH + (i32)(8 * k)));
            n2_x_f2i64(x, RDX, t0, t1, i->sub != 0);
            x_mov_store64(x, xm(RSP, F_SCRATCH + 64 + (i32)(8 * k)), RDX);
        }
        break;
    }
    case M_ILANES: {
        u32 bits = i->imm8;
        bool sg = i->w != 0;
        for (u32 k = 0; k < NL; k++) {
            u32 zero = x_label(x), neg1 = x_label(x), done = x_label(x);
            x_mov_load64(x, RAX, xm(RSP, F_SCRATCH + (i32)(8 * k)));
            if (i->aux2 >= 2) x_mov_load64(x, RCX, xm(RSP, F_SCRATCH + 64 + (i32)(8 * k)));
            switch (i->sub) {
            case IL_POPCNT: case IL_CLZ: case IL_CTZ:
                if (bits < 64) { x_mov_imm64(x, RCX, (1ull << bits) - 1); x_alu_rr(x, ALU_AND, RAX, RCX); }
                if (i->sub == IL_POPCNT) x_popcnt(x, RAX, RAX);
                else if (i->sub == IL_CLZ) { x_lzcnt(x, RAX, RAX); x_alu_imm(x, ALU_SUB, RAX, (i32)(64 - bits)); }
                else { x_tzcnt(x, RAX, RAX); x_mov_imm64(x, RCX, bits); x_alu_rr(x, ALU_CMP, RAX, RCX); x_cmov(x, CC_A, RAX, RCX); }
                break;
            case IL_DIVU: case IL_REMU:   // a / 0 is 0, a % 0 is a
                x_test_rr(x, RCX, RCX);
                x_jcc(x, CC_E, zero);
                x_alu_rr(x, ALU_XOR, RDX, RDX);
                x_f7(x, 6, RCX);
                if (i->sub == IL_REMU) x_mov_rr(x, RAX, RDX);
                x_jmp(x, done);
                x_place(x, zero);
                if (i->sub == IL_DIVU) x_alu_rr(x, ALU_XOR, RAX, RAX);
                break;
            case IL_DIVS: case IL_REMS:   // and a / -1 is -a, a % -1 is 0
                x_test_rr(x, RCX, RCX);
                x_jcc(x, CC_E, zero);
                x_alu_imm(x, ALU_CMP, RCX, -1);
                x_jcc(x, CC_E, neg1);
                x_cqo(x);
                x_f7(x, 7, RCX);
                if (i->sub == IL_REMS) x_mov_rr(x, RAX, RDX);
                x_jmp(x, done);
                x_place(x, neg1);
                if (i->sub == IL_REMS) x_alu_rr(x, ALU_XOR, RAX, RAX); else x_neg(x, RAX);
                x_jmp(x, done);
                x_place(x, zero);
                if (i->sub == IL_DIVS) x_alu_rr(x, ALU_XOR, RAX, RAX);
                break;
            case IL_BITOP:
                if (i->aux2 >= 2) x_mov_rr(x, RDX, RCX); else x_alu_rr(x, ALU_XOR, RDX, RDX);
                x_mov_rr(x, RCX, RAX);
                x_mov_imm64(x, R8, i->aux);
                call_c(G, (const void *)nh_bitop);
                break;
            case IL_MIN: case IL_MAX:
                x_alu_rr(x, ALU_CMP, RCX, RAX);
                x_cmov(x, i->sub == IL_MIN ? (sg ? CC_L : CC_B) : (sg ? CC_G : CC_A), RAX, RCX);
                break;
            case IL_ABS:
                if (sg) { x_mov_rr(x, RCX, RAX); x_neg(x, RCX); x_test_rr(x, RAX, RAX); x_cmov(x, CC_S, RAX, RCX); }
                break;
            case IL_SATC: {
                const N2Sat *st = (const N2Sat *)(uintptr_t)i->imm;
                if (st->tsg && !st->ssg) { x_mov_imm64(x, RCX, st->hi); x_alu_rr(x, ALU_CMP, RAX, RCX); x_cmov(x, CC_A, RAX, RCX); }
                else if (st->tsg) {
                    x_mov_imm64(x, RCX, (u64)st->lo); x_alu_rr(x, ALU_CMP, RAX, RCX); x_cmov(x, CC_L, RAX, RCX);
                    x_mov_imm64(x, RCX, st->hi); x_alu_rr(x, ALU_CMP, RAX, RCX); x_cmov(x, CC_G, RAX, RCX);
                } else {
                    if (st->ssg) { x_alu_rr(x, ALU_XOR, RCX, RCX); x_test_rr(x, RAX, RAX); x_cmov(x, CC_S, RAX, RCX); }
                    if (st->tbits < 64) { x_mov_imm64(x, RCX, st->hi); x_alu_rr(x, ALU_CMP, RAX, RCX); x_cmov(x, CC_A, RAX, RCX); }
                }
                break;
            }
            case IL_I2F: {   // to f64 (u64 correctly rounded), its bits back in rax
                u32 big = x_label(x);
                x_vop_rrr(x, VEX_0F, VEX_NP, VPS_XOR, 15, 15, 15);
                if (!sg) { x_test_rr(x, RAX, RAX); x_jcc(x, CC_S, big); }
                x_cvtsi2s(x, true, 15, RAX);
                if (!sg) {
                    u32 out = x_label(x);
                    x_jmp(x, out);
                    x_place(x, big);
                    x_mov_rr(x, RCX, RAX);
                    x_shift_imm(x, SH_SHR, RAX, 1);
                    x_alu_imm(x, ALU_AND, RCX, 1);
                    x_alu_rr(x, ALU_OR, RAX, RCX);
                    x_cvtsi2s(x, true, 15, RAX);
                    x_vop_rrr(x, VEX_0F, VEX_F2, 0x58, 15, 15, 15);
                    x_place(x, out);
                }
                x_movq_r_x(x, RAX, 15);
                break;
            }
            case IL_CLAMP:   // min(max(x, lo), hi), as the interpreter's x < lo ? lo : x > hi ? hi : x
                x_mov_load64(x, RDX, xm(RSP, F_SCRATCH + 128 + (i32)(8 * k)));
                x_alu_rr(x, ALU_CMP, RAX, RCX); x_cmov(x, sg ? CC_L : CC_B, RAX, RCX);
                x_alu_rr(x, ALU_CMP, RAX, RDX); x_cmov(x, sg ? CC_G : CC_A, RAX, RDX);
                break;
            }
            x_place(x, done);
            x_mov_store64(x, xm(RSP, F_SCRATCH + 192 + (i32)(8 * k)), RAX);
        }
        break;
    }
    case M_PREFIX: {   // lanes at F_SCRATCH (+ 32: the upper half), mask at + 64, sums to + 128
        u32 es = i->w ? 8 : 4;
        int t = P(i->t[0]);
        if (i->sub) x_vop_rrr(x, VEX_0F, VEX_NP, VPS_XOR, t, t, t); else x_alu_rr(x, ALU_XOR, RAX, RAX);
        for (u32 k = 0; k < NL; k++) {
            XMem o = xm(RSP, F_SCRATCH + 128 + (i32)(es * k)), a = xm(RSP, F_SCRATCH + (i32)(es * k));
            if (i->sub) { if (i->w) x_movsd_store(x, o, t); else x_movss_store(x, o, t); }
            else if (i->w) x_mov_store64(x, o, RAX); else x_mov_store32(x, o, RAX);
            u32 skip = x_label(x);
            if (i->aux2) { x_cmp_mem32_imm(x, xm(RSP, F_SCRATCH + 64 + (i32)(4 * k)), 0); x_jcc(x, CC_E, skip); }
            if (i->sub) x_vop_rrm(x, VEX_0F, i->w ? VEX_F2 : VEX_F3, 0x58, t, t, a);   // vaddss / vaddsd
            else if (i->w) { x_mov_load64(x, RCX, a); x_alu_rr(x, ALU_ADD, RAX, RCX); }
            else { x_mov_load32(x, RCX, a); x_alu_rr(x, ALU_ADD, RAX, RCX); }
            x_place(x, skip);
        }
        break;
    }
    case M_BARRIER: call_c(G, (const void *)gang_yield); break;
    case M_TEX: {
        const N2Tex *t = (const N2Tex *)(uintptr_t)i->imm;
        i32 T = (i32)N->tex_area, S = T + 448;
        for (u32 k = 0; k < t->lanes; k++) {
            u32 skip = x_label(x);
            if (t->masked) { x_cmp_mem32_imm(x, xm(RSP, T + 384 + (i32)(4 * k)), 0); x_jcc(x, CC_E, skip); }
            x_alu_rr(x, ALU_XOR, RAX, RAX);
            for (i32 o = 0; o < 64; o += 8) x_mov_store64(x, xm(RSP, S + o), RAX);
            for (u32 dd = 0; dd < t->ncoord; dd++) {
                if (t->kind >= 2) { x_mov_load32(x, RAX, xm(RSP, T + 64 + (i32)(32 * dd + 4 * k))); x_mov_store32(x, xm(RSP, S + (i32)(4 * dd)), RAX); }
                else { x_mov_load64(x, RAX, xm(RSP, T + 64 + (i32)(64 * dd + 8 * k))); x_mov_store64(x, xm(RSP, S + (i32)(8 * dd)), RAX); }
            }
            if (t->kind == 1) {   // the texel, in its memory layout
                for (u32 j = 0; j < t->nleaf; j++) {
                    XMem dst = xm(RSP, S + 32 + t->off[j]);
                    x_mov_load32(x, RAX, xm(RSP, T + 256 + (i32)(32 * j + 4 * k)));
                    if (t->size[j] == 1) x_mov_store8(x, dst, RAX); else if (t->size[j] == 2) x_mov_store16(x, dst, RAX); else x_mov_store32(x, dst, RAX);
                }
            }
            x_mov_load32(x, RCX, xm(RSP, T + (i32)(4 * k)));
            if (t->kind == 3) {   // the reference or component, and which builtin
                x_mov_load32(x, RAX, xm(RSP, T + 160 + (i32)(4 * k)));
                x_mov_store32(x, xm(RSP, S + 12), RAX);
                x_mov_imm64(x, RAX, t->builtin);
                x_mov_store32(x, xm(RSP, S + 16), RAX);
                x_mov_load32(x, RCX, xm(RSP, T + (i32)(4 * k)));
            }
            if (t->kind >= 2) {
                x_mov_load32(x, RDX, xm(RSP, T + 32 + (i32)(4 * k)));
                x_lea(x, R8, xm(RSP, S));
                x_lea(x, R9, xm(RSP, S + 32));
                call_c(G, t->kind == 3 ? (const void *)nh_tex_sample_ext : (const void *)nh_tex_sample);
            } else {
                x_lea(x, RDX, xm(RSP, S));
                x_lea(x, R8, xm(RSP, S + 32));
                call_c(G, t->kind == 0 ? (const void *)nh_tex_load : (const void *)nh_tex_store);
            }
            if (t->kind != 1) {   // the texel back, leaf by leaf
                for (u32 j = 0; j < t->nleaf; j++) {
                    XMem src = xm(RSP, S + 32 + t->off[j]);
                    if (t->fl[j] || t->size[j] == 4) x_mov_load32(x, RAX, src);
                    else if (t->size[j] == 2) { if (t->sg[j]) x_movsx16_load(x, RAX, src); else x_movzx16_load(x, RAX, src); }
                    else { if (t->sg[j]) x_movsx8_load(x, RAX, src); else x_movzx8_load(x, RAX, src); }
                    x_mov_store32(x, xm(RSP, T + 256 + (i32)(32 * j + 4 * k)), RAX);
                }
            }
            x_place(x, skip);
        }
        break;
    }
    case M_DYN: {
        u32 area = (u32)i->imm, spot = (u32)((u64)i->imm >> 32), esz = i->aux2;
        u32 skip = x_label(x), done = x_label(x);
        x_mov_rr(x, RAX, P(i->u[0]));
        x_mov_imm64(x, RCX, i->aux);
        x_alu_rr(x, ALU_CMP, RAX, RCX);
        x_jcc(x, CC_AE, skip);   // negative indices too (unsigned)
        x_mov_imm64(x, RCX, esz);
        x_imul_rr(x, RAX, RCX);
        for (u32 o = 0; o < esz; o += 4) {
            XMem e = xmis(RSP, RAX, 1, (i32)(area + o)), t = xm(RSP, (i32)(spot + o));
            if (i->sub) { x_mov_load32(x, RCX, t); x_mov_store32(x, e, RCX); }
            else { x_mov_load32(x, RCX, e); x_mov_store32(x, t, RCX); }
        }
        x_jmp(x, done);
        x_place(x, skip);
        if (!i->sub) {
            x_alu_rr(x, ALU_XOR, RCX, RCX);
            for (u32 o = 0; o < esz; o += 4) x_mov_store32(x, xm(RSP, (i32)(spot + o)), RCX);
        }
        x_place(x, done);
        break;
    }
    case M_DISPATCH: {
        IrFunc *k = G->m->fns[i->aux];
        enum { D = F_SCRATCH };
        x_lea_label(x, RAX, native_fn_label(G, i->aux));
        x_mov_store64(x, xm(RSP, D + (i32)offsetof(LaneDispatch, fn)), RAX);
        x_lea(x, RAX, xm(RSP, (i32)N->call_area));
        x_mov_store64(x, xm(RSP, D + (i32)offsetof(LaneDispatch, args)), RAX);
        for (u32 d = 0; d < 3; d++) {
            x_mov_imm64(x, RAX, k->group[d] ? k->group[d] : 1);
            x_mov_store32(x, xm(RSP, D + (i32)offsetof(LaneDispatch, group) + (i32)(4 * d)), RAX);
        }
        x_mov_imm64(x, RAX, k->shared_size);
        x_mov_store32(x, xm(RSP, D + (i32)offsetof(LaneDispatch, shared_size)), RAX);
        x_mov_imm64(x, RAX, kernel_uses_barrier(k));
        x_mov_store32(x, xm(RSP, D + (i32)offsetof(LaneDispatch, barrier)), RAX);
        // The pool: cpu.dispatch's first argument points to a cpu.Pool, whose handle comes first.
        if (i->nu) { x_mov_rr(x, RAX, P(i->u[0])); x_mov_load64(x, RAX, xm(RAX, 0)); }
        else x_alu_rr(x, ALU_XOR, RAX, RAX);
        x_mov_store64(x, xm(RSP, D + (i32)offsetof(LaneDispatch, pool)), RAX);
        x_mov_load64(x, RCX, xm(RSP, F_CTX));
        x_lea(x, RDX, xm(RSP, D));
        ng_addr(G, RAX, ng_sym(G, "lane_dispatch", NULL), 0);
        x_vzeroupper(x);
        x_call_reg(x, RAX);
        ctx_reg(G, R10);   // a failed kernel fails the caller
        x_cmp_mem32_imm(x, xm(R10, CTX_OFF(failed)), 0);
        x_jcc(x, CC_NE, G->exit_label);
        break;
    }
    case M_DIVS: {
        // Signed, as the interpreter: a / 0 is 0, a % 0 is a, a / -1 is -a (MIN stays MIN), a % -1 is 0.
        u32 zero = x_label(x), neg1 = x_label(x), done = x_label(x);
        int d = P(i->d);
        x_mov_rr(x, RCX, P(i->u[1]));
        x_mov_rr(x, RAX, P(i->u[0]));
        x_test_rr(x, RCX, RCX);
        x_jcc(x, CC_E, zero);
        x_alu_imm(x, ALU_CMP, RCX, -1);
        x_jcc(x, CC_E, neg1);
        x_cqo(x);
        x_f7(x, 7, RCX);   // idiv
        x_mov_rr(x, d, i->sub ? RDX : RAX);
        x_jmp(x, done);
        x_place(x, neg1);
        if (i->sub) x_alu_rr(x, ALU_XOR, d, d); else { x_neg(x, RAX); x_mov_rr(x, d, RAX); }
        x_jmp(x, done);
        x_place(x, zero);
        if (i->sub) x_mov_rr(x, d, RAX); else x_alu_rr(x, ALU_XOR, d, d);
        x_place(x, done);
        break;
    }
    case M_CVTT2SI: {   // cvttsd2si r64, xmm
        x_cvtts2si(x, true, P(i->d), P(i->u[0]));
        break;
    }
    case M_BITS: {
        int d = P(i->d), t0 = P(i->t[0]), t1 = P(i->t[1]);
        u32 big = x_label(x), done = x_label(x);
        x_mov_rr(x, RCX, P(i->u[1]));
        if (!i->sub) x_mov_rr(x, t0, P(i->u[2]));
        x_mov_rr(x, d, P(i->u[0]));
        if (i->aux < 64) { x_mov_imm64(x, t1, (1ull << i->aux) - 1); x_alu_rr(x, ALU_AND, d, t1); }
        x_alu_imm(x, ALU_CMP, RCX, 64);
        x_jcc(x, CC_AE, big);
        x_mov_imm64(x, t1, (u64)i->imm);
        if (i->sub) {
            x_shift_cl(x, SH_SHR, d);
            x_alu_rr(x, ALU_AND, d, t1);
        } else {
            x_alu_rr(x, ALU_AND, t0, t1);
            x_shift_cl(x, SH_SHL, t0);
            x_shift_cl(x, SH_SHL, t1);
            x_not(x, t1);
            x_alu_rr(x, ALU_AND, d, t1);
            x_alu_rr(x, ALU_OR, d, t0);
        }
        x_jmp(x, done);
        x_place(x, big);
        if (i->sub) x_alu_rr(x, ALU_XOR, d, d);   // bits past 64 read as 0
        x_place(x, done);
        break;
    }
    case M_VADDRS: {   // lane k: rsp + off + k * size
        x_lea(x, RAX, xm(RSP, (i32)i->aux));
        for (u32 k = 0; k < NL; k++) {
            x_mov_store64(x, xm(RSP, F_SCRATCH + (i32)(8 * k)), RAX);
            x_alu_imm(x, ALU_ADD, RAX, (i32)i->aux2);
        }
        x_vmovdqu_load(x, P(i->d), xm(RSP, F_SCRATCH));
        x_vmovdqu_load(x, P(i->d2), xm(RSP, F_SCRATCH + 32));
        break;
    }
    case M_VSHIFTQ: {   // vpsllq (/6) or vpsrlq (/2) ymm, ymm, imm
        int d = P(i->d), a = P(i->u[0]), op = i->sub ? i->sub : 6;
        x_vex(x, VEX_0F, VEX_66, false, true, op, d, -1, a);
        x_byte(x, 0x73);
        x_modrm_reg(x, op, a);
        x_byte(x, i->imm8);
        break;
    }
    case M_GLOBAL: {   // as the first backend: the globals block (executables) or the JIT's table
        int d = P(i->d);
        if (G->obj && G->worker) {   // its place in the globals block is given when the code is merged
            ng_addr(G, d, ng_sym(G, NSYM_GLOBAL_REF, NULL), i->aux);
            break;
        }
        G->global_used[i->aux] = 1;
        if (G->obj) {
            if (!G->global_off[i->aux]) {
                u64 size = type_size(G->c, G->m->globals[i->aux].type);
                G->global_off[i->aux] = G->globals_size + 1;
                G->globals_size += (u32)((size + 15) & ~15ull);
            }
            ng_addr(G, d, ng_sym(G, NSYM_GLOBALS, NULL), G->global_off[i->aux] - 1);
        } else {
            x_mov_imm64(x, d, (u64)(uintptr_t)&G->global_table[i->aux]);
            x_mov_load64(x, d, xm(d, 0));
        }
        break;
    }
    case M_CALLX: {
        // Windows x64: four arguments in rcx, rdx, r8, r9 (floats in xmm0-3),
        // the rest on the stack; values larger than 8 bytes by address; a
        // result larger than 8 bytes through a hidden first argument.
        const N2Ext *e = (const N2Ext *)(uintptr_t)i->imm;
        static const int gpr[4] = { RCX, RDX, R8, R9 };
        u32 shift = e->ret_kind == 4;
        for (u32 a = 0; a < e->nargs; a++) {
            u32 pos = a + shift;
            XMem img = xm(RSP, (i32)e->args[a].img);
            u8 kind = e->args[a].kind;
            if (pos < 4) {
                if (kind == 1) x_movss_load(x, (int)pos, img);
                else if (kind == 2) x_movsd_load(x, (int)pos, img);
                else if (kind == 3) x_lea(x, gpr[pos], img);
                else x_mov_load64(x, gpr[pos], img);
            } else {
                if (kind == 3) x_lea(x, RAX, img); else x_mov_load64(x, RAX, img);
                x_mov_store64(x, xm(RSP, (i32)(8 * pos)), RAX);
            }
        }
        if (shift) x_lea(x, RCX, xm(RSP, (i32)e->ret_img));
        if (e->target_img) {   // through a C function pointer
            x_mov_load64(x, RAX, xm(RSP, (i32)e->target_img));
            x_vzeroupper(x);
            x_call_reg(x, RAX);
        } else {
            Symbol *sym = G->c->syms[e->sym];
            const char *name = n2_cstr(G, sym->name);
            ng_addr(G, RAX, ng_sym(G, name, G->obj ? NULL : nh_find(name)), 0);
            x_vzeroupper(x);
            x_call_reg(x, RAX);
        }
        if (!e->target_img) ng_record_extern(G, e->sym);
        XMem r = xm(RSP, (i32)e->ret_img);
        if (e->ret_kind == 1) x_mov_store64(x, r, RAX);
        else if (e->ret_kind == 2) x_movss_store(x, r, 0);
        else if (e->ret_kind == 3) x_movsd_store(x, r, 0);
        break;
    }
    case M_MINMAXI: {   // rax = a; if (b is the answer) rax = b
        int d = P(i->d), a = P(i->u[0]), b = P(i->u[1]);
        x_mov_rr(x, RAX, a);
        x_alu_rr(x, ALU_CMP, a, b);
        int cc = i->sub ? (i->w ? 0xC : CC_B) : (i->w ? 0xF : CC_A);   // max: a < b; min: a > b
        x_cmov(x, cc, RAX, b);
        x_mov_rr(x, d, RAX);
        break;
    }
    case M_ABSI: {
        int d = P(i->d), a = P(i->u[0]);
        x_mov_rr(x, RAX, a);
        x_neg(x, RAX);
        x_cmov(x, CC_S, RAX, a);   // negative after neg: a was positive
        x_mov_rr(x, d, RAX);
        break;
    }
    case M_VF2I: {
        int d = P(i->d), a = P(i->u[0]), t = P(i->t[0]);
        x_vcvttps2dq(x, d, a);                           // out of range or NaN: 0x80000000
        x_mov_imm64(x, RAX, 0x4F000000);                 // 2^31 as f32
        x_vmovd_xr(x, t, RAX);
        x_vpbroadcastd_rr(x, t, t);
        x_vcmpps(x, t, a, t, 0x1D);                      // a >= 2^31: the largest i32
        x_vop_rrr(x, VEX_0F, VEX_66, 0xEF, d, d, t);     // 0x80000000 ^ all ones = 0x7FFFFFFF there
        x_vcmpps(x, t, a, a, 0x03);                      // NaN: 0
        x_vop_rrr(x, VEX_0F, VEX_66, 0xDF, d, t, d);
        break;
    }
    case M_CVTI2F: {
        int d = P(i->d);
        x_vop_rrr(x, VEX_0F, VEX_NP, VPS_XOR, d, d, d);
        x_cvtsi2s(x, i->w, d, P(i->u[0]));
        break;
    }
    case M_CALL: {
        x_lea(x, RCX, xm(RSP, (i32)N->call_area));
        if (i->w) x_lea(x, RDX, xm(i->nu ? P(i->u[0]) : RSP, i->m.disp)); else x_alu_rr(x, ALU_XOR, RDX, RDX);
        x_mov_load64(x, R8, xm(RSP, F_CTX));
        x_lea(x, R9, xm(RSP, (i32)i->aux2));
        if (i->sub) {   // through a function value: its code at [rsp + imm]
            x_mov_load64(x, RAX, xm(RSP, (i32)i->imm));
            x_call_reg(x, RAX);
        } else {
            x_call_label(x, native_fn_label(G, i->aux));
        }
        // A failure inside the call ends this function too.
        ctx_reg(G, R10);
        x_cmp_mem32_imm(x, xm(R10, CTX_OFF(failed)), 0);
        x_jcc(x, CC_NE, G->exit_label);
        break;
    }
    case M_EXPECT: {
        u32 done = x_label(x);
        int a = P(i->u[0]);
        int mask = i->nu > 1 ? P(i->u[1]) : -1;
        x_vmovmskps(x, RAX, a);
        x_alu_imm(x, ALU_XOR, RAX, 0xFF);   // lanes where it is false
        if (mask >= 0) { x_vmovmskps(x, RCX, mask); x_alu_rr(x, ALU_AND, RAX, RCX); }
        x_test_rr(x, RAX, RAX);
        x_jcc(x, CC_E, done);
        for (u32 k = 0; k < (i->w ? NL : 1); k++) {
            u32 next = x_label(x);
            x_bt_imm(x, RAX, (u8)k);
            x_jcc(x, CC_AE, next);
            fail_exit(G, 3, i->node, k);
            x_place(x, next);
        }
        x_place(x, done);
        break;
    }
    case M_COPY: {   // (u: the bases that are not the frame)
        u32 k = 0;
        int db = i->sub & 1 ? P(i->u[k++]) : RSP, sb = i->sub & 2 ? P(i->u[k]) : RSP;
        n2_x_copy(x, xm(db, (i32)i->imm), xm(sb, (i32)(i->imm >> 32)), i->aux, i->w);
        break;
    }
    case M_FILL: n2_x_fill(x, xm(i->sub & 1 ? P(i->u[0]) : RSP, (i32)i->imm), i->aux, i->w ? P(i->u[i->nu - 1]) : -1); break;
    case M_FAIL: fail_exit(G, i->aux, i->node, 0); break;
    case M_JMP: if (i->tgt[0] != next_block) x_jmp(x, N->b[i->tgt[0]].label); break;
    case M_BR: {
        int yes = CC_NE;
        if (E->br == i) { yes = E->br_cc; E->br = NULL; }   // the compare's flags
        else { int c = P(i->u[0]); x_test_rr(x, c, c); }
        if (i->tgt[1] == next_block) x_jcc(x, yes, N->b[i->tgt[0]].label);
        else if (i->tgt[0] == next_block) x_jcc(x, yes ^ 1, N->b[i->tgt[1]].label);
        else { x_jcc(x, yes, N->b[i->tgt[0]].label); x_jmp(x, N->b[i->tgt[1]].label); }
        break;
    }
    case M_BRMASK: {
        // eax = the lanes for which the condition holds; jump on any / all / none.
        x_vmovmskps(x, RAX, P(i->u[0]));
        if (i->nu > 1) { x_vmovmskps(x, RCX, P(i->u[1])); x_alu_rr(x, ALU_AND, RAX, RCX); }
        int cc;   // the condition for tgt[0]
        if (i->sub == 1) {   // all: no active lane false
            if (i->nu > 1) x_alu_rr(x, ALU_XOR, RAX, RCX); else x_alu_imm(x, ALU_XOR, RAX, 0xFF);
            x_test_rr(x, RAX, RAX);
            cc = CC_E;
        } else {
            x_test_rr(x, RAX, RAX);
            cc = i->sub == 0 ? CC_NE : CC_E;
        }
        if (i->tgt[1] == next_block) x_jcc(x, cc, N->b[i->tgt[0]].label);
        else if (i->tgt[0] == next_block) x_jcc(x, cc ^ 1, N->b[i->tgt[1]].label);
        else { x_jcc(x, cc, N->b[i->tgt[0]].label); x_jmp(x, N->b[i->tgt[1]].label); }
        break;
    }
    case M_EXIT: x_jmp(x, G->exit_label); break;
    case M_LATCH: {
        // The next gang of the workgroup (as runtime/cpu's gang_setup), or the exit.
        IrFunc *f = N->f;
        int ctx = P(i->u[0]);
        bool whole = f->group[1] == 1 && f->group[2] == 1 && f->group[0] % NL == 0;
        u32 next_group = x_label(x);
        x_mov_load32(x, RAX, xm(ctx, CTX_OFF(subgroup)));
        x_alu_imm(x, ALU_ADD, RAX, 1);
        x_mov_load32(x, RCX, xm(ctx, CTX_OFF(gang_end)));
        x_alu_rr(x, ALU_CMP, RAX, RCX);
        x_jcc(x, CC_AE, whole ? next_group : G->exit_label);
        x_mov_store32(x, xm(ctx, CTX_OFF(subgroup)), RAX);
        if (whole) {   // the workgroup's next gang; after its last, the next workgroup's first (if the call has it)
            u32 top = N->b[i->tgt[0]].label;
            // Only the ids something reads: global_id.x's lane 0 alone when nothing loads the vector
            // (one add to memory), local_id not at all when nothing loads it (no calls read the context).
            if (E->gid_vec || E->lid) {
                x_mov_imm64(x, RCX, NL);
                x_vmovd_xr(x, 15, RCX);
                x_vpbroadcastd_rr(x, 15, 15);
            }
            for (int which = 0; which < 2; which++) {
                if (which ? !E->lid : !E->gid_vec) continue;
                i32 at = which ? CTX_OFF(local_id) : CTX_OFF(global_id);
                x_vmovdqu_load(x, 14, xm(ctx, at));
                x_vop_rrr(x, VEX_0F, VEX_66, 0xFE, 14, 14, 15);
                x_vmovdqu_store(x, xm(ctx, at), 14);
            }
            if (!E->gid_vec) {   // add dword [ctx + global_id], NL
                XMem g = xm(ctx, CTX_OFF(global_id));
                x_rex(x, false, 0, g.index, g.base, false);
                x_byte(x, 0x83);
                x_modrm_mem(x, 0, g);
                x_byte(x, (u8)NL);
            }
            x_jmp(x, top);
            u32 cs = x_cold_begin(x, UINT32_MAX);   // (the jump back stays: top is not after the cold code)
            x_place(x, next_group);
            x_mov_load32(x, RAX, xm(ctx, CTX_OFF(group_id)));
            x_alu_imm(x, ALU_ADD, RAX, 1);
            x_mov_load32(x, RCX, xm(ctx, CTX_OFF(group_end)));
            x_alu_rr(x, ALU_CMP, RAX, RCX);
            x_jcc(x, CC_AE, G->exit_label);
            x_mov_store32(x, xm(ctx, CTX_OFF(group_id)), RAX);
            x_mov_load32(x, RAX, xm(ctx, CTX_OFF(group_base)));
            x_alu_imm(x, ALU_ADD, RAX, (i32)f->group[0]);
            x_mov_store32(x, xm(ctx, CTX_OFF(group_base)), RAX);
            x_alu_rr(x, ALU_XOR, RAX, RAX);
            x_mov_store32(x, xm(ctx, CTX_OFF(subgroup)), RAX);
            if (E->gid_vec) {
                x_mov_imm64(x, RCX, NL);   // global ids: on by a gang
                x_vmovd_xr(x, 15, RCX);
                x_vpbroadcastd_rr(x, 15, 15);
                x_vmovdqu_load(x, 14, xm(ctx, CTX_OFF(global_id)));
                x_vop_rrr(x, VEX_0F, VEX_66, 0xFE, 14, 14, 15);
                x_vmovdqu_store(x, xm(ctx, CTX_OFF(global_id)), 14);
            } else {
                XMem g = xm(ctx, CTX_OFF(global_id));
                x_rex(x, false, 0, g.index, g.base, false);
                x_byte(x, 0x83);
                x_modrm_mem(x, 0, g);
                x_byte(x, (u8)NL);
            }
            if (E->lid) {
                x_mov_imm64(x, RCX, (u64)(u32)(NL - f->group[0]));
                x_vmovd_xr(x, 15, RCX);
                x_vpbroadcastd_rr(x, 15, 15);
                x_vmovdqu_load(x, 14, xm(ctx, CTX_OFF(local_id)));
                x_vop_rrr(x, VEX_0F, VEX_66, 0xFE, 14, 14, 15);
                x_vmovdqu_store(x, xm(ctx, CTX_OFF(local_id)), 14);
            }
            x_cold_end(x, cs, top);
            break;
        }
        if (f->group[1] == 1 && f->group[2] == 1) {
            x_mov_imm64(x, RCX, NL);
            x_vmovd_xr(x, 15, RCX);
            x_vpbroadcastd_rr(x, 15, 15);
            for (int which = 0; which < 2; which++) {
                i32 at = which ? CTX_OFF(local_id) : CTX_OFF(global_id);
                x_vmovdqu_load(x, 14, xm(ctx, at));
                x_vop_rrr(x, VEX_0F, VEX_66, 0xFE, 14, 14, 15);
                x_vmovdqu_store(x, xm(ctx, at), 14);
            }
        } else {
            x_mov_imm64(x, RCX, 3 * NL * 4);
            x_imul_rr(x, RCX, RAX);
            x_mov_load64(x, RDX, xm(ctx, CTX_OFF(gang_local)));
            x_alu_rr(x, ALU_ADD, RDX, RCX);
            for (i32 dd = 0; dd < 3; dd++) {
                x_vmovdqu_load(x, 14, xm(RDX, dd * NL * 4));
                x_vmovdqu_store(x, xm(ctx, CTX_OFF(local_id) + dd * NL * 4), 14);
                x_vpbroadcastd(x, 15, xm(ctx, CTX_OFF(group_base) + dd * 4));
                x_vop_rrr(x, VEX_0F, VEX_66, 0xFE, 14, 14, 15);
                x_vmovdqu_store(x, xm(ctx, CTX_OFF(global_id) + dd * NL * 4), 14);
            }
        }
        if ((f->group[0] * f->group[1] * f->group[2]) % NL && i->d) {
            x_mov_imm64(x, RCX, NL * 4);
            x_imul_rr(x, RCX, RAX);
            x_mov_load64(x, RDX, xm(ctx, CTX_OFF(gang_mask)));
            x_alu_rr(x, ALU_ADD, RDX, RCX);
            x_vmovdqu_load(x, 14, xm(RDX, 0));
            x_vmovdqu_store(x, xm(P(i->u[1]), 0), 14);
            x_vmov_yy(x, P(i->d), 14);
        }
        x_jmp(x, N->b[i->tgt[0]].label);
        break;
    }
    default:
        break;
    }
    x->narrow = false;
    #undef P
    // Spilled results back to their slots (and still in their registers for the next instruction).
    memset(E->held, 0, sizeof E->held);
    memset(E->held_y, 0, sizeof E->held_y);
    for (u32 k = 0; k < nd; k++) {
        u32 v = ds[k];
        if (N->phys[v] >= 0) continue;
        bool temp = k >= (u32)((i->d ? 1 : 0) + (i->d2 ? 1 : 0));
        if (temp) continue;
        int r = n2_r(E, v);
        if (N->vclass[v] == RC_GP) { x_mov_store64(x, n2_slot(E, v), r); E->held[r] = v; }
        else { x_vmovdqu_store(x, n2_slot(E, v), r); E->held_y[r] = v; }
    }
}

// The whole function, or false (nothing emitted) when an operation is not covered.
// ---------------------------------------------------------------------------
// Variables for the debug info: which value each named local holds over which
// code (the first backend's dataflow over the blocks), and where that value
// lives: its home (--debug), or its registers (a register holds a value for
// its whole interval) and spill slots (never reused).

// The code offset just after IR instruction v's machine code, or 0.
static u32 n2_ir_end(N2 *N, IrValue v) {
    if (!v || N->ir_mb[v] == UINT32_MAX) return 0;
    u32 mb = N->ir_mb[v];
    if (N->mb_first[mb] == UINT32_MAX) return 0;
    u32 k = N->ir_n[v] > N->b[mb].n ? N->b[mb].n : N->ir_n[v];
    if (!k) return N->G->x.labels[N->b[mb].label];
    return N->mi_end[N->mb_first[mb] + k - 1];
}

// The code offset at the end of the instruction at interval position pos.
static u32 n2_pos_end(N2 *N, u32 pos) { return N->mi_end[pos / 2]; }

static void n2_value_loc(N2 *N, NVar *nv, IrValue v, u32 a, u32 b) {
    NGen *G = N->G;
    IrFunc *f = N->f;
    if (!v || a >= b || f->insts[v].op == IR_UNDEF) return;
    if (vy2(N, v) != nv->varying) return;   // a uniform value in a varying local: not 8 lanes anywhere
    if (N->home[v]) { ng_loc(G, nv, (NLoc){ a, b, NLOC_RSP, 0, (i32)N->home[v], 0 }); return; }
    u32 *p = N->pv[v];
    if (!p) return;
    TypeId t = vt2(N, v);
    NLeaves *ls = leaves(G, t);
    if (!ls->ok || !ls->n) return;
    u32 np = n2_nparts(N, t, nv->varying);
    // Parts never used (d.x of a d only d.y of is read) have no place: the
    // others are described. The range ends where the first live part's register is let go.
    u32 nlive = 0;
    for (u32 k = 0; k < np; k++) {
        u32 r = p[k];
        if (r < VR_FIRST || r >= N->nvreg || N->lo[r] == UINT32_MAX) continue;
        nlive++;
        if (N->phys[r] >= 0) { u32 e = n2_pos_end(N, N->hi[r]); if (e < b) b = e; }
    }
    if (!nlive || a >= b) return;
    // Registers: GPRs; 16 + n for a ymm (eight lanes); 32 + n for an xmm (a uniform float's low bytes).
    #define N2_REG(r) (u8)(N->vclass[r] != RC_Y ? N->phys[r] : nv->varying ? 16 + N->phys[r] : 32 + N->phys[r])
    if (np == 1) {
        u32 r = p[0];
        if (N->phys[r] >= 0) ng_loc(G, nv, (NLoc){ a, b, NLOC_REG, N2_REG(r), 0, 0 });
        else ng_loc(G, nv, (NLoc){ a, b, NLOC_RSP, 0, (i32)(N->spill_at + (u32)N->spill[r]), 0 });
        return;
    }
    u32 k = 0;
    for (u32 li = 0; li < ls->n; li++) {
        u32 halves = nv->varying && ls->l[li].size == 8 ? 2 : 1;
        for (u32 h = 0; h < halves; h++, k++) {
            u32 r = p[k];
            if (r < VR_FIRST || r >= N->nvreg || N->lo[r] == UINT32_MAX) continue;
            u32 off = leaf_offset(G, t, li, nv->varying) + 32 * h;
            if (off > 0xFFFF) continue;   // past what a piece can name
            u16 at = (u16)off;
            if (N->phys[r] >= 0) ng_loc(G, nv, (NLoc){ a, b, NLOC_PIECE, N2_REG(r), at, 0 });
            else ng_loc(G, nv, (NLoc){ a, b, NLOC_RSP_PIECE, 0, (i32)(N->spill_at + (u32)N->spill[r]), at });
        }
    }
    #undef N2_REG
}

static void n2_debug_vars(N2 *N) {
    NGen *G = N->G;
    IrFunc *f = N->f;
    u32 nb = f->block_count;
    u32 *bstart = arena_array(G->arena, u32, nb + 1), *bend = arena_array(G->arena, u32, nb + 1);
    bool *live = arena_array(G->arena, bool, nb + 1);
    for (u32 b = 0; b < nb; b++) {
        u32 mb = N->mb_of_ir[b];
        IrBlock *bl = &f->blocks[b];
        live[b] = (!b || bl->pred_count) && mb != UINT32_MAX && N->mb_first[mb] != UINT32_MAX && bl->count;
        if (!live[b]) continue;
        bstart[b] = b == 0 ? G->funcs[G->func_count - 1].prolog_end : G->x.labels[N->b[mb].label];
        bend[b] = n2_ir_end(N, bl->insts[bl->count - 1]);
        if (bend[b] < bstart[b]) live[b] = false;
    }
    IrValue *in = arena_array(G->arena, IrValue, nb + 1), *out = arena_array(G->arena, IrValue, nb + 1);
    IrValue *phi_of = arena_array(G->arena, IrValue, nb + 1), *last = arena_array(G->arena, IrValue, nb + 1);
    const IrValue TOP = UINT32_MAX;   // not known yet (optimistic, for loops)
    for (u32 var = 0; var < f->var_count; var++) {
        IrVar *iv = &f->vars[var];
        if (!iv->decl) continue;
        for (u32 b = 0; b < nb; b++) {
            phi_of[b] = 0;
            last[b] = TOP;
            out[b] = TOP;
            IrBlock *bl = &f->blocks[b];
            for (u32 i = 0; i < bl->phi_count; i++) if (f->insts[bl->insts[i]].imm == var) phi_of[b] = bl->insts[i];
        }
        for (u32 i = 0; i < f->var_write_count; i++) if (f->var_writes[i].var == var) last[f->var_writes[i].block] = f->var_writes[i].value;
        for (bool changed = true; changed;) {
            changed = false;
            for (u32 b = 0; b < nb; b++) {
                if (!live[b]) continue;
                IrValue v = phi_of[b];
                if (!v && b) {
                    v = TOP;
                    IrBlock *bl = &f->blocks[b];
                    for (u32 k = 0; k < bl->pred_count; k++) {
                        IrValue o = live[bl->preds[k]] ? out[bl->preds[k]] : TOP;
                        if (o == TOP) continue;
                        if (v == TOP) v = o;
                        else if (v != o) v = 0;   // the predecessors disagree (and no phi): not known here
                    }
                }
                in[b] = v;
                IrValue o = last[b] != TOP ? last[b] : v;
                if (o != out[b]) { out[b] = o; changed = true; }
            }
        }
        NVar *nv = ng_new_var(G, iv->decl, iv->type, iv->varying, iv->is_param, !iv->varying && ng_big(G, iv->type));
        for (u32 b = 0; b < nb; b++) {
            if (!live[b]) continue;
            IrValue cur = in[b] == TOP ? 0 : in[b];
            u32 at0 = bstart[b];
            for (u32 i = 0; i < f->var_write_count; i++) {
                IrVarWrite *w = &f->var_writes[i];
                if (w->var != var || w->block != b) continue;
                u32 e = w->after && f->insts[w->after].op != IR_PHI ? n2_ir_end(N, w->after) : 0;
                u32 at = e && e >= at0 && e <= bend[b] ? e : at0;
                n2_value_loc(N, nv, cur, at0, at);
                cur = w->value;
                at0 = at;
            }
            n2_value_loc(N, nv, cur, at0, bend[b]);
        }
    }
    // Locals in memory: their alloca's memory, from the alloca to the end.
    for (u32 i = 0; i < f->resident_count; i++) {
        IrResident *r = &f->residents[i];
        IrInst *a = &f->insts[r->addr];
        if (!N->alloca_off[r->addr]) continue;
        NVar *nv = ng_new_var(G, r->decl, type_get(G->t, a->type)->elem, a->varying, r->is_param, true);
        u32 from = n2_ir_end(N, r->addr);
        if (!from) from = G->funcs[G->func_count - 1].prolog_end;
        ng_loc(G, nv, (NLoc){ from, G->x.labels[G->exit_label], NLOC_RSP, 0, (i32)N->alloca_off[r->addr], 0 });
    }
}

// LANE_TIME: time per backend pass, summed over the functions (lane build prints them).
typedef struct PassTime { const char *name; u64 ns; u64 n; } PassTime;
static PassTime g_pt[64];
static u32 g_ptn;
static _Thread_local PassTime t_pt[64];   // (each thread's, added to g_pt by pt_flush)
static _Thread_local u32 t_ptn;
static SRWLOCK g_pt_lock = SRWLOCK_INIT;
static void pt_add(const char *name, u64 ns) {
    for (u32 i = 0; i < t_ptn; i++) if (t_pt[i].name == name) { t_pt[i].ns += ns; t_pt[i].n++; return; }
    if (t_ptn < 64) t_pt[t_ptn++] = (PassTime){ name, ns, 1 };
}
static void pt_flush(void) {
    AcquireSRWLockExclusive(&g_pt_lock);
    for (u32 k = 0; k < t_ptn; k++) {
        u32 i = 0;
        while (i < g_ptn && g_pt[i].name != t_pt[k].name) i++;
        if (i == g_ptn) { if (g_ptn == 64) continue; g_pt[g_ptn++] = (PassTime){ t_pt[k].name, 0, 0 }; }
        g_pt[i].ns += t_pt[k].ns;
        g_pt[i].n += t_pt[k].n;
    }
    t_ptn = 0;
    ReleaseSRWLockExclusive(&g_pt_lock);
}
#define PT_BEGIN _pt0 = time_now_ns()
#define PT_END(nm) pt_add(nm, time_now_ns() - _pt0)
static void pt_print(void) {
    pt_flush();
    fprintf(stderr, "P (per pass: time summed over threads)\n");
    for (u32 i = 0; i < g_ptn; i++) fprintf(stderr, "P %-22s %9.3f ms  (%llu)\n", g_pt[i].name, g_pt[i].ns / 1e6, (unsigned long long)g_pt[i].n);
}

// Optimization passes and inlining (lane build --opt); off: the development backend.
static bool n2_opt;

static bool nx_function(NGen *G, u32 fi) {
    u64 _pt0;
    PT_BEGIN; IrFunc *f = n2_opt ? ninl_func(G, fi) : G->m->fns[fi]; PT_END("inline");
    N2 *N = arena_item(G->arena, N2);
    N->G = G;
    N->f = f;
    N->fi = fi;
    N->kernel = f->kind == FK_KERNEL;
    N->entry = ng_is_entry(G, fi);
    for (u32 i = 0; i < f->param_count; i++) if (((f->kind != FK_FN && f->param_varying[i]) || !ng_big(G, f->param_types[i])) && !n2_type_ok(N, f->param_types[i])) { N->why = "a parameter type"; break; }
    PT_BEGIN; if (!N->why) n2_select_function(N); PT_END("select");
    if (N->told) return false;
    if (N->why) {
        // What it cannot compile: the IR instruction, its type (and builtin).
        char tb[128] = "";
        if (N->why_v) {
            IrInst *wi = &f->insts[N->why_v];
            type_name(G->t, wi->type, tb, sizeof tb);
            ng_fail(G, wi->node, "%s (%s%s %s%s)", N->why, ir_op_names[wi->op], wi->varying ? " varying" : "", tb,
                    wi->op == IR_INTRINSIC ? builtin_info[wi->imm].name : "");
        } else {
            ng_fail(G, 0, "%s in '%.*s'", N->why, (int)f->name.len, f->name.ptr);
        }
        return false;
    }
    if (n2_opt) {
        PT_BEGIN; n2_lvn(N); PT_END("n2_lvn");
        PT_BEGIN; n2_known_any(N); PT_END("n2_known_any");
        PT_BEGIN; if (n2_thread(N)) n2_dce_live(N); PT_END("thread");
        PT_BEGIN; n2_if_convert(N); PT_END("n2_if_convert");
        n2_dump(N, "after if-conversion");
        n2_dump(N, "after if-conversion");
        n2_dump(N, "after threading");
        PT_BEGIN; n2_hoist(N); PT_END("n2_hoist");
        PT_BEGIN; n2_group_checks(N); PT_END("n2_group_checks");
        PT_BEGIN; n2_step_div(N); PT_END("n2_step_div");
        PT_BEGIN; n2_licm(N); PT_END("n2_licm");
        PT_BEGIN; n2_lvn(N); PT_END("n2_lvn");
        PT_BEGIN; n2_bounds_facts(N); PT_END("n2_bounds_facts");
        PT_BEGIN; for (u32 k = 0; k < 4; k++) { u32 before = N->nb; n2_version_loops(N); if (N->nb == before) break; } PT_END("version_loops");
        PT_BEGIN; n2_vpeep(N); PT_END("n2_vpeep");
        PT_BEGIN; n2_reassoc(N); PT_END("n2_reassoc");
        PT_BEGIN; n2_dce(N); PT_END("n2_dce");
        PT_BEGIN; n2_gang_fast(N); PT_END("n2_gang_fast");
        PT_BEGIN; n2_merge_blocks(N); PT_END("n2_merge_blocks");
        PT_BEGIN; n2_scalar_loop_cnt(N); PT_END("n2_scalar_loop_cnt");
        PT_BEGIN; n2_rotate(N); PT_END("n2_rotate");
        PT_BEGIN; n2_merge_blocks(N); PT_END("n2_merge_blocks");
        PT_BEGIN; n2_skip_masked(N); PT_END("n2_skip_masked");
        PT_BEGIN; n2_sink_rare(N); PT_END("n2_sink_rare");
        PT_BEGIN; n2_mul_lea(N); PT_END("n2_mul_lea");
        PT_BEGIN; n2_bool01(N); PT_END("n2_bool01");
        PT_BEGIN; n2_fold_lea(N); PT_END("n2_fold_lea");
        PT_BEGIN; n2_fold_loads(N); PT_END("n2_fold_loads");
        PT_BEGIN; n2_narrow32(N); PT_END("n2_narrow32");
    }
    PT_BEGIN; n2_mark_remat(N); PT_END("n2_mark_remat");
    PT_BEGIN; n2_intervals(N); PT_END("n2_intervals");
    PT_BEGIN; n2_allocate(N); PT_END("n2_allocate");
    if (N->why) { ng_fail(G, 0, "%s in '%.*s'", N->why, (int)f->name.len, f->name.ptr); return false; }

    // The frame: the first backend's fixed slots and scratch, spills, saved registers.
    u32 off = N->mem_area + N->mem_size;
    u32 spill_base = (off + 31) & ~31u;
    off = spill_base + N->spill_size;
    off = (off + 15) & ~15u;
    G->save_area = off;
    off += 7 * 8 + 8 + 10 * 16;
    G->frame = (off + 15) & ~15u;
    G->used_gprs = 0;
    G->used_ymm = 0;
    for (u32 v = VR_FIRST; v < N->nvreg; v++) {
        int p = N->phys[v];
        if (p < 0 || N->lo[v] == UINT32_MAX) continue;
        if (N->vclass[v] == RC_GP) {
            for (u32 k = 0; k < ARRAY_COUNT(ng_gprs); k++) if (ng_gprs[k] == p) G->used_gprs |= 1u << p;
        } else if (p >= 6) {
            G->used_ymm |= 1u << p;
        }
    }

    X86 *x = &G->x;
    PT_BEGIN;
    G->f = f;
    G->fi = fi;
    while (x->n % 64) x_byte(x, 0xCC);   // functions 64-byte aligned (their loops are aligned from it)
    x_place(x, native_fn_label(G, fi));
    u32 fn_start = x->n;
    u32 line_first = G->line_count;
    G->last_line = 0;
    if (f->sym != UINT32_MAX) {
        Symbol *fs = G->c->syms[f->sym];
        if (fs->module == f->module && fs->unit == f->unit) ng_mark_line(G, fs->node);
    }
    // An entry's caller keeps xmm6-15 over the call (the Windows x64 convention). ymm11-15 are
    // written by spill code and expansions, and any of them by a Lane function it calls.
    u32 xmm_saved = G->used_ymm | (N->entry ? 0xF800u : 0);
    for (u32 b = 0; N->entry && b < N->nb && xmm_saved != 0xFFC0u; b++)
        for (u32 i = 0; i < N->b[b].n; i++) if (N->b[b].ins[i].op == M_CALL) { xmm_saved = 0xFFC0u; break; }
    x_push(x, RBP);
    x_mov_rr(x, RBP, RSP);
    if (G->frame >= 4096) {
        u32 probe = x_label(x);
        x_mov_imm64(x, RAX, G->frame / 4096);
        x_place(x, probe);
        x_alu_imm(x, ALU_SUB, RSP, 4096);
        x_mov_store64(x, xm(RSP, 0), RAX);
        x_alu_imm(x, ALU_SUB, RAX, 1);
        x_jcc(x, CC_NE, probe);
        if (G->frame % 4096) x_alu_imm(x, ALU_SUB, RSP, (i32)(G->frame % 4096));
    } else {
        x_alu_imm(x, ALU_SUB, RSP, (i32)G->frame);
    }
    u32 prolog_end = x->n;
    x_mov_store64(x, xm(RSP, F_ARGS), RCX);
    x_mov_store64(x, xm(RSP, F_RET), RDX);
    x_mov_store64(x, xm(RSP, F_CTX), R8);
    x_mov_store64(x, xm(RSP, F_MASK), R9);
    for (u32 k = 0; k < ARRAY_COUNT(ng_gprs); k++) {
        if (G->used_gprs >> ng_gprs[k] & 1) x_mov_store64(x, xm(RSP, (i32)(G->save_area + 8 * k)), ng_gprs[k]);
    }
    if (N->entry) for (int r = 6; r < 16; r++) if (xmm_saved >> r & 1) x_movdqu_store128(x, xm(RSP, (i32)(G->save_area + 64 + 16 * (r - 6))), r);

    G->exit_label = x_label(x);
    for (u32 b = 0; b < N->nb; b++) N->b[b].label = x_label(x);
    // Jumps to a block that only jumps go straight to where it goes.
    for (u32 b = 0; b < N->nb; b++) {
        for (u32 i = 0; i < N->b[b].n; i++) {
            MInst *mi = &N->b[b].ins[i];
            if (mi->op != M_JMP && mi->op != M_BR && mi->op != M_BRMASK && mi->op != M_BOUNDS_FAST && mi->op != M_LATCH) continue;
            for (u32 k = 0; k < 2; k++) {
                for (u32 hop = 0; hop < 8; hop++) {
                    MBlock *t = &N->b[mi->tgt[k]];
                    u32 q = 0;
                    while (q < t->n && t->ins[q].op == M_NOP) q++;
                    if (q + 1 != t->n || t->ins[q].op != M_JMP || t->ins[q].tgt[0] == mi->tgt[k]) break;
                    mi->tgt[k] = t->ins[q].tgt[0];
                }
            }
        }
    }
    N2Emit E = { .N = N, .spill_base = spill_base };
    E.nuse = arena_array(G->arena, u32, N->nvreg + 1);
    // the ids the latch keeps: whatever a call could read, or a load of the vectors here
    for (u32 b = 0; b < N->nb; b++) for (u32 i = 0; i < N->b[b].n; i++) {
        MInst *m = &N->b[b].ins[i];
        if (m->op == M_CALL || m->op == M_CALLX || m->op == M_BARRIER || m->op == M_DISPATCH || (m->op == M_MOV && m->u[0] == N->ctxp)) E.gid_vec = E.lid = true;
        if (!m->has_m || m->m.base != N->ctxp) continue;
        i32 at = m->m.disp;
        if (at >= CTX_OFF(global_id) && at < CTX_OFF(global_id) + (i32)(NL * 4) &&
            !((m->op == M_LOAD || m->op == M_STORE) && at == CTX_OFF(global_id) && m->aux != 8)) E.gid_vec = true;
        if (at >= CTX_OFF(local_id) && at < CTX_OFF(local_id) + (i32)(NL * 4)) E.lid = true;
    }
    E.nbr = arena_array(G->arena, u32, N->nvreg + 1);
    for (u32 b = 0; b < N->nb; b++) for (u32 i = 0; i < N->b[b].n; i++) {
        u32 us[8];
        u32 nu = n2_uses(&N->b[b].ins[i], us);
        for (u32 k = 0; k < nu; k++) E.nuse[us[k]]++;
        MInst *c = &N->b[b].ins[i];
        u32 nx = i + 1;
        while (nx < N->b[b].n && N->b[b].ins[nx].op == M_NOP) nx++;
        if (c->op == M_SETCC && nx < N->b[b].n && N->b[b].ins[nx].op == M_BR && N->b[b].ins[nx].u[0] == c->d) E.nbr[c->d]++;
    }
    N->spill_at = spill_base;
    u32 total = 0, gi = 0;
    for (u32 oi = 0; oi < N->norder; oi++) total += N->b[N->order[oi]].n;
    N->mb_first = arena_array(G->arena, u32, N->nb + 1);
    N->mi_end = arena_array(G->arena, u32, total + 1);
    for (u32 b = 0; b < N->nb; b++) N->mb_first[b] = UINT32_MAX;
    // loop tops (a block later in the layout branches back to it): 64-byte aligned (Zen 3: scalar sum 10.2 -> 9.0 ms; 32: less)
    u32 *lay_at = arena_array(G->arena, u32, N->nb + 1);
    u8 *loop_top = arena_array(G->arena, u8, N->nb + 1);
    for (u32 oi = 0; oi < N->norder; oi++) lay_at[N->order[oi]] = oi;
    for (u32 oi = 0; oi < N->norder; oi++) {
        MBlock *B = &N->b[N->order[oi]];
        if (B->cold) continue;
        for (u32 k = 0; k < B->nsucc; k++) if (B->succ[k] < N->nb && lay_at[B->succ[k]] <= oi && !N->b[B->succ[k]].cold) loop_top[B->succ[k]] = 1;
    }
    // blocks nothing reaches (threaded around, merged away) take no code, nor the place after a block
    u8 *reach = arena_array(G->arena, u8, N->nb + 1);
    u32 *rstk = arena_array(G->arena, u32, N->nb + 1), rsp = 0;
    reach[N->entry_b] = 1;
    rstk[rsp++] = N->entry_b;
    while (rsp) {
        u32 b = rstk[--rsp];
        for (u32 k = 0; k < N->b[b].nsucc; k++) { u32 c = N->b[b].succ[k]; if (c < N->nb && !reach[c]) { reach[c] = 1; rstk[rsp++] = c; } }
    }
    for (u32 oi = 0; oi < N->norder; oi++) {
        u32 b = N->order[oi];
        if (loop_top[b] && reach[b]) x_align_nops(x, 64);
        x_place(x, N->b[b].label);
        memset(E.held, 0, sizeof E.held);   // other code jumps here
        memset(E.held_y, 0, sizeof E.held_y);
        u32 nxo = oi + 1;
        while (nxo < N->norder && !reach[N->order[nxo]]) nxo++;
        u32 next = nxo < N->norder ? N->order[nxo] : UINT32_MAX;
        E.csr = 2;   // every block starts (and ends) flush-to-zero
        N->mb_first[b] = gi;
        if (!reach[b]) { for (u32 i = 0; i < N->b[b].n; i++) N->mi_end[gi++] = x->n; continue; }
        for (u32 i = 0; i < N->b[b].n; i++) {
            u32 nx = i + 1;
            while (nx < N->b[b].n && N->b[b].ins[nx].op == M_NOP) nx++;
            E.next = nx < N->b[b].n ? &N->b[b].ins[nx] : NULL;
            n2_emit_inst(&E, &N->b[b].ins[i], next);
            N->mi_end[gi++] = x->n;
        }
    }
    x_place(x, G->exit_label);
    if (N->uses_f64) {   // a failure may leave between an f64 instruction and the switch back
        ctx_reg(G, R11);
        x_ldmxcsr(x, xm(R11, CTX_OFF(csr_ftz)));
    }
    for (u32 k = 0; k < ARRAY_COUNT(ng_gprs); k++) {
        if (G->used_gprs >> ng_gprs[k] & 1) x_mov_load64(x, ng_gprs[k], xm(RSP, (i32)(G->save_area + 8 * k)));
    }
    if (N->entry) {
        for (int r = 6; r < 16; r++) if (xmm_saved >> r & 1) x_movdqu_load128(x, r, xm(RSP, (i32)(G->save_area + 64 + 16 * (r - 6))));
    }
    x_vzeroupper(x);
    if (G->frame) x_alu_imm(x, ALU_ADD, RSP, (i32)G->frame);   // (rbp is allocated: not the frame's base)
    x_pop(x, RBP);
    x_ret(x);
    if (G->func_count == G->func_cap) {
        u32 cap = G->func_cap ? G->func_cap * 2 : 64;
        NFunc *nf = arena_array(G->arena, NFunc, cap);
        if (G->func_count) memcpy(nf, G->funcs, sizeof(NFunc) * G->func_count);
        G->funcs = nf;
        G->func_cap = cap;
    }
    // Slow paths after the function's own code; the offsets recorded so far follow.
    u32 *cold_line = x->piece_count ? arena_array(G->arena, u32, x->piece_count) : NULL;
    for (u32 k = 0; k < x->piece_count; k++) {   // each piece of cold code: the line it was emitted under
        cold_line[k] = 0;
        for (u32 j = line_first; j < G->line_count; j++) if (G->lines[j].offset <= x->pieces[k].start) cold_line[k] = G->lines[j].line;
    }
    x_relayout(x, fn_start);
    if (x->piece_count) {
        for (u32 k = 0; k < gi; k++) N->mi_end[k] = x_map(x, N->mi_end[k]);
        for (u32 k = line_first; k < G->line_count; k++) G->lines[k].offset = x_map(x, G->lines[k].offset);
        for (u32 k = 0; k < x->piece_count; k++)
            if (x->pieces[k].cold && cold_line[k]) ng_add_line(G, x_map(x, x->pieces[k].start), cold_line[k]);
        // in code order again
        for (u32 a = line_first + 1; a < G->line_count; a++) {
            NLine t = G->lines[a];
            u32 b = a;
            while (b > line_first && G->lines[b - 1].offset > t.offset) { G->lines[b] = G->lines[b - 1]; b--; }
            G->lines[b] = t;
        }
        x_relayout_done(x);
    }
    u32 xmms = 0;
    if (N->entry) for (int r = 6; r < 16; r++) if (xmm_saved >> r & 1) xmms |= 1u << r;
    G->funcs[G->func_count++] = (NFunc){ fn_start, prolog_end, x->n, G->frame, G->save_area, G->used_gprs, xmms,
                                          fi, line_first, G->line_count - line_first };
    PT_END("emit");
    // Named locals' locations: lane build --debug (FastIDE's F5). Without it the PDB has each
    // function, its frame and its lines (breakpoints, stepping, call stacks), which cost far less.
    PT_BEGIN; if (G->obj && G->debug_locals) n2_debug_vars(N); PT_END("debugvars");
    return true;
}
