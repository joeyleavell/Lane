// native_gen.c: IR instructions, functions and modules to x86-64 (native.c
// has the slot layout, the AVX2 paths and the per-lane building blocks).

static u32 native_fn_label(NGen *G, u32 fi) {
    if (!G->fn_labels[fi]) {
        G->fn_labels[fi] = x_label(&G->x) + 1;
        if (G->queue_count < ARRAY_COUNT(G->queue)) G->queue[G->queue_count++] = fi;
        else ng_fail(G, 0, "more than %u functions in one program", (unsigned)ARRAY_COUNT(G->queue));
    }
    return G->fn_labels[fi] - 1;
}

// Layout of a callee's argument block: its parameters' slots, then its mask.
static u32 param_block_offset(NGen *G, IrFunc *g, u32 index) {
    u32 off = 0;
    for (u32 i = 0; i < index; i++) off += slot_size(G, g->param_types[i], g->kind != FK_FN && g->param_varying[i]);
    return off;
}

// ---------------------------------------------------------------------------
// Contiguous loads and stores
//
// A load or store marked contiguous whose address is elem_addr(uniform base,
// linear index) reaches base + (index of lane 0 + k) * size in lane k, for
// every active lane (lowering marks an index linear only when it is lane_id,
// a foreach index, or global_id.x of a 1-D kernel, plus or minus uniform
// values; lanes past the end of a workgroup may differ, but they are masked
// off). So one masked vector move at lane 0's address does it, and lanes that
// are off are not touched. Values of one 4- or 8-byte leaf.

static bool contig_vec_ok(NGen *G, IrInst *in) {
    if ((in->op != IR_LOAD && in->op != IR_STORE) || in->flags != ACC_CONTIGUOUS) return false;
    if (in->op == IR_LOAD && !in->varying) return false;
    if (!vy(G, in->a)) return false;
    IrInst *ea = &G->f->insts[in->a];
    if (ea->op != IR_ELEM_ADDR || vy(G, ea->a) || !vy(G, ea->b)) return false;
    NLeaves *il = leaves(G, vt_(G, ea->b));
    if (!il->ok || il->n != 1 || il->l[0].kind != LF_INT) return false;
    TypeId t = in->op == IR_LOAD ? in->type : vt_(G, in->b);
    NLeaves *ls = leaves(G, t);
    if (!ls->ok || ls->n != 1) return false;
    NLeaf *l = &ls->l[0];
    if (l->kind == LF_BOOL || l->mem_size != l->size) return false;
    return type_size(G->c, type_get(G->t, ea->type)->elem) == l->size && type_size(G->c, t) == l->size;
}

// gen_contiguous's way around a wrapped index: jumps over it to `done`, then
// at `slow` does each active lane's access at its own address.
static void contig_lanes(NGen *G, IrValue v, IrInst *in, u32 slow, u32 done) {
    X86 *x = &G->x;
    IrInst *ea = &G->f->insts[in->a];
    u64 es = type_size(G->c, type_get(G->t, ea->type)->elem);
    bool load = in->op == IR_LOAD;
    x_jmp(x, done);
    x_place(x, slow);
    for (u32 k = 0; k < NL; k++) {
        u32 skip = lane_guard(G, in->c, k);
        ld_int(G, RAX, ea->b, 0, k);
        x_mov_imm64(x, RCX, es);
        x_imul_rr(x, RAX, RCX);
        ld_int(G, R10, ea->a, 0, 0);
        x_alu_rr(x, ALU_ADD, R10, RAX);
        if (load) mem_to_lane(G, v, k, R10, 0); else lane_to_mem(G, in->b, vy(G, in->b) ? k : 0, R10, 0);
        lane_guard_end(G, skip);
    }
    if (load) {   // the fast path left the result in its register, if it has one: so must this one
        int R = yreg(G, v, 0);
        if (R >= 0) x_vmovdqu_load(x, R, SA(G, v, 0, 0));
    }
    x_place(x, done);
}

static void gen_contiguous(NGen *G, IrValue v, IrInst *in) {
    X86 *x = &G->x;
    IrInst *ea = &G->f->insts[in->a];
    TypeId t = in->op == IR_LOAD ? in->type : vt_(G, in->b);
    NLeaf *l = &leaves(G, t)->l[0];
    // r10 = base + index[lane 0] * size
    NLeaf *il = L_(G, ea->b, 0);
    int R = il->size == 4 ? yreg(G, ea->b, 0) : -1;
    if (R >= 0) {
        x_vmovd_rx(x, RAX, R);
        if (il->sg || il->kind == LF_BOOL) { x_shift_imm(x, SH_SHL, RAX, 32); x_shift_imm(x, SH_SAR, RAX, 32); }
    } else {
        ld_int(G, RAX, ea->b, 0, 0);
    }
    // An unsigned index wraps at the top of its type: when lane 0's is within
    // NL - 1 of it (lane 0 is then off: u32 i - w - 1 at the image's edge),
    // the later lanes are near 0, not past lane 0. Lane by lane then.
    u32 slow = 0, done = 0;
    if (!il->sg && il->kind != LF_BOOL && il->bits < 64) {
        slow = x_label(x);
        done = x_label(x);
        x_mov_imm64(x, RCX, ((1ull << il->bits) - 1) - (NL - 1));
        x_alu_rr(x, ALU_CMP, RAX, RCX);
        x_jcc(x, CC_A, slow);
    }
    x_mov_imm64(x, RCX, l->size);
    x_imul_rr(x, RAX, RCX);
    ld_int(G, R10, ea->a, 0, 0);
    x_alu_rr(x, ALU_ADD, R10, RAX);
    if (l->size == 4) {
        // Every lane on (the usual case): a plain move. vpmaskmov is slower,
        // much slower for stores on AMD Zen; it is only for partial masks.
        u32 masked = UINT32_MAX, join = UINT32_MAX;
        if (in->c) {
            masked = x_label(x);
            join = x_label(x);
            ld_y(G, 1, in->c, 0);
            x_vmovmskps(x, RAX, 1);
            x_alu_imm(x, ALU_CMP, RAX, 0xFF);
            x_jcc(x, CC_NE, masked);
        }
        if (in->op == IR_LOAD) { x_vmovdqu_load(x, 0, xm(R10, 0)); st_y(G, v, 0, 0); }
        else { ld_y(G, 0, in->b, 0); x_vmovdqu_store(x, xm(R10, 0), 0); }
        if (in->c) {
            x_jmp(x, join);
            x_place(x, masked);
            if (in->op == IR_LOAD) { x_vpmaskmov_load(x, false, 0, 1, xm(R10, 0)); st_y(G, v, 0, 0); }
            else { ld_y(G, 0, in->b, 0); x_vpmaskmov_store(x, false, xm(R10, 0), 1, 0); }
            x_place(x, join);
        }
        if (slow) contig_lanes(G, v, in, slow, done);
        return;
    }
    if (in->c) ld_y(G, 1, in->c, 0); else x_vop_rrr(x, VEX_0F, VEX_66, 0x76, 1, 1, 1);
    x_vextracti128(x, 2, 1, 1);   // the mask as qwords: lanes 0-3 in ymm3, 4-7 in ymm2
    x_vpmovsxdq(x, 3, 1);
    x_vpmovsxdq(x, 2, 2);
    if (in->op == IR_LOAD) {
        x_vpmaskmov_load(x, true, 0, 3, xm(R10, 0));
        x_vpmaskmov_load(x, true, 4, 2, xm(R10, 32));
        st_yq(G, v, 0, 0, 4);
    } else {
        ld_yq(G, 0, 4, in->b, 0);
        x_vpmaskmov_store(x, true, xm(R10, 0), 3, 0);
        x_vpmaskmov_store(x, true, xm(R10, 32), 2, 4);
    }
    if (slow) contig_lanes(G, v, in, slow, done);
}

// The elem_addrs only contiguous vector accesses use: not generated.
static void find_elided(NGen *G) {
    IrFunc *f = G->f;
    u8 *bad = arena_array(G->arena, u8, f->inst_count + 1);
    for (IrValue w = 1; w < f->inst_count; w++) {
        IrInst *in = &f->insts[w];
        if (in->removed) continue;
        for (const char *fp = ir_op_formats[in->op]; *fp; fp++) {
            if (*fp == 'l') {
                u32 *items = ir_list_items(f, in->list);
                for (u32 j = 0; j < ir_list_count(f, in->list); j++) bad[items[j]] = 1;
                continue;
            }
            IrValue o = *fp == 'a' ? in->a : *fp == 'b' ? in->b : *fp == 'c' ? in->c : 0;
            if (!o) continue;
            if (!(*fp == 'a' && contig_vec_ok(G, in))) bad[o] = 1;
        }
    }
    for (IrValue v = 1; v < f->inst_count; v++) G->elided[v] = f->insts[v].op == IR_ELEM_ADDR && !bad[v];
    // Which components of each value are read: an extract reads one, any other use all.
    G->comp_used = arena_array(G->arena, u8, f->inst_count + 1);
    for (IrValue w = 1; w < f->inst_count; w++) {
        IrInst *in = &f->insts[w];
        if (in->removed) continue;
        for (const char *fp = ir_op_formats[in->op]; *fp; fp++) {
            if (*fp == 'l') {
                u32 *items = ir_list_items(f, in->list);
                for (u32 j = 0; j < ir_list_count(f, in->list); j++) G->comp_used[items[j]] = 0xFF;
                continue;
            }
            IrValue o = *fp == 'a' ? in->a : *fp == 'b' ? in->b : *fp == 'c' ? in->c : 0;
            if (!o) continue;
            if (in->op == IR_EXTRACT && *fp == 'a' && in->imm < 8) G->comp_used[o] |= (u8)(1u << in->imm);
            else G->comp_used[o] = 0xFF;
        }
    }
}

// Whether an instruction computes in f64 (and so runs with the default MXCSR).
static bool computes_f64(NGen *G, IrInst *in) {
    IrValue probe = 0;
    switch ((IrOp)in->op) {
    case IR_ADD: case IR_SUB: case IR_MUL: case IR_DIV: case IR_REM: case IR_NEG:
    case IR_EQ: case IR_NE: case IR_LT: case IR_LE: case IR_GT: case IR_GE:
    case IR_MATH: case IR_MATMUL: case IR_REDUCE: case IR_PREFIX_ADD:
        probe = in->a;
        break;
    case IR_CONVERT: {
        // f64 to an integer or bool compares in f64; float to float stays in FTZ mode.
        NLeaves *to = leaves(G, in->type);
        if (to->ok && to->n && to->l[0].kind == LF_FLOAT) return false;
        probe = in->a;
    } break;
    default:
        return false;
    }
    NLeaves *ls = leaves(G, vt_(G, probe));
    for (u32 i = 0; ls->ok && i < ls->n; i++) if (ls->l[i].kind == LF_FLOAT && ls->l[i].bits == 64) return true;
    return false;
}

static void ng_inst_body(NGen *G, IrValue v, IrInst *in);
static u32 gang_prefix(IrFunc *f);
static bool nx_function(NGen *G, u32 fi);
static u32 native_fn_label(NGen *G, u32 fi);

// Whether a type is passed in a register by the Windows x64 ABI: 1, 2, 4 or 8 bytes.
static bool win64_in_reg(NGen *G, TypeId t) {
    u64 s = type_size(G->c, t);
    return s == 1 || s == 2 || s == 4 || s == 8;
}

static bool is_float_scalar(NGen *G, TypeId t) { return type_kind(G->t, t) == TY_FLOAT; }

// An extern "C" call with the Windows x64 calling convention: values of 1,
// 2, 4 or 8 bytes in registers (floats in xmm), larger ones by pointer to a
// copy; a large result through a hidden first argument.
static void ng_call_extern(NGen *G, IrValue v, IrInst *in) {
    X86 *x = &G->x;
    IrFunc *f = G->f;
    Symbol *s = G->c->syms[in->imm];
    u32 *items = ir_list_items(f, in->list);
    u32 n = ir_list_count(f, in->list);
    if (!G->obj) { ng_fail(G, in->node, "extern function '%.*s' in a kernel", (int)s->name.len, s->name.ptr); return; }
    if (in->varying) { ng_fail(G, in->node, "extern calls with varying values"); return; }
    for (u32 i = 0; i < n; i++) if (vy(G, items[i])) { ng_fail(G, in->node, "extern calls with varying values"); return; }
    bool has_ret = in->type && in->type != G->t->t_void;
    bool big_ret = has_ret && !is_float_scalar(G, in->type) && !win64_in_reg(G, in->type);
    if (n + big_ret > 4 + F_OUT_ARGS) { ng_fail(G, in->node, "extern functions with more than %d parameters", 4 + F_OUT_ARGS); return; }
    // Copies in memory layout: register-sized values at scratch + 8*i, larger
    // ones after them; the result at scratch + 448. Arguments 5 on go in the
    // frame's outgoing area at rsp + 8*position.
    enum { RET = F_SCRATCH + 448 };
    u32 big_off = F_SCRATCH + 192;
    i32 at[4 + F_OUT_ARGS];
    for (u32 i = 0; i < n; i++) {
        TypeId t = vt_(G, items[i]);
        u32 pos = i + big_ret;
        if (is_float_scalar(G, t)) {
            at[i] = 0;
            if (pos >= 4) lane_to_mem(G, items[i], 0, RSP, (i32)(8 * pos));
            continue;
        }
        u64 size = type_size(G->c, t);
        if (win64_in_reg(G, t)) at[i] = F_SCRATCH + (i32)(8 * i);
        else {
            if (big_off + size > F_SCRATCH + 448) { ng_fail(G, in->node, "extern arguments this large"); return; }
            at[i] = (i32)big_off;
            big_off += (u32)((size + 15) & ~15ull);
        }
        x_alu_rr(x, ALU_XOR, RAX, RAX);
        x_mov_store64(x, xm(RSP, at[i]), RAX);
        lane_to_mem(G, items[i], 0, RSP, at[i]);
    }
    for (u32 i = 0; i < n; i++) {
        u32 pos = i + big_ret;
        TypeId t = vt_(G, items[i]);
        if (pos < 4 || is_float_scalar(G, t)) continue;
        if (win64_in_reg(G, t)) x_mov_load64(x, RAX, xm(RSP, at[i]));
        else x_lea(x, RAX, xm(RSP, at[i]));
        x_mov_store64(x, xm(RSP, (i32)(8 * pos)), RAX);
    }
    static const int gpr[4] = { RCX, RDX, R8, R9 };
    if (big_ret) x_lea(x, RCX, xm(RSP, RET));
    for (u32 i = 0; i < n; i++) {
        u32 pos = i + big_ret;
        if (pos >= 4) break;
        TypeId t = vt_(G, items[i]);
        if (is_float_scalar(G, t)) ld_f(G, (int)pos, items[i], 0, 0);
        else if (win64_in_reg(G, t)) x_mov_load64(x, gpr[pos], xm(RSP, at[i]));
        else x_lea(x, gpr[pos], xm(RSP, at[i]));
    }
    char *name = arena_array(G->arena, char, (u64)s->name.len + 1);
    memcpy(name, s->name.ptr, (size_t)s->name.len);
    ng_addr(G, RAX, ng_sym(G, name, NULL), 0);
    x_vzeroupper(x);
    x_call_reg(x, RAX);
    G->called = true;
    if (G->extern_count < ARRAY_COUNT(G->externs)) {
        bool seen = false;
        for (u32 i = 0; i < G->extern_count; i++) seen |= G->externs[i] == in->imm;
        if (!seen) G->externs[G->extern_count++] = in->imm;
    }
    if (!has_ret) return;
    if (is_float_scalar(G, in->type)) { st_f(G, v, 0, 0, 0); return; }
    if (!big_ret) x_mov_store64(x, xm(RSP, RET), RAX);
    mem_to_lane(G, v, 0, RSP, RET);
}

// Loads a result its code wrote to the slot into its registers.
static void reload_result(NGen *G, IrValue v) {
    if (!G->regs_on || !G->unit_base[v]) return;
    NLeaves *ls = leaves(G, vt_(G, v));
    for (u32 li = 0; li < ls->n; li++) {
        int r = G->ureg[G->unit_base[v] - 1 + li];
        if (r < 0 || G->reg_written[li]) continue;
        NLeaf *l = &ls->l[li];
        XMem m = SA(G, v, li, 0);
        if (r >= 16) x_vmovdqu_load(&G->x, r - 16, m);
        else if (l->size == 8) x_mov_load64(&G->x, r, m);
        else if (l->sg || l->kind == LF_BOOL) x_movsxd_load(&G->x, r, m);
        else x_mov_load32(&G->x, r, m);
    }
}

static void ng_inst(NGen *G, IrValue v, IrInst *in) {
    G->cur = v;
    G->called = false;
    G->mem_only = G->self_mem[v] != 0;
    memset(G->reg_written, 0, sizeof G->reg_written);
    bool f64 = computes_f64(G, in);
    if (f64) csr_set(G, false);
    ng_inst_body(G, v, in);
    if (f64) csr_set(G, true);
    if (G->called) G->inst_calls[v] = 1;
    if (in->type && in->type != G->t->t_void) reload_result(G, v);
    G->cur = 0;
    G->mem_only = false;
}

static void ng_inst_body(NGen *G, IrValue v, IrInst *in) {
    X86 *x = &G->x;
    IrFunc *f = G->f;
    u32 node = in->node;
    u32 nl = in->varying ? NL : 1;
    if (in->type && in->type != G->t->t_void && !leaves(G, in->type)->ok) {
        char tn[96];
        ng_fail(G, node, "values of type %s", TN(G->c, in->type, tn));
        return;
    }
    switch ((IrOp)in->op) {
    case IR_NOP: case IR_PHI: return;
    case IR_BARRIER: call_c(G, (const void *)gang_yield); return;   // the workgroup's other gangs catch up
    case IR_CONST: {
        NLeaf *l = L_(G, v, 0);
        u64 bits = f->consts[in->imm];
        if (l->kind == LF_BOOL) bits = bits ? ~0ull : 0;
        x_mov_imm64(x, RAX, bits);
        if (l->size == 8) x_mov_store64(x, S(G, v, 0, 0), RAX); else x_mov_store32(x, S(G, v, 0, 0), RAX);
        return;
    }
    case IR_UNDEF: {
        x_alu_rr(x, ALU_XOR, RAX, RAX);
        u32 size = slot_size(G, in->type, in->varying);
        for (u32 o = 0; o + 4 <= size; o += 4) x_mov_store32(x, xm(RSP, (i32)(G->voff[v] + o)), RAX);
        return;
    }
    case IR_PARAM: {
        x_mov_load64(x, R10, xm(RSP, F_ARGS));
        copy_layout(G, in->type, RSP, (i32)G->voff[v], in->varying, R10, (i32)param_block_offset(G, f, in->imm), in->varying);
        return;
    }
    case IR_ENTRY_MASK:
        x_mov_load64(x, R10, xm(RSP, F_MASK));
        copy_layout(G, in->type, RSP, (i32)G->voff[v], true, R10, 0, true);
        return;
    case IR_LANE_ID:
        for (u32 k = 0; k < NL; k++) { x_mov_imm64(x, RAX, k); x_mov_store32(x, S(G, v, 0, k), RAX); }
        return;
    case IR_LANE_COUNT:
        x_mov_imm64(x, RAX, NL);
        x_mov_store32(x, S(G, v, 0, 0), RAX);
        return;
    case IR_GLOBAL_ID: case IR_LOCAL_ID: case IR_GROUP_ID: case IR_GROUP_COUNT: case IR_SUBGROUP_ID: {
        ctx_reg(G, R10);
        if (in->op == IR_SUBGROUP_ID) {
            x_mov_load32(x, RAX, xm(R10, CTX_OFF(subgroup)));
            x_mov_store32(x, S(G, v, 0, 0), RAX);
            return;
        }
        for (u32 d = 0; d < 3; d++) {
            if (G->comp_used && !(G->comp_used[v] >> d & 1)) continue;   // global_id.x alone: the rest unread
            if (in->op == IR_GLOBAL_ID || in->op == IR_LOCAL_ID) {
                i32 base = in->op == IR_GLOBAL_ID ? CTX_OFF(global_id) : CTX_OFF(local_id);
                x_vmovdqu_load(x, 0, xm(R10, base + (i32)(d * NL * 4)));
                x_vmovdqu_store(x, S(G, v, d, 0), 0);
            } else {
                i32 base = in->op == IR_GROUP_ID ? CTX_OFF(group_id) : CTX_OFF(group_count);
                x_mov_load32(x, RAX, xm(R10, base + (i32)(d * 4)));
                x_mov_store32(x, S(G, v, d, 0), RAX);
            }
        }
        return;
    }
    case IR_ADD: case IR_SUB: case IR_MUL: case IR_DIV: case IR_REM: case IR_AND: case IR_OR: case IR_XOR:
    case IR_SHL: case IR_SHR: case IR_SAT_ADD: case IR_SAT_SUB: case IR_SAT_MUL: {
        if (vec_binary(G, v, in)) return;
        if (vec_binary64(G, v, in)) return;
        if (vec_udiv32(G, v, in)) return;
        for (u32 li = 0; li < nleaves(G, v); li++) {
            NLeaf *l = L_(G, v, li);
            u32 bl = nleaves(G, in->b) == 1 ? 0 : li;
            for (u32 k = 0; k < nl; k++) {
                u32 ka = vy(G, in->a) ? k : 0, kb = vy(G, in->b) ? k : 0;
                if (l->kind == LF_FLOAT) {
                    ld_f(G, 0, in->a, li, ka);
                    ld_f(G, 1, in->b, bl, kb);
                    float_binary_lane(G, in, node, l->bits == 64);
                    st_f(G, v, li, k, 0);
                } else {
                    ld_int(G, RAX, in->a, li, ka);
                    ld_int(G, RCX, in->b, bl, kb);
                    if (l->kind == LF_BOOL) {
                        if (in->op == IR_AND) x_alu_rr(x, ALU_AND, RAX, RCX);
                        else if (in->op == IR_OR) x_alu_rr(x, ALU_OR, RAX, RCX);
                        else x_alu_rr(x, ALU_XOR, RAX, RCX);
                    } else {
                        int_binary_lane(G, in, l, node);
                    }
                    st_int(G, v, li, k, RAX);
                }
                if (G->failed) return;
            }
        }
        return;
    }
    case IR_EQ: case IR_NE: case IR_LT: case IR_LE: case IR_GT: case IR_GE: {
        if (vec_compare(G, v, in) || vec_compare64(G, v, in)) return;
        for (u32 li = 0; li < nleaves(G, v); li++) {
            NLeaf *ol = L_(G, in->a, li);
            for (u32 k = 0; k < nl; k++) {
                u32 ka = vy(G, in->a) ? k : 0, kb = vy(G, in->b) ? k : 0;
                if (ol->kind == LF_FLOAT) {
                    ld_f(G, 0, in->a, li, ka);
                    ld_f(G, 1, in->b, li, kb);
                    float_compare_lane(G, in->op, ol->bits == 64);
                } else {
                    ld_int(G, RAX, in->a, li, ka);
                    ld_int(G, RCX, in->b, li, kb);
                    x_alu_rr(x, ALU_CMP, RAX, RCX);
                    bool sg = ol->sg || ol->kind == LF_BOOL;
                    static const int scc[] = { CC_E, CC_NE, CC_L, CC_LE, CC_G, CC_GE };
                    static const int ucc[] = { CC_E, CC_NE, CC_B, CC_BE, CC_A, CC_AE };
                    bool_result(G, (sg ? scc : ucc)[in->op - IR_EQ]);
                }
                st_int(G, v, li, k, RAX);
            }
        }
        return;
    }
    case IR_NEG: case IR_NOT:
        if (vec_unary(G, v, in)) return;
        for (u32 li = 0; li < nleaves(G, v); li++) {
            NLeaf *l = L_(G, v, li);
            for (u32 k = 0; k < nl; k++) {
                u32 ka = vy(G, in->a) ? k : 0;
                if (l->kind == LF_FLOAT) {
                    if (l->bits == 64) {   // flip the sign bit, as the interpreter's -x
                        x_mov_load64(x, RAX, S(G, in->a, li, ka));
                        x_mov_imm64(x, RCX, 0x8000000000000000ull);
                        x_alu_rr(x, ALU_XOR, RAX, RCX);
                        x_mov_store64(x, S(G, v, li, k), RAX);
                        continue;
                    }
                    ld_f(G, 0, in->a, li, ka);
                    x_mov_imm64(x, RAX, 0xBF800000u);   // * -1.0: flushes a denormal input like the interpreter
                    x_movq_x_r(x, 1, RAX);
                    x_fop(x, false, 0x59, 0, 1);
                    st_f(G, v, li, k, 0);
                } else {
                    ld_int(G, RAX, in->a, li, ka);
                    if (in->op == IR_NEG) x_neg(x, RAX); else x_not(x, RAX);
                    st_int(G, v, li, k, RAX);
                }
            }
        }
        return;
    case IR_CONVERT:
        if (vec_convert(G, v, in) || vec_convert_int(G, v, in)) return;
        for (u32 li = 0; li < nleaves(G, v); li++) for (u32 k = 0; k < nl; k++) gen_convert_lane(G, in, v, li, k);
        return;
    case IR_BITCAST: {
        // Through memory layout: write the source lane, read the target lane.
        if (slot_size(G, vt_(G, in->a), false) > 128 || type_size(G->c, in->type) > 128) { ng_fail(G, node, "large bitcasts"); return; }
        for (u32 k = 0; k < nl; k++) {
            x_alu_rr(x, ALU_XOR, RAX, RAX);
            for (u32 o = 0; o < 16; o++) x_mov_store64(x, xm(RSP, F_SCRATCH + 256 + (i32)(o * 8)), RAX);
            lane_to_mem(G, in->a, vy(G, in->a) ? k : 0, RSP, F_SCRATCH + 256);
            mem_to_lane(G, v, k, RSP, F_SCRATCH + 256);
        }
        return;
    }
    case IR_SPLAT:
        for (u32 li = 0; li < nleaves(G, v); li++) copy_leaf(G, v, li, in->a, 0);
        return;
    case IR_SELECT:
        if (vec_select(G, v, in)) return;
        for (u32 li = 0; li < nleaves(G, v); li++) {
            u32 cl = nleaves(G, in->a) == 1 ? 0 : li;
            u32 size = L_(G, v, li)->size;
            for (u32 k = 0; k < nl; k++) {
                if (size == 8) { x_mov_load64(x, RAX, S(G, in->b, li, vy(G, in->b) ? k : 0)); x_mov_load64(x, RCX, S(G, in->c, li, vy(G, in->c) ? k : 0)); }
                else { x_mov_load32(x, RAX, S(G, in->b, li, vy(G, in->b) ? k : 0)); x_mov_load32(x, RCX, S(G, in->c, li, vy(G, in->c) ? k : 0)); }
                x_cmp_mem32_imm(x, S(G, in->a, cl, vy(G, in->a) ? k : 0), 0);
                x_cmov(x, CC_E, RAX, RCX);
                if (size == 8) x_mov_store64(x, S(G, v, li, k), RAX); else x_mov_store32(x, S(G, v, li, k), RAX);
            }
        }
        return;
    case IR_EXTRACT: {
        u32 first = member_leaf(G, vt_(G, in->a), in->imm);
        for (u32 li = 0; li < nleaves(G, v); li++) copy_leaf(G, v, li, in->a, first + li);
        return;
    }
    case IR_INSERT: {
        u32 first = member_leaf(G, in->type, in->imm);
        u32 n = nleaves(G, in->b);
        for (u32 li = 0; li < nleaves(G, v); li++) {
            if (li >= first && li < first + n) copy_leaf(G, v, li, in->b, li - first);
            else copy_leaf(G, v, li, in->a, li);
        }
        return;
    }
    case IR_MAKE: {
        u32 *items = ir_list_items(f, in->list);
        u32 n = ir_list_count(f, in->list);
        for (u32 i = 0; i < n; i++) {
            u32 first = member_leaf(G, in->type, i);
            for (u32 j = 0; j < nleaves(G, items[i]); j++) copy_leaf(G, v, first + j, items[i], j);
        }
        return;
    }
    case IR_SWIZZLE: {
        u32 count = in->imm & 15;
        for (u32 i = 0; i < count; i++) copy_leaf(G, v, i, in->a, (in->imm >> (4 + 2 * i)) & 3);
        return;
    }
    case IR_EXTRACT_DYN: case IR_INSERT_DYN: {
        TypeId agg = vt_(G, in->a);
        const Type *ty = type_get(G->t, agg);
        u32 count = (u32)ty->count;
        if (ty->kind == TY_MATRIX) { ng_fail(G, node, "indexing a matrix at run time"); return; }
        u32 m = leaves(G, ty->elem)->n;
        if (in->op == IR_INSERT_DYN) for (u32 li = 0; li < nleaves(G, v); li++) copy_leaf(G, v, li, in->a, li);
        for (u32 k = 0; k < nl; k++) {
            u32 skip = x_label(x), done = x_label(x);
            ld_int(G, RAX, in->b, 0, vy(G, in->b) ? k : 0);
            x_alu_imm(x, ALU_CMP, RAX, (i32)count);
            x_jcc(x, CC_AE, skip);
            for (u32 j = 0; j < m; j++) {
                NLeaf *l = &leaves(G, ty->elem)->l[j];
                bool av = vy(G, in->a);
                u32 block = l->size * (av ? NL : 1);
                // Element e's leaf j is at leaf index e*m + j: same size and stride for every e.
                x_mov_rr(x, R10, RAX);
                x_mov_imm64(x, RCX, block * m);
                x_imul_rr(x, R10, RCX);
                XMem elem = S(G, in->a, j, av ? k : 0);
                elem.index = R10;
                if (in->op == IR_EXTRACT_DYN) {
                    if (l->size == 8) { x_mov_load64(x, RCX, elem); x_mov_store64(x, S(G, v, j, k), RCX); }
                    else { x_mov_load32(x, RCX, elem); x_mov_store32(x, S(G, v, j, k), RCX); }
                } else {
                    XMem dst = S(G, v, j, k);
                    dst.index = R10;
                    XMem src = S(G, in->c, j, vy(G, in->c) ? k : 0);
                    if (l->size == 8) { x_mov_load64(x, RCX, src); x_mov_store64(x, dst, RCX); }
                    else { x_mov_load32(x, RCX, src); x_mov_store32(x, dst, RCX); }
                }
            }
            x_jmp(x, done);
            x_place(x, skip);
            if (in->op == IR_EXTRACT_DYN) {
                x_alu_rr(x, ALU_XOR, RCX, RCX);
                for (u32 j = 0; j < m; j++) {
                    if (L_(G, v, j)->size == 8) x_mov_store64(x, S(G, v, j, k), RCX); else x_mov_store32(x, S(G, v, j, k), RCX);
                }
            }
            x_place(x, done);
        }
        return;
    }
    case IR_BITS_GET: case IR_BITS_SET: case IR_CONCAT: {
        for (u32 k = 0; k < nl; k++) {
            if (in->op == IR_CONCAT) {
                u32 *items = ir_list_items(f, in->list);
                u32 n = ir_list_count(f, in->list);
                x_alu_rr(x, ALU_XOR, R8, R8);
                for (u32 i = 0; i < n; i++) {
                    NLeaf *pl = L_(G, items[i], 0);
                    ld_int(G, RAX, items[i], 0, vy(G, items[i]) ? k : 0);
                    if (pl->bits < 64) { x_mov_imm64(x, RCX, (1ull << pl->bits) - 1); x_alu_rr(x, ALU_AND, RAX, RCX); }
                    if (pl->bits < 64) x_shift_imm(x, SH_SHL, R8, (u8)pl->bits); else x_alu_rr(x, ALU_XOR, R8, R8);
                    x_alu_rr(x, ALU_OR, R8, RAX);
                }
                x_mov_rr(x, RAX, R8);
                st_int(G, v, 0, k, RAX);
                continue;
            }
            bool get = in->op == IR_BITS_GET;
            NLeaf *bl = L_(G, in->a, 0);
            IrValue offv = get ? in->b : in->c;
            u64 wmask = in->imm >= 64 ? ~0ull : (1ull << in->imm) - 1;
            u32 big = x_label(x), done = x_label(x);
            ld_int(G, R8, in->a, 0, vy(G, in->a) ? k : 0);
            if (bl->bits < 64) { x_mov_imm64(x, RAX, (1ull << bl->bits) - 1); x_alu_rr(x, ALU_AND, R8, RAX); }
            ld_int(G, RCX, offv, 0, vy(G, offv) ? k : 0);
            x_alu_imm(x, ALU_CMP, RCX, 64);
            x_jcc(x, CC_AE, big);
            x_mov_imm64(x, R9, wmask);
            if (get) {
                x_mov_rr(x, RAX, R8);
                x_shift_cl(x, SH_SHR, RAX);
                x_alu_rr(x, ALU_AND, RAX, R9);
            } else {
                ld_int(G, RDX, in->b, 0, vy(G, in->b) ? k : 0);
                x_alu_rr(x, ALU_AND, RDX, R9);
                x_shift_cl(x, SH_SHL, RDX);
                x_shift_cl(x, SH_SHL, R9);         // the field's mask in place
                x_mov_rr(x, RAX, R9);
                x_not(x, RAX);
                x_alu_rr(x, ALU_AND, RAX, R8);
                x_alu_rr(x, ALU_AND, RDX, R9);
                x_alu_rr(x, ALU_OR, RAX, RDX);
            }
            x_jmp(x, done);
            x_place(x, big);
            if (get) x_alu_rr(x, ALU_XOR, RAX, RAX);   // bits past 64 read as 0
            else x_mov_rr(x, RAX, R8);
            x_place(x, done);
            st_int(G, v, 0, k, RAX);
        }
        return;
    }
    case IR_SLICE_MAKE:
        copy_leaf(G, v, 0, in->a, 0);
        copy_leaf(G, v, 1, in->b, 0);
        return;
    case IR_SLICE_PTR: case IR_SLICE_LEN:
        copy_leaf(G, v, 0, in->a, in->op == IR_SLICE_LEN ? 1 : 0);
        return;
    case IR_ELEM_ADDR: case IR_FIELD_ADDR: {
        if (G->elided[v]) return;   // its contiguous loads and stores compute lane 0's address themselves
        if (vec_addr(G, v, in)) return;
        u64 es = in->op == IR_ELEM_ADDR ? type_size(G->c, type_get(G->t, in->type)->elem) : 0;
        for (u32 k = 0; k < nl; k++) {
            ld_int(G, R10, in->a, 0, vy(G, in->a) ? k : 0);
            if (in->op == IR_ELEM_ADDR) {
                ld_int(G, RAX, in->b, 0, vy(G, in->b) ? k : 0);
                x_mov_imm64(x, RCX, es);
                x_imul_rr(x, RAX, RCX);
            } else {
                x_mov_imm64(x, RAX, in->imm);
            }
            x_alu_rr(x, ALU_ADD, RAX, R10);
            x_mov_store64(x, S(G, v, 0, k), RAX);
        }
        return;
    }
    case IR_LOAD: case IR_STORE: {
        if (contig_vec_ok(G, in)) { gen_contiguous(G, v, in); return; }
        if (in->op == IR_LOAD && in->varying && vy(G, in->a) && one_plain_leaf(G, in->type)) { gen_gather(G, v, in); return; }
        if (in->op == IR_STORE && vy(G, in->a) && one_plain_leaf(G, vt_(G, in->b))) { gen_scatter(G, in); return; }
        bool load = in->op == IR_LOAD;
        IrValue val = load ? v : in->b;
        bool per_lane = vy(G, in->a) || (!load && vy(G, in->b)) || (load && in->varying);
        if (!per_lane) {
            u32 skip = any_guard(G, in->c);
            ld_int(G, R10, in->a, 0, 0);
            if (load) mem_to_lane(G, v, 0, R10, 0); else lane_to_mem(G, val, 0, R10, 0);
            lane_guard_end(G, skip);
            return;
        }
        for (u32 k = 0; k < NL; k++) {
            u32 skip = lane_guard(G, in->c, k);
            ld_int(G, R10, in->a, 0, vy(G, in->a) ? k : 0);
            if (load) mem_to_lane(G, v, k, R10, 0); else lane_to_mem(G, val, vy(G, val) ? k : 0, R10, 0);
            lane_guard_end(G, skip);
        }
        return;
    }
    case IR_ALLOCA: {
        u64 es = type_size(G->c, type_get(G->t, in->type)->elem);
        for (u32 k = 0; k < nl; k++) {
            x_lea(x, RAX, xm(RSP, (i32)(G->alloca_mem[v] + es * k)));
            x_mov_store64(x, S(G, v, 0, k), RAX);
        }
        return;
    }
    case IR_SHARED_ADDR:
        ctx_reg(G, R10);
        x_mov_load64(x, RAX, xm(R10, CTX_OFF(shared)));
        x_alu_imm(x, ALU_ADD, RAX, (i32)in->imm);
        x_mov_store64(x, S(G, v, 0, 0), RAX);
        return;
    case IR_DATA_ADDR:
        ng_addr(G, RAX, ng_sym(G, NSYM_DATA, G->m->data), (i64)in->imm);
        x_mov_store64(x, S(G, v, 0, 0), RAX);
        return;
    case IR_BOUNDS: {
        u32 done = UINT32_MAX;
        if (vy(G, in->a) && L_(G, in->a, 0)->size == 8 && !vy(G, in->b) && (in->flags & 1)) {
            // A contiguous 64-bit index: lane 0's + NL - 1 (not wrapping) below the length.
            u32 lanes = x_label(x);
            done = x_label(x);
            ld_int(G, RAX, in->a, 0, 0);
            x_alu_imm(x, ALU_ADD, RAX, NL - 1);
            x_jcc(x, CC_B, lanes);   // carried: wrapped
            ld_int(G, RCX, in->b, 0, 0);
            x_alu_rr(x, ALU_CMP, RAX, RCX);
            x_jcc(x, CC_B, done);
            x_place(x, lanes);
        }
        if (vy(G, in->a) && L_(G, in->a, 0)->size == 4 && !vy(G, in->b)) done = x_label(x);
        if (done != UINT32_MAX && (in->flags & 1) && L_(G, in->a, 0)->size == 4) {
            // A contiguous index: lane k's is lane 0's + k, so lane 0's + NL - 1
            // below the length (as unsigned 64-bit, so a negative or wrapping
            // index fails this) means every lane is in range.
            int R = yreg(G, in->a, 0);
            if (R >= 0) {
                x_vmovd_rx(x, RAX, R);
                if (L_(G, in->a, 0)->sg) { x_shift_imm(x, SH_SHL, RAX, 32); x_shift_imm(x, SH_SAR, RAX, 32); }
            } else {
                ld_int(G, RAX, in->a, 0, 0);
            }
            x_alu_imm(x, ALU_ADD, RAX, NL - 1);
            ld_int(G, RCX, in->b, 0, 0);
            x_alu_rr(x, ALU_CMP, RAX, RCX);
            x_jcc(x, CC_B, done);
        }
        if (done != UINT32_MAX && L_(G, in->a, 0)->size == 4) {
            // Every active lane at once: unsigned idx >= len, with len below 2^31 (so a
            // negative signed index, as u32, is out of range too). Any failure (or a
            // larger length) takes the per-lane code, which reports the lane.
            u32 slow = x_label(x);
            ld_int(G, RAX, in->b, 0, 0);
            x_mov_imm64(x, RCX, 0x7FFFFFFF);
            x_alu_rr(x, ALU_CMP, RAX, RCX);
            x_jcc(x, CC_A, slow);
            x_test_rr(x, RAX, RAX);
            x_jcc(x, CC_E, slow);
            x_alu_imm(x, ALU_SUB, RAX, 1);
            x_alu_imm(x, ALU_XOR, RAX, (i32)0x80000000);
            x_vmovd_xr(x, 1, RAX);
            x_vpbroadcastd_rr(x, 1, 1);                       // (len - 1) ^ sign
            ld_y(G, 0, in->a, 0);
            y_const(G, 2, 0x80000000u);
            x_vop_rrr(x, VEX_0F, VEX_66, 0xEF, 0, 0, 2);      // idx ^ sign
            x_vop_rrr(x, VEX_0F, VEX_66, 0x66, 0, 0, 1);      // idx > len - 1: out of range
            if (in->c) { ld_y(G, 1, in->c, 0); x_vps(x, VPS_AND, 0, 0, 1); }
            x_vmovmskps(x, RAX, 0);
            x_test_rr(x, RAX, RAX);
            x_jcc(x, CC_E, done);
            x_place(x, slow);
        }
        // The per-lane check is the cold path: an index or mask in a register is
        // written to its slot here, so the hot path need not keep the slot.
        bool spill_a = done != UINT32_MAX && yreg(G, in->a, 0) >= 0;
        bool spill_c = done != UINT32_MAX && in->c && vy(G, in->c) && yreg(G, in->c, 0) >= 0;
        if (spill_a) x_vmovdqu_store(x, SA(G, in->a, 0, 0), yreg(G, in->a, 0));
        if (spill_c) x_vmovdqu_store(x, SA(G, in->c, 0, 0), yreg(G, in->c, 0));
        for (u32 k = 0; k < NL; k++) {
            if (k > 0 && !vy(G, in->a) && !vy(G, in->b)) break;
            u32 skip = UINT32_MAX, ok = x_label(x);
            if (spill_c) {
                skip = x_label(x);
                x_cmp_mem32_imm(x, SA(G, in->c, 0, k), 0);
                x_jcc(x, CC_E, skip);
            } else {
                skip = lane_guard(G, in->c, k);
            }
            if (spill_a) {
                if (L_(G, in->a, 0)->sg) x_movsxd_load(x, RAX, SA(G, in->a, 0, k)); else x_mov_load32(x, RAX, SA(G, in->a, 0, k));
            } else {
                ld_int(G, RAX, in->a, 0, vy(G, in->a) ? k : 0);
            }
            ld_int(G, RCX, in->b, 0, vy(G, in->b) ? k : 0);
            x_alu_rr(x, ALU_CMP, RAX, RCX);
            x_jcc(x, CC_B, ok);
            ctx_reg(G, R11);
            x_mov_store64(x, xm(R11, CTX_OFF(fail_a)), RAX);
            x_mov_store64(x, xm(R11, CTX_OFF(fail_b)), RCX);
            fail_exit(G, 1, node, k);
            x_place(x, ok);
            lane_guard_end(G, skip);
        }
        if (done != UINT32_MAX) x_place(x, done);
        return;
    }
    case IR_EXPECT:
        for (u32 k = 0; k < NL; k++) {
            if (k > 0 && !vy(G, in->a) && !(in->c && vy(G, in->c))) break;
            u32 skip = lane_guard(G, in->c, k), ok = x_label(x);
            x_cmp_mem32_imm(x, S(G, in->a, 0, vy(G, in->a) ? k : 0), 0);
            x_jcc(x, CC_NE, ok);
            fail_exit(G, 3, node, k);
            x_place(x, ok);
            lane_guard_end(G, skip);
        }
        return;
    case IR_MATH: {
        if (vec_math(G, v, in)) return;
        TypeId at = vt_(G, in->a);
        NLeaf *l0 = &leaves(G, at)->l[0];
        bool fl = l0->kind == LF_FLOAT;
        bool dbl = fl && l0->bits == 64;
        u32 kind = in->imm;
        if (kind == MATH_DOT || kind == MATH_LENGTH || kind == MATH_NORMALIZE || kind == MATH_CROSS) {
            u32 n = leaves(G, at)->n;
            for (u32 k = 0; k < nl; k++) {
                u32 ka = vy(G, in->a) ? k : 0, kb = in->b && vy(G, in->b) ? k : 0;
                if (kind == MATH_CROSS) {
                    for (u32 i = 0; i < 3; i++) {
                        u32 j = (i + 1) % 3, q = (i + 2) % 3;
                        ld_f(G, 0, in->a, j, ka); ld_f(G, 1, in->b, q, kb); x_fop(x, dbl, 0x59, 0, 1);
                        ld_f(G, 2, in->a, q, ka); ld_f(G, 3, in->b, j, kb); x_fop(x, dbl, 0x59, 2, 3);
                        x_fop(x, dbl, 0x5C, 0, 2);
                        st_f(G, v, i, k, 0);
                    }
                    continue;
                }
                // acc = 0; acc += a[i] * b[i], every step rounded (and flushed).
                x_alu_rr(x, ALU_XOR, RAX, RAX);
                x_movq_x_r(x, 4, RAX);
                for (u32 i = 0; i < n; i++) {
                    ld_f(G, 0, in->a, i, ka);
                    if (kind == MATH_DOT) ld_f(G, 1, in->b, i, kb); else ld_f(G, 1, in->a, i, ka);
                    x_fop(x, dbl, 0x59, 0, 1);
                    x_fop(x, dbl, 0x58, 4, 0);
                }
                if (kind == MATH_DOT) { st_f(G, v, 0, k, 4); continue; }
                x_fop(x, dbl, 0x51, 4, 4);   // sqrt
                if (kind == MATH_LENGTH) { st_f(G, v, 0, k, 4); continue; }
                for (u32 i = 0; i < n; i++) {
                    ld_f(G, 0, in->a, i, ka);
                    x_fop(x, dbl, 0x5E, 0, 4);
                    st_f(G, v, i, k, 0);
                }
            }
            return;
        }
        for (u32 li = 0; li < nleaves(G, v); li++) {
            NLeaf *l = L_(G, in->a, li);
            for (u32 k = 0; k < nl; k++) {
                u32 ka = vy(G, in->a) ? k : 0, kb = in->b && vy(G, in->b) ? k : 0, kc = in->c && vy(G, in->c) ? k : 0;
                u32 bli = in->b && nleaves(G, in->b) == 1 ? 0 : li;
                if (fl) {
                    ld_f(G, 0, in->a, li, ka);
                    if (in->b) ld_f(G, 1, in->b, bli, kb);
                    if (in->c) ld_f(G, 2, in->c, li, kc);
                    switch (kind) {
                    case MATH_SQRT:  x_fop(x, dbl, 0x51, 0, 0); break;
                    case MATH_FLOOR: x_rounds(x, dbl, 0, 0, 9); break;
                    case MATH_CEIL:  x_rounds(x, dbl, 0, 0, 10); break;
                    case MATH_ROUND: x_rounds(x, dbl, 0, 0, 8); break;
                    case MATH_ABS:
                        if (!dbl) flush_xmm(G, 0, false);
                        x_movq_r_x(x, RAX, 0);
                        x_mov_imm64(x, RCX, dbl ? 0x7FFFFFFFFFFFFFFFull : 0x7FFFFFFFu);
                        x_alu_rr(x, ALU_AND, RAX, RCX);
                        x_movq_x_r(x, 0, RAX);
                        break;
                    case MATH_MIN: float_min_max_lane(G, false, dbl); break;
                    case MATH_MAX: float_min_max_lane(G, true, dbl); break;
                    case MATH_CLAMP:
                        float_min_max_lane(G, true, dbl);
                        x_sse_rr(x, 0, 0x0F28, 1, 2, false);   // movaps xmm1, xmm2
                        float_min_max_lane(G, false, dbl);
                        break;
                    case MATH_FMA: case MATH_SIN: case MATH_COS: case MATH_EXP: case MATH_LOG: case MATH_POW: {
                        if (dbl) {
                            call_c(G, kind == MATH_FMA ? (const void *)nh_fma : kind == MATH_SIN ? (const void *)nh_sin
                                    : kind == MATH_COS ? (const void *)nh_cos : kind == MATH_EXP ? (const void *)nh_exp
                                    : kind == MATH_LOG ? (const void *)nh_log : (const void *)nh_pow);
                            break;
                        }
                        flush_xmm(G, 0, false);
                        if (in->b) flush_xmm(G, 1, false);
                        if (in->c) flush_xmm(G, 2, false);
                        const void *fn = kind == MATH_FMA ? (const void *)nh_fmaf : kind == MATH_SIN ? (const void *)nh_sinf
                                       : kind == MATH_COS ? (const void *)nh_cosf : kind == MATH_EXP ? (const void *)nh_expf
                                       : kind == MATH_LOG ? (const void *)nh_logf : (const void *)nh_powf;
                        call_c(G, fn);
                        flush_xmm(G, 0, false);
                    } break;
                    default: ng_fail(G, node, "%s on floats", ir_math_names[kind]); return;
                    }
                    st_f(G, v, li, k, 0);
                    continue;
                }
                ld_int(G, RAX, in->a, li, ka);
                if (in->b) ld_int(G, RCX, in->b, bli, kb);
                if (in->c) ld_int(G, RDX, in->c, li, kc);
                NLeaf *rl = L_(G, v, li);
                switch (kind) {
                case MATH_ABS: {
                    x_mov_rr(x, RCX, RAX);
                    x_neg(x, RCX);
                    if (l->sg) { x_test_rr(x, RAX, RAX); x_cmov(x, CC_S, RAX, RCX); }
                } break;
                case MATH_MIN: x_alu_rr(x, ALU_CMP, RCX, RAX); x_cmov(x, l->sg ? CC_L : CC_B, RAX, RCX); break;
                case MATH_MAX: x_alu_rr(x, ALU_CMP, RCX, RAX); x_cmov(x, l->sg ? CC_G : CC_A, RAX, RCX); break;
                case MATH_CLAMP:
                    x_alu_rr(x, ALU_CMP, RAX, RCX); x_cmov(x, l->sg ? CC_L : CC_B, RAX, RCX);
                    x_alu_rr(x, ALU_CMP, RAX, RDX); x_cmov(x, l->sg ? CC_G : CC_A, RAX, RDX);
                    break;
                case MATH_POPCOUNT: case MATH_CLZ: case MATH_CTZ: {
                    if (l->bits < 64) { x_mov_imm64(x, RCX, (1ull << l->bits) - 1); x_alu_rr(x, ALU_AND, RAX, RCX); }
                    if (kind == MATH_POPCOUNT) x_popcnt(x, RAX, RAX);
                    else if (kind == MATH_CLZ) { x_lzcnt(x, RAX, RAX); x_alu_imm(x, ALU_SUB, RAX, (i32)(64 - l->bits)); }
                    else {
                        x_tzcnt(x, RAX, RAX);
                        x_mov_imm64(x, RCX, l->bits);
                        x_alu_rr(x, ALU_CMP, RAX, RCX);
                        x_cmov(x, CC_A, RAX, RCX);
                    }
                } break;
                case MATH_BIT_REVERSE: case MATH_BYTE_SWAP: case MATH_ROTL: case MATH_ROTR:
                    x_mov_rr(x, R8, RCX);   // amount (rotations)
                    x_mov_rr(x, RCX, RAX);
                    x_mov_rr(x, RDX, R8);
                    x_mov_imm64(x, R8, (kind == MATH_BIT_REVERSE ? LANE_BITOP_REVERSE : kind == MATH_BYTE_SWAP ? LANE_BITOP_BYTE_SWAP
                                        : kind == MATH_ROTL ? LANE_BITOP_ROTL : LANE_BITOP_ROTR) << 8 | l->bits);
                    call_c(G, (const void *)nh_bitop);
                    break;
                default: ng_fail(G, node, "%s on integers", ir_math_names[kind]); return;
                }
                st_int(G, v, li, k, RAX);
                (void)rl;
            }
        }
        return;
    }
    case IR_ANY: case IR_ALL: case IR_NONE: case IR_BALLOT: case IR_ACTIVE_COUNT: case IR_FIRST_ACTIVE: {
        if (in->op == IR_ALL) {
            // all: every active lane true -> no active lane false.
            ld_y(G, 0, in->a, 0);
            if (in->c) ld_y(G, 1, in->c, 0); else x_vop_rrr(x, VEX_0F, VEX_66, 0x76, 1, 1, 1);
            x_vps(x, VPS_ANDN, 0, 0, 1);   // ~a & mask
            x_vmovmskps(x, RAX, 0);
            x_test_rr(x, RAX, RAX);
            bool_result(G, CC_E);
            st_int(G, v, 0, 0, RAX);
            return;
        }
        bool count = in->op == IR_ACTIVE_COUNT || in->op == IR_FIRST_ACTIVE;
        lane_bits(G, count ? 0 : in->a, in->c);
        switch (in->op) {
        case IR_ANY:  x_test_rr(x, RAX, RAX); bool_result(G, CC_NE); break;
        case IR_NONE: x_test_rr(x, RAX, RAX); bool_result(G, CC_E); break;
        case IR_BALLOT: break;
        case IR_ACTIVE_COUNT: x_popcnt(x, RAX, RAX); break;
        default:
            x_alu_imm(x, ALU_OR, RAX, 1 << NL);   // none active: lane_count
            x_tzcnt(x, RAX, RAX);
            break;
        }
        st_int(G, v, 0, 0, RAX);
        return;
    }
    case IR_REDUCE: gen_reduce(G, v, in); return;
    case IR_PREFIX_ADD:
        for (u32 li = 0; li < nleaves(G, v); li++) {
            NLeaf *l = L_(G, v, li);
            if (l->kind == LF_FLOAT) { x_alu_rr(x, ALU_XOR, RAX, RAX); x_movq_x_r(x, 4, RAX); }
            else x_alu_rr(x, ALU_XOR, R8, R8);
            for (u32 k = 0; k < NL; k++) {
                if (l->kind == LF_FLOAT) st_f(G, v, li, k, 4); else { x_mov_rr(x, RAX, R8); st_int(G, v, li, k, RAX); }
                u32 skip = lane_guard(G, in->c, k);
                if (l->kind == LF_FLOAT) { ld_f(G, 0, in->a, li, vy(G, in->a) ? k : 0); x_fop(x, l->bits == 64, 0x58, 4, 0); }
                else { ld_int(G, RAX, in->a, li, vy(G, in->a) ? k : 0); x_alu_rr(x, ALU_ADD, R8, RAX); norm_reg(G, R8, l); }
                lane_guard_end(G, skip);
            }
        }
        return;
    case IR_BROADCAST_FIRST: case IR_EXTRACT_LANE: {
        if (in->op == IR_BROADCAST_FIRST) {
            lane_bits(G, 0, in->c);
            u32 some = x_label(x);
            x_test_rr(x, RAX, RAX);
            x_jcc(x, CC_NE, some);
            x_mov_imm64(x, RAX, 1);   // none active: lane 0
            x_place(x, some);
            x_tzcnt(x, RAX, RAX);
        } else {
            ld_int(G, RAX, in->b, 0, 0);
            x_alu_imm(x, ALU_AND, RAX, NL - 1);
        }
        copy_from_lane_reg(G, v, 0, in->a);
        return;
    }
    case IR_SHUFFLE: case IR_ROTATE:
        for (u32 k = 0; k < NL; k++) {
            ld_int(G, RAX, in->b, 0, vy(G, in->b) ? k : 0);
            if (in->op == IR_ROTATE) x_alu_imm(x, ALU_ADD, RAX, (i32)k);
            x_alu_imm(x, ALU_AND, RAX, NL - 1);
            copy_from_lane_reg(G, v, k, in->a);
        }
        return;
    case IR_CALL: {
        IrFunc *g = G->m->fns[in->imm];
        if (g->kind == FK_KERNEL) { ng_fail(G, node, "calling a kernel"); return; }
        u32 *items = ir_list_items(f, in->list);
        u32 n = ir_list_count(f, in->list);
        u32 off = 0;
        for (u32 i = 0; i < n && i < g->param_count; i++) {
            bool pv = g->kind != FK_FN && g->param_varying[i];
            need_slot(G, items[i]);
            copy_layout(G, g->param_types[i], RSP, (i32)(G->call_area + off), pv, RSP, (i32)G->voff[items[i]], vy(G, items[i]));
            off += slot_size(G, g->param_types[i], pv);
        }
        u32 mask_off = G->call_area + off;
        if (g->kind == FK_SPMD) {
            need_slot(G, in->c);
            if (in->c) copy_layout(G, G->t->t_bool, RSP, (i32)mask_off, true, RSP, (i32)G->voff[in->c], vy(G, in->c));
            else {
                x_mov_imm64(x, RAX, 0xFFFFFFFFu);
                for (u32 k = 0; k < NL; k++) x_mov_store32(x, xm(RSP, (i32)(mask_off + 4 * k)), RAX);
            }
        }
        x_lea(x, RCX, xm(RSP, (i32)G->call_area));
        if (in->type && in->type != G->t->t_void) x_lea(x, RDX, xm(RSP, (i32)G->voff[v]));
        else x_alu_rr(x, ALU_XOR, RDX, RDX);
        x_mov_load64(x, R8, xm(RSP, F_CTX));
        x_lea(x, R9, xm(RSP, (i32)mask_off));
        x_call_label(x, native_fn_label(G, in->imm));
        G->called = true;
        // A failure inside the call ends this function too.
        ctx_reg(G, R10);
        x_cmp_mem32_imm(x, xm(R10, CTX_OFF(failed)), 0);
        x_jcc(x, CC_NE, G->exit_label);
        return;
    }
    case IR_MATMUL: {
        // Element (r, c) = sum over j of A(r, j) * B(j, c), from 0.0, every step
        // rounded: the interpreter's order. Matrices are column-major leaves.
        TypeId at = vt_(G, in->a), bt = vt_(G, in->b);
        const Type ta = *type_get(G->t, at), tb = *type_get(G->t, bt);
        bool dbl = L_(G, in->a, 0)->bits == 64;
        u32 a_rows = ta.kind == TY_MATRIX ? ta.bits : 1, a_cols = (u32)ta.count;
        u32 b_rows = tb.kind == TY_MATRIX ? tb.bits : (u32)tb.count, b_cols = tb.kind == TY_MATRIX ? (u32)tb.count : 1;
        for (u32 k = 0; k < nl; k++) {
            u32 ka = vy(G, in->a) ? k : 0, kb = vy(G, in->b) ? k : 0;
            for (u32 cc = 0; cc < b_cols; cc++) {
                for (u32 r = 0; r < a_rows; r++) {
                    x_alu_rr(x, ALU_XOR, RAX, RAX);
                    x_movq_x_r(x, 4, RAX);
                    for (u32 j = 0; j < a_cols; j++) {
                        ld_f(G, 0, in->a, j * a_rows + r, ka);
                        ld_f(G, 1, in->b, cc * b_rows + j, kb);
                        x_fop(x, dbl, 0x59, 0, 1);
                        x_fop(x, dbl, 0x58, 4, 0);
                    }
                    st_f(G, v, cc * a_rows + r, k, 4);
                }
            }
        }
        return;
    }
    case IR_GLOBAL_ADDR:
        G->global_used[in->imm] = 1;
        if (G->obj) {
            // Executables: every module variable has a place in the globals block.
            if (!G->global_off[in->imm]) {
                u64 size = type_size(G->c, G->m->globals[in->imm].type);
                G->global_off[in->imm] = G->globals_size + 1;
                G->globals_size += (u32)((size + 15) & ~15ull);
            }
            ng_addr(G, RAX, ng_sym(G, NSYM_GLOBALS, NULL), G->global_off[in->imm] - 1);
            x_mov_store64(x, S(G, v, 0, 0), RAX);
            return;
        }
        // The JIT: module variables live in the interpreter's memory; the
        // dispatch fills the kernel's table with their addresses.
        x_mov_imm64(x, RAX, (u64)(uintptr_t)&G->global_table[in->imm]);
        x_mov_load64(x, RAX, xm(RAX, 0));
        x_mov_store64(x, S(G, v, 0, 0), RAX);
        return;
    case IR_CALL_EXTERN: ng_call_extern(G, v, in); return;
    case IR_GPU_SPIRV: {
        // The words go in the object's constant data, once per kernel.
        if (!G->obj) { ng_fail(G, node, "gpu.spirv inside a kernel"); return; }
        IrFunc *k = G->m->fns[in->imm];
        if (!k->spv_data_at) {
            u32 errors = G->c->diags->error_count;
            if (!kernel_spirv(G->c, G->m, in->imm, module_gpu_lanes(G->c, G->f->module))) {
                if (G->c->diags->error_count == errors) ng_fail(G, node, "this kernel as SPIR-V");
                G->failed = true;
                return;
            }
            u64 at = data_reserve(G->m, (u64)k->spv_count * 4, 4);
            memcpy(G->m->data + at, k->spv_words, (size_t)k->spv_count * 4);
            k->spv_data_at = (u32)at + 1;
        }
        ng_addr(G, RAX, ng_sym(G, NSYM_DATA, G->m->data), (i64)(k->spv_data_at - 1));
        x_mov_store64(x, S(G, v, 0, 0), RAX);
        x_mov_imm64(x, RAX, k->spv_count);
        x_mov_store64(x, S(G, v, 1, 0), RAX);
        return;
    }
    case IR_DISPATCH: {
        if (!G->obj) { ng_fail(G, node, "cpu.dispatch inside a kernel"); return; }
        if (in->varying) { ng_fail(G, node, "cpu.dispatch from SPMD code"); return; }
        IrFunc *k = G->m->fns[in->imm];
        u32 *items = ir_list_items(f, in->list);
        u32 n = ir_list_count(f, in->list);
        // The kernel's arguments in its slot layout, in the call area.
        u32 off = 0;
        for (u32 i = 0; i + 1 < n && i < k->param_count; i++) {
            bool pv = k->param_varying[i];
            need_slot(G, items[i + 1]);
            copy_layout(G, k->param_types[i], RSP, (i32)(G->call_area + off), pv, RSP, (i32)G->voff[items[i + 1]], vy(G, items[i + 1]));
            off += slot_size(G, k->param_types[i], pv);
        }
        // The LaneDispatch descriptor at the start of the scratch area.
        enum { D = F_SCRATCH };
        x_lea_label(x, RAX, native_fn_label(G, in->imm));
        x_mov_store64(x, xm(RSP, D + (i32)offsetof(LaneDispatch, fn)), RAX);
        x_lea(x, RAX, xm(RSP, (i32)G->call_area));
        x_mov_store64(x, xm(RSP, D + (i32)offsetof(LaneDispatch, args)), RAX);
        u32 count_dims = nleaves(G, items[0]);
        for (u32 d = 0; d < 3; d++) {
            if (d < count_dims) x_mov_load32(x, RAX, S(G, items[0], d, 0)); else x_mov_imm64(x, RAX, 1);
            x_mov_store32(x, xm(RSP, D + (i32)offsetof(LaneDispatch, count) + (i32)(4 * d)), RAX);
            x_mov_imm64(x, RAX, k->group[d] ? k->group[d] : 1);
            x_mov_store32(x, xm(RSP, D + (i32)offsetof(LaneDispatch, group) + (i32)(4 * d)), RAX);
        }
        x_mov_imm64(x, RAX, k->shared_size);
        x_mov_store32(x, xm(RSP, D + (i32)offsetof(LaneDispatch, shared_size)), RAX);
        x_mov_imm64(x, RAX, kernel_uses_barrier(k));
        x_mov_store32(x, xm(RSP, D + (i32)offsetof(LaneDispatch, barrier)), RAX);
        // The pool: cpu.dispatch's first argument points to a cpu.Pool, whose handle comes first.
        x_mov_imm64(x, RAX, 0);
        if (in->a) {
            need_slot(G, in->a);
            x_mov_load64(x, RAX, S(G, in->a, 0, 0));
            x_mov_load64(x, RAX, xm(RAX, 0));
        }
        x_mov_store64(x, xm(RSP, D + (i32)offsetof(LaneDispatch, pool)), RAX);
        x_mov_load64(x, RCX, xm(RSP, F_CTX));
        x_lea(x, RDX, xm(RSP, D));
        ng_addr(G, RAX, ng_sym(G, "lane_dispatch", NULL), 0);
        x_vzeroupper(x);
        x_call_reg(x, RAX);
        G->called = true;
        // A failed kernel fails the caller.
        ctx_reg(G, R10);
        x_cmp_mem32_imm(x, xm(R10, CTX_OFF(failed)), 0);
        x_jcc(x, CC_NE, G->exit_label);
        return;
    }
    case IR_INTRINSIC: {
        u32 *args = ir_list_items(f, in->list);
        u16 b = (u16)in->imm;
        if (G->obj) {
            if (strncmp(builtin_info[b].name, "gpu.", 4) == 0 && b != B_LOAD && b != B_STORE && b != B_SAMPLE_LOD) {
                // The GPU host API: reported once, as a skipped output.
                if (!G->gpu_host) {
                    Unit *u = &G->c->modules[f->module]->units[f->unit];
                    u32 tok = u->ast.token[node];
                    diag_emit(G->c->diags, DIAG_WARNING, 705, u->file, u->toks.offset[tok], u->toks.length[tok],
                              "not built: %s is part of the std.gpu host API, which executables get with roadmap M3",
                              builtin_info[b].name);
                }
                G->gpu_host = true;
                G->failed = true;
                return;
            }
            ng_fail(G, node, "%s in executables", builtin_info[b].name);
            return;
        }
        if (b != B_LOAD && b != B_STORE && b != B_SAMPLE_LOD) { ng_fail(G, node, "%s in native code", builtin_info[b].name); return; }
        // Scratch: coordinates (24 bytes) at +0, the texel (16 bytes) at +32.
        IrValue coord = b == B_SAMPLE_LOD ? args[2] : args[1];
        TypeId texel_type = b == B_STORE ? vt_(G, args[2]) : in->type;
        (void)texel_type;
        u32 lanes = (b == B_STORE) ? NL : nl;
        for (u32 k = 0; k < lanes; k++) {
            if (b == B_STORE && k > 0 && !vy(G, args[0]) && !vy(G, args[1]) && !vy(G, args[2]) && !(in->c && vy(G, in->c))) break;
            u32 skip = b == B_STORE ? lane_guard(G, in->c, k) : UINT32_MAX;
            x_alu_rr(x, ALU_XOR, RAX, RAX);
            for (u32 o = 0; o < 64; o += 8) x_mov_store64(x, xm(RSP, F_SCRATCH + 128 + (i32)o), RAX);
            for (u32 d = 0; d < nleaves(G, coord) && d < 3; d++) {
                if (b == B_SAMPLE_LOD) { x_mov_load32(x, RAX, S(G, coord, d, vy(G, coord) ? k : 0)); x_mov_store32(x, xm(RSP, F_SCRATCH + 128 + (i32)(4 * d)), RAX); }
                else { ld_int(G, RAX, coord, d, vy(G, coord) ? k : 0); x_mov_store64(x, xm(RSP, F_SCRATCH + 128 + (i32)(8 * d)), RAX); }
            }
            if (b == B_STORE) lane_to_mem(G, args[2], vy(G, args[2]) ? k : 0, RSP, F_SCRATCH + 160);
            ld_int(G, RCX, args[0], 0, vy(G, args[0]) ? k : 0);
            if (b == B_SAMPLE_LOD) {
                ld_int(G, RDX, args[1], 0, vy(G, args[1]) ? k : 0);
                x_lea(x, R8, xm(RSP, F_SCRATCH + 128));
                x_lea(x, R9, xm(RSP, F_SCRATCH + 160));
                call_c(G, (const void *)nh_tex_sample);
            } else {
                x_lea(x, RDX, xm(RSP, F_SCRATCH + 128));
                x_lea(x, R8, xm(RSP, F_SCRATCH + 160));
                call_c(G, b == B_LOAD ? (const void *)nh_tex_load : (const void *)nh_tex_store);
            }
            if (b != B_STORE) mem_to_lane(G, v, k, RSP, F_SCRATCH + 160);
            lane_guard_end(G, skip);
        }
        return;
    }
    case IR_JUMP: case IR_BRANCH: case IR_RETURN: case IR_UNREACHABLE: case IR_COUNT:
        return;
    }
}

// Writes leaf sl of value src (lane layout of dst's phi: varying or not)
// to memory at [RSP + off].
static void leaf_to_slot(NGen *G, IrValue src, u32 sl, NLeaf *l, bool dvar, i32 off) {
    X86 *x = &G->x;
    if (dvar && l->size == 4) { ld_y(G, 0, src, sl); x_vmovdqu_store(x, xm(RSP, off), 0); return; }
    if (l->kind != LF_FLOAT && !vy(G, src)) {
        ld_int(G, RAX, src, sl, 0);
        for (u32 k = 0; k < (dvar ? NL : 1u); k++) {
            if (l->size == 8) x_mov_store64(x, xm(RSP, off + (i32)(8 * k)), RAX); else x_mov_store32(x, xm(RSP, off + (i32)(4 * k)), RAX);
        }
        return;
    }
    for (u32 k = 0; k < (dvar ? NL : 1u); k++) copy_lane_raw(G, xm(RSP, off + (i32)(l->size * k)), SA(G, src, sl, vy(G, src) ? k : 0), l->size);
}

// Copies the values a jump from block `from` gives the phis of block `to`.
// When a source is itself a phi of `to`, all of them go through the staging
// area first (the copies are parallel); otherwise each goes straight to its
// phi's register or slot.
static void phi_copies(NGen *G, u32 from, u32 to) {
    IrFunc *f = G->f;
    X86 *x = &G->x;
    IrBlock *b = &f->blocks[to];
    if (!b->phi_count) return;
    u32 pred = 0;
    while (pred < b->pred_count && b->preds[pred] != from) pred++;
    bool staged = false;
    for (u32 i = 0; i < b->phi_count; i++) {
        IrValue src = ir_list_items(f, f->insts[b->insts[i]].list)[pred];
        for (u32 j = 0; j < b->phi_count; j++) staged |= src == b->insts[j] && j != i;
    }
    G->cur = 0;
    u32 off = 0;
    for (u32 i = 0; i < b->phi_count; i++) {
        IrValue p = b->insts[i];
        IrValue src = ir_list_items(f, f->insts[p].list)[pred];
        if (src == p) { off += slot_size(G, f->insts[p].type, vy(G, p)); continue; }
        NLeaves *ls = leaves(G, f->insts[p].type);
        bool pv = vy(G, p);
        for (u32 li = 0; li < ls->n; li++) {
            NLeaf *l = &ls->l[li];
            i32 at = staged ? (i32)(G->phi_stage + off + leaf_offset(G, f->insts[p].type, li, pv)) : (i32)(G->voff[p] + leaf_offset(G, f->insts[p].type, li, pv));
            int yr = yreg(G, p, li), gr = greg(G, p, li);
            if (!staged && yr >= 0) {
                ld_y(G, yr, src, li);
                if (slot_kept(G, p)) x_vmovdqu_store(x, xm(RSP, at), yr);
            } else if (!staged && gr >= 0) {
                ld_int(G, gr, src, li, 0);
                if (slot_kept(G, p)) {
                    if (l->size == 8) x_mov_store64(x, xm(RSP, at), gr); else x_mov_store32(x, xm(RSP, at), gr);
                }
            } else {
                leaf_to_slot(G, src, li, l, pv, at);
            }
        }
        off += slot_size(G, f->insts[p].type, pv);
    }
    if (!staged) return;
    off = 0;
    for (u32 i = 0; i < b->phi_count; i++) {
        IrValue p = b->insts[i];
        IrValue src = ir_list_items(f, f->insts[p].list)[pred];
        bool pv = vy(G, p);
        u32 size = slot_size(G, f->insts[p].type, pv);
        if (src == p) { off += size; continue; }
        NLeaves *ls = leaves(G, f->insts[p].type);
        for (u32 li = 0; li < ls->n; li++) {
            NLeaf *l = &ls->l[li];
            u32 lo = leaf_offset(G, f->insts[p].type, li, pv);
            XMem from_m = xm(RSP, (i32)(G->phi_stage + off + lo));
            int yr = yreg(G, p, li), gr = greg(G, p, li);
            if (yr >= 0) x_vmovdqu_load(x, yr, from_m);
            else if (gr >= 0) {
                if (l->size == 8) x_mov_load64(x, gr, from_m);
                else if (l->sg || l->kind == LF_BOOL) x_movsxd_load(x, gr, from_m);
                else x_mov_load32(x, gr, from_m);
            }
            if ((yr < 0 && gr < 0) || slot_kept(G, p)) {
                u32 n = l->size * (pv ? NL : 1);
                for (u32 o = 0; o < n; o += 4) copy_lane_raw(G, xm(RSP, (i32)(G->voff[p] + lo + o)), xm(RSP, (i32)(G->phi_stage + off + lo + o)), 4);
            }
        }
        off += size;
    }
}

// ---------------------------------------------------------------------------
// Register allocation: liveness over the blocks, one interval per value (the
// hull of where it is live), then linear scan.

static const int ng_gprs[] = { RBX, RSI, RDI, R12, R13, R14, R15 };

typedef struct NUnit {
    u32 lo, hi;
    u32 unit;
    u8  ymm;
} NUnit;

static int nunit_cmp(const void *a, const void *b) {
    const NUnit *x = a, *y = b;
    return x->lo != y->lo ? (x->lo < y->lo ? -1 : 1) : (x->unit < y->unit ? -1 : x->unit > y->unit);
}

static void ng_regalloc(NGen *G) {
    IrFunc *f = G->f;
    u32 nv = f->inst_count, nb = f->block_count;
    u32 *pos = arena_array(G->arena, u32, nv + 1);
    u32 *bstart = arena_array(G->arena, u32, nb + 1), *bend = arena_array(G->arena, u32, nb + 1);
    bool *live_block = arena_array(G->arena, bool, nb + 1);
    u32 p = 2;
    for (u32 b = 0; b < nb; b++) {
        IrBlock *bl = &f->blocks[b];
        live_block[b] = !b || bl->pred_count;
        if (!live_block[b]) continue;
        bstart[b] = p;
        for (u32 i = 0; i < bl->count; i++) { pos[bl->insts[i]] = p; p += 2; }
        bend[b] = p - 2;
    }

    // Liveness: live_in(b) = uses(b) + (live_out(b) - defs(b)); a phi's
    // operand is live out of the matching predecessor.
    u32 words = (nv + 63) / 64;
    u64 *in = arena_array(G->arena, u64, (u64)words * nb + 1), *out = arena_array(G->arena, u64, (u64)words * nb + 1);
    u64 *use = arena_array(G->arena, u64, (u64)words * nb + 1), *def = arena_array(G->arena, u64, (u64)words * nb + 1);
    #define BIT_SET(set, b, v) ((set)[(u64)(b) * words + (v) / 64] |= 1ull << ((v) % 64))
    #define BIT_GET(set, b, v) (((set)[(u64)(b) * words + (v) / 64] >> ((v) % 64)) & 1)
    for (u32 b = 0; b < nb; b++) {
        if (!live_block[b]) continue;
        IrBlock *bl = &f->blocks[b];
        for (u32 i = 0; i < bl->count; i++) {
            IrValue v = bl->insts[i];
            IrInst *ins = &f->insts[v];
            BIT_SET(def, b, v);
            if (ins->op == IR_PHI) continue;
            if ((ins->op == IR_LOAD || ins->op == IR_STORE) && G->elided[ins->a]) {
                IrInst *ea = &f->insts[ins->a];   // the access computes its address from these
                if (f->insts[ea->a].block != b) BIT_SET(use, b, ea->a);
                if (f->insts[ea->b].block != b) BIT_SET(use, b, ea->b);
            }
            for (const char *fp = ir_op_formats[ins->op]; *fp; fp++) {
                IrValue o = *fp == 'a' ? ins->a : *fp == 'b' ? ins->b : *fp == 'c' ? ins->c : 0;
                if (o && f->insts[o].block != b) BIT_SET(use, b, o);
                if (*fp == 'l') {
                    u32 *items = ir_list_items(f, ins->list);
                    for (u32 j = 0; j < ir_list_count(f, ins->list); j++) if (items[j] && f->insts[items[j]].block != b) BIT_SET(use, b, items[j]);
                }
            }
        }
    }
    for (bool changed = true; changed;) {
        changed = false;
        for (u32 bi = nb; bi-- > 0;) {
            if (!live_block[bi]) continue;
            IrBlock *bl = &f->blocks[bi];
            IrInst *term = &f->insts[bl->insts[bl->count - 1]];
            u32 succ[2], ns = 0;
            if (term->op == IR_JUMP) succ[ns++] = term->imm;
            if (term->op == IR_BRANCH) { succ[ns++] = term->imm; succ[ns++] = term->imm2; }
            u64 *o = out + (u64)bi * words;
            for (u32 s = 0; s < ns; s++) {
                u64 *si = in + (u64)succ[s] * words;
                for (u32 w = 0; w < words; w++) { u64 nw = o[w] | si[w]; changed |= nw != o[w]; o[w] = nw; }
                IrBlock *sb = &f->blocks[succ[s]];
                u32 pi = 0;
                while (pi < sb->pred_count && sb->preds[pi] != bi) pi++;
                for (u32 j = 0; j < sb->phi_count && pi < sb->pred_count; j++) {
                    IrValue src = ir_list_items(f, f->insts[sb->insts[j]].list)[pi];
                    if (src && !BIT_GET(out, bi, src)) { BIT_SET(out, bi, src); changed = true; }
                }
            }
            u64 *ii = in + (u64)bi * words, *uu = use + (u64)bi * words, *dd = def + (u64)bi * words;
            for (u32 w = 0; w < words; w++) { u64 nw = uu[w] | (o[w] & ~dd[w]); changed |= nw != ii[w]; ii[w] = nw; }
        }
    }

    // Intervals: the hull of the definition, the uses and the blocks the value is live through.
    u32 *lo = arena_array(G->arena, u32, nv + 1), *hi = arena_array(G->arena, u32, nv + 1);
    for (IrValue v = 1; v < nv; v++) { lo[v] = hi[v] = pos[v]; }
    for (u32 b = 0; b < nb; b++) {
        if (!live_block[b]) continue;
        IrBlock *bl = &f->blocks[b];
        for (u32 i = 0; i < bl->count; i++) {
            IrValue v = bl->insts[i];
            IrInst *ins = &f->insts[v];
            if (ins->op == IR_PHI) {
                // Written at the end of each predecessor.
                for (u32 j = 0; j < bl->pred_count; j++) {
                    u32 e = bend[bl->preds[j]];
                    if (!live_block[bl->preds[j]]) continue;
                    if (e < lo[v]) lo[v] = e;
                    if (e > hi[v]) hi[v] = e;
                }
                continue;
            }
            if ((ins->op == IR_LOAD || ins->op == IR_STORE) && G->elided[ins->a]) {
                IrInst *ea = &f->insts[ins->a];
                if (pos[v] > hi[ea->a]) hi[ea->a] = pos[v];
                if (pos[v] > hi[ea->b]) hi[ea->b] = pos[v];
            }
            for (const char *fp = ir_op_formats[ins->op]; *fp; fp++) {
                IrValue o = *fp == 'a' ? ins->a : *fp == 'b' ? ins->b : *fp == 'c' ? ins->c : 0;
                if (o && pos[v] > hi[o]) hi[o] = pos[v];
                if (*fp == 'l') {
                    u32 *items = ir_list_items(f, ins->list);
                    for (u32 j = 0; j < ir_list_count(f, ins->list); j++) if (items[j] && pos[v] > hi[items[j]]) hi[items[j]] = pos[v];
                }
            }
        }
        for (IrValue v = 1; v < nv; v++) {
            if (BIT_GET(in, b, v)) { if (bstart[b] < lo[v]) lo[v] = bstart[b]; if (bstart[b] > hi[v]) hi[v] = bstart[b]; }
            if (BIT_GET(out, b, v)) { if (bend[b] > hi[v]) hi[v] = bend[b]; }
        }
    }
    // A kernel's gang loop keeps its prefix (parameters, entry mask) for every
    // gang: live to the end.
    u32 prefix = gang_prefix(f);
    if (prefix) {
        u32 last = 0;
        for (u32 b = 0; b < nb; b++) if (live_block[b] && bend[b] > last) last = bend[b];
        IrBlock *b0 = &f->blocks[0];
        for (u32 i = b0->phi_count; i < prefix; i++) hi[b0->insts[i]] = last;
    }
    #undef BIT_SET
    #undef BIT_GET
    // The instruction at the end of each value's interval (debug info clips
    // register locations there: the register may hold something else after).
    if (G->hi_inst) {
        IrValue *at = arena_array(G->arena, IrValue, p / 2 + 2);
        for (IrValue v = 1; v < nv; v++) if (pos[v]) at[pos[v] / 2] = v;
        for (IrValue v = 1; v < nv; v++) G->hi_inst[v] = pos[v] ? at[hi[v] / 2] : 0;
    }

    // Units: varying 4-byte leaves (ymm; not live across a call, which
    // clobbers ymm) and uniform non-float leaves (callee-saved GPRs).
    u32 *calls = arena_array(G->arena, u32, nv + 1), ncalls = 0;
    for (IrValue v = 1; v < nv; v++) if (G->inst_calls[v] && pos[v]) calls[ncalls++] = pos[v];
    u32 nunits = 0;
    for (IrValue v = 1; v < nv; v++) if (G->voff[v] && pos[v]) { G->unit_base[v] = nunits + 1; nunits += leaves(G, vt_(G, v))->n; }
    G->ureg = arena_array(G->arena, i8, nunits + 1);
    memset(G->ureg, -1, nunits + 1);
    NUnit *units = arena_array(G->arena, NUnit, nunits + 1);
    u32 n = 0;
    for (IrValue v = 1; v < nv; v++) {
        if (!G->unit_base[v]) continue;
        IrInst *ins = &f->insts[v];
        NLeaves *ls = leaves(G, ins->type);
        bool across_call = false;
        for (u32 c = 0; c < ncalls; c++) across_call |= calls[c] > lo[v] && calls[c] < hi[v];
        for (u32 li = 0; li < ls->n; li++) {
            NLeaf *l = &ls->l[li];
            bool ymm = ins->varying && l->size == 4;
            bool gpr = !ins->varying && l->kind != LF_FLOAT;
            if ((ymm && across_call) || (!ymm && !gpr)) continue;
            units[n++] = (NUnit){ lo[v], hi[v], G->unit_base[v] - 1 + li, ymm };
        }
    }
    qsort(units, n, sizeof *units, nunit_cmp);
    for (int cls = 0; cls < 2; cls++) {
        NUnit *active[16];
        u32 nactive = 0;
        u32 nregs = cls ? NG_YMMS : ARRAY_COUNT(ng_gprs);   // ymm6-15 (callee-saved for C: entries save what they use)
        bool used[16] = { false };
        for (u32 i = 0; i < n; i++) {
            NUnit *u = &units[i];
            if (u->ymm != cls) continue;
            for (u32 a = 0; a < nactive;) {   // free what ended before u starts
                if (active[a]->hi < u->lo) {
                    int r = G->ureg[active[a]->unit];
                    u32 idx = 0;
                    if (cls) idx = (u32)(r - 16 - NG_YMM0);
                    else while (ng_gprs[idx] != r) idx++;
                    used[idx] = false;
                    active[a] = active[--nactive];
                } else {
                    a++;
                }
            }
            int pick = -1;
            for (u32 r = 0; r < nregs; r++) if (!used[r]) { pick = (int)r; break; }
            if (pick < 0) {
                // Spill whichever interval ends last (maybe this one).
                u32 latest = 0;
                for (u32 a = 1; a < nactive; a++) if (active[a]->hi > active[latest]->hi) latest = a;
                if (active[latest]->hi <= u->hi) continue;
                G->ureg[u->unit] = G->ureg[active[latest]->unit];
                G->ureg[active[latest]->unit] = -1;
                active[latest] = u;
                continue;
            }
            used[pick] = true;
            G->ureg[u->unit] = (i8)(cls ? 16 + NG_YMM0 + pick : ng_gprs[pick]);
            if (!cls) G->used_gprs |= 1u << ng_gprs[pick];
            else G->used_ymm |= 1u << (NG_YMM0 + pick);
            active[nactive++] = u;
        }
    }
}

// A kernel's gang loop re-enters its first block after this many
// instructions: the entry mask, constants and parameters, which are the same
// for every gang (the latch reloads the mask). 0: not a kernel.
static u32 gang_prefix(IrFunc *f) {
    if (f->kind != FK_KERNEL || !f->block_count) return 0;
    IrBlock *bl = &f->blocks[0];
    u32 i = bl->phi_count;
    while (i < bl->count) {
        u8 op = f->insts[bl->insts[i]].op;
        if (op != IR_ENTRY_MASK && op != IR_PARAM && op != IR_CONST) break;
        i++;
    }
    return i;
}

// Prologue, blocks, epilogue.
static void ng_body(NGen *G, u32 fi) {
    IrFunc *f = G->f;
    X86 *x = &G->x;
    bool entry = f->kind == FK_KERNEL || fi == G->entry_fi;   // called from C
    x_place(x, native_fn_label(G, fi));
    u32 fn_start = x->n;
    u32 line_first = G->line_count;
    G->last_line = 0;
    if (f->sym != UINT32_MAX) {   // the prologue: the declaration's line
        Symbol *fs = G->c->syms[f->sym];
        if (fs->module == f->module && fs->unit == f->unit) ng_mark_line(G, fs->node);
    }
    x_push(x, RBP);
    x_mov_rr(x, RBP, RSP);
    // Windows commits the stack a page at a time, behind a guard page: a
    // frame of a page or more touches each page in order.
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
    // The callee-saved registers this function uses; for C callers also the
    // xmm6-15 it uses (only allocation puts values there: scratch is xmm0-5).
    for (u32 i = 0; i < ARRAY_COUNT(ng_gprs); i++) {
        if (G->used_gprs >> ng_gprs[i] & 1) x_mov_store64(x, xm(RSP, (i32)(G->save_area + 8 * i)), ng_gprs[i]);
    }
    if (entry) for (int r = 6; r < 16; r++) if (G->used_ymm >> r & 1) x_movdqu_store128(x, xm(RSP, (i32)(G->save_area + 64 + 16 * (r - 6))), r);

    G->exit_label = x_label(x);
    bool gang_loop = f->kind == FK_KERNEL;
    G->gang_latch = gang_loop ? x_label(x) : 0;
    u32 gang_top = gang_loop ? x_label(x) : 0, prefix = gang_prefix(f);
    G->block_labels = arena_array(G->arena, u32, f->block_count + 1);
    for (u32 b = 0; b < f->block_count; b++) G->block_labels[b] = x_label(x);

    for (u32 b = 0; b < f->block_count && !G->failed; b++) {
        IrBlock *bl = &f->blocks[b];
        x_place(x, G->block_labels[b]);
        if (b && !bl->pred_count) { x_jmp(x, G->exit_label); if (G->block_end) G->block_end[b] = x->n; continue; }
        for (u32 i = bl->phi_count; i < bl->count && !G->failed; i++) {
            if (gang_loop && b == 0 && i == prefix) x_place(x, gang_top);
            IrValue v = bl->insts[i];
            IrInst *in = &f->insts[v];
            ng_mark_line(G, in->node);
            if (G->inst_start && G->regs_on) G->inst_start[v] = x->n;
            switch (in->op) {
            case IR_JUMP:
                phi_copies(G, b, in->imm);
                x_jmp(x, G->block_labels[in->imm]);
                break;
            case IR_BRANCH: {
                u32 yes = x_label(x);
                int R = vy(G, in->a) ? -1 : greg(G, in->a, 0);
                if (R >= 0) x_test_rr(x, R, R);
                else x_cmp_mem32_imm(x, vy(G, in->a) ? S(G, in->a, 0, 0) : SA(G, in->a, 0, 0), 0);
                x_jcc(x, CC_NE, yes);
                phi_copies(G, b, in->imm2);
                x_jmp(x, G->block_labels[in->imm2]);
                x_place(x, yes);
                phi_copies(G, b, in->imm);
                x_jmp(x, G->block_labels[in->imm]);
            } break;
            case IR_RETURN:
                if (in->a) {
                    x_mov_load64(x, R10, xm(RSP, F_RET));
                    bool rv = f->kind != FK_FN && f->ret_varying;
                    need_slot(G, in->a);
                    copy_layout(G, f->ret, R10, 0, rv, RSP, (i32)G->voff[in->a], vy(G, in->a));
                }
                x_jmp(x, gang_loop ? G->gang_latch : G->exit_label);
                break;
            case IR_UNREACHABLE:
                fail_exit(G, 2, in->node, 0);
                break;
            default:
                ng_inst(G, v, in);
                break;
            }
            if (G->inst_end && G->regs_on) G->inst_end[v] = x->n;
        }
        if (G->block_end) G->block_end[b] = x->n;
    }
    if (gang_loop) {
        // The next gang of the workgroup, if the runtime gave more than one:
        // what gang_setup does in runtime/cpu, then the body again from the top.
        x_place(x, G->gang_latch);
        x_mov_load64(x, R10, xm(RSP, F_CTX));
        x_mov_load32(x, RAX, xm(R10, CTX_OFF(subgroup)));
        x_alu_imm(x, ALU_ADD, RAX, 1);
        x_mov_load32(x, RCX, xm(R10, CTX_OFF(gang_end)));
        x_alu_rr(x, ALU_CMP, RAX, RCX);
        x_jcc(x, CC_AE, G->exit_label);
        x_mov_store32(x, xm(R10, CTX_OFF(subgroup)), RAX);
        // The ids the kernel reads (a component nothing reads is left as it is).
        u8 used_global = 0, used_local = 0;
        for (IrValue w = 1; w < f->inst_count; w++) {
            u8 c = G->comp_used ? G->comp_used[w] : 0xFF;
            if (f->insts[w].op == IR_GLOBAL_ID) used_global |= c;
            if (f->insts[w].op == IR_LOCAL_ID) used_local |= c;
        }
        if (f->group[1] == 1 && f->group[2] == 1) {
            // A 1-D group: the next gang's x ids are the last one's + NL; y and z stay.
            y_const(G, 1, NL);
            for (int which = 0; which < 2; which++) {
                if (!((which ? used_local : used_global) & 1)) continue;
                i32 at = which ? CTX_OFF(local_id) : CTX_OFF(global_id);
                x_vmovdqu_load(x, 0, xm(R10, at));
                x_vop_rrr(x, VEX_0F, VEX_66, 0xFE, 0, 0, 1);   // vpaddd
                x_vmovdqu_store(x, xm(R10, at), 0);
            }
        } else if (used_global | used_local) {
            x_mov_imm64(x, RCX, 3 * NL * 4);
            x_imul_rr(x, RCX, RAX);
            x_mov_load64(x, R11, xm(R10, CTX_OFF(gang_local)));
            x_alu_rr(x, ALU_ADD, R11, RCX);
            for (i32 d = 0; d < 3; d++) {
                x_vmovdqu_load(x, 0, xm(R11, d * NL * 4));
                x_vmovdqu_store(x, xm(R10, CTX_OFF(local_id) + d * NL * 4), 0);
                x_vpbroadcastd(x, 1, xm(R10, CTX_OFF(group_base) + d * 4));
                x_vop_rrr(x, VEX_0F, VEX_66, 0xFE, 0, 0, 1);   // vpaddd
                x_vmovdqu_store(x, xm(R10, CTX_OFF(global_id) + d * NL * 4), 0);
            }
        }
        // A group of whole gangs has every lane of every gang on: the mask stays.
        if ((f->group[0] * f->group[1] * f->group[2]) % NL) {
            x_mov_imm64(x, RCX, NL * 4);
            x_imul_rr(x, RCX, RAX);
            x_mov_load64(x, R11, xm(R10, CTX_OFF(gang_mask)));
            x_alu_rr(x, ALU_ADD, R11, RCX);
            x_vmovdqu_load(x, 0, xm(R11, 0));
            x_mov_load64(x, R11, xm(RSP, F_MASK));
            x_vmovdqu_store(x, xm(R11, 0), 0);
            // The parameters stay where they are; the entry mask is read again.
            IrBlock *b0 = &f->blocks[0];
            for (u32 i = b0->phi_count; i < prefix; i++) {
                IrValue v = b0->insts[i];
                if (f->insts[v].op == IR_ENTRY_MASK) ng_inst(G, v, &f->insts[v]);
            }
        }
        x_jmp(x, gang_top);
    }
    x_place(x, G->exit_label);
    for (u32 i = 0; i < ARRAY_COUNT(ng_gprs); i++) {
        if (G->used_gprs >> ng_gprs[i] & 1) x_mov_load64(x, ng_gprs[i], xm(RSP, (i32)(G->save_area + 8 * i)));
    }
    if (entry) {
        for (int r = 6; r < 16; r++) if (G->used_ymm >> r & 1) x_movdqu_load128(x, r, xm(RSP, (i32)(G->save_area + 64 + 16 * (r - 6))));
        x_vzeroupper(x);
    }
    x_mov_rr(x, RSP, RBP);
    x_pop(x, RBP);
    x_ret(x);
    if (G->regs_on) {   // the code that is kept: record it for its unwind data
        if (G->func_count == G->func_cap) {
            u32 cap = G->func_cap ? G->func_cap * 2 : 64;
            NFunc *nf = arena_array(G->arena, NFunc, cap);
            if (G->func_count) memcpy(nf, G->funcs, sizeof(NFunc) * G->func_count);
            G->funcs = nf;
            G->func_cap = cap;
        }
        u32 xmms = 0;
        if (entry) for (int r = 6; r < 16; r++) if (G->used_ymm >> r & 1) xmms |= 1u << r;
        G->funcs[G->func_count++] = (NFunc){ fn_start, prolog_end, x->n, G->frame, G->save_area, G->used_gprs, xmms,
                                              fi, line_first, G->line_count - line_first };
    }
}

// Windows x64 unwind data (UNWIND_INFO) for every generated function into
// `out` (4-byte aligned; NULL: only the size). unwind_at[i] receives the
// offset of function i's info. The prologue is push rbp; mov rbp, rsp; sub
// rsp, frame; then the callee-saved registers are stored at fixed offsets
// from rsp, which does not move in the body: so no frame register is
// described, and the saves count as part of the prologue.
static u32 ng_unwind(NGen *G, u8 *out, u32 *unwind_at) {
    u32 n = 0;
    for (u32 i = 0; i < G->func_count; i++) {
        NFunc *f = &G->funcs[i];
        u16 codes[64];
        u32 nc = 0;
        u8 end = (u8)(f->prolog_end - f->start);
        #define UW(off, op, info) ((u16)((off) | ((op) | (info) << 4) << 8))
        for (int r = 15; r >= 6; r--) {
            if (!(f->xmms >> r & 1)) continue;
            codes[nc++] = UW(end, 8, r);   // UWOP_SAVE_XMM128, offset / 16
            codes[nc++] = (u16)((f->save_area + 64 + 16 * (r - 6)) / 16);
        }
        for (int i2 = ARRAY_COUNT(ng_gprs) - 1; i2 >= 0; i2--) {
            if (!(f->gprs >> ng_gprs[i2] & 1)) continue;
            codes[nc++] = UW(end, 4, ng_gprs[i2]);   // UWOP_SAVE_NONVOL, offset / 8
            codes[nc++] = (u16)((f->save_area + 8 * (u32)i2) / 8);
        }
        if (f->frame / 8 < 0x10000) { codes[nc++] = UW(end, 1, 0); codes[nc++] = (u16)(f->frame / 8); }   // UWOP_ALLOC_LARGE
        else { codes[nc++] = UW(end, 1, 1); codes[nc++] = (u16)f->frame; codes[nc++] = (u16)(f->frame >> 16); }
        codes[nc++] = UW(1, 0, RBP);   // UWOP_PUSH_NONVOL rbp, after the 1-byte push
        #undef UW
        u32 size = 4 + 2 * ((nc + 1) & ~1u);
        if (out) {
            unwind_at[i] = n;
            out[n] = 1;                // version 1, no flags
            out[n + 1] = end;          // size of the prologue
            out[n + 2] = (u8)nc;
            out[n + 3] = 0;            // no frame register
            memset(out + n + 4, 0, size - 4);
            memcpy(out + n + 4, codes, 2 * nc);
        }
        n += size;
    }
    return n;
}

// ---------------------------------------------------------------------------
// Variables for the debug info: which value each named local holds where
// (a forward dataflow over the blocks: a phi of the variable, or the value
// every predecessor agrees on, then the assignments in order), and where
// that value lives: its slot, its register (until its interval ends), or a
// register per leaf.

static void ng_loc(NGen *G, NVar *nv, NLoc loc) {
    if (loc.start >= loc.end) return;
    if (nv->loc_count) {   // extend the previous range when nothing changed
        NLoc *last = &G->locs[G->loc_count - 1];
        if (last->kind == loc.kind && last->reg == loc.reg && last->off == loc.off && last->parent == loc.parent && last->end == loc.start) { last->end = loc.end; return; }
    }
    if (G->loc_count == G->loc_cap) {
        u32 cap = G->loc_cap ? G->loc_cap * 2 : 1024;
        NLoc *l = arena_array(G->arena, NLoc, cap);
        if (G->loc_count) memcpy(l, G->locs, sizeof(NLoc) * G->loc_count);
        G->locs = l;
        G->loc_cap = cap;
    }
    G->locs[G->loc_count++] = loc;
    nv->loc_count++;
}

// Where value v is from `a` to `b` (code offsets).
static void ng_value_loc(NGen *G, NVar *nv, IrValue v, u32 a, u32 b) {
    IrFunc *f = G->f;
    if (!v || a >= b || !G->voff[v] || f->insts[v].op == IR_UNDEF) return;
    if (vy(G, v) != nv->varying) return;   // a uniform value in a varying local: not 8 lanes anywhere
    NLeaves *ls = leaves(G, vt_(G, v));
    if (!ls->ok || !ls->n) return;
    u32 in_regs = 0;
    for (u32 li = 0; li < ls->n; li++) in_regs += G->unit_base[v] && G->ureg[G->unit_base[v] - 1 + li] >= 0;
    if (!in_regs || slot_kept(G, v)) {   // the slot: never reused, so good to the end
        ng_loc(G, nv, (NLoc){ a, b, NLOC_RSP, 0, (i32)G->voff[v], 0 });
        return;
    }
    if (in_regs != ls->n) return;   // some leaves only in registers, some only in the slot: not described
    IrValue h = G->hi_inst ? G->hi_inst[v] : 0;
    if (h && G->inst_end[h] && G->inst_end[h] < b) b = G->inst_end[h];
    if (a >= b) return;
    for (u32 li = 0; li < ls->n; li++) {
        int r = G->ureg[G->unit_base[v] - 1 + li];
        if (ls->n == 1) ng_loc(G, nv, (NLoc){ a, b, NLOC_REG, (u8)r, 0, 0 });
        else ng_loc(G, nv, (NLoc){ a, b, NLOC_PIECE, (u8)r, (i32)leaf_offset(G, vt_(G, v), li, vy(G, v)), 0 });
    }
}

static NVar *ng_new_var(NGen *G, u32 decl, TypeId type, bool varying, bool param, bool memory) {
    if (G->var_count == G->var_cap) {
        u32 cap = G->var_cap ? G->var_cap * 2 : 256;
        NVar *nv = arena_array(G->arena, NVar, cap);
        if (G->var_count) memcpy(nv, G->vars, sizeof(NVar) * G->var_count);
        G->vars = nv;
        G->var_cap = cap;
    }
    NVar *nv = &G->vars[G->var_count++];
    *nv = (NVar){ G->func_count - 1, decl, type, varying, param, memory, G->loc_count, 0 };
    return nv;
}

static void ng_debug_vars(NGen *G) {
    IrFunc *f = G->f;
    u32 nb = f->block_count;
    u32 *bstart = arena_array(G->arena, u32, nb + 1);
    bool *live = arena_array(G->arena, bool, nb + 1);
    for (u32 b = 0; b < nb; b++) { bstart[b] = G->x.labels[G->block_labels[b]]; live[b] = !b || f->blocks[b].pred_count; }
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
        NVar *nv = ng_new_var(G, iv->decl, iv->type, iv->varying, iv->is_param, false);
        for (u32 b = 0; b < nb; b++) {
            if (!live[b]) continue;
            IrValue cur = in[b] == TOP ? 0 : in[b];
            u32 at0 = bstart[b];
            for (u32 i = 0; i < f->var_write_count; i++) {
                IrVarWrite *w = &f->var_writes[i];
                if (w->var != var || w->block != b) continue;
                u32 at = w->after && f->insts[w->after].op != IR_PHI && G->inst_end[w->after] ? G->inst_end[w->after] : bstart[b];
                ng_value_loc(G, nv, cur, at0, at);
                cur = w->value;
                at0 = at;
            }
            ng_value_loc(G, nv, cur, at0, G->block_end[b]);
        }
    }
    // Locals in memory: their alloca's memory, from the prologue to the end.
    for (u32 i = 0; i < f->resident_count; i++) {
        IrResident *r = &f->residents[i];
        IrInst *a = &f->insts[r->addr];
        NVar *nv = ng_new_var(G, r->decl, type_get(G->t, a->type)->elem, a->varying, r->is_param, true);
        ng_loc(G, nv, (NLoc){ G->inst_end[r->addr] ? G->inst_end[r->addr] : bstart[0], G->x.labels[G->exit_label], NLOC_RSP, 0,
                              (i32)G->alloca_mem[r->addr] , 0 });
    }
}

static void ng_function(NGen *G, u32 fi) {
    IrFunc *f = G->m->fns[fi];
    X86 *x = &G->x;
    G->f = f;
    G->fi = fi;
    if (!f->built || f->broken) { ng_fail(G, 0, "function '%.*s' has no IR", (int)f->name.len, f->name.ptr); return; }
    // The second backend first (native2.c); the first one for what it does not cover yet.
    static int use2 = -1;
    if (use2 < 0) { const char *e = getenv("LANE_NATIVE2"); use2 = !(e && e[0] == '0'); }
    if (use2 && nx_function(G, fi)) return;
    for (u32 i = 0; i < f->param_count; i++) {
        if (!leaves(G, f->param_types[i])->ok) { char tn[96]; ng_fail(G, 0, "parameters of type %s", TN(G->c, f->param_types[i], tn)); return; }
    }

    // The frame: shadow space and saved arguments, scratch, phi staging, the
    // argument area for calls, then every value's slot and alloca memory.
    G->voff = arena_array(G->arena, u32, f->inst_count + 1);
    G->alloca_mem = arena_array(G->arena, u32, f->inst_count + 1);
    u32 phi_max = 0, call_max = 0;
    for (u32 b = 0; b < f->block_count; b++) {
        u32 s = 0;
        for (u32 i = 0; i < f->blocks[b].phi_count; i++) {
            IrInst *p = &f->insts[f->blocks[b].insts[i]];
            s += slot_size(G, p->type, p->varying);
        }
        if (s > phi_max) phi_max = s;
    }
    for (IrValue v = 1; v < f->inst_count; v++) {
        IrInst *in = &f->insts[v];
        if (in->op != IR_CALL && in->op != IR_DISPATCH) continue;
        IrFunc *g = G->m->fns[in->imm];
        u32 s = NL * 4;
        for (u32 i = 0; i < g->param_count; i++) s += slot_size(G, g->param_types[i], g->kind != FK_FN && g->param_varying[i]);
        if (s > call_max) call_max = s;
    }
    u32 off = F_SCRATCH + SCRATCH_SIZE;
    G->phi_stage = off;
    off += (phi_max + 15) & ~15u;
    G->call_area = off;
    off += (call_max + 15) & ~15u;
    G->save_area = off;
    off += 7 * 8 + 8 + 10 * 16;   // callee-saved GPRs (+ padding), xmm6-15
    for (IrValue v = 1; v < f->inst_count; v++) {
        IrInst *in = &f->insts[v];
        if (!in->type || in->type == G->t->t_void || in->op == IR_STORE) continue;
        if (!leaves(G, in->type)->ok) continue;   // reported when generated
        G->voff[v] = off;
        off += (slot_size(G, in->type, in->varying) + 15) & ~15u;
        if (in->op == IR_ALLOCA) {
            G->alloca_mem[v] = off;
            off += (u32)((type_size(G->c, type_get(G->t, in->type)->elem) * (in->varying ? NL : 1) + 15) & ~15ull);
        }
    }
    G->frame = (off + 15) & ~15u;
    if (G->frame > 0x7FFF0000) { ng_fail(G, 0, "a frame this large"); return; }

    // Two passes: the first records which values are read from their slots
    // and which instructions call; registers are assigned; the second
    // generates the code that is kept.
    G->needs_mem = arena_array(G->arena, u8, f->inst_count + 1);
    G->self_mem = arena_array(G->arena, u8, f->inst_count + 1);
    G->inst_calls = arena_array(G->arena, u8, f->inst_count + 1);
    G->unit_base = arena_array(G->arena, u32, f->inst_count + 1);
    G->elided = arena_array(G->arena, u8, f->inst_count + 1);
    find_elided(G);
    if (G->obj) {   // variables in the debug info
        G->inst_start = arena_array(G->arena, u32, f->inst_count + 1);
        G->inst_end = arena_array(G->arena, u32, f->inst_count + 1);
        G->block_end = arena_array(G->arena, u32, f->block_count + 1);
        G->hi_inst = arena_array(G->arena, IrValue, f->inst_count + 1);
    }
    G->used_gprs = 0;
    G->used_ymm = 0;
    u32 n0 = x->n, fix0 = x->fixup_count, rel0 = x->reloc_count, str0 = G->strings_n;
    G->regs_on = false;
    ng_body(G, fi);
    if (G->failed) return;
    x->n = n0;
    x->fixup_count = fix0;
    x->reloc_count = rel0;
    G->strings_n = str0;
    if (!getenv("LANE_NO_REGALLOC")) ng_regalloc(G);
    if (G->debug_locals) {   // --debug: every value a named local takes is also written to its slot
        for (u32 i = 0; i < f->var_write_count; i++) if (f->var_writes[i].value) G->needs_mem[f->var_writes[i].value] = 1;
        for (IrValue v = 1; v < f->inst_count; v++) {
            IrInst *in = &f->insts[v];
            if (in->op == IR_PHI && !in->removed && in->imm < f->var_count && f->vars[in->imm].decl) G->needs_mem[v] = 1;
        }
    }
    G->regs_on = true;
    ng_body(G, fi);
    if (G->obj && !G->failed) ng_debug_vars(G);
    G->regs_on = false;
}

// ---------------------------------------------------------------------------
// Modules: one kernel and everything it calls, in executable memory.

typedef struct NativeKernel {
    NativeFn fn;
    u8      *code;
    u32      code_size;
    u8     **global_table;
    u32     *globals, global_count;   // the module variables the kernel reaches
    u32      param_off[64];
    u32      args_size;
} NativeKernel;

static bool native_compile(Checker *c, IrModule *m, u32 kernel_fi, NativeKernel *out) {
    NGen *G = arena_item(c->arena, NGen);
    G->entry_fi = UINT32_MAX;   // kernels are the entries
    G->c = c;
    G->m = m;
    G->t = &c->types;
    G->arena = c->arena;
    G->x.arena = c->arena;
    G->fn_labels = arena_array(c->arena, u32, m->fn_count + 1);
    G->global_table = arena_array(c->arena, u8 *, m->global_count + 1);
    G->global_used = arena_array(c->arena, u8, m->global_count + 1);
    memset(out, 0, sizeof *out);
    u32 entry = native_fn_label(G, kernel_fi);
    for (u32 q = 0; q < G->queue_count && !G->failed; q++) {
        IrFunc *f = m->fns[G->queue[q]];
        SavedCtx saved = ctx_enter(c, f->module, f->unit);
        ng_function(G, G->queue[q]);
        ctx_leave(c, saved);
    }
    if (G->failed) return false;
    if (!x_finish(&G->x)) { diag_emit(c->diags, DIAG_ERROR, 701, 0, 0, 0, "internal: a native label was never placed"); return false; }
    // Code, then unwind data and the function table (offsets from the code's
    // base), so a fault in native code unwinds to the dispatch's handler.
    u32 xdata_at = (G->x.n + 7) & ~7u;
    u32 xdata_size = ng_unwind(G, NULL, NULL);
    u32 pdata_at = (xdata_at + xdata_size + 7) & ~7u;
    u32 total = pdata_at + G->func_count * (u32)sizeof(RUNTIME_FUNCTION);
    u8 *code = VirtualAlloc(NULL, total, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE);
    memcpy(code, G->x.code, G->x.n);
    u32 *unwind_at = arena_array(c->arena, u32, G->func_count + 1);
    ng_unwind(G, code + xdata_at, unwind_at);
    RUNTIME_FUNCTION *rf = (RUNTIME_FUNCTION *)(code + pdata_at);
    for (u32 i = 0; i < G->func_count; i++) {
        rf[i].BeginAddress = G->funcs[i].start;
        rf[i].EndAddress = G->funcs[i].end;
        rf[i].UnwindData = xdata_at + unwind_at[i];
    }
    DWORD old;
    VirtualProtect(code, total, PAGE_EXECUTE_READ, &old);
    FlushInstructionCache(GetCurrentProcess(), code, G->x.n);
    RtlAddFunctionTable(rf, G->func_count, (DWORD64)(uintptr_t)code);
    out->code = code;
    out->code_size = G->x.n;
    out->fn = (NativeFn)(void *)(code + G->x.labels[entry]);
    IrFunc *k = m->fns[kernel_fi];
    for (u32 i = 0; i < k->param_count && i < 64; i++) {
        out->param_off[i] = param_block_offset(G, k, i);
    }
    out->args_size = param_block_offset(G, k, k->param_count);
    out->global_table = G->global_table;
    out->globals = arena_array(c->arena, u32, m->global_count + 1);
    for (u32 g = 0; g < m->global_count; g++) if (G->global_used[g]) out->globals[out->global_count++] = g;
    return true;
}

// Converts a uniform value from memory layout to its slot layout.
static void native_value_from_mem(NGen *G, TypeId t, const u8 *mem, u8 *slot) {
    NLeaves *ls = leaves(G, t);
    u32 at = 0;
    for (u32 i = 0; i < ls->n; i++) {
        NLeaf *l = &ls->l[i];
        u64 raw = 0;
        memcpy(&raw, mem + l->mem_off, l->mem_size);
        if (l->kind == LF_BOOL) raw = (raw & 0xFF) ? ~0ull : 0;
        else if (l->kind == LF_INT) raw = (u64)norm_int(raw, l->bits, l->sg);
        memcpy(slot + at, &raw, l->size);
        at += l->size;
    }
}
