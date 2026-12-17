// native_gen.c: IR instructions, functions and modules to x86-64 (native.c
// has the slot layout, the AVX2 paths and the per-lane building blocks).

static u32 native_fn_label(NGen *G, u32 fi) {
    if (!G->fn_labels[fi]) {
        G->fn_labels[fi] = x_label(&G->x) + 1;
        if (G->queue_count < ARRAY_COUNT(G->queue)) G->queue[G->queue_count++] = fi;
    }
    return G->fn_labels[fi] - 1;
}

// Layout of a callee's argument block: its parameters' slots, then its mask.
static u32 param_block_offset(NGen *G, IrFunc *g, u32 index) {
    u32 off = 0;
    for (u32 i = 0; i < index; i++) off += slot_size(G, g->param_types[i], g->kind != FK_FN && g->param_varying[i]);
    return off;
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
    if (n + big_ret > 4) { ng_fail(G, in->node, "extern functions with more than 4 parameters"); return; }
    // Copies in memory layout: register-sized values at scratch + 16*i, larger
    // ones after them; the result at scratch + 256.
    enum { RET = F_SCRATCH + 256 };
    u32 big_off = F_SCRATCH + 64;
    i32 at[4];
    for (u32 i = 0; i < n; i++) {
        TypeId t = vt_(G, items[i]);
        if (is_float_scalar(G, t)) { at[i] = 0; continue; }
        u64 size = type_size(G->c, t);
        if (win64_in_reg(G, t)) at[i] = F_SCRATCH + (i32)(16 * i);
        else {
            if (big_off + size > F_SCRATCH + 256) { ng_fail(G, in->node, "extern arguments this large"); return; }
            at[i] = (i32)big_off;
            big_off += (u32)((size + 15) & ~15ull);
        }
        x_alu_rr(x, ALU_XOR, RAX, RAX);
        x_mov_store64(x, xm(RSP, at[i]), RAX);
        lane_to_mem(G, items[i], 0, RSP, at[i]);
    }
    static const int gpr[4] = { RCX, RDX, R8, R9 };
    if (big_ret) x_lea(x, RCX, xm(RSP, RET));
    for (u32 i = 0; i < n; i++) {
        u32 pos = i + big_ret;
        TypeId t = vt_(G, items[i]);
        if (is_float_scalar(G, t)) ld_f(G, (int)pos, items[i], 0, 0);
        else if (win64_in_reg(G, t)) x_mov_load64(x, gpr[pos], xm(RSP, at[i]));
        else x_lea(x, gpr[pos], xm(RSP, at[i]));
    }
    char *name = arena_array(G->arena, char, (u64)s->name.len + 1);
    memcpy(name, s->name.ptr, (size_t)s->name.len);
    ng_addr(G, RAX, ng_sym(G, name, NULL), 0);
    x_call_reg(x, RAX);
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

static void ng_inst(NGen *G, IrValue v, IrInst *in) {
    bool f64 = computes_f64(G, in);
    if (f64) csr_set(G, false);
    ng_inst_body(G, v, in);
    if (f64) csr_set(G, true);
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
        if (vec_compare(G, v, in)) return;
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
        u64 es = in->op == IR_ELEM_ADDR ? type_size(G->c, type_get(G->t, in->type)->elem) : 0;
        for (u32 k = 0; k < nl; k++) {
            x_mov_load64(x, R10, S(G, in->a, 0, vy(G, in->a) ? k : 0));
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
        bool load = in->op == IR_LOAD;
        IrValue val = load ? v : in->b;
        bool per_lane = vy(G, in->a) || (!load && vy(G, in->b)) || (load && in->varying);
        if (!per_lane) {
            u32 skip = any_guard(G, in->c);
            x_mov_load64(x, R10, S(G, in->a, 0, 0));
            if (load) mem_to_lane(G, v, 0, R10, 0); else lane_to_mem(G, val, 0, R10, 0);
            lane_guard_end(G, skip);
            return;
        }
        for (u32 k = 0; k < NL; k++) {
            u32 skip = lane_guard(G, in->c, k);
            x_mov_load64(x, R10, S(G, in->a, 0, vy(G, in->a) ? k : 0));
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
    case IR_BOUNDS:
        for (u32 k = 0; k < NL; k++) {
            if (k > 0 && !vy(G, in->a) && !vy(G, in->b)) break;
            u32 skip = lane_guard(G, in->c, k), ok = x_label(x);
            ld_int(G, RAX, in->a, 0, vy(G, in->a) ? k : 0);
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
        return;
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
            x_alu_rr(x, ALU_XOR, R8, R8);
            for (u32 k = 0; k < NL; k++) {
                x_mov_load32(x, RAX, S(G, in->a, 0, vy(G, in->a) ? k : 0));
                x_not(x, RAX);
                if (in->c) { x_mov_load32(x, RCX, S(G, in->c, 0, vy(G, in->c) ? k : 0)); x_alu_rr(x, ALU_AND, RAX, RCX); }
                x_alu_imm(x, ALU_AND, RAX, 1);
                x_alu_rr(x, ALU_OR, R8, RAX);
            }
            x_test_rr(x, R8, R8);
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
            copy_layout(G, g->param_types[i], RSP, (i32)(G->call_area + off), pv, RSP, (i32)G->voff[items[i]], vy(G, items[i]));
            off += slot_size(G, g->param_types[i], pv);
        }
        u32 mask_off = G->call_area + off;
        if (g->kind == FK_SPMD) {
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
        x_mov_load64(x, RCX, xm(RSP, F_CTX));
        x_lea(x, RDX, xm(RSP, D));
        ng_addr(G, RAX, ng_sym(G, "lane_dispatch", NULL), 0);
        x_call_reg(x, RAX);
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

// Copies the values a jump from block `from` gives the phis of block `to`:
// first all of them to the staging area, then into the phis.
static void phi_copies(NGen *G, u32 from, u32 to) {
    IrFunc *f = G->f;
    IrBlock *b = &f->blocks[to];
    if (!b->phi_count) return;
    u32 pred = 0;
    while (pred < b->pred_count && b->preds[pred] != from) pred++;
    u32 off = 0;
    for (u32 i = 0; i < b->phi_count; i++) {
        IrValue p = b->insts[i];
        IrValue src = ir_list_items(f, f->insts[p].list)[pred];
        copy_layout(G, f->insts[p].type, RSP, (i32)(G->phi_stage + off), vy(G, p), RSP, (i32)G->voff[src], vy(G, src));
        off += slot_size(G, f->insts[p].type, vy(G, p));
    }
    off = 0;
    for (u32 i = 0; i < b->phi_count; i++) {
        IrValue p = b->insts[i];
        u32 size = slot_size(G, f->insts[p].type, vy(G, p));
        for (u32 o = 0; o + 4 <= size; o += 4) copy_lane_raw(G, xm(RSP, (i32)(G->voff[p] + o)), xm(RSP, (i32)(G->phi_stage + off + o)), 4);
        off += size;
    }
}

static void ng_function(NGen *G, u32 fi) {
    IrFunc *f = G->m->fns[fi];
    X86 *x = &G->x;
    G->f = f;
    G->fi = fi;
    if (!f->built || f->broken) { ng_fail(G, 0, "function '%.*s' has no IR", (int)f->name.len, f->name.ptr); return; }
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

    x_place(x, native_fn_label(G, fi));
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
    x_mov_store64(x, xm(RSP, F_ARGS), RCX);
    x_mov_store64(x, xm(RSP, F_RET), RDX);
    x_mov_store64(x, xm(RSP, F_CTX), R8);
    x_mov_store64(x, xm(RSP, F_MASK), R9);
    // Kernels: global memory is shared with the CPU; no other setup.

    G->exit_label = x_label(x);
    G->block_labels = arena_array(G->arena, u32, f->block_count + 1);
    for (u32 b = 0; b < f->block_count; b++) G->block_labels[b] = x_label(x);

    for (u32 b = 0; b < f->block_count && !G->failed; b++) {
        IrBlock *bl = &f->blocks[b];
        x_place(x, G->block_labels[b]);
        if (b && !bl->pred_count) { x_jmp(x, G->exit_label); continue; }
        for (u32 i = bl->phi_count; i < bl->count && !G->failed; i++) {
            IrValue v = bl->insts[i];
            IrInst *in = &f->insts[v];
            switch (in->op) {
            case IR_JUMP:
                phi_copies(G, b, in->imm);
                x_jmp(x, G->block_labels[in->imm]);
                break;
            case IR_BRANCH: {
                u32 yes = x_label(x);
                x_cmp_mem32_imm(x, S(G, in->a, 0, 0), 0);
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
                    copy_layout(G, f->ret, R10, 0, rv, RSP, (i32)G->voff[in->a], vy(G, in->a));
                }
                x_jmp(x, G->exit_label);
                break;
            case IR_UNREACHABLE:
                fail_exit(G, 2, in->node, 0);
                break;
            default:
                ng_inst(G, v, in);
                break;
            }
        }
    }
    x_place(x, G->exit_label);
    x_mov_rr(x, RSP, RBP);
    x_pop(x, RBP);
    x_ret(x);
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
    u8 *code = VirtualAlloc(NULL, G->x.n, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE);
    memcpy(code, G->x.code, G->x.n);
    DWORD old;
    VirtualProtect(code, G->x.n, PAGE_EXECUTE_READ, &old);
    FlushInstructionCache(GetCurrentProcess(), code, G->x.n);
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
