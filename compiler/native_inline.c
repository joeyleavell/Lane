// native_inline.c: native code only. Small functions are inlined into a
// private copy of the caller, so a call no longer
// costs its argument block, its frame and every vector register live across
// it (Lane-to-Lane calls keep no ymm). The interpreter and SPIR-V keep the
// module's IR as it is.
//
// The call's block is split after the call: the callee's blocks (cloned, its
// parameters read as the arguments and its entry mask as the call's mask) run
// in between, each return a jump to the rest, and the call itself becomes the
// phi of the returned values there, so its uses stay as they are. Callees are
// inlined into first (bottom up); a function in a recursion is not inlined. A
// failure or crash in inlined code names the caller (and the callee's line).

enum {
    NINL_MAX_INSTS = 400,
    NINL_SINGLE_SPMD_INSTS = 2000,   // single-caller SPMD callees (avoids saving/clobbering all YMMs)
    NINL_CALLER_MAX = 2000,          // cap resulting caller size for scalar fn
    NINL_CALLER_SPMD_MAX = 4000,     // cap resulting caller size for kernels / spmd fn
};

static IrFunc *ninl_clone(IrModule *m, IrFunc *f) {
    Arena *A = m->arena;
    IrFunc *c = arena_item(A, IrFunc);
    *c = *f;
    c->insts = arena_array(A, IrInst, f->inst_count + 1);
    memcpy(c->insts, f->insts, sizeof(IrInst) * f->inst_count);
    c->inst_cap = f->inst_count;
    c->blocks = arena_array(A, IrBlock, f->block_count + 1);
    c->block_cap = f->block_count;
    for (u32 b = 0; b < f->block_count; b++) {
        IrBlock *s = &f->blocks[b], *d = &c->blocks[b];
        *d = *s;
        d->insts = arena_array(A, u32, s->count + 1);
        memcpy(d->insts, s->insts, sizeof(u32) * s->count);
        d->cap = s->count;
        d->preds = arena_array(A, u32, s->pred_count + 1);
        memcpy(d->preds, s->preds, sizeof(u32) * s->pred_count);
        d->pred_cap = s->pred_count;
    }
    c->consts = arena_array(A, u64, f->const_count + 1);
    memcpy(c->consts, f->consts, sizeof(u64) * f->const_count);
    c->const_cap = f->const_count;
    c->extra = arena_array(A, u32, f->extra_count + 1);
    memcpy(c->extra, f->extra, sizeof(u32) * f->extra_count);
    c->extra_cap = f->extra_count;
    c->var_writes = arena_array(A, IrVarWrite, f->var_write_count + 1);
    if (f->var_write_count) memcpy(c->var_writes, f->var_writes, sizeof(IrVarWrite) * f->var_write_count);
    c->var_write_cap = f->var_write_count;
    return c;
}

static u32 ninl_size(IrFunc *f) {
    u32 n = 0;
    for (u32 b = 0; b < f->block_count; b++) n += f->blocks[b].count;
    return n;
}

static bool ninl_uses(IrFunc *g, u8 op) {
    for (u32 b = 0; b < g->block_count; b++)
        for (u32 i = 0; i < g->blocks[b].count; i++) if (g->insts[g->blocks[b].insts[i]].op == op) return true;
    return false;
}

static IrFunc *ninl_func(NGen *G, u32 fi);

// Whether call v (in f) to g can be inlined, g being g's own inlined copy.
static bool ninl_ok(NGen *G, IrFunc *f, IrInst *call, IrFunc *g, IrFunc *orig, u32 g_size) {
    if (!orig->built || orig->broken || orig->kind == FK_KERNEL) return false;
    u32 lim = (orig->kind == FK_SPMD && G->inl_callers && G->inl_callers[call->imm] == 1)
              ? NINL_SINGLE_SPMD_INSTS : NINL_MAX_INSTS;
    if (g_size > lim) return false;
    u32 n = ir_list_count(f, call->list);
    u32 *args = ir_list_items(f, call->list);
    if (n != orig->param_count) return false;
    for (u32 i = 0; i < n; i++) {
        bool pv = orig->kind != FK_FN && orig->param_varying[i];
        if (!pv && f->insts[args[i]].varying) return false;
        if (pv && !f->insts[args[i]].varying && !call->c) return false;
    }
    if (!call->c && ninl_uses(g, IR_ENTRY_MASK)) return false;
    if (G->inl_rec[call->imm]) return false;   // part of a recursion: no call would go away
    if (ninl_uses(g, IR_BARRIER) || ninl_uses(g, IR_SHARED_ADDR)) return false;
    bool has_ret = call->type && call->type != G->t->t_void;
    for (u32 b = 0; b < g->block_count; b++) {
        for (u32 i = 0; i < g->blocks[b].count; i++) {
            IrInst *in = &g->insts[g->blocks[b].insts[i]];
            if (in->op != IR_RETURN) continue;
            if (has_ret && (!in->a || g->insts[in->a].varying != call->varying)) return false;
        }
    }
    return true;
}

static void ninl_set_pred(IrFunc *f, u32 block, u32 from, u32 to) {
    IrBlock *b = &f->blocks[block];
    for (u32 k = 0; k < b->pred_count; k++) if (b->preds[k] == from) b->preds[k] = to;
}

// Inlines call v, at index pos of block bi of f, to g (an inlined copy).
// foreign: g is from another unit, whose node numbers mean nothing in f's: its instructions take
// the call's node (a failure in them names the call's line; a debugger does not step into them).
static void ninl_one(NGen *G, IrFunc *f, u32 bi, u32 pos, IrValue v, IrFunc *g, bool foreign) {
    IrModule *m = G->m;
    Arena *A = m->arena;
    IrInst call = f->insts[v];
    u32 nargs = ir_list_count(f, call.list);
    u32 *argp = ir_list_items(f, call.list);
    IrValue args[64];
    for (u32 i = 0; i < nargs && i < 64; i++) args[i] = argp[i];

    // The rest of the block after the call, in a block of its own.
    u32 cb = ir_new_block(m, f);
    IrBlock *B = &f->blocks[bi];
    for (u32 i = pos + 1; i < B->count; i++) {
        IrValue w = B->insts[i];
        f->insts[w].block = cb;
        IrBlock *C = &f->blocks[cb];
        IR_GROW(A, C->insts, C->count, C->cap, 1);
        C->insts[C->count++] = w;
        B = &f->blocks[bi];
    }
    B = &f->blocks[bi];
    B->count = pos;
    // Promote any uniform argument passed to a varying parameter (select(mask, arg, arg) -> broadcast).
    for (u32 i = 0; i < nargs && i < 64; i++) {
        bool pv = g->kind != FK_FN && g->param_varying[i];
        if (pv && !f->insts[args[i]].varying) {
            IR_GROW(A, f->insts, f->inst_count, f->inst_cap, 1);
            IrValue bid = f->inst_count++;
            f->insts[bid] = (IrInst){ .op = IR_SELECT, .type = g->param_types[i], .a = call.c, .b = args[i], .c = args[i],
                                      .node = call.node, .block = bi, .varying = 1 };
            B = &f->blocks[bi];
            IR_GROW(A, B->insts, B->count, B->cap, 1);
            B->insts[B->count++] = bid;
            args[i] = bid;
        }
    }
    {   // its successors come from the rest now
        IrBlock *C = &f->blocks[cb];
        IrInst *t = C->count ? &f->insts[C->insts[C->count - 1]] : NULL;
        if (t && t->op == IR_JUMP) ninl_set_pred(f, t->imm, bi, cb);
        if (t && t->op == IR_BRANCH) { ninl_set_pred(f, t->imm, bi, cb); if (t->imm2 != t->imm) ninl_set_pred(f, t->imm2, bi, cb); }
    }
    for (u32 i = 0; i < f->var_write_count; i++) {   // debug info: writes after the call are in the rest
        IrVarWrite *w = &f->var_writes[i];
        if (w->block == bi && w->after && f->insts[w->after].block == cb) w->block = cb;
        if (w->after == v) w->block = cb;
    }

    // The callee's blocks and instructions, renumbered.
    u32 *bmap = arena_array(A, u32, g->block_count + 1);
    for (u32 b = 0; b < g->block_count; b++) bmap[b] = ir_new_block(m, f);
    IrValue *vmap = arena_array(A, IrValue, g->inst_count + 1);
    for (u32 b = 0; b < g->block_count; b++) {
        for (u32 i = 0; i < g->blocks[b].count; i++) {
            IrValue w = g->blocks[b].insts[i];
            IrInst *in = &g->insts[w];
            if (in->op == IR_PARAM) { vmap[w] = in->imm < nargs ? args[in->imm] : 0; continue; }
            if (in->op == IR_ENTRY_MASK) { vmap[w] = call.c; continue; }
            IR_GROW(A, f->insts, f->inst_count, f->inst_cap, 1);
            vmap[w] = f->inst_count++;
        }
    }
    IrValue rets[256];
    u32 rblocks[256], nret = 0;
    for (u32 b = 0; b < g->block_count; b++) {
        u32 nb = bmap[b];
        IrBlock *gb = &g->blocks[b];
        for (u32 k = 0; k < gb->pred_count; k++) ir_add_pred(m, f, nb, bmap[gb->preds[k]]);
        for (u32 i = 0; i < gb->count; i++) {
            IrValue w = gb->insts[i];
            IrInst in = g->insts[w];
            if (in.op == IR_PARAM || in.op == IR_ENTRY_MASK) continue;
            IrValue id = vmap[w];
            in.a = in.a ? vmap[in.a] : 0;
            in.b = in.b ? vmap[in.b] : 0;
            in.c = in.c ? vmap[in.c] : 0;
            in.block = nb;
            if (foreign) in.node = call.node;
            if (in.list) {
                u32 n = ir_list_count(g, in.list);
                u32 *items = ir_list_items(g, in.list);
                IrValue tmp[256], *vals = n <= 256 ? tmp : arena_array(A, IrValue, n);
                for (u32 k = 0; k < n; k++) vals[k] = items[k] ? vmap[items[k]] : 0;
                in.list = ir_list(m, f, vals, n);
            }
            switch (in.op) {
            case IR_CONST: in.imm = ir_const_index(m, f, g->consts[in.imm]); break;
            case IR_JUMP: in.imm = bmap[in.imm]; break;
            case IR_BRANCH: in.imm = bmap[in.imm]; in.imm2 = bmap[in.imm2]; break;
            case IR_PHI: in.imm = UINT32_MAX; break;   // not a named local of the caller
            case IR_RETURN:
                if (nret < 256) { rets[nret] = in.a; rblocks[nret++] = nb; }
                in = (IrInst){ .op = IR_JUMP, .imm = cb, .node = foreign ? call.node : in.node, .block = nb };
                break;
            default: break;
            }
            f->insts[id] = in;
            IrBlock *NB = &f->blocks[nb];
            IR_GROW(A, NB->insts, NB->count, NB->cap, 1);
            NB->insts[NB->count++] = id;
            if (in.op == IR_PHI) NB->phi_count++;
        }
    }
    // The call's block goes into the callee's first block.
    IrInst jump = { .op = IR_JUMP, .imm = bmap[0], .node = call.node, .block = bi };
    IR_GROW(A, f->insts, f->inst_count, f->inst_cap, 1);
    IrValue jid = f->inst_count++;
    f->insts[jid] = jump;
    B = &f->blocks[bi];
    IR_GROW(A, B->insts, B->count, B->cap, 1);
    B->insts[B->count++] = jid;
    ir_add_pred(m, f, bmap[0], bi);
    // The rest starts with the call, now the phi of what was returned.
    for (u32 k = 0; k < nret; k++) ir_add_pred(m, f, cb, rblocks[k]);
    IrInst *ci = &f->insts[v];
    if (call.type && call.type != G->t->t_void && nret) {
        ci->op = IR_PHI;
        ci->a = ci->b = ci->c = 0;
        ci->imm = UINT32_MAX;
        ci->list = ir_list(m, f, rets, nret);
        ci->block = cb;
        IrBlock *C = &f->blocks[cb];
        IR_GROW(A, C->insts, C->count, C->cap, 1);
        memmove(&C->insts[1], &C->insts[0], sizeof(u32) * C->count);
        C->insts[0] = v;
        C->count++;
        C->phi_count = 1;
    } else {
        ci->removed = 1;   // a void call: nothing reads it
    }
}

// f's copy with its small callees inlined (memoized; f itself while it is being made).
static IrFunc *ninl_func(NGen *G, u32 fi) {
    IrModule *m = G->m;
    if (!G->inl) {
        G->inl = arena_array(G->arena, IrFunc *, m->fn_count + 1);
        G->inl_state = arena_array(G->arena, u8, m->fn_count + 1);
        G->inl_rec = arena_array(G->arena, u8, m->fn_count + 1);
        G->inl_callers = arena_array(G->arena, u32, m->fn_count + 1);
        G->inl_stack = arena_array(G->arena, u32, m->fn_count + 1);
        for (u32 k = 0; k < m->fn_count; k++) {
            IrFunc *mf = m->fns[k];
            if (!mf || !mf->built || mf->broken) continue;
            for (u32 b = 0; b < mf->block_count; b++)
                for (u32 i = 0; i < mf->blocks[b].count; i++) {
                    IrInst *in = &mf->insts[mf->blocks[b].insts[i]];
                    if (in->op == IR_CALL && !in->removed && in->imm < m->fn_count) G->inl_callers[in->imm]++;
                }
        }
    }
    IrFunc *orig = m->fns[fi];
    if (G->inl_state[fi] == 2) return G->inl[fi];
    if (G->inl_state[fi] == 1 || !orig->built || orig->broken) return orig;   // recursion: as it is
    static int off = -1;   // LANE_NO_INLINE=1: calls stay calls
    if (off < 0) off = getenv("LANE_NO_INLINE") != NULL;
    // The PDB has no inline frames. Preserve call sites for F5 breakpoints and stepping.
    if (off || G->debug_locals) return orig;
    G->inl_state[fi] = 1;
    G->inl_stack[G->inl_depth++] = fi;
    IrFunc *f = ninl_clone(m, orig);
    u32 f_size = ninl_size(f);
    u32 f_cap = f->kind == FK_FN ? NINL_CALLER_MAX : NINL_CALLER_SPMD_MAX;
    for (u32 b = 0; b < f->block_count; b++) {
        for (u32 i = 0; i < f->blocks[b].count; i++) {
            IrValue v = f->blocks[b].insts[i];
            IrInst *in = &f->insts[v];
            if (in->op != IR_CALL || in->removed) continue;
            IrFunc *gorig = m->fns[in->imm];
            if (G->inl_state[in->imm] == 1) {   // a recursion: every function from that one to here is in it
                u32 k = G->inl_depth;
                while (k > 0 && G->inl_stack[k - 1] != in->imm) k--;
                for (u32 q = k ? k - 1 : 0; q < G->inl_depth; q++) G->inl_rec[G->inl_stack[q]] = 1;
                continue;
            }
            IrFunc *g = ninl_func(G, in->imm);
            u32 g_size = ninl_size(g);
            if (!ninl_ok(G, f, in, g, gorig, g_size)) continue;
            if (f_size + g_size > f_cap) continue;
            ninl_one(G, f, b, i, v, g, gorig->module != orig->module || gorig->unit != orig->unit);
            f_size += g_size;
            break;   // the rest of this block moved: go on with the next block (the rest comes later)
        }
    }
    G->inl_depth--;
    G->inl[fi] = f;
    G->inl_state[fi] = 2;
    return f;
}
