// simt.c: whether a kernel or stage can run its GPU copy (IrFunc.simt, lower.c), in which
// varying conditions branch and the GPU masks the lanes a branch leaves out; and the votes
// such a copy does not need.
//
// In the masked IR every lane runs everything and the mask says who counts. In the copy the
// lanes that run are the lanes that are on. The two differ for an instruction that needs the
// lanes that are off: a shuffle that reads them, a barrier they have to reach, a derivative
// between a fragment and a neighbor that is off.

// Whether the device keeps invocations maximally reconverged (VK_KHR_shader_maximal_reconvergence):
// a runtime that finds it missing clears this, and kernels with votes stay masked.
static bool spirv_maximal_reconvergence = true;

// ---------------------------------------------------------------------------
// Votes that only save work
//
// `if (none(alive)) { break; }` and `if (any(edge)) { if (edge) { ... } }` ask the gang so that
// it can skip work no lane needs. A lane that branches skips its own work already, and the vote
// costs it: an instruction, and maximal reconvergence for the whole kernel, which keeps the
// driver from unrolling and merging loops (the ray tracer of bench/ ran 13% slower for one).
//
// The lane's own condition replaces the vote when a lane cannot tell the difference. Take any(p):
// a lane with p true knows the answer. A lane with p false does not, so both answers must
// lead it to the same place with the same values and nothing done on the way:
// - the branch is an `if`: from both sides the lane reaches the merge, with equal phis there;
// - it leaves a loop: every further iteration, with p false, changes nothing the lane still
//   uses, keeps p false, and leaves the loop at the same exit with the same values.
// The proof follows the blocks the lane can reach when p is false. What it cannot show, stays.

typedef struct Votes {
    Types    *t;
    IrModule *m;
    IrFunc   *f;
    u32      *order, *pos, order_count;     // reachable blocks in reverse postorder; block -> index
    u8       *reach;
    u8       *fn_seen;                      // simt_pure_fn: 1 being looked at, 2 pure, 3 not
    // One question: p is false.
    IrValue   fact[16];
    bool      fact_is[16];
    u32       fact_count;
    u8       *live;                         // per block: the lane may reach it
    u8       *edge;                         // per block: bits 0 and 1: the lane may take that successor
    u8       *in_loop;                      // per block, when the branch leaves a loop
    u32       header;                       // that loop's header (UINT32_MAX: an if)
    u8       *visiting;                     // per value: a phi being resolved
    u32       work;                         // steps left before giving up
} Votes;

static u32 ir_successors(IrFunc *f, u32 b, u32 succ[2]) {
    IrBlock *bl = &f->blocks[b];
    if (!bl->count) return 0;
    IrInst *t = &f->insts[bl->insts[bl->count - 1]];
    if (t->op == IR_JUMP) { succ[0] = t->imm; return 1; }
    if (t->op == IR_BRANCH) { succ[0] = t->imm; succ[1] = t->imm2; return 2; }
    return 0;
}

// The reachable blocks in reverse postorder, which puts every block after
// its dominators, as SPIR-V requires. Returns how many there are.
static u32 ir_block_order(IrFunc *f, u8 *seen, u32 *order) {
    u32 n = f->block_count;
    u32 *stack = calloc(n + 1, sizeof(u32)), *next = calloc(n + 1, sizeof(u32)), *post = calloc(n + 1, sizeof(u32));
    u32 sp = 0, np = 0;
    stack[sp++] = 0;
    seen[0] = 1;
    while (sp) {
        u32 b = stack[sp - 1];
        u32 succ[2];
        u32 ns = ir_successors(f, b, succ);
        if (next[b] < ns) {
            // Visit the second successor first, so the first (a then-branch, a
            // loop body) comes first in the final order.
            u32 s = succ[ns - 1 - next[b]++];
            if (!seen[s]) { seen[s] = 1; stack[sp++] = s; }
            continue;
        }
        post[np++] = b;
        sp--;
    }
    for (u32 i = 0; i < np; i++) order[i] = post[np - 1 - i];
    free(stack);
    free(next);
    free(post);
    return np;
}

// An instruction whose value depends on its operands alone.
static bool simt_value_op(u8 op) {
    switch (op) {
    case IR_CONST: case IR_PARAM: case IR_ENTRY_MASK: case IR_LANE_ID: case IR_LANE_COUNT: case IR_GLOBAL_ID: case IR_LOCAL_ID:
    case IR_GROUP_ID: case IR_GROUP_COUNT: case IR_SUBGROUP_ID: case IR_STAGE_IN:
    case IR_ADD: case IR_SUB: case IR_MUL: case IR_DIV: case IR_REM: case IR_AND: case IR_OR: case IR_XOR: case IR_SHL: case IR_SHR:
    case IR_SAT_ADD: case IR_SAT_SUB: case IR_SAT_MUL:
    case IR_EQ: case IR_NE: case IR_LT: case IR_LE: case IR_GT: case IR_GE: case IR_NEG: case IR_NOT: case IR_MATMUL:
    case IR_CONVERT: case IR_BITCAST: case IR_SPLAT: case IR_BITS_GET: case IR_BITS_SET: case IR_CONCAT:
    case IR_EXTRACT: case IR_INSERT: case IR_EXTRACT_DYN: case IR_INSERT_DYN: case IR_MAKE: case IR_SWIZZLE: case IR_SELECT:
    case IR_SLICE_MAKE: case IR_SLICE_PTR: case IR_SLICE_LEN: case IR_ELEM_ADDR: case IR_FIELD_ADDR: case IR_MATH:
        return true;
    default: return false;
    }
}

static bool simt_pure_fn(Votes *V, u32 fi);

// Whether a lane that runs this instruction for nothing leaves no trace: no memory written, and
// no other lane that would notice it missing.
static bool simt_pure(Votes *V, IrInst *in) {
    if (simt_value_op(in->op)) return true;
    switch (in->op) {
    case IR_NOP: case IR_PHI: case IR_UNDEF: case IR_LOAD: case IR_SHARED_ADDR:
    case IR_JUMP: case IR_BRANCH:
    case IR_BOUNDS: case IR_EXPECT:         // (nothing in GPU code)
        return true;
    case IR_INTRINSIC:
        return in->imm == B_LOAD || in->imm == B_SAMPLE_LOD || in->imm == B_SAMPLE_CMP_LOD || in->imm == B_GATHER4 ||
               in->imm == B_GATHER4_CMP;
    case IR_CALL: return simt_pure_fn(V, in->imm);
    default: return false;
    }
}

static bool simt_pure_fn(Votes *V, u32 fi) {
    if (V->fn_seen[fi]) return V->fn_seen[fi] == 2;   // (a function that calls itself: not)
    V->fn_seen[fi] = 1;
    IrFunc *f = V->m->fns[fi];
    if (f->simt) f = f->simt;
    bool pure = f->built && !f->broken;
    for (u32 b = 0; pure && b < f->block_count; b++) {
        for (u32 i = 0; pure && i < f->blocks[b].count; i++) {
            IrInst *in = &f->insts[f->blocks[b].insts[i]];
            pure = in->op == IR_RETURN || in->op == IR_UNREACHABLE || simt_pure(V, in);
        }
    }
    V->fn_seen[fi] = pure ? 2 : 3;
    return pure;
}

static int simt_truth(Votes *V, IrValue v, u32 depth);

// The value v has for the lane: a phi all of whose live edges bring one value is that value, a
// select on a known condition the side it takes. Otherwise v itself.
static IrValue simt_resolve(Votes *V, IrValue v, u32 depth) {
    IrFunc *f = V->f;
    IrInst *in = &f->insts[v];
    if (depth > 24 || !V->work) return v;
    V->work--;
    if (in->op == IR_SELECT) {
        int c = simt_truth(V, in->a, depth + 1);
        return c < 0 ? v : simt_resolve(V, c ? in->b : in->c, depth + 1);
    }
    if (in->op != IR_PHI || in->block == V->header || !V->live[in->block]) return v;
    if (V->visiting[v]) return 0;           // around a loop to itself: no other value
    V->visiting[v] = 1;
    IrBlock *bl = &f->blocks[in->block];
    IrValue same = 0;
    bool one = true;
    for (u32 k = 0; one && k < bl->pred_count; k++) {
        u32 p = bl->preds[k], succ[2];
        if (!V->reach[p]) continue;
        // An edge from a block not looked at yet (an inner loop's latch) counts as taken.
        if (V->pos[p] < V->pos[in->block]) {
            if (!V->live[p]) continue;
            u32 ns = ir_successors(f, p, succ);
            bool taken = false;
            for (u32 s = 0; s < ns; s++) taken |= succ[s] == in->block && (V->edge[p] >> s & 1);
            if (!taken) continue;
        }
        IrValue o = simt_resolve(V, ir_list_items(f, in->list)[k], depth + 1);
        if (!o || o == v) continue;
        if (same && same != o) one = false;
        same = o;
    }
    V->visiting[v] = 0;
    return one && same ? same : v;
}

// Whether two values are the same for the lane, by what they are computed from.
static bool simt_same(Votes *V, IrValue a, IrValue b, u32 depth) {
    if (a == b) return true;
    if (!a || !b || depth > 12) return false;
    a = simt_resolve(V, a, depth);
    b = simt_resolve(V, b, depth);
    if (a == b) return a != 0;
    if (!a || !b || !V->work) return false;
    IrFunc *f = V->f;
    IrInst *x = &f->insts[a], *y = &f->insts[b];
    if (x->op != y->op || x->type != y->type || !simt_value_op(x->op)) return false;
    if (x->op == IR_CONST) return f->consts[x->imm] == f->consts[y->imm];
    if (x->flags != y->flags || x->imm != y->imm || x->imm2 != y->imm2 || !x->list != !y->list) return false;
    if ((x->a || y->a) && !simt_same(V, x->a, y->a, depth + 1)) return false;
    if ((x->b || y->b) && !simt_same(V, x->b, y->b, depth + 1)) return false;
    if ((x->c || y->c) && !simt_same(V, x->c, y->c, depth + 1)) return false;
    if (x->list) {
        u32 n = ir_list_count(f, x->list);
        if (n != ir_list_count(f, y->list)) return false;
        for (u32 i = 0; i < n; i++) if (!simt_same(V, ir_list_items(f, x->list)[i], ir_list_items(f, y->list)[i], depth + 1)) return false;
    }
    return true;
}

static bool simt_scalar_bool(Votes *V, IrValue v) {
    return type_kind(V->t, V->f->insts[v].type) == TY_BOOL;
}

// A bool the lane knows: 1, 0, or -1 for one it does not.
static int simt_truth(Votes *V, IrValue v, u32 depth) {
    if (!v || depth > 12 || !V->work || !simt_scalar_bool(V, v)) return -1;
    for (u32 i = 0; i < V->fact_count; i++) if (V->fact[i] == v) return V->fact_is[i];
    IrFunc *f = V->f;
    IrValue r = simt_resolve(V, v, depth);
    if (!r) return -1;
    if (r != v) return simt_truth(V, r, depth + 1);
    IrInst *in = &f->insts[v];
    if (in->op == IR_CONST) return f->consts[in->imm] != 0;
    if (in->op == IR_NOT) { int a = simt_truth(V, in->a, depth + 1); return a < 0 ? a : !a; }
    if (in->op == IR_AND || in->op == IR_OR) {
        int stop = in->op == IR_OR, a = simt_truth(V, in->a, depth + 1), b = simt_truth(V, in->b, depth + 1);
        if (a == stop || b == stop) return stop;
        if (a >= 0 && b >= 0) return !stop;
    }
    if (in->op != IR_PHI) {
        for (u32 i = 0; i < V->fact_count; i++) if (simt_same(V, V->fact[i], v, depth + 1)) return V->fact_is[i];
    }
    return -1;
}

static void simt_assume(Votes *V, IrValue v, bool is) {
    if (V->fact_count == ARRAY_COUNT(V->fact)) return;
    V->fact[V->fact_count] = v;
    V->fact_is[V->fact_count++] = is;
    IrInst *in = &V->f->insts[v];
    if (in->op == IR_NOT) simt_assume(V, in->a, !is);
    if ((in->op == IR_AND && is) || (in->op == IR_OR && !is)) {
        simt_assume(V, in->a, is);
        simt_assume(V, in->b, is);
    }
}

// Whether v, in the loop being left, is the same in every later iteration while p is false.
static bool simt_stable(Votes *V, IrValue v, u32 depth) {
    IrFunc *f = V->f;
    if (!v) return true;
    IrInst *in = &f->insts[v];
    if (in->op == IR_CONST || in->op == IR_UNDEF || !V->in_loop[in->block]) return true;
    if (depth > 12 || !V->work) return false;
    if (in->op == IR_PHI && in->block == V->header) {
        IrBlock *bl = &f->blocks[in->block];
        for (u32 k = 0; k < bl->pred_count; k++) {
            u32 p = bl->preds[k];
            if (!V->reach[p] || !V->in_loop[p] || !V->live[p]) continue;
            IrValue next = ir_list_items(f, in->list)[k];
            if (simt_same(V, next, v, 0)) continue;
            int now = simt_truth(V, v, 0);
            if (now < 0 || simt_truth(V, next, 0) != now) return false;
        }
        return true;
    }
    IrValue r = simt_resolve(V, v, 0);
    if (!r) return false;
    if (r != v) return simt_stable(V, r, depth + 1);
    if (!simt_value_op(in->op)) return false;
    if (!simt_stable(V, in->a, depth + 1) || !simt_stable(V, in->b, depth + 1) || !simt_stable(V, in->c, depth + 1)) return false;
    for (u32 i = 0; in->list && i < ir_list_count(f, in->list); i++) {
        if (!simt_stable(V, ir_list_items(f, in->list)[i], depth + 1)) return false;
    }
    return true;
}

// Marks the blocks and edges the lane can take from `from` on (whose own instructions do not
// count unless `whole`), up to `stop`. False when it meets something with an effect, or goes
// where it may not: out of the function, or out of the loops around an `if`.
// `vote`: the vote in question, which would be gone.
static bool simt_walk(Votes *V, u32 from, bool whole, u32 stop, IrValue vote) {
    IrFunc *f = V->f;
    memset(V->live, 0, f->block_count);
    memset(V->edge, 0, f->block_count);
    V->live[from] = 1;
    for (u32 oi = V->pos[from]; oi < V->order_count; oi++) {
        u32 b = V->order[oi];
        if (!V->live[b] || b == stop) continue;
        IrBlock *bl = &f->blocks[b];
        for (u32 i = 0; i < bl->count; i++) {
            if (b == from && !whole && i + 1 < bl->count) continue;
            if (bl->insts[i] != vote && !simt_pure(V, &f->insts[bl->insts[i]])) return false;
        }
        IrInst *t = &f->insts[bl->insts[bl->count - 1]];
        u32 succ[2], ns = ir_successors(f, b, succ);
        int c = t->op == IR_BRANCH && !(b == from && !whole) ? simt_truth(V, t->a, 0) : -1;
        for (u32 s = 0; s < ns; s++) {
            if (c >= 0 && s != (c ? 0u : 1u)) continue;
            u32 to = succ[s];
            V->edge[b] |= (u8)(1u << s);
            if (to == stop || to == V->header) { V->live[to] = 1; continue; }
            if (V->header != UINT32_MAX && !V->in_loop[to]) return false;
            if (V->pos[to] <= V->pos[b]) {         // back to an inner loop's header
                if (!V->live[to]) return false;
                continue;
            }
            V->live[to] = 1;
        }
    }
    return V->live[stop] && V->work;
}

// Every live edge into block `to` brings its phis equal values (stable ones, leaving a loop).
static bool simt_phis_agree(Votes *V, u32 to) {
    IrFunc *f = V->f;
    IrBlock *bl = &f->blocks[to];
    for (u32 i = 0; i < bl->phi_count; i++) {
        u32 *ops = ir_list_items(f, f->insts[bl->insts[i]].list);
        IrValue first = 0;
        for (u32 k = 0; k < bl->pred_count; k++) {
            u32 p = bl->preds[k], succ[2];
            if (!V->reach[p] || !V->live[p]) continue;
            u32 ns = ir_successors(f, p, succ);
            bool taken = false;
            for (u32 s = 0; s < ns; s++) taken |= succ[s] == to && (V->edge[p] >> s & 1);
            if (!taken) continue;
            if (V->header != UINT32_MAX && !simt_stable(V, ops[k], 0)) return false;
            if (!first) first = ops[k];
            else if (!simt_same(V, first, ops[k], 0)) {
                int a = simt_truth(V, first, 0);
                if (a < 0 || a != simt_truth(V, ops[k], 0)) return false;
            }
        }
    }
    return true;
}

// The innermost loop around block b: its header, or UINT32_MAX. Marks its blocks in in_loop.
static u32 simt_loop_of(Votes *V, u32 b) {
    IrFunc *f = V->f;
    u32 *stack = arena_array(V->m->arena, u32, V->order_count * 2 + 2);
    for (u32 oi = V->pos[b] + 1; oi-- > 0;) {      // headers before b, nearest first
        u32 h = V->order[oi];
        IrBlock *hb = &f->blocks[h];
        if (hb->construct != CONSTRUCT_LOOP) continue;
        memset(V->in_loop, 0, f->block_count);
        u32 sp = 0;
        stack[sp++] = h;
        V->in_loop[h] = 1;
        while (sp) {
            u32 succ[2], x = stack[--sp], ns = ir_successors(f, x, succ);
            for (u32 s = 0; s < ns; s++) {
                if (succ[s] == hb->merge - 1 || V->in_loop[succ[s]]) continue;
                V->in_loop[succ[s]] = 1;
                stack[sp++] = succ[s];
            }
        }
        if (V->in_loop[b]) return h;
    }
    memset(V->in_loop, 0, f->block_count);
    return UINT32_MAX;
}

// Whether a lane with p false cannot tell which way block b's branch goes. `own` is the
// successor its own condition would take.
static bool simt_vote_needless(Votes *V, u32 b, IrValue vote, IrValue p, bool p_is, u32 own) {
    IrFunc *f = V->f;
    IrBlock *bl = &f->blocks[b];
    V->fact_count = 0;
    V->work = 20000;
    simt_assume(V, p, p_is);
    // An `if`: both sides to the merge.
    if (bl->construct == CONSTRUCT_SELECTION) {
        u32 merge = bl->merge - 1;
        V->header = UINT32_MAX;
        if (V->reach[merge]) {
            // (a jump out of the loops around the if meets their merge or continue block)
            bool out = !simt_walk(V, b, false, merge, vote);
            for (u32 h = 0; !out && h < f->block_count; h++) {
                IrBlock *hb = &f->blocks[h];
                if (hb->construct != CONSTRUCT_LOOP || V->live[h]) continue;
                u32 after = hb->merge - 1, latch = hb->cont - 1;    // (b itself may be what comes after a loop)
                out = (V->live[after] && after != merge && after != b) || (V->live[latch] && latch != merge && latch != b);
            }
            if (!out && simt_phis_agree(V, merge) && V->work) return true;
        }
    }
    // Leaving a loop.
    V->work = 20000;
    u32 h = V->header = simt_loop_of(V, b);
    if (h == UINT32_MAX) return false;
    u32 exit = f->blocks[h].merge - 1;
    // Its own condition takes the lane out, and nowhere else.
    for (u32 at = own, n = 0; at != exit; n++) {
        IrBlock *x = &f->blocks[at];
        if (n > 4 || !V->in_loop[at] || x->phi_count || x->count != 1 || f->insts[x->insts[0]].op != IR_JUMP) return false;
        at = f->insts[x->insts[0]].imm;
    }
    if (!simt_walk(V, h, true, exit, vote)) return false;
    if (!simt_stable(V, p, 0) || !simt_phis_agree(V, exit)) return false;
    // What the loop computes and code after it uses.
    for (u32 oi = 0; oi < V->order_count; oi++) {
        u32 u = V->order[oi];
        if (V->in_loop[u]) continue;
        for (u32 i = u == exit ? f->blocks[u].phi_count : 0; i < f->blocks[u].count; i++) {
            IrInst *in = &f->insts[f->blocks[u].insts[i]];
            IrValue ops[3] = { in->a, in->b, in->c };
            for (u32 k = 0; k < 3; k++) if (ops[k] && !simt_stable(V, ops[k], 0)) return false;
            for (u32 k = 0; in->list && k < ir_list_count(f, in->list); k++) {
                if (!simt_stable(V, ir_list_items(f, in->list)[k], 0)) return false;
            }
        }
    }
    return V->work != 0;
}

static u32 simt_uses(IrFunc *f, IrValue v) {
    u32 n = 0;
    for (u32 b = 0; b < f->block_count; b++) {
        for (u32 i = 0; i < f->blocks[b].count; i++) {
            IrInst *in = &f->insts[f->blocks[b].insts[i]];
            n += (in->a == v) + (in->b == v) + (in->c == v);
            for (u32 k = 0; in->list && k < ir_list_count(f, in->list); k++) n += ir_list_items(f, in->list)[k] == v;
        }
    }
    return n;
}

// An instruction as it was before a vote was dropped.
typedef struct VoteUndo VoteUndo;
struct VoteUndo { VoteUndo *next; u32 inst; IrInst was; };

static void vote_change(IrModule *m, IrFunc *f, IrInst *in) {
    VoteUndo *u = arena_item(m->arena, VoteUndo);
    *u = (VoteUndo){ f->votes, (u32)(in - f->insts), *in };
    f->votes = u;
}

static void simt_keep_votes(IrFunc *f) {
    for (VoteUndo *u = f->votes; u; u = u->next) f->insts[u->inst] = u->was;
    f->votes = NULL;
}

static void simt_drop_votes(Types *t, IrModule *m, IrFunc *f) {
    if (f->votes) return;
    bool any = false;
    for (u32 v = 1; v < f->inst_count; v++) any |= f->insts[v].op == IR_ANY || f->insts[v].op == IR_ALL || f->insts[v].op == IR_NONE;
    if (!any) return;
    u32 nb = f->block_count + 1;
    Votes *V = arena_item(m->arena, Votes);
    V->t = t;
    V->m = m;
    V->f = f;
    V->order = arena_array(m->arena, u32, nb);
    V->pos = arena_array(m->arena, u32, nb);
    V->reach = arena_array(m->arena, u8, nb);
    V->live = arena_array(m->arena, u8, nb);
    V->edge = arena_array(m->arena, u8, nb);
    V->in_loop = arena_array(m->arena, u8, nb);
    V->visiting = arena_array(m->arena, u8, f->inst_count + 1);
    V->fn_seen = arena_array(m->arena, u8, m->fn_count + 1);
    V->order_count = ir_block_order(f, V->reach, V->order);
    for (u32 i = 0; i < V->order_count; i++) V->pos[V->order[i]] = i;
    // Inner branches first; a vote that goes can make one around it needless too.
    for (bool changed = true; changed;) {
        changed = false;
        for (u32 oi = V->order_count; oi-- > 0;) {
            u32 b = V->order[oi];
            IrBlock *bl = &f->blocks[b];
            IrInst *br = &f->insts[bl->insts[bl->count - 1]];
            if (br->op != IR_BRANCH) continue;
            IrValue c = br->a;
            bool flip = false;
            while (f->insts[c].op == IR_NOT) { c = f->insts[c].a; flip = !flip; }
            IrInst *vote = &f->insts[c];
            if (vote->op != IR_ANY && vote->op != IR_ALL && vote->op != IR_NONE) continue;
            // The branch on the lane's own x: `flip` when it is taken on x false. A lane is unsure of
            // any(x) and none(x) when its x is false, of all(x) when it is true.
            if (vote->op == IR_NONE) flip = !flip;
            IrValue x = vote->a;
            bool unsure = vote->op == IR_ALL;
            u32 own = unsure != flip ? br->imm : br->imm2;
            if (!simt_vote_needless(V, b, c, x, unsure, own)) continue;
            IrValue old = br->a;
            vote_change(m, f, br);
            br->a = x;
            if (flip) { u32 yes = br->imm; br->imm = br->imm2; br->imm2 = yes; }
            while (!simt_uses(f, old)) {           // the vote, and the nots on it
                IrInst *in = &f->insts[old];
                if (in->op != IR_NOT && in != vote) break;
                IrValue next = in->op == IR_NOT ? in->a : 0;
                vote_change(m, f, in);
                *in = (IrInst){ .op = IR_NOP, .block = in->block, .node = in->node };
                if (!next) break;
                old = next;
            }
            changed = true;
        }
    }
}

// ---------------------------------------------------------------------------
// The choice

typedef struct SimtUse {
    IrModule *m;
    u8       *seen;      // per function: 1 reached with every lane on, 2 with some that may be off
    bool      crosses;   // ballots and the like: operations between lanes other than votes
    bool      leaves;    // lanes leave a loop before others
    bool      lost;      // IrFunc.continue_lost
    bool      barrier;
} SimtUse;

// Whether function fi, reached with every lane on (`full`) or with some that may be off, can
// run its GPU copy.
static bool simt_ok(SimtUse *U, u32 fi, bool full) {
    u8 bit = full ? 1 : 2;
    if (U->seen[fi] & (bit | 2)) return true;      // (what holds with lanes off holds with all on)
    U->seen[fi] |= bit;
    IrFunc *f = U->m->fns[fi];
    if (!f->simt) return false;
    for (u32 i = 0; i < f->note_count; i++) if (f->notes[i].kind == NOTE_FOREACH) return false;   // (its gangs keep a mask of their own)
    U->leaves |= f->lanes_leave;
    U->lost |= f->continue_lost;
    for (u32 v = 1; v < f->inst_count; v++) {
        IrInst *in = &f->insts[v];
        bool all_on = full && !in->partial;
        switch (in->op) {
        case IR_REDUCE: case IR_PREFIX_ADD: case IR_EXTRACT_LANE: case IR_SHUFFLE: case IR_ROTATE:   // read other lanes
            // (With all_on they could run here, under maximal reconvergence: LaneEngine's 26 such
            // kernels ran no faster for it.)
            return false;
        case IR_BALLOT: case IR_BROADCAST_FIRST: case IR_ACTIVE_COUNT: case IR_FIRST_ACTIVE: U->crosses = true; break;
        case IR_BARRIER:                           // every lane has to reach it
            if (!all_on) return false;
            U->barrier = true;
            break;
        case IR_INTRINSIC:                         // a derivative needs the neighbors
            if (all_on) break;
            if (in->imm == B_DDX || in->imm == B_DDY || in->imm == B_FWIDTH || in->imm == B_SAMPLE || in->imm == B_SAMPLE_CMP) return false;
            break;
        case IR_CALL:
            if (U->m->fns[in->imm]->kind == FK_SPMD && !simt_ok(U, in->imm, all_on)) return false;
            break;
        default: break;
        }
    }
    return true;
}

static bool simt_votes(IrFunc *f) {
    for (u32 b = 0; b < f->block_count; b++) {
        for (u32 i = 0; i < f->blocks[b].count; i++) {
            u8 op = f->insts[f->blocks[b].insts[i]].op;
            if (op == IR_ANY || op == IR_ALL || op == IR_NONE) return true;
        }
    }
    return false;
}

// Whether to generate a kernel or stage from its GPU copy. *reconverge: votes, ballots and
// other cross-lane operations are left, which count or read the invocations running: maximal
// reconvergence makes those exactly the lanes that are on, and the SPIR-V asks for it.
//
// Where the device does not have it, such a kernel runs masked. So does one in which lanes
// also leave a loop before others: under maximal reconvergence AMD's compiler (2026) gives such
// loops wrong values, or does not come to an end (tests/spirv/control_flow.lane, late_exits).
static bool simt_use(Types *t, IrModule *m, u32 fi, bool *reconverge) {
    SimtUse U = { .m = m, .seen = arena_array(m->arena, u8, m->fn_count + 1) };
    *reconverge = false;
    if (!simt_ok(&U, fi, true)) return false;
    // Masks and branches disagree about these, and which is meant is open (spec/roadmap.md): each
    // keeps the answer it has had, branches in kernels without barriers and masks elsewhere.
    if (U.lost && (U.barrier || fk_stage(m->fns[fi]->kind))) return false;
    bool votes = false;
    for (u32 i = 0; i < m->fn_count; i++) {
        if (!U.seen[i]) continue;
        if (!U.crosses) simt_drop_votes(t, m, m->fns[i]->simt);
        votes |= simt_votes(m->fns[i]->simt);
    }
    if (!votes && !U.crosses) return true;
    // (every vote as it was written: a lane's own condition would make it leave loops alone)
    for (u32 i = 0; i < m->fn_count; i++) if (U.seen[i]) simt_keep_votes(m->fns[i]->simt);
    *reconverge = true;
    return spirv_maximal_reconvergence && !U.leaves && !fk_stage(m->fns[fi]->kind);
}
