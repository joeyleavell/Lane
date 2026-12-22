// native_mem.c: large uniform aggregates in memory (spec/x86-backend.md, "Large aggregates").
//
// A uniform struct, tuple, array or union of more than NG_BIG_BYTES is not split into virtual
// registers. It is held in Lane's memory layout, and so is every aggregate read out of one. Before
// selection, n2_mem_plan decides where each lives:
//
//   MK_SLOT   storage of its own in the frame (or the caller's result memory, for what is returned)
//   MK_EXT    memory someone else owns: a parameter (the caller's), or what a load reads when
//             nothing is written between the load and its uses
//   MK_ZERO   every bit 0: no storage, its uses write zeros
//   MK_VIEW   a member or element of another such value: an address
//   MK_BUILD  made only for the value or the store that uses it, which makes it in place there
//
// Slots are shared by values that are never live at once. A phi and its sources share one where
// they can (no copy on the edge), and so do an insert and the aggregate it replaces, when that is
// not read again: `d.pads[p].axes[i] = x` on a local is one store. A value in a slot is written
// only by the instruction that defines it, so views and pointers to it stay good while it is live.

enum { MK_NONE, MK_SLOT, MK_EXT, MK_ZERO, MK_VIEW, MK_BUILD };

typedef struct N2Slot { u32 size; i32 off; bool ret; } N2Slot;

struct N2Mem {
    u8      *kind;           // per IR value: MK_*
    u8      *zero;           // per IR value: 0 not known yet, 1 every bit 0, 2 not
    u8      *proven;         // per extract_dyn / insert_dyn: its index is in range
    IrValue *root;           // MK_VIEW: the slot or external value it is part of
    MMem    *loc;            // where it is (MK_SLOT from the start, MK_EXT and MK_VIEW once selected)
    u32     *blk, *pos;      // per IR value: its block, and its place there
    u32     *sidx;           // MK_SLOT: its number
    IrValue *slots;          // the MK_SLOT values, by number
    u32      nslot, words;
    u32     *cls;            // per number: its class (values sharing storage), by union-find
    u32     *slot_of;        // per class: its place in `st`
    N2Slot  *st;
    u32      nst;
    u64     *mem, *inter;    // per class: its values, and those live where one of them is written
    IrValue *uses;           // mem_uses' result: the slots and external values an instruction reads
    u32      nuse, cuse;
};

// ---------------------------------------------------------------------------
// Types and members

static bool n2_is_aggr(NGen *G, TypeId t) {
    switch (type_kind(G->t, t)) {
    case TY_STRUCT: case TY_RESOURCES: case TY_TUPLE: case TY_ARRAY: case TY_UNION: return true;
    default: return false;
    }
}

static bool n2_in_mem(N2 *N, IrValue v) { return N->mem && v && N->mem->kind[v] != MK_NONE; }

static bool n2_big_value(N2 *N, IrValue v) { return v && !vy2(N, v) && ng_big(N->G, vt2(N, v)); }

// Member i of an aggregate: its type, and its offset in memory.
static TypeId mem_member(NGen *G, TypeId agg, u32 i, u32 *off) {
    const Type ty = *type_get(G->t, agg);
    switch ((TypeKind)ty.kind) {
    case TY_STRUCT: case TY_RESOURCES: {
        type_size(G->c, agg);
        Symbol *s = G->c->syms[ty.decl];
        if (i >= s->field_count) return 0;
        *off = (u32)s->fields[i].offset;
        return s->fields[i].type;
    }
    case TY_TUPLE:
        if (i >= type_tuple_count(G->t, agg)) return 0;
        *off = (u32)tuple_offset(G->c, agg, i);
        return type_tuple_elem(G->t, agg, i);
    case TY_ARRAY:
        if (i >= ty.count) return 0;
        *off = (u32)(type_size(G->c, ty.elem) * i);
        return ty.elem;
    default:
        return 0;
    }
}

// Whether every bit of uniform value v is 0.
static bool mem_zero(N2 *N, IrValue v) {
    if (!v) return true;
    struct N2Mem *M = N->mem;
    if (M->zero[v]) return M->zero[v] == 1;
    IrFunc *f = N->f;
    IrInst *in = &f->insts[v];
    bool z = false;
    M->zero[v] = 2;
    if (!in->varying) {
        switch (in->op) {
        case IR_CONST: z = f->consts[in->imm] == 0; break;
        case IR_UNDEF: z = true; break;
        case IR_BITCAST: case IR_SPLAT: case IR_EXTRACT: z = mem_zero(N, in->a); break;
        case IR_EXTRACT_DYN: z = !vy2(N, in->b) && mem_zero(N, in->a); break;
        case IR_SLICE_MAKE: z = mem_zero(N, in->a) && mem_zero(N, in->b); break;
        case IR_MAKE: {
            u32 *items = ir_list_items(f, in->list), n = ir_list_count(f, in->list);
            z = true;
            for (u32 i = 0; i < n && z; i++) if (!i || items[i] != items[i - 1]) z = mem_zero(N, items[i]);
            break;
        }
        default: break;
        }
    }
    M->zero[v] = z ? 1 : 2;
    return z;
}

// ---------------------------------------------------------------------------
// The plan

static bool mem_live_inst(N2 *N, IrValue v, IrInst *in) {
    return !in->removed && (N->uses[v] || (n2_side_effect(in->op) && in->op != IR_PHI));
}

static void mem_push(N2 *N, IrValue v) {
    struct N2Mem *M = N->mem;
    if (M->nuse == M->cuse) {
        u32 cap = M->cuse ? M->cuse * 2 : 64;
        IrValue *u = arena_array(N->G->arena, IrValue, cap);
        if (M->nuse) memcpy(u, M->uses, sizeof(IrValue) * M->nuse);
        M->uses = u;
        M->cuse = cap;
    }
    M->uses[M->nuse++] = v;
}

static void mem_ops(N2 *N, IrInst *in);

static void mem_use(N2 *N, IrValue o) {
    struct N2Mem *M = N->mem;
    if (!o) return;
    switch (M->kind[o]) {
    case MK_SLOT: case MK_EXT: mem_push(N, o); break;
    case MK_VIEW: mem_push(N, M->root[o]); break;
    case MK_BUILD: mem_ops(N, &N->f->insts[o]); break;
    default: break;
    }
}

static void mem_ops(N2 *N, IrInst *in) {
    if (in->op == IR_PHI) return;   // read on the edges
    for (const char *p = ir_op_formats[in->op]; *p; p++) {
        if (*p == 'l') {
            u32 *items = ir_list_items(N->f, in->list), n = ir_list_count(N->f, in->list);
            for (u32 j = 0; j < n; j++) if (!j || items[j] != items[j - 1]) mem_use(N, items[j]);
        } else if (*p == 'a') mem_use(N, in->a);
        else if (*p == 'b') mem_use(N, in->b);
        else if (*p == 'c') mem_use(N, in->c);
    }
}

// The slots and external values instruction v reads when it is selected (M->uses): none for a
// view (an address) and for what its user makes.
static void mem_uses(N2 *N, IrValue v) {
    struct N2Mem *M = N->mem;
    M->nuse = 0;
    if (M->kind[v] == MK_VIEW || M->kind[v] == MK_BUILD || M->kind[v] == MK_ZERO) return;
    mem_ops(N, &N->f->insts[v]);
}

// What the memory being written already holds: nothing, value `agg`, or its element (`elem`)
// k (or run-time index kv).
typedef struct MemHave { IrValue agg; bool elem; u32 k; IrValue kv; } MemHave;

static bool mem_have(N2 *N, IrValue v, MemHave h) {
    if (!h.agg || !v) return false;
    if (!h.elem) return v == h.agg;
    IrInst *in = &N->f->insts[v];
    if (in->a != h.agg) return false;
    return h.kv ? in->op == IR_EXTRACT_DYN && in->b == h.kv : in->op == IR_EXTRACT && in->imm == h.k;
}

static MemHave mem_have_member(IrInst *in) {   // of an insert: its aggregate's member, about to be replaced
    return in->op == IR_INSERT ? (MemHave){ in->a, true, in->imm, 0 } : (MemHave){ in->a, true, 0, in->b };
}

// Whether making v (over what `h` says is there) reads slot value r's storage.
static bool mem_reads(N2 *N, IrValue v, IrValue r, MemHave h) {
    struct N2Mem *M = N->mem;
    if (!v || mem_have(N, v, h)) return false;
    IrInst *in = &N->f->insts[v];
    switch (M->kind[v]) {
    case MK_SLOT: return v == r;
    case MK_VIEW: return M->root[v] == r;
    case MK_BUILD:
        if (in->op == IR_MAKE) {
            u32 *items = ir_list_items(N->f, in->list), n = ir_list_count(N->f, in->list);
            for (u32 j = 0; j < n; j++) if ((!j || items[j] != items[j - 1]) && mem_reads(N, items[j], r, (MemHave){ 0 })) return true;
            return false;
        }
        return mem_reads(N, in->a, r, h) || mem_reads(N, in->op == IR_INSERT ? in->b : in->c, r, mem_have_member(in));
    default: return false;
    }
}

// The slot value an insert may update in place, if nothing reads it afterwards: its aggregate.
// Not when making the new member reads other parts of it (they could be overwritten already);
// one plain copy of a part is fine: a member is the same memory or none of it.
static IrValue mem_in_place(N2 *N, IrInst *in) {
    struct N2Mem *M = N->mem;
    if ((in->op != IR_INSERT && in->op != IR_INSERT_DYN) || M->kind[in->a] != MK_SLOT) return 0;
    IrValue x = in->op == IR_INSERT ? in->b : in->c;
    if (M->kind[x] == MK_BUILD && mem_reads(N, x, in->a, mem_have_member(in))) return 0;
    // (Not through a bitcast: there a part may overlap another at any offset.)
    for (IrValue p = x; M->kind[p] == MK_VIEW; p = N->f->insts[p].a) if (N->f->insts[p].op == IR_BITCAST) return 0;
    return in->a;
}

static bool mem_writes(u8 op) {   // may write memory a program can address
    switch (op) {
    case IR_STORE: case IR_CALL: case IR_CALL_EXTERN: case IR_CALL_PTR: case IR_CALL_C: case IR_DISPATCH: case IR_ATOMIC:
    case IR_BARRIER: case IR_INTRINSIC:
        return true;
    default:
        return false;
    }
}

static u32 mem_find(u32 *cls, u32 x) { while (cls[x] != x) x = cls[x] = cls[cls[x]]; return x; }

static bool mem_conflict(struct N2Mem *M, const u64 *ma, const u64 *ia, u32 b) {
    const u64 *mb = M->mem + (u64)b * M->words, *ib = M->inter + (u64)b * M->words;
    for (u32 w = 0; w < M->words; w++) if ((ia[w] & mb[w]) | (ib[w] & ma[w])) return true;
    return false;
}

// Values a and b (by number) into one class, unless one is live where the other's class is written.
static void mem_join(struct N2Mem *M, u32 a, u32 b) {
    a = mem_find(M->cls, a);
    b = mem_find(M->cls, b);
    if (a == b) return;
    u64 *ma = M->mem + (u64)a * M->words, *ia = M->inter + (u64)a * M->words;
    if (mem_conflict(M, ma, ia, b)) return;
    for (u32 w = 0; w < M->words; w++) {
        ma[w] |= M->mem[(u64)b * M->words + w];
        ia[w] |= M->inter[(u64)b * M->words + w];
    }
    M->cls[b] = a;
}

#define BSET(set, i) ((set)[(i) / 64] |= 1ull << ((i) % 64))
#define BCLR(set, i) ((set)[(i) / 64] &= ~(1ull << ((i) % 64)))
#define BGET(set, i) ((set)[(i) / 64] >> ((i) % 64) & 1)

// The number of the slot value a phi reads from predecessor block b, or UINT32_MAX.
static u32 mem_phi_src(N2 *N, IrValue phi, u32 b, IrValue *src) {
    struct N2Mem *M = N->mem;
    IrInst *in = &N->f->insts[phi];
    IrBlock *bl = &N->f->blocks[in->block];
    u32 pi = 0;
    while (pi < bl->pred_count && bl->preds[pi] != b) pi++;
    IrValue s = pi < ir_list_count(N->f, in->list) ? ir_list_items(N->f, in->list)[pi] : 0;
    if (src) *src = s;
    if (s && M->kind[s] == MK_VIEW) s = M->root[s];
    return s && M->kind[s] == MK_SLOT ? M->sidx[s] : UINT32_MAX;
}

static u32 mem_succ(IrFunc *f, u32 b, u32 out[2]) {
    IrBlock *bl = &f->blocks[b];
    IrInst *t = bl->count ? &f->insts[bl->insts[bl->count - 1]] : NULL;
    if (t && t->op == IR_JUMP) { out[0] = t->imm; return 1; }
    if (t && t->op == IR_BRANCH) { out[0] = t->imm; out[1] = t->imm2; return t->imm == t->imm2 ? 1 : 2; }
    return 0;
}

// A run-time index known to be below count: a constant, or one a bounds check in the same block
// (that no lane skips) has passed.
typedef struct MemBound { u32 blk; u64 len; } MemBound;
static bool mem_proves(N2 *N, MemBound *bd, IrValue idx, u64 count, u32 b) {
    IrInst *in = &N->f->insts[idx];
    if (in->varying) return false;
    if (in->op == IR_CONST) {
        u64 k = N->f->consts[in->imm];
        return k < count && k < (1u << 31) && leaves(N->G, in->type)->n == 1 && (!lf2(N, idx, 0)->sg || k < (1ull << (lf2(N, idx, 0)->bits - 1)));
    }
    return bd[idx].blk == b + 1 && bd[idx].len <= count;
}

// Where the function's large values live. order: its reachable blocks in reverse postorder.
static void n2_mem_plan(N2 *N, const u32 *order, u32 norder) {
    IrFunc *f = N->f;
    NGen *G = N->G;
    Arena *A = G->arena;
    N->mem_area = (N->alloca_area + N->alloca_size + 31) & ~31u;
    bool any = false;
    for (IrValue v = 1; v < f->inst_count && !any; v++) any = !f->insts[v].varying && f->insts[v].type && ng_big(G, f->insts[v].type);
    if (!any) return;

    u32 nv = f->inst_count + 1;
    struct N2Mem *M = N->mem = arena_item(A, struct N2Mem);
    M->kind = arena_array(A, u8, nv);
    M->zero = arena_array(A, u8, nv);
    M->proven = arena_array(A, u8, nv);
    M->root = arena_array(A, IrValue, nv);
    M->loc = arena_array(A, MMem, nv);
    M->blk = arena_array(A, u32, nv);
    M->pos = arena_array(A, u32, nv);
    M->sidx = arena_array(A, u32, nv);
    MemBound *bd = arena_array(A, MemBound, nv);
    IrValue *user = arena_array(A, IrValue, nv);   // the last instruction reading each value

    // What each value is.
    for (u32 oi = 0; oi < norder; oi++) {
        u32 b = order[oi];
        IrBlock *bl = &f->blocks[b];
        for (u32 i = 0; i < bl->count; i++) {
            IrValue v = bl->insts[i];
            IrInst *in = &f->insts[v];
            M->blk[v] = b;
            M->pos[v] = i;
            if (in->removed) continue;
            if (in->op != IR_PHI) {
                for (const char *p = ir_op_formats[in->op]; *p; p++) {
                    if (*p == 'l') { u32 *it = ir_list_items(f, in->list); for (u32 j = 0; j < ir_list_count(f, in->list); j++) user[it[j]] = v; }
                    else if (*p == 'a') user[in->a] = v;
                    else if (*p == 'b') user[in->b] = v;
                    else if (*p == 'c') user[in->c] = v;
                }
            }
            if (in->op == IR_BOUNDS && !in->c && !vy2(N, in->a) && f->insts[in->b].op == IR_CONST) {
                u64 len = f->consts[f->insts[in->b].imm];
                if (bd[in->a].blk != b + 1 || len < bd[in->a].len) bd[in->a] = (MemBound){ b + 1, len };
                continue;
            }
            if (in->op == IR_EXTRACT_DYN || in->op == IR_INSERT_DYN) {
                const Type *at = type_get(G->t, vt2(N, in->a));
                M->proven[v] = at->kind == TY_ARRAY && mem_proves(N, bd, in->b, at->count, b);
            }
            if (in->varying || !in->type || !n2_is_aggr(G, in->type)) continue;
            bool big = ng_big(G, in->type), call = in->op == IR_CALL || in->op == IR_CALL_PTR || in->op == IR_CALL_EXTERN || in->op == IR_CALL_C;
            if (!N->uses[v] && !(big && call)) continue;   // (a call writes its result, read or not)
            bool part = in->op == IR_EXTRACT || in->op == IR_EXTRACT_DYN || in->op == IR_BITCAST;
            if (part && M->kind[in->a]) {
                if (M->kind[in->a] == MK_ZERO && (in->op != IR_EXTRACT_DYN || !vy2(N, in->b))) { M->kind[v] = MK_ZERO; continue; }
                if ((in->op != IR_EXTRACT_DYN || M->proven[v]) && (big || !leaves(G, in->type)->ok || leaves(G, in->type)->n > 1)) {
                    M->kind[v] = MK_VIEW;
                    M->root[v] = M->kind[in->a] == MK_VIEW ? M->root[in->a] : in->a;
                    continue;
                }
            }
            if (!big) continue;
            if (in->op == IR_PARAM) M->kind[v] = MK_EXT;
            else M->kind[v] = mem_zero(N, v) ? MK_ZERO : MK_SLOT;
        }
    }

    // What its only user, later in the same block, makes in place. Users first: whether they are
    // in memory themselves is then known.
    for (u32 oi = 0; oi < norder; oi++) {
        IrBlock *bl = &f->blocks[order[oi]];
        for (u32 i = bl->count; i-- > bl->phi_count;) {
            IrValue v = bl->insts[i], c = user[v];
            IrInst *in = &f->insts[v];
            if (in->op != IR_MAKE && in->op != IR_INSERT && in->op != IR_INSERT_DYN) continue;
            if (in->removed || in->varying || N->uses[v] != 1 || !c || M->blk[c] != order[oi] || !n2_is_aggr(G, in->type)) continue;
            if (M->kind[v] != MK_SLOT && (M->kind[v] != MK_NONE || in->op == IR_MAKE)) continue;
            IrInst *cn = &f->insts[c];
            bool into = M->kind[c] == MK_SLOT || M->kind[c] == MK_BUILD, ins = false;
            switch (cn->op) {
            case IR_MAKE: break;
            case IR_INSERT: into = into && cn->b == v; ins = true; break;
            case IR_INSERT_DYN: into = into && cn->c == v; ins = true; break;
            case IR_STORE: into = cn->b == v && cn->flags == ACC_SCALAR && !vy2(N, cn->a) && M->kind[v] == MK_SLOT; break;
            default: into = false; break;
            }
            if (!into) continue;
            // A small one is a value in registers, but as an update of the member it replaces.
            if (M->kind[v] == MK_NONE && !(ins && M->kind[in->a] == MK_VIEW && mem_have(N, in->a, mem_have_member(cn)))) continue;
            M->kind[v] = MK_BUILD;
        }
    }

    // Loads whose uses are all in their block with nothing written before the last: the memory
    // itself. (A store of the loaded value, the last use, reads it before it writes.)
    {
        u32 *wdef = arena_array(A, u32, nv);
        u8 *bad = arena_array(A, u8, nv);
        IrValue *lds = arena_array(A, IrValue, nv);
        u32 nl = 0;
        for (u32 oi = 0; oi < norder; oi++) {
            u32 b = order[oi], w = 0;
            IrBlock *bl = &f->blocks[b];
            for (u32 i = bl->phi_count; i < bl->count; i++) {
                IrValue v = bl->insts[i];
                IrInst *in = &f->insts[v];
                if (!mem_live_inst(N, v, in)) continue;
                mem_uses(N, v);
                bool wr = mem_writes(in->op), direct = in->op == IR_STORE && M->kind[in->b] != MK_BUILD;
                for (u32 k = 0; k < M->nuse; k++) {
                    IrValue r = M->uses[k];
                    if (f->insts[r].op == IR_LOAD && (M->blk[r] != b || w != wdef[r] || (wr && !direct))) bad[r] = 1;
                }
                if (wr) w++;
                if (in->op == IR_LOAD && M->kind[v] == MK_SLOT && in->flags == ACC_SCALAR && !vy2(N, in->a) && !(in->c && vy2(N, in->c))) {
                    wdef[v] = w;
                    lds[nl++] = v;
                }
            }
            u32 succ[2], ns = mem_succ(f, b, succ);
            for (u32 s = 0; s < ns; s++) {
                IrBlock *sb = &f->blocks[succ[s]];
                for (u32 j = 0; j < sb->phi_count; j++) {
                    IrValue r;
                    mem_phi_src(N, sb->insts[j], b, &r);
                    if (!r || !M->kind[r]) continue;
                    if (M->kind[r] == MK_VIEW) r = M->root[r];
                    if (f->insts[r].op == IR_LOAD && (M->blk[r] != b || w != wdef[r])) bad[r] = 1;
                }
            }
        }
        for (u32 k = 0; k < nl; k++) if (!bad[lds[k]]) M->kind[lds[k]] = MK_EXT;
    }

    // Liveness of the slot values, and who is live where each is written.
    M->slots = arena_array(A, IrValue, nv);
    for (u32 oi = 0; oi < norder; oi++) {
        IrBlock *bl = &f->blocks[order[oi]];
        for (u32 i = 0; i < bl->count; i++) {
            IrValue v = bl->insts[i];
            if (f->insts[v].removed || M->kind[v] != MK_SLOT) continue;
            M->sidx[v] = M->nslot;
            M->slots[M->nslot++] = v;
        }
    }
    u32 ns = M->nslot, W = M->words = (ns + 63) / 64;
    if (!ns) return;
    M->cls = arena_array(A, u32, ns);
    M->mem = arena_array(A, u64, (u64)ns * W);
    M->inter = arena_array(A, u64, (u64)ns * W);
    for (u32 s = 0; s < ns; s++) { M->cls[s] = s; BSET(M->mem + (u64)s * W, s); }
    u64 *in_ = arena_array(A, u64, (u64)f->block_count * W), *gen = arena_array(A, u64, (u64)f->block_count * W);
    u64 *def = arena_array(A, u64, (u64)f->block_count * W), *edge = arena_array(A, u64, (u64)f->block_count * W);
    for (u32 oi = 0; oi < norder; oi++) {
        u32 b = order[oi];
        IrBlock *bl = &f->blocks[b];
        for (u32 i = 0; i < bl->count; i++) {
            IrValue v = bl->insts[i];
            IrInst *in = &f->insts[v];
            if (in->removed) continue;
            if (M->kind[v] == MK_SLOT) BSET(def + (u64)b * W, M->sidx[v]);
            if (!mem_live_inst(N, v, in)) continue;
            mem_uses(N, v);
            for (u32 k = 0; k < M->nuse; k++) if (M->kind[M->uses[k]] == MK_SLOT) BSET(gen + (u64)b * W, M->sidx[M->uses[k]]);
        }
        u32 succ[2], n = mem_succ(f, b, succ);
        for (u32 s = 0; s < n; s++) {
            IrBlock *sb = &f->blocks[succ[s]];
            for (u32 j = 0; j < sb->phi_count; j++) {
                if (M->kind[sb->insts[j]] != MK_SLOT) continue;
                u32 k = mem_phi_src(N, sb->insts[j], b, NULL);
                if (k != UINT32_MAX) BSET(edge + (u64)b * W, k);
            }
        }
    }
    u64 *live = arena_array(A, u64, W);
    for (bool changed = true; changed;) {
        changed = false;
        for (u32 oi = norder; oi-- > 0;) {
            u32 b = order[oi], succ[2], n = mem_succ(f, b, succ);
            for (u32 w = 0; w < W; w++) {
                u64 x = edge[(u64)b * W + w];
                for (u32 s = 0; s < n; s++) x |= in_[(u64)succ[s] * W + w];
                x = (x | gen[(u64)b * W + w]) & ~def[(u64)b * W + w];   // (SSA: what a block defines it does not read before)
                if (x != in_[(u64)b * W + w]) { in_[(u64)b * W + w] = x; changed = true; }
            }
        }
    }
    for (u32 oi = 0; oi < norder; oi++) {
        u32 b = order[oi], succ[2], n = mem_succ(f, b, succ);
        IrBlock *bl = &f->blocks[b];
        for (u32 w = 0; w < W; w++) {
            live[w] = edge[(u64)b * W + w];
            for (u32 s = 0; s < n; s++) live[w] |= in_[(u64)succ[s] * W + w];
        }
        for (u32 i = bl->count; i-- > bl->phi_count;) {
            IrValue v = bl->insts[i];
            IrInst *in = &f->insts[v];
            if (in->removed) continue;
            bool slot = M->kind[v] == MK_SLOT;
            u64 *iv = NULL;
            IrValue over = 0;
            if (slot) {
                iv = M->inter + (u64)M->sidx[v] * W;
                BCLR(live, M->sidx[v]);
                for (u32 w = 0; w < W; w++) iv[w] |= live[w];
                over = mem_in_place(N, in);
                if (over && BGET(live, M->sidx[over])) over = 0;
            } else if (!mem_live_inst(N, v, in)) continue;
            mem_uses(N, v);
            for (u32 k = 0; k < M->nuse; k++) {
                IrValue u = M->uses[k];
                if (M->kind[u] != MK_SLOT) continue;
                if (slot && u != over) BSET(iv, M->sidx[u]);   // read while v is written
                BSET(live, M->sidx[u]);
            }
        }
        for (u32 i = 0; i < bl->phi_count; i++) {
            IrValue v = bl->insts[i];
            if (f->insts[v].removed || M->kind[v] != MK_SLOT) continue;
            u64 *iv = M->inter + (u64)M->sidx[v] * W;
            for (u32 w = 0; w < W; w++) iv[w] |= live[w];
            BCLR(iv, M->sidx[v]);
        }
    }

    // Classes: an insert with what it updates, a phi with its sources.
    for (u32 s = 0; s < ns; s++) {
        IrValue over = mem_in_place(N, &f->insts[M->slots[s]]);
        if (over) mem_join(M, s, M->sidx[over]);
    }
    for (u32 s = 0; s < ns; s++) {
        IrInst *in = &f->insts[M->slots[s]];
        if (in->op != IR_PHI) continue;
        for (u32 j = 0; j < ir_list_count(f, in->list); j++) {
            IrValue x = ir_list_items(f, in->list)[j];
            if (x && M->kind[x] == MK_SLOT) mem_join(M, s, M->sidx[x]);
        }
    }

    // Storage: classes never live at once share it. What is returned goes to the caller's memory.
    u32 *size = arena_array(A, u32, ns);
    u8 *ret = arena_array(A, u8, ns);
    for (u32 s = 0; s < ns; s++) {
        u32 c = mem_find(M->cls, s), z = (u32)type_size(G->c, vt2(N, M->slots[s]));
        if (z > size[c]) size[c] = z;
    }
    bool varying_ret = f->kind != FK_FN && f->ret_varying;
    if (!N->kernel && !varying_ret && f->ret && ng_big(G, f->ret)) {
        for (u32 oi = 0; oi < norder; oi++) {
            IrBlock *bl = &f->blocks[order[oi]];
            IrInst *t = bl->count ? &f->insts[bl->insts[bl->count - 1]] : NULL;
            if (!t || t->op != IR_RETURN || !t->a || M->kind[t->a] != MK_SLOT) continue;
            u32 c = mem_find(M->cls, M->sidx[t->a]);
            if (size[c] == type_size(G->c, f->ret)) ret[c] = 1;
        }
    }
    M->slot_of = arena_array(A, u32, ns);
    M->st = arena_array(A, N2Slot, ns + 1);
    u64 *smem = arena_array(A, u64, (u64)(ns + 1) * W), *sint = arena_array(A, u64, (u64)(ns + 1) * W);
    M->st[M->nst++] = (N2Slot){ 0, 0, true };   // (0: the caller's)
    for (u32 c = 0; c < ns; c++) {
        if (mem_find(M->cls, c) != c) continue;
        u32 k = ret[c] ? 0 : 1;
        for (; k < M->nst; k++) if (!mem_conflict(M, smem + (u64)k * W, sint + (u64)k * W, c)) break;
        if (k == M->nst) M->st[M->nst++] = (N2Slot){ 0 };
        if (size[c] > M->st[k].size) M->st[k].size = size[c];
        for (u32 w = 0; w < W; w++) {
            smem[(u64)k * W + w] |= M->mem[(u64)c * W + w];
            sint[(u64)k * W + w] |= M->inter[(u64)c * W + w];
        }
        M->slot_of[c] = k;
    }
    for (u32 k = 1; k < M->nst; k++) {
        M->st[k].off = (i32)(N->mem_area + N->mem_size);
        N->mem_size += (M->st[k].size + 31) & ~31u;
    }
    for (u32 s = 0; s < ns; s++) {
        N2Slot *st = &M->st[M->slot_of[mem_find(M->cls, s)]];
        M->loc[M->slots[s]] = (MMem){ st->ret ? N->retp : VR_RSP, 0, 1, st->off };
    }
}

// ---------------------------------------------------------------------------
// Selection

static MMem mem_at(MMem m, u32 off) { m.disp += (i32)off; return m; }
static bool mem_same(MMem a, MMem b) { return a.base == b.base && a.index == b.index && a.scale == b.scale && a.disp == b.disp; }

static u32 mem_lea(N2 *N, MMem m) {
    u32 r = n2_vreg(N, RC_GP);
    MInst *i = n2_emit(N, M_LEA);
    i->d = r; i->has_m = 1; i->m = m;
    return r;
}

static MMem mem_flat(N2 *N, MMem m) { return m.index ? (MMem){ mem_lea(N, m), 0, 1, 0 } : m; }   // without an index

// Frame memory for one use (never shared).
static MMem mem_temp(N2 *N, u32 size) {
    MMem m = { VR_RSP, 0, 1, (i32)(N->mem_area + N->mem_size) };
    N->mem_size += (size + 31) & ~31u;
    return m;
}

// M_COPY, M_FILL: the registers of the memory operands (none for the frame) in u, their offsets in imm.
static void mem_copy(N2 *N, MMem d, MMem s, u32 size, bool overlap) {
    if (!size || mem_same(d, s)) return;
    d = mem_flat(N, d);
    s = mem_flat(N, s);
    MInst *i = n2_emit(N, M_COPY);
    if (d.base != VR_RSP) { i->u[i->nu++] = d.base; i->sub |= 1; }
    if (s.base != VR_RSP) { i->u[i->nu++] = s.base; i->sub |= 2; }
    i->imm = (i64)(u32)d.disp | (i64)((u64)(u32)s.disp << 32);
    i->aux = size;
    i->w = overlap;
}

// size bytes of zeros, or (y) of a 32-byte pattern (then at least 32).
static void mem_fill(N2 *N, MMem d, u32 size, u32 y) {
    if (!size) return;
    d = mem_flat(N, d);
    MInst *i = n2_emit(N, M_FILL);
    if (d.base != VR_RSP) { i->u[i->nu++] = d.base; i->sub |= 1; }
    if (y) { i->u[i->nu++] = y; i->w = 1; }
    i->imm = (i64)(u32)d.disp;
    i->aux = size;
}

// A leaf's register from memory, and to it. (Bools are 0 or 1 in memory, 0 or -1 in registers.)
static u32 mem_leaf_load(N2 *N, MMem m, NLeaf *l) {
    m.disp += (i32)l->mem_off;
    u32 r = n2_vreg(N, l->kind == LF_FLOAT ? RC_Y : RC_GP);
    MInst *x = n2_emit(N, l->kind == LF_FLOAT ? M_SLOAD : M_LOAD);
    x->d = r; x->has_m = 1; x->m = m;
    if (l->kind == LF_FLOAT) { x->w = l->size == 8; return r; }
    x->aux = l->mem_size;
    x->sub = l->kind == LF_INT && l->sg;
    if (l->kind != LF_BOOL) return r;
    u32 n = n2_vreg(N, RC_GP), z = n2_gp_imm(N, 0);
    MInst *ng = n2_emit(N, M_ALU);
    ng->d = n; ng->u[0] = z; ng->u[1] = r; ng->nu = 2; ng->sub = A_SUB;
    return n;
}

static void mem_leaf_store(N2 *N, MMem m, NLeaf *l, u32 r) {
    m.disp += (i32)l->mem_off;
    if (l->kind == LF_BOOL) {
        u32 one = n2_vreg(N, RC_GP);
        MInst *a = n2_emit(N, M_ALUI);
        a->d = one; a->u[0] = r; a->nu = 1; a->sub = A_AND; a->imm = 1;
        r = one;
    }
    MInst *x = n2_emit(N, l->kind == LF_FLOAT ? M_SSTORE : M_STORE);
    x->u[0] = r; x->nu = 1; x->has_m = 1; x->m = m;
    if (l->kind == LF_FLOAT) x->w = l->size == 8; else x->aux = l->mem_size;
}

static u32 mem_leaf_zero(N2 *N, NLeaf *l) { return l->kind == LF_FLOAT ? n2_y_const(N, 0, false) : n2_gp_imm(N, 0); }

// One leaf of a value in memory, and all of them: for the instructions that take registers.
static u32 n2_mem_leaf(N2 *N, IrValue v, u32 li) {
    NLeaf *l = lf2(N, v, li);
    if (N->mem->kind[v] == MK_ZERO) return mem_leaf_zero(N, l);
    if (N->mem->kind[v] == MK_BUILD) { n2_no(N, "internal: a value its user makes, read by another"); return mem_leaf_zero(N, l); }
    return mem_leaf_load(N, N->mem->loc[v], l);
}

static u32 *n2_mem_parts(N2 *N, IrValue v) {
    NLeaves *ls = leaves(N->G, vt2(N, v));
    if (!ls->ok) n2_no(N, "a value of this type in registers");
    u32 *p = arena_array(N->G->arena, u32, ls->n + 1);
    for (u32 i = 0; i < ls->n; i++) p[i] = n2_mem_leaf(N, v, i);
    return p;
}

static void mem_parts_store(N2 *N, u32 *p, TypeId t, MMem d) {
    NLeaves *ls = leaves(N->G, t);
    for (u32 i = 0; i < ls->n; i++) mem_leaf_store(N, d, &ls->l[i], p[i]);
}

// Element idx of an array at m.
static MMem mem_elem(N2 *N, MMem m, IrValue idx, u32 es) {
    IrInst *in = &N->f->insts[idx];
    if (in->op == IR_CONST) return mem_at(m, (u32)N->f->consts[in->imm] * es);
    m = mem_flat(N, m);
    u32 r = n2_parts(N, idx)[0];
    if (es == 1 || es == 2 || es == 4 || es == 8) { m.index = r; m.scale = (u8)es; return m; }
    u32 size = n2_gp_imm(N, es), off = n2_vreg(N, RC_GP);
    MInst *mu = n2_emit(N, M_IMUL);
    mu->d = off; mu->u[0] = r; mu->u[1] = size; mu->nu = 2;
    m.index = off;
    m.scale = 1;
    return m;
}

// The branch just made: selection goes on in the block for its condition holding; the caller ends
// that and *no with a jump to *done.
static void mem_branch(N2 *N, u32 *no, u32 *done) {
    u32 here = N->cur, yes = n2_block(N);
    *no = n2_block(N);
    *done = n2_block(N);
    n2_lay_after(N, yes, here);
    n2_lay_after(N, *no, yes);
    n2_lay_after(N, *done, *no);
    MInst *br = &N->b[here].ins[N->b[here].n - 1];
    br->tgt[0] = yes; br->tgt[1] = *no;
    N->b[here].succ[0] = yes; N->b[here].succ[1] = *no; N->b[here].nsucc = 2;
    N->cur = yes;
}

static void mem_if_in_range(N2 *N, IrValue idx, u64 count, u32 *no, u32 *done) {
    u32 r = n2_vreg(N, RC_GP), x = n2_parts(N, idx)[0], c = n2_gp_imm(N, (i64)count);
    MInst *s = n2_emit(N, M_SETCC);   // negative indices are out of range too (unsigned)
    s->d = r; s->u[0] = x; s->u[1] = c; s->nu = 2; s->sub = CC_B;
    MInst *br = n2_emit(N, M_BR);
    br->u[0] = r; br->nu = 1;
    mem_branch(N, no, done);
}

static void mem_if_any(N2 *N, IrValue mask, u32 *no, u32 *done) {
    u32 m = n2_parts(N, mask)[0];
    MInst *br = n2_emit(N, M_BRMASK);
    br->u[0] = m; br->nu = 1;
    mem_branch(N, no, done);
}

static void mem_make(N2 *N, IrInst *in, MMem d, bool overlap);

// Value v into the memory at d, which already holds what h says.
static void mem_build(N2 *N, IrValue v, MMem d, MemHave h, bool overlap) {
    struct N2Mem *M = N->mem;
    if (mem_have(N, v, h)) return;
    IrInst *in = &N->f->insts[v];
    TypeId t = in->type;
    u32 size = (u32)type_size(N->G->c, t);
    if (!size) return;
    switch (M->kind[v]) {
    case MK_ZERO: mem_fill(N, d, size, 0); return;
    case MK_SLOT: mem_copy(N, d, M->loc[v], size, false); return;
    case MK_EXT: mem_copy(N, d, M->loc[v], size, overlap); return;
    case MK_VIEW: mem_copy(N, d, M->loc[v], size, overlap && M->kind[M->root[v]] == MK_EXT); return;
    case MK_NONE: {
        u32 *p = n2_parts(N, v);
        if (!p || vy2(N, v)) { n2_no(N, "a varying member of a uniform value"); return; }
        mem_parts_store(N, p, t, d);
        return;
    }
    default: break;
    }
    if (in->op == IR_MAKE) { mem_make(N, in, d, overlap); return; }
    mem_build(N, in->a, d, h, overlap);
    // The member: what is there now is the aggregate's own.
    if (in->op == IR_INSERT) {
        u32 off = 0;
        if (!mem_member(N->G, t, in->imm, &off)) { n2_no(N, "inserting into this type"); return; }
        mem_build(N, in->b, mem_at(d, off), mem_have_member(in), overlap);
        return;
    }
    const Type ty = *type_get(N->G->t, t);
    if (ty.kind != TY_ARRAY || vy2(N, in->b)) { n2_no(N, "indexing this type at run time"); return; }
    u32 no = 0, done = 0, es = (u32)type_size(N->G->c, ty.elem);
    if (!M->proven[v]) mem_if_in_range(N, in->b, ty.count, &no, &done);
    mem_build(N, in->c, mem_elem(N, d, in->b, es), mem_have_member(in), overlap);
    if (done) {
        n2_jump(N, done);
        N->cur = no;
        n2_jump(N, done);
        N->cur = done;
    }
}

// n elements of `size` bytes, all value v.
static void mem_repeat(N2 *N, IrValue v, MMem d, u32 size, u32 n) {
    struct N2Mem *M = N->mem;
    u64 total = (u64)size * n;
    NLeaves *ls = M->kind[v] == MK_NONE && n >= 4 ? leaves(N->G, vt2(N, v)) : NULL;
    if (ls && ls->n == 1 && ls->l[0].mem_size == size && total >= 32) {   // a scalar: a 32-byte pattern
        NLeaf *l = &ls->l[0];
        u32 p = n2_parts(N, v)[0], y;
        if (l->kind == LF_FLOAT) y = n2_y_op(N, VEX_0F38, VEX_66, l->size == 8 ? 0x59 : 0x58, false, 0, p);
        else if (size >= 4) y = n2_y_bcast(N, p, size == 8);
        else {
            u32 low = n2_vreg(N, RC_GP), x = n2_vreg(N, RC_GP);
            MInst *a = n2_emit(N, M_ALUI);
            a->d = low; a->u[0] = p; a->nu = 1; a->sub = A_AND; a->imm = l->kind == LF_BOOL ? 1 : size == 1 ? 0xFF : 0xFFFF;
            u32 k = n2_gp_imm(N, size == 1 ? 0x0101010101010101ll : 0x0001000100010001ll);
            MInst *mu = n2_emit(N, M_IMUL);
            mu->d = x; mu->u[0] = low; mu->u[1] = k; mu->nu = 2;
            y = n2_y_bcast(N, x, true);
        }
        mem_fill(N, d, (u32)total, y);
        return;
    }
    d = mem_flat(N, d);
    mem_build(N, v, d, (MemHave){ 0 }, false);
    for (u32 done = 1; done < n;) {   // twice as many each time
        u32 c = done < n - done ? done : n - done;
        mem_copy(N, mem_at(d, done * size), d, c * size, false);
        done += c;
    }
}

static void mem_make(N2 *N, IrInst *in, MMem d, bool overlap) {
    u32 *items = ir_list_items(N->f, in->list), n = ir_list_count(N->f, in->list);
    bool array = type_kind(N->G->t, in->type) == TY_ARRAY;
    u32 lo = 0, hi = 0;   // zeros not written yet
    if (n > 4) d = mem_flat(N, d);
    for (u32 j = 0, k; j < n; j = k) {
        u32 off = 0;
        TypeId mt = mem_member(N->G, in->type, j, &off);
        if (!mt) { n2_no(N, "a make of this type"); return; }
        u32 size = (u32)type_size(N->G->c, mt);
        k = j + 1;
        while (array && k < n && items[k] == items[j]) k++;
        if (!size) continue;
        if (mem_zero(N, items[j])) {   // (with the padding before it)
            if (hi == 0) lo = off;
            hi = off + size * (k - j);
            continue;
        }
        if (hi) mem_fill(N, mem_at(d, lo), hi - lo, 0);
        hi = 0;
        if (k - j > 1) mem_repeat(N, items[j], mem_at(d, off), size, k - j);
        else mem_build(N, items[j], mem_at(d, off), (MemHave){ 0 }, overlap);
    }
    if (hi) mem_fill(N, mem_at(d, lo), hi - lo, 0);
}

// Value v (in memory) into the memory at base + off.
static void n2_mem_put(N2 *N, IrValue v, u32 base, i32 off) { mem_build(N, v, (MMem){ base, 0, 1, off }, (MemHave){ 0 }, false); }

static MMem n2_mem_loc(N2 *N, IrValue v) { return N->mem->loc[v]; }
static void n2_mem_move(N2 *N, MMem d, MMem s, u32 size) { mem_copy(N, d, s, size, false); }

static u32 n2_mem_addr(N2 *N, IrValue v) {   // a register holding v's address
    struct N2Mem *M = N->mem;
    MMem m = M->loc[v];
    if (M->kind[v] == MK_ZERO) {
        u32 size = (u32)type_size(N->G->c, vt2(N, v));
        m = mem_temp(N, size);
        mem_fill(N, m, size, 0);
    }
    return !m.index && !m.disp && m.base != VR_RSP ? m.base : mem_lea(N, m);
}

// Leaves of type t read at m, as value v's parts.
static void mem_read(N2 *N, IrValue v, TypeId t, MMem m) {
    NLeaves *ls = leaves(N->G, t);
    u32 *p = n2_parts_new(N, v, ls->n);
    if (ls->n > 1) m = mem_flat(N, m);
    for (u32 i = 0; i < ls->n; i++) p[i] = mem_leaf_load(N, m, &ls->l[i]);
}

// Selects v when it is, or reads, a value in memory: 1, or 0 for the general selection (which
// reads such operands leaf by leaf, and whose result n2_mem_result stores).
static int n2_mem_inst(N2 *N, IrValue v, IrInst *in) {
    struct N2Mem *M = N->mem;
    u8 kind = M->kind[v];
    MMem at = M->loc[v];
    TypeId t = in->type;
    if (kind == MK_ZERO || kind == MK_BUILD) return 1;
    switch (in->op) {
    case IR_PARAM:
        if (kind != MK_EXT) return 0;
        M->loc[v] = (MMem){ n2_gp_load(N, N->argp, (i32)param_block_offset(N->G, N->f, in->imm), 8, false), 0, 1, 0 };
        return 1;
    case IR_LOAD: {
        if (!kind) return 0;
        if (in->flags != ACC_SCALAR || vy2(N, in->a)) return 0;
        MMem s = { n2_parts(N, in->a)[0], 0, 1, 0 };
        if (kind == MK_EXT) { M->loc[v] = s; return 1; }
        u32 size = (u32)type_size(N->G->c, t), no = 0, done = 0;
        if (in->c && vy2(N, in->c)) mem_if_any(N, in->c, &no, &done);   // with no lane on, 0
        mem_copy(N, at, s, size, false);
        if (done) {
            n2_jump(N, done);
            N->cur = no;
            mem_fill(N, at, size, 0);
            n2_jump(N, done);
            N->cur = done;
        }
        return 1;
    }
    case IR_STORE: {
        if (!M->kind[in->b] || in->flags != ACC_SCALAR || vy2(N, in->a)) return 0;
        u32 no = 0, done = 0;
        MMem d = { n2_parts(N, in->a)[0], 0, 1, 0 };
        if (in->c && vy2(N, in->c)) mem_if_any(N, in->c, &no, &done);
        mem_build(N, in->b, d, (MemHave){ 0 }, true);
        if (done) {
            n2_jump(N, done);
            N->cur = no;
            n2_jump(N, done);
            N->cur = done;
        }
        return 1;
    }
    case IR_BITCAST: {   // the same bytes
        if (M->kind[in->a]) {
            MMem s = M->loc[in->a];
            if (M->kind[in->a] == MK_ZERO) return 0;
            if (kind == MK_VIEW) { M->loc[v] = s; return 1; }
            if (in->varying || !n2_type_ok(N, t) || type_size(N->G->c, t) != type_size(N->G->c, vt2(N, in->a))) return 0;
            mem_read(N, v, t, s);
            return 1;
        }
        if (kind != MK_SLOT || vy2(N, in->a) || !n2_type_ok(N, vt2(N, in->a))) return 0;
        mem_parts_store(N, n2_parts(N, in->a), vt2(N, in->a), at);
        return 1;
    }
    case IR_EXTRACT: {
        if (!M->kind[in->a]) return 0;
        if (in->varying) return n2_no(N, "a uniform extract from a varying value"), 1;
        u32 off = 0;
        TypeId mt = mem_member(N->G, vt2(N, in->a), in->imm, &off);
        if (!mt) return n2_no(N, "extracting from this type"), 1;
        if (!kind && type_size(N->G->c, mt) && !n2_type_ok(N, mt)) return n2_no(N, "extracting a value of this type"), 1;
        if (M->kind[in->a] == MK_ZERO) {
            NLeaves *ls = leaves(N->G, mt);
            u32 *p = n2_parts_new(N, v, ls->n);
            for (u32 i = 0; i < ls->n; i++) p[i] = mem_leaf_zero(N, &ls->l[i]);
        } else if (kind == MK_VIEW) M->loc[v] = mem_at(M->loc[in->a], off);
        else mem_read(N, v, mt, mem_at(M->loc[in->a], off));
        return 1;
    }
    case IR_EXTRACT_DYN: {
        if (!M->kind[in->a]) return 0;
        const Type ty = *type_get(N->G->t, vt2(N, in->a));
        if (in->varying || vy2(N, in->b)) return n2_no(N, "a varying run-time index"), 1;
        if (ty.kind != TY_ARRAY || !(kind || n2_type_ok(N, t))) return n2_no(N, "indexing this type at run time"), 1;
        NLeaves *ls = kind ? NULL : leaves(N->G, t);
        u32 es = (u32)type_size(N->G->c, ty.elem);
        if (M->kind[in->a] == MK_ZERO) {
            u32 *p = n2_parts_new(N, v, ls ? ls->n : 0);
            for (u32 i = 0; ls && i < ls->n; i++) p[i] = mem_leaf_zero(N, &ls->l[i]);
            return 1;
        }
        MMem s = M->loc[in->a];
        if (kind == MK_VIEW) { M->loc[v] = mem_elem(N, s, in->b, es); return 1; }
        if (M->proven[v] && !kind) { mem_read(N, v, t, mem_elem(N, s, in->b, es)); return 1; }
        // Out of range reads zeros.
        u32 no, done;
        mem_if_in_range(N, in->b, ty.count, &no, &done);
        if (kind == MK_SLOT) {
            mem_copy(N, at, mem_elem(N, s, in->b, es), es, false);
            n2_jump(N, done);
            N->cur = no;
            mem_fill(N, at, es, 0);
            n2_jump(N, done);
            N->cur = done;
            return 1;
        }
        mem_read(N, v, t, mem_elem(N, s, in->b, es));
        u32 *p = n2_parts(N, v);
        for (u32 i = 0; i < ls->n; i++) {
            u32 r = n2_vreg(N, N->vclass[p[i]]);
            MInst *m = n2_emit(N, N->vclass[r] == RC_GP ? M_MOV : M_VMOV);
            m->d = r; m->u[0] = p[i]; m->nu = 1;
            p[i] = r;
        }
        n2_jump(N, done);
        N->cur = no;
        for (u32 i = 0; i < ls->n; i++) {
            if (N->vclass[p[i]] == RC_GP) { MInst *m = n2_emit(N, M_MOVI); m->d = p[i]; m->imm = 0; continue; }
            u32 z = n2_y_const(N, 0, false);
            MInst *m = n2_emit(N, M_VMOV);
            m->d = p[i]; m->u[0] = z; m->nu = 1;
        }
        n2_jump(N, done);
        N->cur = done;
        return 1;
    }
    case IR_MAKE:
        if (kind != MK_SLOT) return 0;
        mem_make(N, in, at, false);
        return 1;
    case IR_INSERT: case IR_INSERT_DYN: {
        if (kind != MK_SLOT) return 0;
        // The aggregate first (nothing to do where it is updated in place), then the member over it.
        mem_build(N, in->a, at, (MemHave){ 0 }, false);
        u8 k = M->kind[v];
        M->kind[v] = MK_BUILD;
        mem_build(N, v, at, (MemHave){ in->a, false, 0, 0 }, false);
        M->kind[v] = k;
        return 1;
    }
    case IR_SELECT: {
        if (kind != MK_SLOT || vy2(N, in->a) || leaves(N->G, vt2(N, in->a))->n != 1) return 0;
        u32 b = n2_mem_addr(N, in->b), c = n2_mem_addr(N, in->c), m = n2_parts(N, in->a)[0], r = n2_vreg(N, RC_GP);
        MInst *i = n2_emit(N, M_CMOV);
        i->d = r; i->u[0] = m; i->u[1] = b; i->u[2] = c; i->nu = 3;
        mem_copy(N, at, (MMem){ r, 0, 1, 0 }, (u32)type_size(N->G->c, t), false);
        return 1;
    }
    default:
        return 0;
    }
}

// After the general selection of v: its registers to its storage.
static void n2_mem_result(N2 *N, IrValue v) {
    if (N->mem->kind[v] != MK_SLOT || !N->pv[v]) return;
    mem_parts_store(N, N->pv[v], vt2(N, v), N->mem->loc[v]);
    N->pv[v] = NULL;
}

// The copies into large phis on the edge pred -> succ: all at once, as the phis' are. One whose
// target no other copy still reads goes first; in a cycle one source is moved aside.
static void n2_mem_phi_copies(N2 *N, u32 ir_pred, u32 ir_succ) {
    struct N2Mem *M = N->mem;
    IrBlock *sb = &N->f->blocks[ir_succ];
    typedef struct { IrValue src; MMem from; u32 to_slot, from_slot, size; MMem to; } Copy;
    Copy *c = arena_array(N->G->arena, Copy, sb->phi_count + 1);
    u32 n = 0;
    for (u32 j = 0; j < sb->phi_count; j++) {
        IrValue p = sb->insts[j], s;
        if (M->kind[p] != MK_SLOT || N->f->insts[p].removed) continue;
        u32 from = mem_phi_src(N, p, ir_pred, &s);
        if (!s) continue;
        if (!M->kind[s]) { n2_no(N, "a phi of a value not yet selected"); return; }
        if (M->kind[s] != MK_ZERO && mem_same(M->loc[s], M->loc[p])) continue;   // there already
        c[n++] = (Copy){ s, M->loc[s], M->slot_of[mem_find(M->cls, M->sidx[p])],
                         from == UINT32_MAX ? UINT32_MAX : M->slot_of[mem_find(M->cls, from)], (u32)type_size(N->G->c, vt2(N, p)), M->loc[p] };
    }
    // (A source already in place is read by nothing here, and nothing here writes its slot:
    // its phi lives there from now on, so no other phi of the block does.)
    while (n) {
        u32 k = 0;
        for (; k < n; k++) {
            bool read = false;
            for (u32 j = 0; j < n && !read; j++) read = j != k && c[j].from_slot == c[k].to_slot;
            if (!read) break;
        }
        if (k == n) {
            k = 0;
            MMem t = mem_temp(N, c[0].size);
            mem_copy(N, t, c[0].from, c[0].size, false);
            c[0].from = t;
            c[0].from_slot = UINT32_MAX;
            continue;
        }
        if (M->kind[c[k].src] == MK_ZERO) mem_fill(N, c[k].to, c[k].size, 0);
        else mem_copy(N, c[k].to, c[k].from, c[k].size, c[k].from_slot == c[k].to_slot);   // (a part of what was there may overlap)
        c[k] = c[--n];
    }
}

// ---------------------------------------------------------------------------
// Emission: rax, rcx, ymm14 and ymm15 are free (the operands use neither).

static void mem_x_move(X86 *x, XMem d, XMem s, u32 n) {   // 1 to 31 bytes, read before they are written
    if (n >= 16) {
        x_movdqu_load128(x, 15, s);
        if (n > 16) { XMem s2 = s; s2.disp += (i32)n - 16; x_movdqu_load128(x, 14, s2); }
        x_movdqu_store128(x, d, 15);
        if (n > 16) { d.disp += (i32)n - 16; x_movdqu_store128(x, d, 14); }
        return;
    }
    // The first and the last k bytes, which may overlap.
    u32 k = n >= 8 ? 8 : n >= 4 ? 4 : n >= 2 ? 2 : 1;
    XMem s2 = s, d2 = d;
    s2.disp += (i32)(n - k);
    d2.disp += (i32)(n - k);
    if (k == 8) { x_mov_load64(x, RAX, s); if (n > k) x_mov_load64(x, RCX, s2); x_mov_store64(x, d, RAX); if (n > k) x_mov_store64(x, d2, RCX); }
    else if (k == 4) { x_mov_load32(x, RAX, s); if (n > k) x_mov_load32(x, RCX, s2); x_mov_store32(x, d, RAX); if (n > k) x_mov_store32(x, d2, RCX); }
    else if (k == 2) { x_movzx16_load(x, RAX, s); if (n > k) x_movzx16_load(x, RCX, s2); x_mov_store16(x, d, RAX); if (n > k) x_mov_store16(x, d2, RCX); }
    else { x_movzx8_load(x, RAX, s); x_mov_store8(x, d, RAX); }
}

enum { MEM_UNROLL = 256 };   // larger ones loop, 128 bytes a turn

static XMem mem_x_idx(XMem m, bool loop) { return loop ? xmis(m.base, RAX, 1, m.disp) : m; }

// s == NULL: n bytes of ymm15 (or y).
static void mem_x_blocks(X86 *x, XMem d, const XMem *s, u32 n, int y) {
    u32 at = 0;
    if (n > MEM_UNROLL) {
        u32 top = x_label(x), end = n / 128 * 128;
        x_alu_rr(x, ALU_XOR, RAX, RAX);
        x_place(x, top);
        for (u32 o = 0; o < 128; o += 32) {
            XMem dd = mem_x_idx(d, true);
            dd.disp += (i32)o;
            if (s) { XMem ss = mem_x_idx(*s, true); ss.disp += (i32)o; x_vmovdqu_load(x, 15, ss); }
            x_vmovdqu_store(x, dd, y);
        }
        x_alu_imm(x, ALU_ADD, RAX, 128);
        x_alu_imm(x, ALU_CMP, RAX, (i32)end);
        x_jcc(x, CC_B, top);
        at = end;
    }
    for (; at < n; at += 32) {
        u32 o = n - at < 32 ? n - 32 : at;   // the last one over the end of the one before
        XMem dd = d;
        dd.disp += (i32)o;
        if (s) { XMem ss = *s; ss.disp += (i32)o; x_vmovdqu_load(x, 15, ss); }
        x_vmovdqu_store(x, dd, y);
    }
}

static void n2_x_copy(X86 *x, XMem d, XMem s, u32 n, bool overlap) {
    u32 slow = 0, done = 0;
    if (overlap && n > 32) {
        // Memory a program can address: closer than n bytes (only through pointer casts), byte by byte.
        slow = x_label(x);
        done = x_label(x);
        x_lea(x, RAX, d);
        x_lea(x, RCX, s);
        x_alu_rr(x, ALU_SUB, RAX, RCX);
        x_alu_imm(x, ALU_ADD, RAX, (i32)n - 1);
        x_alu_imm(x, ALU_CMP, RAX, (i32)(2 * n - 1));
        x_jcc(x, CC_B, slow);
    }
    if (n < 32) {
        mem_x_move(x, d, s, n);
        return;
    }
    mem_x_blocks(x, d, &s, n, 15);
    if (!slow) return;
    u32 back = x_label(x), up = x_label(x);
    x_jmp(x, done);
    u32 cs = x_cold_begin(x, done);
    x_place(x, slow);
    x_lea(x, RAX, d);
    x_lea(x, RCX, s);
    x_alu_rr(x, ALU_CMP, RAX, RCX);
    u32 fwd = x_label(x);
    x_jcc(x, CC_B, fwd);
    x_mov_imm64(x, RAX, n);
    x_place(x, back);   // the target above the source: from the end
    XMem sb = xmis(s.base, RAX, 1, s.disp - 1), db = xmis(d.base, RAX, 1, d.disp - 1);
    x_movzx8_load(x, RCX, sb);
    x_mov_store8(x, db, RCX);
    x_alu_imm(x, ALU_SUB, RAX, 1);
    x_jcc(x, CC_NE, back);
    x_jmp(x, done);
    x_place(x, fwd);
    x_alu_rr(x, ALU_XOR, RAX, RAX);
    x_place(x, up);
    x_movzx8_load(x, RCX, xmis(s.base, RAX, 1, s.disp));
    x_mov_store8(x, xmis(d.base, RAX, 1, d.disp), RCX);
    x_alu_imm(x, ALU_ADD, RAX, 1);
    x_alu_imm(x, ALU_CMP, RAX, (i32)n);
    x_jcc(x, CC_B, up);
    x_cold_end(x, cs, done);
    x_place(x, done);
}

static void n2_x_fill(X86 *x, XMem d, u32 n, int y) {   // y < 0: zeros
    if (y < 0 && n < 16) {
        x_alu_rr(x, ALU_XOR, RAX, RAX);
        while (n) {
            u32 k = n >= 8 ? 8 : n >= 4 ? 4 : n >= 2 ? 2 : 1;
            if (k == 8) x_mov_store64(x, d, RAX);
            else if (k == 4) x_mov_store32(x, d, RAX);
            else if (k == 2) x_mov_store16(x, d, RAX);
            else x_mov_store8(x, d, RAX);
            d.disp += (i32)k;
            n -= k;
        }
        return;
    }
    if (y < 0) { y = 15; x_vop_rrr(x, VEX_0F, VEX_66, 0xEF, 15, 15, 15); }
    if (n < 32) {
        x_movdqu_store128(x, d, y);
        if (n > 16) { d.disp += (i32)n - 16; x_movdqu_store128(x, d, y); }
        return;
    }
    mem_x_blocks(x, d, NULL, n, y);
}
