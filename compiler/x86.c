// x86.c: an x86-64 machine-code encoder.
//
// Just what the native backend uses: 64-bit integer instructions, scalar
// SSE, and 256-bit AVX2 instructions in VEX form. Memory operands are
// [base + disp32] or [base + index + disp32]; jumps and calls are rel32 to
// labels, patched when the code is finished.

enum { RAX, RCX, RDX, RBX, RSP, RBP, RSI, RDI, R8, R9, R10, R11, R12, R13, R14, R15 };

typedef struct X86Fixup {
    u32 at;       // where the rel32 is
    u32 label;
} X86Fixup;

// An absolute 64-bit address in the code, resolved by the linker (object
// files) or the loader: symbol `sym` (the backend's numbering) + addend.
typedef struct X86Reloc {
    u32 at;
    u32 sym;
    i64 addend;
} X86Reloc;

typedef struct X86 {
    Arena    *arena;
    X86Reloc *relocs;
    u32       reloc_count, reloc_cap;
    u8       *code;
    u32       n, cap;
    u32      *labels;      // label -> code offset (UINT32_MAX: not placed yet)
    u32       label_count, label_cap;
    X86Fixup *fixups;
    u32       fixup_count, fixup_cap;
    // Cold code (slow paths), moved after the function's own by x_relayout,
    // and the jumps over it, dropped: in emission order, apart.
    struct X86Piece { u32 start, end; bool cold; } *pieces;
    u32       piece_count, piece_cap;
    u32       hot_end;     // after x_relayout: where the cold code starts
    bool      narrow;      // general register operations in their 32-bit form (no REX.W)
} X86;

static void x_byte(X86 *x, u8 b) {
    if (x->n == x->cap) {
        u32 cap = x->cap ? x->cap * 2 : 4096;
        u8 *c = arena_array(x->arena, u8, cap);
        if (x->n) memcpy(c, x->code, x->n);
        x->code = c;
        x->cap = cap;
    }
    x->code[x->n++] = b;
}

static void x_u32(X86 *x, u32 v) { for (u32 i = 0; i < 4; i++) x_byte(x, (u8)(v >> (8 * i))); }
static void x_u64(X86 *x, u64 v) { for (u32 i = 0; i < 8; i++) x_byte(x, (u8)(v >> (8 * i))); }

static u32 x_label(X86 *x) {
    if (x->label_count == x->label_cap) {
        u32 cap = x->label_cap ? x->label_cap * 2 : 256;
        u32 *l = arena_array(x->arena, u32, cap);
        if (x->label_count) memcpy(l, x->labels, sizeof(u32) * x->label_count);
        x->labels = l;
        x->label_cap = cap;
    }
    x->labels[x->label_count] = UINT32_MAX;
    return x->label_count++;
}

static void x_place(X86 *x, u32 label) { x->labels[label] = x->n; }

static void x_rel32(X86 *x, u32 label) {
    if (x->fixup_count == x->fixup_cap) {
        u32 cap = x->fixup_cap ? x->fixup_cap * 2 : 256;
        X86Fixup *f = arena_array(x->arena, X86Fixup, cap);
        if (x->fixup_count) memcpy(f, x->fixups, sizeof(X86Fixup) * x->fixup_count);
        x->fixups = f;
        x->fixup_cap = cap;
    }
    x->fixups[x->fixup_count++] = (X86Fixup){ x->n, label };
    x_u32(x, 0);
}

static void x_piece(X86 *x, u32 start, u32 end, bool cold) {
    if (x->piece_count == x->piece_cap) {
        u32 cap = x->piece_cap ? x->piece_cap * 2 : 64;
        struct X86Piece *p = arena_array(x->arena, struct X86Piece, cap);
        if (x->piece_count) memcpy(p, x->pieces, sizeof *p * x->piece_count);
        x->pieces = p;
        x->piece_cap = cap;
    }
    x->pieces[x->piece_count++] = (struct X86Piece){ start, end, cold };
}

// Cold code from here to x_cold_end, which ends it with a jump to `done`
// (placed right after). The fast path's jump to `done` just before is dropped
// when the cold code moves out from between them.
static u32 x_cold_begin(X86 *x, u32 done) {
    if (x->fixup_count && x->n >= 5 && x->fixups[x->fixup_count - 1].at + 4 == x->n &&
        x->fixups[x->fixup_count - 1].label == done && x->code[x->n - 5] == 0xE9)
        x_piece(x, x->n - 5, x->n, false);
    return x->n;
}

// The last instruction is a jump to `label` (code after it is only jumped to).
static bool x_ends_with_jmp(X86 *x, u32 label) {
    return x->fixup_count && x->n >= 5 && x->fixups[x->fixup_count - 1].at + 4 == x->n &&
           x->fixups[x->fixup_count - 1].label == label && x->code[x->n - 5] == 0xE9;
}

static void x_jmp(X86 *x, u32 label);
// What leaves the hot path (the cold code, and the jump over it if dropped)
// is a multiple of 64 bytes (int3 after the cold code's jump back): the hot
// code keeps its offsets mod 64, so alignment made while emitting holds.
static void x_cold_end(X86 *x, u32 start, u32 done) {
    x_jmp(x, done);
    bool dropped = x->piece_count && !x->pieces[x->piece_count - 1].cold && x->pieces[x->piece_count - 1].end == start;
    while ((x->n - start + (dropped ? 5 : 0)) % 64) x_byte(x, 0xCC);
    x_piece(x, start, x->n, true);
}

// NOPs (the long forms) up to a multiple of `to` bytes.
static void x_align_nops(X86 *x, u32 to) {
    static const u8 nops[9][9] = {
        { 0x90 }, { 0x66, 0x90 }, { 0x0F, 0x1F, 0x00 }, { 0x0F, 0x1F, 0x40, 0x00 }, { 0x0F, 0x1F, 0x44, 0x00, 0x00 },
        { 0x66, 0x0F, 0x1F, 0x44, 0x00, 0x00 }, { 0x0F, 0x1F, 0x80, 0x00, 0x00, 0x00, 0x00 },
        { 0x0F, 0x1F, 0x84, 0x00, 0x00, 0x00, 0x00, 0x00 }, { 0x66, 0x0F, 0x1F, 0x84, 0x00, 0x00, 0x00, 0x00, 0x00 },
    };
    u32 pad = (to - x->n % to) % to;
    while (pad) {
        u32 k = pad > 9 ? 9 : pad;
        for (u32 j = 0; j < k; j++) x_byte(x, nops[k - 1][j]);
        pad -= k;
    }
}

// Where code at offset p (of the function x_relayout last laid out) went.
static u32 x_map(X86 *x, u32 p) {
    u32 removed = 0, cold_at = x->hot_end;
    for (u32 k = 0; k < x->piece_count; k++) {
        struct X86Piece *q = &x->pieces[k];
        if (p >= q->start && p < q->end) return q->cold ? cold_at + (p - q->start) : p - removed;
        if (q->end <= p) removed += q->end - q->start;
        if (q->cold) cold_at += q->end - q->start;
    }
    return p - removed;
}

// The function's code from `from`: cold pieces after the rest, dropped jumps
// gone; labels, rel32s and relocations follow. x_map maps other offsets until
// the next call; pieces are cleared by x_relayout_done.
static void x_relayout(X86 *x, u32 from) {
    u32 total = 0, dropped = 0;
    for (u32 k = 0; k < x->piece_count; k++) {
        total += x->pieces[k].end - x->pieces[k].start;
        if (!x->pieces[k].cold) dropped += x->pieces[k].end - x->pieces[k].start;
    }
    u32 n = x->n;
    x->hot_end = n - total;
    if (!x->piece_count) return;
    u8 *old = arena_array(x->arena, u8, n - from);
    memcpy(old, x->code + from, n - from);
    u32 at = from, cold_at = x->hot_end, prev = from;
    for (u32 k = 0; k <= x->piece_count; k++) {
        u32 s = k < x->piece_count ? x->pieces[k].start : n;
        memcpy(x->code + at, old + (prev - from), s - prev);
        at += s - prev;
        if (k == x->piece_count) break;
        struct X86Piece *q = &x->pieces[k];
        if (q->cold) { memcpy(x->code + cold_at, old + (q->start - from), q->end - q->start); cold_at += q->end - q->start; }
        prev = q->end;
    }
    for (u32 l = 0; l < x->label_count; l++)
        if (x->labels[l] != UINT32_MAX && x->labels[l] >= from && x->labels[l] < n) x->labels[l] = x_map(x, x->labels[l]);
    u32 kept = 0;
    for (u32 f = 0; f < x->fixup_count; f++) {
        X86Fixup fx = x->fixups[f];
        if (fx.at >= from && fx.at < n) {
            bool gone = false;
            for (u32 k = 0; k < x->piece_count && !gone; k++)
                gone = !x->pieces[k].cold && fx.at >= x->pieces[k].start && fx.at < x->pieces[k].end;
            if (gone) continue;
            fx.at = x_map(x, fx.at);
        }
        x->fixups[kept++] = fx;
    }
    x->fixup_count = kept;
    for (u32 r = 0; r < x->reloc_count; r++)
        if (x->relocs[r].at >= from && x->relocs[r].at < n) x->relocs[r].at = x_map(x, x->relocs[r].at);
    x->n = n - dropped;
}

static void x_relayout_done(X86 *x) { x->piece_count = 0; }

// Resolves every rel32. Returns false if a label was never placed.
static bool x_finish(X86 *x) {
    for (u32 i = 0; i < x->fixup_count; i++) {
        u32 target = x->labels[x->fixups[i].label];
        if (target == UINT32_MAX) return false;
        i32 rel = (i32)target - (i32)(x->fixups[i].at + 4);
        memcpy(x->code + x->fixups[i].at, &rel, 4);
    }
    return true;
}

// ---------------------------------------------------------------------------
// Operands. A memory operand is [base + index + disp32]; index < 0: none.

typedef struct XMem {
    i8  base, index;
    i32 disp;
    u8  scale;      // of the index: 1, 2, 4 or 8 (0 means 1)
} XMem;

static XMem xm(int base, i32 disp) { return (XMem){ (i8)base, -1, disp, 1 }; }
static XMem xmi(int base, int index, i32 disp) { return (XMem){ (i8)base, (i8)index, disp, 1 }; }
static XMem xmis(int base, int index, u8 scale, i32 disp) { return (XMem){ (i8)base, (i8)index, disp, scale }; }

static u8 x_scale_bits(u8 scale) { return scale == 8 ? 3 : scale == 4 ? 2 : scale == 2 ? 1 : 0; }

// ModRM (+ SIB) + compact disp0/disp8/disp32 for a memory operand, with `reg` in the reg field.
static void x_modrm_mem(X86 *x, int reg, XMem m) {
    u8 mod = (m.disp == 0 && (m.base & 7) != RBP) ? 0x00 : (m.disp >= -128 && m.disp <= 127) ? 0x40 : 0x80;
    if (m.index >= 0) {
        x_byte(x, (u8)(mod | (reg & 7) << 3 | 4));
        x_byte(x, (u8)(x_scale_bits(m.scale) << 6 | (m.index & 7) << 3 | (m.base & 7)));
    } else {
        x_byte(x, (u8)(mod | (reg & 7) << 3 | (m.base & 7)));
        if ((m.base & 7) == RSP) x_byte(x, 0x24);
    }
    if (mod == 0x40) x_byte(x, (u8)(i8)m.disp);
    else if (mod == 0x80) x_u32(x, (u32)m.disp);
}

static void x_modrm_reg(X86 *x, int reg, int rm) { x_byte(x, (u8)(0xC0 | (reg & 7) << 3 | (rm & 7))); }

static void x_rex(X86 *x, bool w, int reg, int index, int base, bool force) {
    w = w && !x->narrow;
    u8 rex = (u8)(0x40 | (w ? 8 : 0) | ((reg >> 3) & 1) << 2 | ((index >= 0 ? (index >> 3) & 1 : 0)) << 1 | ((base >> 3) & 1));
    if (rex != 0x40 || force) x_byte(x, rex);
}

// op reg, [mem] / op [mem], reg with a legacy opcode (one or two bytes).
static void x_op_mem(X86 *x, bool w, u32 opcode, int reg, XMem m, int prefix) {
    if (prefix) x_byte(x, (u8)prefix);
    x_rex(x, w, reg, m.index, m.base, false);
    if (opcode > 0xFF) x_byte(x, (u8)(opcode >> 8));
    x_byte(x, (u8)opcode);
    x_modrm_mem(x, reg, m);
}

static void x_op_reg(X86 *x, bool w, u32 opcode, int reg, int rm, int prefix) {
    if (prefix) x_byte(x, (u8)prefix);
    x_rex(x, w, reg, -1, rm, false);
    if (opcode > 0xFF) x_byte(x, (u8)(opcode >> 8));
    x_byte(x, (u8)opcode);
    x_modrm_reg(x, reg, rm);
}

// ---------------------------------------------------------------------------
// Integer instructions

static void x_mov_load64(X86 *x, int r, XMem m) { x_op_mem(x, true, 0x8B, r, m, 0); }
static void x_mov_store64(X86 *x, XMem m, int r) { x_op_mem(x, true, 0x89, r, m, 0); }
static void x_mov_load32(X86 *x, int r, XMem m) { x_op_mem(x, false, 0x8B, r, m, 0); }   // zero-extends
static void x_mov_store32(X86 *x, XMem m, int r) { x_op_mem(x, false, 0x89, r, m, 0); }
static void x_movsxd_load(X86 *x, int r, XMem m) { x_op_mem(x, true, 0x63, r, m, 0); }
static void x_movzx8_load(X86 *x, int r, XMem m) { x_op_mem(x, false, 0x0FB6, r, m, 0); }
static void x_movsx8_load(X86 *x, int r, XMem m) { x_op_mem(x, true, 0x0FBE, r, m, 0); }
static void x_movzx16_load(X86 *x, int r, XMem m) { x_op_mem(x, false, 0x0FB7, r, m, 0); }
static void x_movsx16_load(X86 *x, int r, XMem m) { x_op_mem(x, true, 0x0FBF, r, m, 0); }
static void x_mov_store8(X86 *x, XMem m, int r) {
    x_rex(x, false, r, m.index, m.base, r >= 4);   // a REX prefix selects sil/dil and friends, not ah..bh
    x_byte(x, 0x88);
    x_modrm_mem(x, r, m);
}
static void x_mov_store16(X86 *x, XMem m, int r) { x_op_mem(x, false, 0x89, r, m, 0x66); }
static void x_mov_rr(X86 *x, int dst, int src) { x_op_reg(x, true, 0x89, src, dst, 0); }
static void x_lea(X86 *x, int r, XMem m) { x_op_mem(x, true, 0x8D, r, m, 0); }

// bt r64, imm8: the bit into CF.
static void x_bt_imm(X86 *x, int r, u8 bit) {
    x_rex(x, true, 0, -1, r, false);
    x_byte(x, 0x0F);
    x_byte(x, 0xBA);
    x_modrm_reg(x, 4, r);
    x_byte(x, bit);
}

// lea r, [rip + label]
static void x_lea_label(X86 *x, int r, u32 label) {
    x_rex(x, true, r, -1, 0, false);
    x_byte(x, 0x8D);
    x_byte(x, (u8)(0x00 | (r & 7) << 3 | 5));
    x_rel32(x, label);
}

static void x_mov_imm64(X86 *x, int r, u64 v) {
    if (v <= 0xFFFFFFFFull) {   // mov r32, imm32 zero-extends
        x_rex(x, false, 0, -1, r, false);
        x_byte(x, (u8)(0xB8 + (r & 7)));
        x_u32(x, (u32)v);
        return;
    }
    x_rex(x, true, 0, -1, r, false);
    x_byte(x, (u8)(0xB8 + (r & 7)));
    x_u64(x, v);
}

// mov r, imm64 holding symbol + addend: always the 10-byte form, with a
// relocation at the immediate (its addend stored there, as COFF wants).
static void x_mov_imm64_sym(X86 *x, int r, u32 sym, i64 addend) {
    x_rex(x, true, 0, -1, r, false);
    x_byte(x, (u8)(0xB8 + (r & 7)));
    if (x->reloc_count == x->reloc_cap) {
        u32 cap = x->reloc_cap ? x->reloc_cap * 2 : 256;
        X86Reloc *rl = arena_array(x->arena, X86Reloc, cap);
        if (x->reloc_count) memcpy(rl, x->relocs, sizeof(X86Reloc) * x->reloc_count);
        x->relocs = rl;
        x->reloc_cap = cap;
    }
    x->relocs[x->reloc_count++] = (X86Reloc){ x->n, sym, addend };
    x_u64(x, (u64)addend);
}

// add/or/adc/sbb/and/sub/xor/cmp r64, r64: opcode 01 09 11 19 21 29 31 39
enum { ALU_ADD = 0, ALU_OR = 1, ALU_AND = 4, ALU_SUB = 5, ALU_XOR = 6, ALU_CMP = 7 };
static void x_alu_rr(X86 *x, int op, int dst, int src) { x_op_reg(x, true, (u32)(op * 8 + 1), src, dst, 0); }
static void x_alu_imm(X86 *x, int op, int r, i32 imm) {   // r64, imm8/imm32 (sign-extended)
    x_rex(x, true, 0, -1, r, false);
    if (imm >= -128 && imm <= 127) {
        x_byte(x, 0x83);
        x_modrm_reg(x, op, r);
        x_byte(x, (u8)(i8)imm);
    } else {
        x_byte(x, 0x81);
        x_modrm_reg(x, op, r);
        x_u32(x, (u32)imm);
    }
}
static void x_alu_imm32(X86 *x, int op, int r, u32 imm) {   // r32, imm32
    x_rex(x, false, 0, -1, r, false);
    x_byte(x, 0x81);
    x_modrm_reg(x, op, r);
    x_u32(x, imm);
}
static void x_cmp_mem32_imm(X86 *x, XMem m, i32 imm) {    // cmp dword [m], imm8/imm32
    x_rex(x, false, 0, m.index, m.base, false);
    if (imm >= -128 && imm <= 127) {
        x_byte(x, 0x83);
        x_modrm_mem(x, 7, m);
        x_byte(x, (u8)(i8)imm);
    } else {
        x_byte(x, 0x81);
        x_modrm_mem(x, 7, m);
        x_u32(x, (u32)imm);
    }
}
static void x_test_rr(X86 *x, int a, int b) { x_op_reg(x, true, 0x85, b, a, 0); }
static void x_imul_rr(X86 *x, int dst, int src) { x_op_reg(x, true, 0x0FAF, dst, src, 0); }

// F7 /n: not=2 neg=3 mul=4 imul=5 div=6 idiv=7
static void x_f7(X86 *x, int n, int r) { x_op_reg(x, true, 0xF7, n, r, 0); }
static void x_neg(X86 *x, int r) { x_f7(x, 3, r); }
static void x_not(X86 *x, int r) { x_f7(x, 2, r); }
static void x_cqo(X86 *x) { x_byte(x, 0x48); x_byte(x, 0x99); }

// D3 /n (by cl) and C1 /n ib: rol=0 ror=1 shl=4 shr=5 sar=7
static void x_shift_cl(X86 *x, int n, int r) { x_op_reg(x, true, 0xD3, n, r, 0); }
static void x_shift_imm(X86 *x, int n, int r, u8 imm) {
    if (!imm) return;
    x_op_reg(x, true, 0xC1, n, r, 0);
    x_byte(x, imm);
}
enum { SH_ROL = 0, SH_ROR = 1, SH_SHL = 4, SH_SHR = 5, SH_SAR = 7 };

// Condition codes.
enum { CC_O = 0, CC_NO = 1, CC_B = 2, CC_AE = 3, CC_E = 4, CC_NE = 5, CC_BE = 6, CC_A = 7, CC_S = 8, CC_NS = 9,
       CC_P = 10, CC_NP = 11, CC_L = 12, CC_GE = 13, CC_LE = 14, CC_G = 15 };

static void x_setcc(X86 *x, int cc, int r) {
    x_rex(x, false, 0, -1, r, r >= 4);
    x_byte(x, 0x0F);
    x_byte(x, (u8)(0x90 + cc));
    x_modrm_reg(x, 0, r);
}
static void x_movzx8_rr(X86 *x, int dst, int src) {
    x_rex(x, false, dst, -1, src, src >= 4);
    x_byte(x, 0x0F);
    x_byte(x, 0xB6);
    x_modrm_reg(x, dst, src);
}
static void x_cmov(X86 *x, int cc, int dst, int src) { x_op_reg(x, true, (u32)(0x0F40 + cc), dst, src, 0); }
static void x_popcnt(X86 *x, int dst, int src) { x_op_reg(x, true, 0x0FB8, dst, src, 0xF3); }
static void x_lzcnt(X86 *x, int dst, int src) { x_op_reg(x, true, 0x0FBD, dst, src, 0xF3); }
static void x_tzcnt(X86 *x, int dst, int src) { x_op_reg(x, true, 0x0FBC, dst, src, 0xF3); }
static void x_bswap(X86 *x, int r) {
    x_rex(x, true, 0, -1, r, false);
    x_byte(x, 0x0F);
    x_byte(x, (u8)(0xC8 + (r & 7)));
}

static void x_jmp(X86 *x, u32 label) { x_byte(x, 0xE9); x_rel32(x, label); }
static void x_jcc(X86 *x, int cc, u32 label) { x_byte(x, 0x0F); x_byte(x, (u8)(0x80 + cc)); x_rel32(x, label); }
static void x_call_label(X86 *x, u32 label) { x_byte(x, 0xE8); x_rel32(x, label); }
static void x_call_reg(X86 *x, int r) { x_op_reg(x, false, 0xFF, 2, r, 0); }
static void x_ret(X86 *x) { x_byte(x, 0xC3); }
static void x_push(X86 *x, int r) { x_rex(x, false, 0, -1, r, false); x_byte(x, (u8)(0x50 + (r & 7))); }
static void x_pop(X86 *x, int r) { x_rex(x, false, 0, -1, r, false); x_byte(x, (u8)(0x58 + (r & 7))); }

// ---------------------------------------------------------------------------
// Scalar SSE (xmm registers 0-15)

static void x_vex(X86 *x, int map, int pp, bool w, bool l256, int reg, int vvvv, int index, int base);
static int sse_pp(int prefix) { return prefix == 0x66 ? 1 : prefix == 0xF3 ? 2 : prefix == 0xF2 ? 3 : 0; }
static void x_sse_mem(X86 *x, int prefix, u32 opcode, int xr, XMem m, bool w) {   // loads and stores: no first source
    x_vex(x, 1, sse_pp(prefix), w, false, xr, 0, m.index, m.base);
    x_byte(x, (u8)opcode);
    x_modrm_mem(x, xr, m);
}
// Scalar SSE is encoded as VEX.128: legacy SSE next to 256-bit code is slow
// (and VEX.128 zeroes bits 128-255, which only scratch registers see). The
// arithmetic and conversions take dst as their first source, as legacy SSE.
static bool sse_nds(u8 op) {
    return op == 0x10 || op == 0x51 || op == 0x58 || op == 0x59 || op == 0x5C || op == 0x5D || op == 0x5E || op == 0x5F || op == 0x2A || op == 0x5A;
}
static void x_sse_rr(X86 *x, int prefix, u32 opcode, int dst, int src, bool w) {
    u8 op = (u8)opcode;
    x_vex(x, 1, sse_pp(prefix), w, false, dst, sse_nds(op) ? dst : 0, -1, src);
    x_byte(x, op);
    x_modrm_reg(x, dst, src);
}

static void x_movss_load(X86 *x, int xr, XMem m) { x_sse_mem(x, 0xF3, 0x0F10, xr, m, false); }
static void x_movss_store(X86 *x, XMem m, int xr) { x_sse_mem(x, 0xF3, 0x0F11, xr, m, false); }
static void x_ldmxcsr(X86 *x, XMem m) { x_vex(x, 1, 0, false, false, 2, 0, m.index, m.base); x_byte(x, 0xAE); x_modrm_mem(x, 2, m); }   // vldmxcsr
static void x_movsd_load(X86 *x, int xr, XMem m) { x_sse_mem(x, 0xF2, 0x0F10, xr, m, false); }
static void x_movsd_store(X86 *x, XMem m, int xr) { x_sse_mem(x, 0xF2, 0x0F11, xr, m, false); }
// 58 add, 59 mul, 5C sub, 5E div, 51 sqrt; prefix F3 single, F2 double
static void x_fop(X86 *x, bool dbl, u8 op, int dst, int src) { x_sse_rr(x, dbl ? 0xF2 : 0xF3, 0x0F00u | op, dst, src, false); }
static void x_ucomis(X86 *x, bool dbl, int a, int b) { x_sse_rr(x, dbl ? 0x66 : 0, 0x0F2E, a, b, false); }
static void x_cvtsi2s(X86 *x, bool dbl, int xr, int r) { x_sse_rr(x, dbl ? 0xF2 : 0xF3, 0x0F2A, xr, r, true); }
static void x_cvtts2si(X86 *x, bool dbl, int r, int xr) { x_sse_rr(x, dbl ? 0xF2 : 0xF3, 0x0F2C, r, xr, true); }
static void x_cvtss2sd(X86 *x, int dst, int src) { x_sse_rr(x, 0xF3, 0x0F5A, dst, src, false); }
static void x_cvtsd2ss(X86 *x, int dst, int src) { x_sse_rr(x, 0xF2, 0x0F5A, dst, src, false); }
static void x_movq_x_r(X86 *x, int xr, int r) { x_sse_rr(x, 0x66, 0x0F6E, xr, r, true); }   // movq xmm, r64
static void x_movq_r_x(X86 *x, int r, int xr) { x_sse_rr(x, 0x66, 0x0F7E, xr, r, true); }   // movq r64, xmm
static void x_rounds(X86 *x, bool dbl, int dst, int src, u8 mode) {   // vroundss/vroundsd
    x_vex(x, 3, 1, false, false, dst, dst, -1, src);
    x_byte(x, dbl ? 0x0B : 0x0A);
    x_modrm_reg(x, dst, src);
    x_byte(x, mode);
}

// ---------------------------------------------------------------------------
// AVX2 (VEX), 256-bit

enum { VEX_0F = 1, VEX_0F38 = 2, VEX_0F3A = 3 };
enum { VEX_NP = 0, VEX_66 = 1, VEX_F3 = 2, VEX_F2 = 3 };

static void x_vex(X86 *x, int map, int pp, bool w, bool l256, int reg, int vvvv, int index, int base) {
    bool xbit = index >= 0 && (index & 8);
    bool bbit = base >= 0 && (base & 8);
    if (map == VEX_0F && !w && !xbit && !bbit) {
        x_byte(x, 0xC5);
        x_byte(x, (u8)((((reg >> 3) & 1) ^ 1) << 7 | ((~vvvv) & 15) << 3 | (l256 ? 4 : 0) | pp));
        return;
    }
    x_byte(x, 0xC4);
    x_byte(x, (u8)((((reg >> 3) & 1) ^ 1) << 7 | (xbit ? 0 : 0x40) | (bbit ? 0 : 0x20) | map));
    x_byte(x, (u8)((w ? 0x80 : 0) | ((~vvvv) & 15) << 3 | (l256 ? 4 : 0) | pp));
}

static void x_vop_rrr(X86 *x, int map, int pp, u8 op, int dst, int a, int b) {
    x_vex(x, map, pp, false, true, dst, a, -1, b);
    x_byte(x, op);
    x_modrm_reg(x, dst, b);
}

static void x_vop_rrm(X86 *x, int map, int pp, u8 op, int dst, int a, XMem m) {
    x_vex(x, map, pp, false, true, dst, a, m.index, m.base);
    x_byte(x, op);
    x_modrm_mem(x, dst, m);
}

static void x_vmovdqu_load(X86 *x, int y, XMem m) { x_vop_rrm(x, VEX_0F, VEX_F3, 0x6F, y, 0, m); }
static void x_vmovdqu_store(X86 *x, XMem m, int y) { x_vop_rrm(x, VEX_0F, VEX_F3, 0x7F, y, 0, m); }
static void x_vpbroadcastd(X86 *x, int y, XMem m) { x_vop_rrm(x, VEX_0F38, VEX_66, 0x58, y, 0, m); }
static void x_vpslld_imm(X86 *x, int y, u8 imm) { x_vex(x, VEX_0F, VEX_66, false, true, 6, y, -1, y); x_byte(x, 0x72); x_modrm_reg(x, 6, y); x_byte(x, imm); }
static void x_vpsrad_imm(X86 *x, int y, u8 imm) { x_vex(x, VEX_0F, VEX_66, false, true, 4, y, -1, y); x_byte(x, 0x72); x_modrm_reg(x, 4, y); x_byte(x, imm); }
static void x_vmov_yy(X86 *x, int dst, int src) { x_vop_rrr(x, VEX_0F, VEX_66, 0x6F, dst, 0, src); }   // vmovdqa
static void x_vmovd_xr(X86 *x, int xr, int r) { x_vex(x, VEX_0F, VEX_66, false, false, xr, 0, -1, r); x_byte(x, 0x6E); x_modrm_reg(x, xr, r); }
static void x_vpbroadcastd_rr(X86 *x, int y, int xr) { x_vop_rrr(x, VEX_0F38, VEX_66, 0x58, y, 0, xr); }
// Packed single: op ymm dst, ymm a, ymm b (VEX.256.0F op).
enum { VPS_SQRT = 0x51, VPS_AND = 0x54, VPS_ANDN = 0x55, VPS_OR = 0x56, VPS_XOR = 0x57, VPS_ADD = 0x58, VPS_MUL = 0x59,
       VPS_SUB = 0x5C, VPS_MIN = 0x5D, VPS_DIV = 0x5E, VPS_MAX = 0x5F };
static void x_vps(X86 *x, u8 op, int dst, int a, int b) { x_vop_rrr(x, VEX_0F, VEX_NP, op, dst, a, b); }
static void x_vsqrtps(X86 *x, int dst, int src) { x_vop_rrr(x, VEX_0F, VEX_NP, 0x51, dst, 0, src); }
static void x_vroundps(X86 *x, int dst, int src, u8 mode) { x_vop_rrr(x, VEX_0F3A, VEX_66, 0x08, dst, 0, src); x_byte(x, mode); }
static void x_vcvtdq2ps(X86 *x, int dst, int src) { x_vop_rrr(x, VEX_0F, VEX_NP, 0x5B, dst, 0, src); }
static void x_vcvtdq2pd(X86 *x, int dst, int src) { x_vop_rrr(x, VEX_0F, VEX_F3, 0xE6, dst, 0, src); }   // ymm <- 4 x i32 (xmm)
static void x_vcvttpd2dq(X86 *x, int dst, int src) { x_vop_rrr(x, VEX_0F, VEX_66, 0xE6, dst, 0, src); }  // xmm <- 4 x f64 (ymm)
static void x_vroundpd(X86 *x, int dst, int src, u8 mode) { x_vop_rrr(x, VEX_0F3A, VEX_66, 0x09, dst, 0, src); x_byte(x, mode); }
static void x_vinserti128(X86 *x, int dst, int a, int b, u8 imm) { x_vop_rrr(x, VEX_0F3A, VEX_66, 0x38, dst, a, b); x_byte(x, imm); }
enum { VPD_ADD = 0x58, VPD_SUB = 0x5C, VPD_DIV = 0x5E };
static void x_vpd(X86 *x, u8 op, int dst, int a, int b) { x_vop_rrr(x, VEX_0F, VEX_66, op, dst, a, b); }
static void x_vcvttps2dq(X86 *x, int dst, int src) { x_vop_rrr(x, VEX_0F, VEX_F3, 0x5B, dst, 0, src); }
static void x_vpabsd(X86 *x, int dst, int src) { x_vop_rrr(x, VEX_0F38, VEX_66, 0x1E, dst, 0, src); }
static void x_vmovmskps(X86 *x, int r, int y) { x_vex(x, VEX_0F, VEX_NP, false, true, r, 0, -1, y); x_byte(x, 0x50); x_modrm_reg(x, r, y); }
// VEX with an explicit W bit: register form and memory form.
static void x_vop_w(X86 *x, int map, int pp, bool w, u8 op, int dst, int a, int b) {
    x_vex(x, map, pp, w, true, dst, a, -1, b);
    x_byte(x, op);
    x_modrm_reg(x, dst, b);
}
static void x_vop_wm(X86 *x, int map, int pp, bool w, u8 op, int reg, int a, XMem m) {
    x_vex(x, map, pp, w, true, reg, a, m.index, m.base);
    x_byte(x, op);
    x_modrm_mem(x, reg, m);
}
static void x_vpmaskmov_load(X86 *x, bool q, int dst, int mask, XMem m) { x_vop_wm(x, VEX_0F38, VEX_66, q, 0x8C, dst, mask, m); }
static void x_vpmaskmov_store(X86 *x, bool q, XMem m, int mask, int src) { x_vop_wm(x, VEX_0F38, VEX_66, q, 0x8E, src, mask, m); }
static void x_vpmovsxdq(X86 *x, int dst, int src) { x_vop_w(x, VEX_0F38, VEX_66, false, 0x25, dst, 0, src); }
static void x_vpmovzxdq(X86 *x, int dst, int src) { x_vop_w(x, VEX_0F38, VEX_66, false, 0x35, dst, 0, src); }
static void x_vextracti128(X86 *x, int dst, int src, u8 imm) { x_vex(x, VEX_0F3A, VEX_66, false, true, src, 0, -1, dst); x_byte(x, 0x39); x_modrm_reg(x, src, dst); x_byte(x, imm); }
static void x_vpermq(X86 *x, int dst, int src, u8 imm) { x_vop_w(x, VEX_0F3A, VEX_66, true, 0x00, dst, 0, src); x_byte(x, imm); }
static void x_vshufps(X86 *x, int dst, int a, int b, u8 imm) { x_vop_rrr(x, VEX_0F, VEX_NP, 0xC6, dst, a, b); x_byte(x, imm); }
static void x_vmovq_xr(X86 *x, int xr, int r) { x_vex(x, VEX_0F, VEX_66, true, false, xr, 0, -1, r); x_byte(x, 0x6E); x_modrm_reg(x, xr, r); }
static void x_vmovd_rx(X86 *x, int r, int xr) { x_vex(x, VEX_0F, VEX_66, false, false, xr, 0, -1, r); x_byte(x, 0x7E); x_modrm_reg(x, xr, r); }
static void x_vpbroadcastq_rr(X86 *x, int y, int xr) { x_vop_rrr(x, VEX_0F38, VEX_66, 0x59, y, 0, xr); }
static void x_vpbroadcastq(X86 *x, int y, XMem m) { x_vop_rrm(x, VEX_0F38, VEX_66, 0x59, y, 0, m); }
// vpgatherqd xmm dst, [ymm idx * 1], xmm mask (q = vpgatherqq: ymm dst and mask).
// The indices are absolute addresses: a VSIB operand with no base, disp32 0.
static void x_vgatherq(X86 *x, bool q, int dst, int mask, int idx) {
    x_vex(x, VEX_0F38, VEX_66, q, true, dst, mask, idx, 0);
    x_byte(x, 0x91);
    x_byte(x, (u8)(0x00 | (dst & 7) << 3 | 4));
    x_byte(x, (u8)(0 << 6 | (idx & 7) << 3 | 5));
    x_u32(x, 0);
}
// vpgatherqd xmm dst, [base + ymm idx * scale], xmm mask: four dwords at
// 64-bit indices (the mask is cleared as lanes complete).
static void x_vpgatherqd(X86 *x, int dst, int mask, int base, int idx, u8 scale) {
    x_vex(x, VEX_0F38, VEX_66, false, true, dst, mask, idx, base);
    x_byte(x, 0x91);
    x_byte(x, (u8)(0x80 | (dst & 7) << 3 | 4));
    x_byte(x, (u8)(x_scale_bits(scale) << 6 | (idx & 7) << 3 | (base & 7)));
    x_u32(x, 0);
}
static void x_vpsllq_imm(X86 *x, int y, u8 imm) { x_vex(x, VEX_0F, VEX_66, false, true, 6, y, -1, y); x_byte(x, 0x73); x_modrm_reg(x, 6, y); x_byte(x, imm); }
static void x_vzeroupper(X86 *x) { x_byte(x, 0xC5); x_byte(x, 0xF8); x_byte(x, 0x77); }
// vmovdqu xmm (VEX.128): no legacy SSE next to 256-bit code.
static void x_movdqu_load128(X86 *x, int xr, XMem m) { x_vex(x, VEX_0F, VEX_F3, false, false, xr, 0, m.index, m.base); x_byte(x, 0x6F); x_modrm_mem(x, xr, m); }
static void x_movdqu_store128(X86 *x, XMem m, int xr) { x_vex(x, VEX_0F, VEX_F3, false, false, xr, 0, m.index, m.base); x_byte(x, 0x7F); x_modrm_mem(x, xr, m); }
static void x_vcmpps(X86 *x, int dst, int a, int b, u8 pred) { x_vop_rrr(x, VEX_0F, VEX_NP, 0xC2, dst, a, b); x_byte(x, pred); }
static void x_vblendvps(X86 *x, int dst, int a, int b, int mask) {
    // dst = mask ? b : a, per lane (by each element's sign bit)
    x_vex(x, VEX_0F3A, VEX_66, false, true, dst, a, -1, b);
    x_byte(x, 0x4A);
    x_modrm_reg(x, dst, b);
    x_byte(x, (u8)(mask << 4));
}
