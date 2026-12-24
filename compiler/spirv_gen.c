// spirv_gen.c: IR instructions, functions and modules to SPIR-V (spirv.c has
// the module builder, types, constants and subgroup helpers).

// Float to integer, saturating; NaN gives 0.
static u32 float_to_int(SpvGen *G, TypeId from, TypeId to, u32 x) {
    TypeId fs = scalar_of_t(G, from);
    u32 fbits = type_get(G->t, fs)->bits;
    IntT it = int_t(G, to);
    double lo = it.sg ? -ldexp(1.0, (int)it.bits - 1) : 0.0;
    double hi = it.sg ? ldexp(1.0, (int)it.bits - 1) - 1.0 : ldexp(1.0, (int)it.bits) - 1.0;
    // The clamp limits, rounded toward zero so they convert without overflow.
    u64 lo_bits, hi_bits;
    if (fbits == 64) {
        double h = hi;
        while (h > hi) h = nextafter(h, 0.0);
        memcpy(&lo_bits, &lo, 8);
        memcpy(&hi_bits, &h, 8);
    } else {
        float h = (float)hi;
        while ((double)h > hi) h = nextafterf(h, 0.0f);
        float l = (float)lo;
        u32 a, b;
        memcpy(&a, &l, 4);
        memcpy(&b, &h, 4);
        lo_bits = a;
        hi_bits = b;
    }
    u32 fty = vt(G, from, 0);
    u32 nan = op1(G, SpvOpIsNan, vt(G, bool_like_t(G, from), 0), x);
    u32 zero = spv_const_of(G, from, 0);
    u32 clamped = ext3(G, fty, GLSL_FClamp, x, spv_const_of(G, from, lo_bits), spv_const_of(G, from, hi_bits));
    u32 safe = op3(G, SpvOpSelect, fty, nan, zero, clamped);
    u32 r = op1(G, it.sg ? SpvOpConvertFToS : SpvOpConvertFToU, vt(G, to, 0), safe);
    // The clamp limit was rounded down to a float; at or above max + 1 (a power
    // of two, exact as a float) the answer is the integer maximum itself.
    double limit = hi + 1.0;
    u64 limit_bits;
    if (fbits == 64) memcpy(&limit_bits, &limit, 8);
    else { float l = (float)limit; u32 b; memcpy(&b, &l, 4); limit_bits = b; }
    u32 over = op2(G, SpvOpFOrdGreaterThanEqual, vt(G, bool_like_t(G, from), 0), x, spv_const_of(G, from, limit_bits));
    u64 max_bits = it.sg ? (1ull << (it.bits - 1)) - 1 : (it.bits >= 64 ? ~0ull : (1ull << it.bits) - 1);
    return op3(G, SpvOpSelect, vt(G, to, 0), over, spv_const_of(G, to, max_bits), r);
}

static u32 convert(SpvGen *G, TypeId from, TypeId to, u32 x, u32 mode, u32 node) {
    TypeKind fk = type_kind(G->t, scalar_of_t(G, from)), tk_ = type_kind(G->t, scalar_of_t(G, to));
    u32 tty = vt(G, to, node);
    if (fk == TY_BOOL) return op3(G, SpvOpSelect, tty, x, spv_const_of(G, to, 1), spv_const_of(G, to, 0));
    if (tk_ == TY_BOOL) return op2(G, SpvOpINotEqual, tty, x, spv_const_of(G, from, 0));
    if (fk == TY_FLOAT && tk_ == TY_FLOAT) {
        return type_get(G->t, scalar_of_t(G, from))->bits == type_get(G->t, scalar_of_t(G, to))->bits ? x
             : op1(G, SpvOpFConvert, tty, x);
    }
    if (tk_ == TY_FLOAT) return op1(G, int_t(G, from).sg ? SpvOpConvertSToF : SpvOpConvertUToF, tty, x);
    if (fk == TY_FLOAT) return float_to_int(G, from, to, x);
    IntT fi = int_t(G, from), ti = int_t(G, to);
    if (mode == CONV_SAT) {
        // Clamp in the source type first: every limit of the target that the
        // source can exceed is written in the source type.
        u32 fty = vt(G, from, node);
        u32 bty = vt(G, bool_like_t(G, from), node);
        u64 hi = ti.sg ? (1ull << (ti.bits - 1)) - 1 : (ti.bits >= 64 ? ~0ull : (1ull << ti.bits) - 1);
        if (fi.sg) {
            i64 lo = ti.sg ? -(i64)(1ull << (ti.bits - 1)) : 0;
            bool lo_reachable = !ti.sg || fi.bits > ti.bits;
            bool hi_reachable = ti.sg ? fi.bits > ti.bits : fi.bits - 1 > ti.bits;
            if (lo_reachable) {
                u32 below = op2(G, SpvOpSLessThan, bty, x, c_int(G, from, (u64)lo));
                x = op3(G, SpvOpSelect, fty, below, c_int(G, from, (u64)lo), x);
            }
            if (hi_reachable) {
                u32 above = op2(G, SpvOpSGreaterThan, bty, x, c_int(G, from, hi));
                x = op3(G, SpvOpSelect, fty, above, c_int(G, from, hi), x);
            }
        } else if (fi.bits > ti.bits || (ti.sg && fi.bits >= ti.bits)) {
            u32 above = op2(G, SpvOpUGreaterThan, bty, x, c_int(G, from, hi));
            x = op3(G, SpvOpSelect, fty, above, c_int(G, from, hi), x);
        }
    }
    if (fi.cbits != ti.cbits) x = op1(G, (fi.sg && ti.cbits > fi.cbits) ? SpvOpSConvert : SpvOpUConvert, tty, x);
    if (!fi.sg && ti.sg && ti.bits > fi.bits) return x;   // zero-extended: already a valid value
    return normalize(G, to, x);
}

static u32 int_binary(SpvGen *G, IrInst *in, u32 a, u32 b) {
    TypeId type = in->type;
    u32 ty = vt(G, type, in->node);
    IntT it = int_t(G, type);
    u32 bty = vt(G, bool_like_t(G, type), in->node);
    switch (in->op) {
    case IR_ADD: return normalize(G, type, op2(G, SpvOpIAdd, ty, a, b));
    case IR_SUB: return normalize(G, type, op2(G, SpvOpISub, ty, a, b));
    case IR_MUL: return normalize(G, type, op2(G, SpvOpIMul, ty, a, b));
    case IR_AND: return op2(G, SpvOpBitwiseAnd, ty, a, b);
    case IR_OR:  return op2(G, SpvOpBitwiseOr, ty, a, b);
    case IR_XOR: return op2(G, SpvOpBitwiseXor, ty, a, b);
    case IR_DIV: case IR_REM: {
        // x / 0 == 0, x % 0 == x, and MIN / -1 wraps: never divide by them.
        IrInst *by = &G->f->insts[in->b];
        if (!it.sg && by->op == IR_CONST && G->f->consts[by->imm]) return op2(G, in->op == IR_DIV ? SpvOpUDiv : SpvOpUMod, ty, a, b);
        u32 zero = c_int(G, type, 0), one = c_int(G, type, 1);
        if (!it.sg && it.cbits == 32) {
            // Divided by max(b, 1); then x % b is x - q * b, which is x for a b of 0 as it stands.
            u32 q = op2(G, SpvOpUDiv, ty, a, ext2(G, ty, GLSL_UMax, b, one));
            if (in->op == IR_REM) return op2(G, SpvOpISub, ty, a, op2(G, SpvOpIMul, ty, q, b));
            return op3(G, SpvOpSelect, ty, op2(G, SpvOpIEqual, bty, b, zero), zero, q);
        }
        u32 by_zero = op2(G, SpvOpIEqual, bty, b, zero);
        if (it.sg) {
            u32 minus_one = c_int(G, type, ~0ull);
            u64 minv = it.cbits >= 64 ? (1ull << 63) : (~0ull << (it.cbits - 1));
            u32 overflow = op2(G, SpvOpLogicalAnd, bty, op2(G, SpvOpIEqual, bty, b, minus_one),
                               op2(G, SpvOpIEqual, bty, a, c_int(G, type, minv)));
            u32 bad = op2(G, SpvOpLogicalOr, bty, by_zero, overflow);
            u32 safe_b = op3(G, SpvOpSelect, ty, bad, one, b);
            if (in->op == IR_REM) {
                u32 r = op2(G, SpvOpSRem, ty, a, safe_b);
                r = op3(G, SpvOpSelect, ty, op2(G, SpvOpIEqual, bty, b, minus_one), zero, r);
                return op3(G, SpvOpSelect, ty, by_zero, a, r);
            }
            u32 r = op2(G, SpvOpSDiv, ty, a, safe_b);   // MIN / 1 == MIN, the wrapped answer
            return normalize(G, type, op3(G, SpvOpSelect, ty, by_zero, zero, r));
        }
        u32 safe_b = op3(G, SpvOpSelect, ty, by_zero, one, b);
        u32 r = op2(G, in->op == IR_DIV ? SpvOpUDiv : SpvOpUMod, ty, a, safe_b);
        return op3(G, SpvOpSelect, ty, by_zero, in->op == IR_DIV ? zero : a, r);
    }
    case IR_SHL: case IR_SHR: {
        TypeId st = G->f->insts[in->b].type;
        IntT si = int_t(G, st);
        u32 sbty = vt(G, bool_like_t(G, st), in->node);
        u32 big = op2(G, SpvOpUGreaterThanEqual, sbty, b, c_int(G, st, it.bits));
        if (si.sg) big = op2(G, SpvOpLogicalOr, sbty, big, op2(G, SpvOpSLessThan, sbty, b, c_int(G, st, 0)));
        u32 safe = op3(G, SpvOpSelect, vt(G, st, in->node), big, c_int(G, st, 0), b);
        if (in->op == IR_SHL) {
            u32 r = normalize(G, type, op2(G, SpvOpShiftLeftLogical, ty, a, safe));
            return op3(G, SpvOpSelect, ty, big, c_int(G, type, 0), r);
        }
        if (it.sg) {
            u32 fill = op2(G, SpvOpShiftRightArithmetic, ty, a, c_int(G, type, it.cbits - 1));
            return op3(G, SpvOpSelect, ty, big, fill, op2(G, SpvOpShiftRightArithmetic, ty, a, safe));
        }
        return op3(G, SpvOpSelect, ty, big, c_int(G, type, 0), op2(G, SpvOpShiftRightLogical, ty, a, safe));
    }
    case IR_SAT_ADD: case IR_SAT_SUB: case IR_SAT_MUL: {
        if (it.cbits == 64) { spv_fail(G, in->node, "saturating 64-bit arithmetic"); return a; }
        // Exact in a type twice as wide, clamped, then narrowed.
        TypeId wide = type_int(G->t, it.cbits * 2, it.sg);
        if (type_kind(G->t, type) == TY_VECTOR) wide = type_vector(G->t, wide, (u32)type_get(G->t, type)->count);
        u32 wty = vt(G, wide, in->node);
        u16 ext = it.sg ? SpvOpSConvert : SpvOpUConvert;
        u32 wa = op1(G, ext, wty, a), wb = op1(G, ext, wty, b);
        u16 o = in->op == IR_SAT_ADD ? SpvOpIAdd : in->op == IR_SAT_SUB ? SpvOpISub : SpvOpIMul;
        u32 r = op2(G, o, wty, wa, wb);
        u64 hi = it.sg ? (1ull << (it.bits - 1)) - 1 : (1ull << it.bits) - 1;
        u64 lo = it.sg ? (u64)(-(i64)(1ull << (it.bits - 1))) : 0;
        // An unsigned difference can go below zero: read it as signed. (The wide
        // type has room: both operands are at most half its width.)
        bool signed_clamp = it.sg || in->op == IR_SAT_SUB;
        r = ext3(G, wty, signed_clamp ? GLSL_SClamp : GLSL_UClamp, r, c_int(G, wide, lo), c_int(G, wide, hi));
        return normalize(G, type, op1(G, SpvOpUConvert, ty, r));
    }
    }
    return a;
}

static u32 compare(SpvGen *G, IrInst *in, u32 a, u32 b) {
    TypeId ot = G->f->insts[in->a].type;
    u32 ty = vt(G, in->type, in->node);
    if (is_float_t(G, ot)) {
        static const u16 fops[] = { SpvOpFOrdEqual, SpvOpFUnordNotEqual, SpvOpFOrdLessThan, SpvOpFOrdLessThanEqual,
                                    SpvOpFOrdGreaterThan, SpvOpFOrdGreaterThanEqual };
        return op2(G, fops[in->op - IR_EQ], ty, a, b);
    }
    if (is_bool_t(G, ot)) return op2(G, in->op == IR_EQ ? SpvOpLogicalEqual : SpvOpLogicalNotEqual, ty, a, b);
    static const u16 sops[] = { SpvOpIEqual, SpvOpINotEqual, SpvOpSLessThan, SpvOpSLessThanEqual, SpvOpSGreaterThan, SpvOpSGreaterThanEqual };
    static const u16 uops[] = { SpvOpIEqual, SpvOpINotEqual, SpvOpULessThan, SpvOpULessThanEqual, SpvOpUGreaterThan, SpvOpUGreaterThanEqual };
    return op2(G, (int_t(G, ot).sg ? sops : uops)[in->op - IR_EQ], ty, a, b);
}

// Whether a float value is never NaN: what that rests on is in plain sight (a constant, a
// conversion from an integer, a min or max with such a value).
static bool never_nan(SpvGen *G, IrValue v, u32 depth) {
    IrFunc *f = G->f;
    IrInst *in = &f->insts[v];
    if (depth > 8) return false;
    switch (in->op) {
    case IR_CONST: {
        u32 bits = type_get(G->t, scalar_of_t(G, in->type))->bits;
        u64 x = f->consts[in->imm];
        if (bits == 32) return (x & 0x7FFFFFFF) <= 0x7F800000;
        if (bits == 64) return (x & ~(1ull << 63)) <= 0x7FFull << 52;
        return false;
    }
    case IR_SPLAT: return never_nan(G, in->a, depth + 1);
    case IR_CONVERT: return !is_float_t(G, f->insts[in->a].type);
    case IR_MAKE: {
        u32 *items = ir_list_items(f, in->list);
        for (u32 i = 0; i < ir_list_count(f, in->list); i++) if (!never_nan(G, items[i], depth + 1)) return false;
        return true;
    }
    case IR_SELECT: return never_nan(G, in->b, depth + 1) && never_nan(G, in->c, depth + 1);
    case IR_MATH:
        if (in->imm == MATH_CLAMP && never_nan(G, in->c, depth + 1)) return true;
        if (in->imm != MATH_MIN && in->imm != MATH_MAX && in->imm != MATH_CLAMP) return false;
        return never_nan(G, in->a, depth + 1) || never_nan(G, in->b, depth + 1);
    default: return false;
    }
}

// Whether an f32 instruction is arithmetic, which takes denormal operands as zero and gives none.
static bool flushes(SpvGen *G, IrInst *in) {
    switch (in->op) {
    case IR_ADD: case IR_SUB: case IR_MUL: case IR_DIV: case IR_MATMUL: return is_float_t(G, in->type);
    case IR_MATH: return in->imm == MATH_FMA || in->imm == MATH_SQRT;
    default: return false;
    }
}

static bool never_denormal(SpvGen *G, IrValue v, u32 depth) {
    IrFunc *f = G->f;
    IrInst *in = &f->insts[v];
    if (depth > 8) return false;
    if (flushes(G, in)) return true;
    switch (in->op) {
    case IR_CONVERT: return !is_float_t(G, f->insts[in->a].type);
    case IR_SPLAT: case IR_EXTRACT: case IR_NEG: case IR_SWIZZLE: return never_denormal(G, in->a, depth + 1);
    case IR_SELECT: return never_denormal(G, in->b, depth + 1) && never_denormal(G, in->c, depth + 1);
    case IR_MAKE: {
        u32 *items = ir_list_items(f, in->list);
        for (u32 i = 0; i < ir_list_count(f, in->list); i++) if (!never_denormal(G, items[i], depth + 1)) return false;
        return true;
    }
    default: return false;
    }
}

// Fills raw_use: the values used by anything but arithmetic and comparisons, directly or
// through what only moves them.
static void find_raw_uses(SpvGen *G) {
    IrFunc *f = G->f;
    for (u32 v = f->inst_count; v-- > 1;) {
        IrInst *in = &f->insts[v];
        if (in->removed || in->op == IR_NOP || flushes(G, in) || (in->op >= IR_EQ && in->op <= IR_GE)) continue;
        bool moves = in->op == IR_SPLAT || in->op == IR_MAKE || in->op == IR_EXTRACT || in->op == IR_INSERT ||
                     in->op == IR_SWIZZLE || in->op == IR_SELECT || in->op == IR_NEG;
        IrValue ops[3] = { in->a, in->b, in->c };
        for (u32 i = 0; i < 3; i++) if (ops[i]) G->raw_use[ops[i]] |= moves && ops[i] < v ? G->raw_use[v] : 1;
        for (u32 i = 0; in->list && i < ir_list_count(f, in->list); i++) {
            IrValue o = ir_list_items(f, in->list)[i];
            if (o) G->raw_use[o] |= moves && o < v ? G->raw_use[v] : 1;
        }
    }
}

// Float min and max: when one operand is NaN, the other; otherwise a select
// on <, written out because the built-in FMin/FMax leave NaN undefined (and NMin/NMax, or
// the hardware under them, the sign of a zero). One compare does when an operand is never NaN.
static u32 float_min_max(SpvGen *G, TypeId type, u32 a, bool a_num, u32 b, bool b_num, bool is_max) {
    u32 ty = vt(G, type, 0), bty = vt(G, bool_like_t(G, type), 0);
    if (b_num && !a_num) {   // a when it is in order with b, equal included; b when a is NaN
        u32 keep = op2(G, is_max ? SpvOpFOrdGreaterThanEqual : SpvOpFOrdLessThanEqual, bty, a, b);
        return op3(G, SpvOpSelect, ty, keep, a, b);
    }
    u32 better = op2(G, is_max ? SpvOpFOrdGreaterThan : SpvOpFOrdLessThan, bty, b, a);
    u32 r = op3(G, SpvOpSelect, ty, better, b, a);
    if (a_num) return r;     // (a NaN b is not better: a)
    return op3(G, SpvOpSelect, ty, op1(G, SpvOpIsNan, bty, a), b, r);
}

// sum(a[i] * b[i]) from 0.0, in order, every step rounded: the interpreter's
// order, where the built-in OpDot may reorder or fuse.
static u32 exact_dot(SpvGen *G, TypeId vec, u32 a, u32 b) {
    TypeId e = scalar_of_t(G, vec);
    u32 ety = vt(G, e, 0);
    u32 acc = 0;   // the first product, then a fused multiply-add per element (as every backend)
    for (u32 i = 0; i < type_get(G->t, vec)->count; i++) {
        u32 x = spv_id(G), y = spv_id(G);
        SPV(G, &G->code, SpvOpCompositeExtract, ety, x, a, i);
        SPV(G, &G->code, SpvOpCompositeExtract, ety, y, b, i);
        acc = i ? ext3(G, ety, GLSL_Fma, x, y, acc) : op2(G, SpvOpFMul, ety, x, y);
    }
    return acc;
}

// atan2(y, x) of f32s as C defines it. GLSL's Atan2 leaves (0, 0) undefined and
// may ignore signed zeros and infinities, so the quadrant and the special cases
// are decided on the bits; only atan of a ratio in 0..1 is the driver's.
static u32 gen_atan2(SpvGen *G, IrInst *in, u32 y, u32 x) {
    TypeId ft = G->t->t_f32, ut = G->t->t_u32;
    if (type_kind(G->t, in->type) == TY_VECTOR) {
        u32 n = (u32)type_get(G->t, in->type)->count;
        ft = type_vector(G->t, ft, n);
        ut = type_vector(G->t, ut, n);
    }
    if (ft != in->type) {
        if (type_get(G->t, scalar_of_t(G, in->type))->bits == 64) { spv_fail(G, in->node, "atan2 of f64 (Vulkan's functions take f16 and f32)"); return y; }
        y = convert(G, in->type, ft, y, 0, in->node);
        x = convert(G, in->type, ft, x, 0, in->node);
    }
    u32 f = vt(G, ft, in->node), u = vt(G, ut, in->node), b = vt(G, bool_like_t(G, ut), in->node);
    u32 mag = c_int(G, ut, 0x7FFFFFFF), sign = c_int(G, ut, 0x80000000u), zero = c_int(G, ut, 0);
    u32 pi = spv_const_of(G, ft, 0x40490FDB), half_pi = spv_const_of(G, ft, 0x3FC90FDB);
    u32 yb = op1(G, SpvOpBitcast, u, y), xb = op1(G, SpvOpBitcast, u, x);
    u32 ay = op2(G, SpvOpBitwiseAnd, u, yb, mag), ax = op2(G, SpvOpBitwiseAnd, u, xb, mag);
    u32 x_neg = op2(G, SpvOpINotEqual, b, op2(G, SpvOpBitwiseAnd, u, xb, sign), zero);
    u32 hi = ext2(G, u, GLSL_UMax, ay, ax), lo = ext2(G, u, GLSL_UMin, ay, ax);
    // Above 2^125 the reciprocal of hi would be denormal: divide both by 2^32 first.
    u32 scale = op3(G, SpvOpSelect, f, op2(G, SpvOpUGreaterThanEqual, b, hi, c_int(G, ut, 0x7E000000)),
                    spv_const_of(G, ft, 0x2F800000), spv_const_of(G, ft, 0x3F800000));
    u32 t = op2(G, SpvOpFDiv, f, op2(G, SpvOpFMul, f, op1(G, SpvOpBitcast, f, lo), scale),
                op2(G, SpvOpFMul, f, op1(G, SpvOpBitcast, f, hi), scale));
    t = op3(G, SpvOpSelect, f, op2(G, SpvOpIEqual, b, ay, ax), spv_const_of(G, ft, 0x3F800000), t);   // inf / inf too
    u32 r = ext1(G, f, 18, t);   // GLSL.std.450 Atan
    r = op3(G, SpvOpSelect, f, op2(G, SpvOpUGreaterThan, b, ay, ax), op2(G, SpvOpFSub, f, half_pi, r), r);
    r = op3(G, SpvOpSelect, f, x_neg, op2(G, SpvOpFSub, f, pi, r), r);
    u32 on_axis = op3(G, SpvOpSelect, f, x_neg, pi, spv_const_of(G, ft, 0));   // y is 0 or denormal
    r = op3(G, SpvOpSelect, f, op2(G, SpvOpULessThan, b, ay, c_int(G, ut, 0x00800000)), on_axis, r);
    u32 bits = op2(G, SpvOpBitwiseOr, u, op1(G, SpvOpBitcast, u, r), op2(G, SpvOpBitwiseAnd, u, yb, sign));
    bits = op3(G, SpvOpSelect, u, op2(G, SpvOpUGreaterThan, b, hi, c_int(G, ut, 0x7F800000)), c_int(G, ut, 0x7FC00000), bits);
    r = op1(G, SpvOpBitcast, f, bits);
    return ft == in->type ? r : convert(G, ft, in->type, r, 0, in->node);
}

static u32 gen_math(SpvGen *G, IrInst *in) {
    TypeId type = in->type;
    u32 ty = vt(G, type, in->node);
    u32 a = val(G, in->a), b = in->b ? val(G, in->b) : 0, c = in->c ? val(G, in->c) : 0;
    TypeId at = G->f->insts[in->a].type;
    bool fl = is_float_t(G, at);
    IntT it = fl ? (IntT){ 0, 0, false } : int_t(G, at);
    switch (in->imm) {
    case MATH_ABS:   return fl ? ext1(G, ty, GLSL_FAbs, a) : it.sg ? normalize(G, type, ext1(G, ty, GLSL_SAbs, a)) : a;
    case MATH_SQRT:  return ext1(G, ty, GLSL_Sqrt, a);
    case MATH_FLOOR: return ext1(G, ty, GLSL_Floor, a);
    case MATH_CEIL:  return ext1(G, ty, GLSL_Ceil, a);
    case MATH_ROUND: return ext1(G, ty, GLSL_RoundEven, a);
    case MATH_SIN:   return ext1(G, ty, GLSL_Sin, a);
    case MATH_TAN:   return ext1(G, ty, 15, a);   // GLSL.std.450 Tan
    case MATH_COS:   return ext1(G, ty, GLSL_Cos, a);
    case MATH_EXP:   return ext1(G, ty, GLSL_Exp, a);
    case MATH_LOG:   return ext1(G, ty, GLSL_Log, a);
    case MATH_POW:   return ext2(G, ty, GLSL_Pow, a, b);
    case MATH_ATAN2: return gen_atan2(G, in, a, b);
    case MATH_MIN:   return fl ? float_min_max(G, type, a, never_nan(G, in->a, 0), b, never_nan(G, in->b, 0), false) : ext2(G, ty, it.sg ? GLSL_SMin : GLSL_UMin, a, b);
    case MATH_MAX:   return fl ? float_min_max(G, type, a, never_nan(G, in->a, 0), b, never_nan(G, in->b, 0), true) : ext2(G, ty, it.sg ? GLSL_SMax : GLSL_UMax, a, b);
    case MATH_CLAMP:
        if (fl) {
            bool x = never_nan(G, in->a, 0), lo = never_nan(G, in->b, 0), hi = never_nan(G, in->c, 0);
            return float_min_max(G, type, float_min_max(G, type, a, x, b, lo, true), x || lo, c, hi, false);
        }
        return ext3(G, ty, it.sg ? GLSL_SClamp : GLSL_UClamp, a, b, c);
    case MATH_FMA:   return ext3(G, ty, GLSL_Fma, a, b, c);
    case MATH_DOT:   return exact_dot(G, at, a, b);
    case MATH_CROSS: {
        // a.y*b.z - a.z*b.y, ..., each product and difference rounded on its own.
        TypeId e = scalar_of_t(G, at);
        u32 ety = vt(G, e, in->node);
        u32 ac[3], bc[3];
        for (u32 i = 0; i < 3; i++) {
            ac[i] = spv_id(G);
            SPV(G, &G->code, SpvOpCompositeExtract, ety, ac[i], a, i);
            bc[i] = spv_id(G);
            SPV(G, &G->code, SpvOpCompositeExtract, ety, bc[i], b, i);
        }
        u32 r[3];
        for (u32 i = 0; i < 3; i++) {
            u32 j = (i + 1) % 3, k = (i + 2) % 3;
            r[i] = op2(G, SpvOpFSub, ety, op2(G, SpvOpFMul, ety, ac[j], bc[k]), op2(G, SpvOpFMul, ety, ac[k], bc[j]));
        }
        u32 id = spv_id(G);
        SPV(G, &G->code, SpvOpCompositeConstruct, ty, id, r[0], r[1], r[2]);
        return id;
    }
    case MATH_LENGTH: return ext1(G, ty, GLSL_Length, a);
    case MATH_NORMALIZE: return ext1(G, ty, GLSL_Normalize, a);
    case MATH_POPCOUNT: case MATH_CLZ: case MATH_CTZ: case MATH_BIT_REVERSE: {
        if (it.cbits == 64) {
            // In two 32-bit halves.
            if (type_kind(G->t, at) == TY_VECTOR) { spv_fail(G, in->node, "%s on vectors of 64-bit integers", ir_math_names[in->imm]); return a; }
            u32 u32ty = spv_int(G, 32), u64ty = spv_int(G, 64);
            u32 lo = op1(G, SpvOpUConvert, u32ty, a);
            u32 hi = op1(G, SpvOpUConvert, u32ty, op2(G, SpvOpShiftRightLogical, u64ty, a, spv_const_u32(G, 32)));
            u32 bt = spv_bool(G), zero = spv_const_u32(G, 0);
            switch (in->imm) {
            case MATH_POPCOUNT:
                return op2(G, SpvOpIAdd, u32ty, op1(G, SpvOpBitCount, u32ty, lo), op1(G, SpvOpBitCount, u32ty, hi));
            case MATH_CLZ: {
                u32 hz = op2(G, SpvOpISub, u32ty, spv_const_u32(G, 31), ext1(G, u32ty, GLSL_FindUMsb, hi));
                u32 lz = op2(G, SpvOpISub, u32ty, spv_const_u32(G, 63), ext1(G, u32ty, GLSL_FindUMsb, lo));   // 64 when zero
                return op3(G, SpvOpSelect, u32ty, op2(G, SpvOpINotEqual, bt, hi, zero), hz, lz);
            }
            case MATH_CTZ: {
                u32 lt = ext1(G, u32ty, GLSL_FindILsb, lo);
                u32 ht = op2(G, SpvOpIAdd, u32ty, spv_const_u32(G, 32), ext1(G, u32ty, GLSL_FindILsb, hi));
                u32 r = op3(G, SpvOpSelect, u32ty, op2(G, SpvOpINotEqual, bt, lo, zero), lt, ht);
                u32 all_zero = op2(G, SpvOpLogicalAnd, bt, op2(G, SpvOpIEqual, bt, lo, zero), op2(G, SpvOpIEqual, bt, hi, zero));
                return op3(G, SpvOpSelect, u32ty, all_zero, spv_const_u32(G, 64), r);
            }
            default: {
                u32 rl = op1(G, SpvOpUConvert, u64ty, op1(G, SpvOpBitReverse, u32ty, lo));
                u32 rh = op1(G, SpvOpUConvert, u64ty, op1(G, SpvOpBitReverse, u32ty, hi));
                u32 r = op2(G, SpvOpBitwiseOr, u64ty, op2(G, SpvOpShiftLeftLogical, u64ty, rl, spv_const_u32(G, 32)), rh);
                return normalize(G, type, r);
            }
            }
        }
        // In 32 bits, with any sign bits above the width cleared.
        TypeId u32t = G->t->t_u32;
        if (type_kind(G->t, at) == TY_VECTOR) u32t = type_vector(G->t, u32t, (u32)type_get(G->t, at)->count);
        u32 u32ty = vt(G, u32t, in->node);
        u32 x = it.cbits == 32 ? a : op1(G, SpvOpUConvert, u32ty, a);
        if (it.bits < 32) x = op2(G, SpvOpBitwiseAnd, u32ty, x, c_int(G, u32t, (1ull << it.bits) - 1));
        if (in->imm == MATH_POPCOUNT) return op1(G, SpvOpBitCount, u32ty, x);
        if (in->imm == MATH_CLZ) {
            u32 msb = ext1(G, u32ty, GLSL_FindUMsb, x);   // -1 for zero, giving `bits`
            return op2(G, SpvOpISub, u32ty, c_int(G, u32t, it.bits - 1), msb);
        }
        if (in->imm == MATH_CTZ) {
            u32 lsb = ext1(G, u32ty, GLSL_FindILsb, x);
            u32 bty = vt(G, bool_like_t(G, u32t), in->node);
            return op3(G, SpvOpSelect, u32ty, op2(G, SpvOpIEqual, bty, x, c_int(G, u32t, 0)), c_int(G, u32t, it.bits), lsb);
        }
        u32 r = op2(G, SpvOpShiftRightLogical, u32ty, op1(G, SpvOpBitReverse, u32ty, x), c_int(G, u32t, 32 - it.bits));
        if (it.cbits != 32) r = op1(G, SpvOpUConvert, ty, r);
        return normalize(G, type, r);
    }
    case MATH_ROTL: case MATH_ROTR: {
        TypeId st = G->f->insts[in->b].type;
        u32 sty = vt(G, st, in->node);
        u32 k = op2(G, SpvOpUMod, sty, b, c_int(G, st, it.bits));
        u32 back = op2(G, SpvOpISub, sty, c_int(G, st, it.bits), k);
        u32 x = it.sg ? op2(G, SpvOpBitwiseAnd, ty, a, c_int(G, type, it.bits >= 64 ? ~0ull : (1ull << it.bits) - 1)) : a;
        u32 l = op2(G, SpvOpShiftLeftLogical, ty, x, in->imm == MATH_ROTL ? k : back);
        u32 r = op2(G, SpvOpShiftRightLogical, ty, x, in->imm == MATH_ROTL ? back : k);
        u32 both = normalize(G, type, op2(G, SpvOpBitwiseOr, ty, l, r));
        u32 bty = vt(G, bool_like_t(G, st), in->node);
        return op3(G, SpvOpSelect, ty, op2(G, SpvOpIEqual, bty, k, c_int(G, st, 0)), a, both);
    }
    default:
        spv_fail(G, in->node, "%s", ir_math_names[in->imm]);
        return a;
    }
}

static void note_narrow_access(SpvGen *G, TypeId type, bool push) {
    TypeKind k = type_kind(G->t, scalar_of_t(G, type));
    u32 bits = k == TY_BOOL ? 8 : (k == TY_INT || k == TY_ENUM || k == TY_PACKED) ? int_t(G, type).cbits : 32;
    if (bits == 8) spv_cap(G, push ? SpvCapStoragePushConstant8 : SpvCapStorageBuffer8BitAccess);
    if (bits == 16) spv_cap(G, push ? SpvCapStoragePushConstant16 : SpvCapStorageBuffer16BitAccess);
}

// An element of a slice of numbers, as GLSL indexes a buffer reference: the base as a pointer to
// a runtime array (stride = the element's size), then OpAccessChain with the index. Computing
// base + index * size in 64 bits and converting that was 1.6x slower on AMD (collatz's one
// store): the driver addresses an array from a scalar base and a 32-bit offset.
static u32 elem_ptr(SpvGen *G, IrValue addr, TypeId vty, u32 node) {
    IrFunc *f = G->f;
    IrInst *a = &f->insts[addr];
    if (a->op != IR_ELEM_ADDR || G->logical[a->a] || G->logical[addr]) return 0;
    if (type_get(G->t, a->type)->elem != vty) return 0;
    TypeKind k = type_kind(G->t, vty);
    if (k != TY_INT && k != TY_FLOAT) return 0;
    u64 es = type_size(G->c, vty);
    if (es != 1 && es != 2 && es != 4 && es != 8) return 0;
    u32 mty = mt(G, vty, node);
    u32 at = 0;   // (keyed by the memory type: its size is the stride)
    while (at < G->pa_n && G->pa_key[at] != mty) at++;
    if (at == G->pa_n) {
        if (at == ARRAY_COUNT(G->pa_key)) return 0;
        u32 rt = spv_id(G), st = spv_id(G);
        SPV(G, &G->globals, SpvOpTypeRuntimeArray, rt, mty);
        SPV(G, &G->annot, SpvOpDecorate, rt, SpvDecArrayStride, (u32)es);
        SPV(G, &G->globals, SpvOpTypeStruct, st, rt);
        SPV(G, &G->annot, SpvOpDecorate, st, SpvDecBlock);
        SPV(G, &G->annot, SpvOpMemberDecorate, st, 0, SpvDecOffset, 0);
        G->pa_key[at] = mty;
        G->pa_ptr[at] = spv_ptr(G, SpvStoragePhysical, st);
        G->pa_n++;
    }
    // The index: 32 bits as GLSL's (drivers may read it as signed: 4- and 8-byte elements past
    // 2^31 would be 8 GB in), else 64.
    IntT ii = int_t(G, f->insts[a->b].type);
    u32 idx = val(G, a->b);
    if (ii.sg || ii.cbits > 32 || es < 4) { if (ii.cbits != 64) idx = op1(G, ii.sg ? SpvOpSConvert : SpvOpUConvert, spv_int(G, 64), idx); }
    else if (ii.cbits < 32) idx = op1(G, SpvOpUConvert, spv_int(G, 32), idx);
    u32 base = op1(G, SpvOpConvertUToPtr, G->pa_ptr[at], val(G, a->a));
    return op3(G, SpvOpAccessChain, spv_ptr(G, SpvStoragePhysical, mty), base, spv_const_u32(G, 0), idx);
}

static void gen_store(SpvGen *G, IrInst *in) {
    TypeId vty = G->f->insts[in->b].type;
    u32 v = val(G, in->b);
    u32 after = 0;
    if (needs_guard(G, in->c)) begin_guard(G, val(G, in->c), &after);
    if (G->logical[in->a]) {
        SPV(G, &G->code, SpvOpStore, val(G, in->a), v);
    } else {
        u32 mty = mt(G, vty, in->node);
        u32 p = elem_ptr(G, in->a, vty, in->node);
        if (!p) p = op1(G, SpvOpConvertUToPtr, spv_ptr(G, SpvStoragePhysical, mty), val(G, in->a));
        u64 size, align;
        type_layout(G->c, vty, &size, &align);
        SPV(G, &G->code, SpvOpStore, p, to_mem(G, vty, v), 2, (u32)(align ? align : 1));
        note_narrow_access(G, vty, false);
    }
    if (after) end_guard(G, after);
}

static bool load_masked(SpvGen *G, IrFunc *f, u32 fi, IrValue v);

static u32 gen_load(SpvGen *G, IrValue v, IrInst *in) {
    u32 ty = vt(G, in->type, in->node);
    u32 after = 0, before = G->cur_label;
    // A uniform load must give every invocation of the gang the same value, the lanes that are
    // off too: they still run the uniform loops and branches it decides, and the cross-lane
    // operations in them. Where its address is known to be valid it just loads. Else it loads
    // when any lane is on (its address is uniform), and gives zero when none is. (Not in a stage:
    // no cross-lane operation there depends on it.)
    bool uniform = !in->varying;
    if (load_masked(G, G->f, G->fi, v)) {
        u32 m = val(G, in->c);
        if (uniform && !fk_stage(G->stage)) {
            spv_cap(G, SpvCapGroupNonUniformVote);
            u32 any = spv_id(G);
            SPV(G, &G->code, SpvOpGroupNonUniformAny, spv_bool(G), any, spv_const_u32(G, SpvScopeSubgroup), m);
            m = any;
        }
        begin_guard(G, m, &after);
    }
    u32 r;
    if (G->logical[in->a]) {
        r = op1(G, SpvOpLoad, ty, val(G, in->a));
    } else {
        u32 mty = mt(G, in->type, in->node);
        u32 p = elem_ptr(G, in->a, in->type, in->node);
        if (!p) p = op1(G, SpvOpConvertUToPtr, spv_ptr(G, SpvStoragePhysical, mty), val(G, in->a));
        u64 size, align;
        type_layout(G->c, in->type, &size, &align);
        r = spv_id(G);
        SPV(G, &G->code, SpvOpLoad, mty, r, p, 2, (u32)(align ? align : 1));
        r = from_mem(G, in->type, r);
        note_narrow_access(G, in->type, false);
    }
    if (!after) return r;
    // Lanes that do not load a varying value get an undefined one (zero costs about
    // 2% in LaneEngine's lighting), as for any load in a stage: the IR never uses it.
    u32 inner = G->cur_label;
    end_guard(G, after);
    u32 undef = spv_id(G);
    SPV(G, &G->globals, uniform && !fk_stage(G->stage) ? 46 : SpvOpUndef, ty, undef);   // OpConstantNull
    u32 phi = spv_id(G);
    SPV(G, &G->code, SpvOpPhi, ty, phi, r, inner, undef, before);
    return phi;
}

// Ends a guard around what made r (0: nothing). Lanes that did not take part get an undefined
// value: the IR never uses it.
static u32 guarded(SpvGen *G, u32 r, u32 ty, u32 before, u32 after) {
    u32 inner = G->cur_label;
    end_guard(G, after);
    if (!r) return 0;
    u32 undef = spv_id(G);
    SPV(G, &G->globals, SpvOpUndef, ty, undef);
    u32 phi = spv_id(G);
    SPV(G, &G->code, SpvOpPhi, ty, phi, r, inner, undef, before);
    return phi;
}

// IR_ATOMIC: OpAtomic* on the lane's pointer (a buffer address, or group_shared
// memory), under the lane's mask. Each lane gets its old value.
static u32 gen_atomic(SpvGen *G, IrInst *in) {
    IrFunc *f = G->f;
    TypeId V = in->type;
    u32 ty = vt(G, V, in->node);
    u32 *items = ir_list_items(f, in->list);
    bool shared = G->logical[in->a];
    if (int_t(G, V).cbits == 64) spv_cap(G, 12);   // Int64Atomics
    u32 after = 0, before = G->cur_label;
    if (needs_guard(G, in->c)) begin_guard(G, val(G, in->c), &after);
    u32 p;
    if (shared) {
        p = val(G, in->a);
    } else {
        u32 mty = mt(G, V, in->node);
        p = elem_ptr(G, in->a, V, in->node);
        if (!p) p = op1(G, SpvOpConvertUToPtr, spv_ptr(G, SpvStoragePhysical, mty), val(G, in->a));
    }
    static const u32 scopes[] = { [ASCOPE_SUBGROUP] = 3, [ASCOPE_GROUP] = 2, [ASCOPE_DEVICE] = 1 };
    static const u32 orders[] = { [AORDER_RELAXED] = 0, [AORDER_ACQUIRE] = 0x2, [AORDER_RELEASE] = 0x4, [AORDER_ACQ_REL] = 0x8 };
    u32 order = in->imm2 & 15, scope = scopes[in->imm2 >> 4];
    u32 storage = shared ? 0x100 : 0x40;   // WorkgroupMemory, UniformMemory (buffers)
    u32 sem = order == AORDER_RELAXED ? 0 : orders[order] | storage;
    u32 sc = spv_const_u32(G, scope), sm = spv_const_u32(G, sem);
    bool sg = int_t(G, V).sg;
    u32 r = spv_id(G);
    if (in->imm == ATOM_CAS) {
        // The unequal case only reads: it keeps the acquire part of the order.
        u32 unequal = (order == AORDER_ACQUIRE || order == AORDER_ACQ_REL) ? 0x2 | storage : 0;
        SPV(G, &G->code, 230, ty, r, p, sc, sm, spv_const_u32(G, unequal), val(G, items[1]), val(G, items[0]));   // OpAtomicCompareExchange
    } else {
        static const u16 ops[] = { [ATOM_ADD] = 234, [ATOM_AND] = 240, [ATOM_OR] = 241, [ATOM_XOR] = 242, [ATOM_EXCHANGE] = 229 };
        u16 op = in->imm == ATOM_MIN ? (sg ? 236 : 237) : in->imm == ATOM_MAX ? (sg ? 238 : 239) : ops[in->imm];
        SPV(G, &G->code, op, ty, r, p, sc, sm, val(G, items[0]));
    }
    return after ? guarded(G, r, ty, before, after) : r;
}

static bool member_in_memory(SpvGen *G, TypeId agg) {
    TypeKind k = type_kind(G->t, agg);
    return k == TY_STRUCT || k == TY_RESOURCES || k == TY_TUPLE || k == TY_ARRAY;
}

// The texture operation itself, with the texture's and sampler's values (0: it has none).
static u32 texture_op(SpvGen *G, IrInst *in, u32 tex, u32 smpl) {
    IrFunc *f = G->f;
    u32 *args = ir_list_items(f, in->list);
    u32 node = in->node;
    switch (in->imm) {
    case B_LOAD: case B_STORE: {
        TypeId tt = f->insts[args[0]].type;
        bool storage = (type_get(G->t, tt)->flags & TF_RW) != 0;
        TexInfo ti = tex_info(G, tt, storage);
        if (ti.dim == TEX_CUBE) { spv_fail(G, node, "load and store on cube textures"); return 0; }
        u32 img_type;
        u32 var = tex_var(G, ti, &img_type, node);
        if (!var) return 0;
        u32 img = load_descriptor(G, var, img_type, tex, f->insts[args[0]].varying,
                                  storage ? SpvCapStorageImageArrayNonUniformIndexing : SpvCapSampledImageArrayNonUniformIndexing);
        if (storage) spv_cap(G, in->imm == B_STORE ? SpvCapStorageImageWriteWithoutFormat : SpvCapStorageImageReadWithoutFormat);
        TypeId ct = f->insts[args[1]].type;
        u32 coords = val(G, args[1]);
        u32 inside = coords_in_range(G, ti, img, ct, coords);
        if (in->imm == B_STORE) {
            // Out-of-range stores are dropped, like inactive lanes.
            u32 cond = in->c && !G->known_true[in->c] ? op2(G, SpvOpLogicalAnd, spv_bool(G), inside, val(G, in->c)) : inside;
            u32 texel = texel_to_vec4(G, ti, val(G, args[2]));
            u32 after;
            begin_guard(G, cond, &after);
            SPV(G, &G->code, SpvOpImageWrite, img, coords, texel);
            end_guard(G, after);
            return 0;
        }
        // Out-of-range loads read zero: fetch from (0, 0) and select.
        u32 safe = op3(G, SpvOpSelect, vt(G, ct, node), inside, coords, spv_const_of(G, ct, 0));
        u32 v4 = spv_id(G);
        if (storage) SPV(G, &G->code, SpvOpImageRead, image_vec4(G, ti), v4, img, safe);
        else SPV(G, &G->code, SpvOpImageFetch, image_vec4(G, ti), v4, img, safe, 2, spv_const_u32(G, 0));   // Lod 0
        u32 texel = texel_from_vec4(G, ti, v4);
        return op3(G, SpvOpSelect, vt(G, ti.texel, node), inside, texel, spv_const_of(G, ti.texel, 0));
    }
    case B_DDX: case B_DDY: case B_FWIDTH: {
        if (G->stage != FK_FRAGMENT) {
            spv_fail(G, node, "%s outside a fragment stage (it needs a fragment's neighbors)", builtin_info[in->imm].name);
            return 0;
        }
        u16 o = in->imm == B_DDX ? 207 : in->imm == B_DDY ? 208 : 209;   // OpDPdx, OpDPdy, OpFwidth
        return op1(G, o, vt(G, in->type, node), val(G, args[0]));
    }
    case B_SAMPLE:
        if (G->stage != FK_FRAGMENT) {
            spv_fail(G, node, "sample outside a fragment stage (its level of detail comes from neighbors); use sample_lod");
            return 0;
        }
        // fall through
    case B_SAMPLE_LOD: {
        TypeId tt = f->insts[args[0]].type;
        TexInfo ti = tex_info(G, tt, false);
        u32 img_type;
        u32 var = tex_var(G, ti, &img_type, node);
        if (!var) return 0;
        bool varying = f->insts[args[0]].varying || f->insts[args[1]].varying;
        u32 img = load_descriptor(G, var, img_type, tex, f->insts[args[0]].varying,
                                  SpvCapSampledImageArrayNonUniformIndexing);
        u32 svar = sampler_var(G);
        u32 smp = load_descriptor(G, svar, G->sampler_type, smpl, f->insts[args[1]].varying, 0);
        u32 si = op2(G, SpvOpSampledImage, sampled_image_type(G, img_type), img, smp);
        if (varying) SPV(G, &G->annot, SpvOpDecorate, si, SpvDecNonUniform);
        u32 v4 = spv_id(G);
        if (in->imm == B_SAMPLE) SPV(G, &G->code, 87, image_vec4(G, ti), v4, si, val(G, args[2]));   // OpImageSampleImplicitLod
        else SPV(G, &G->code, SpvOpImageSampleExplicitLod, image_vec4(G, ti), v4, si, val(G, args[2]), 2, val(G, args[3]));
        return texel_from_vec4(G, ti, v4);
    }
    case B_SAMPLE_CMP:
        if (G->stage != FK_FRAGMENT) {
            spv_fail(G, node, "sample_cmp outside a fragment stage (its level of detail comes from neighbors); use sample_cmp_lod");
            return 0;
        }
        // fall through
    case B_SAMPLE_CMP_LOD: case B_GATHER4: case B_GATHER4_CMP: {
        // The image type is the one sample and load use (Depth 0): Dref sampling is a
        // property of the instruction and the compare sampler, so a depth texture
        // needs no type or descriptor array of its own.
        TypeId tt = f->insts[args[0]].type;
        TexInfo ti = tex_info(G, tt, false);
        u32 img_type;
        u32 var = tex_var(G, ti, &img_type, node);
        if (!var) return 0;
        bool varying = f->insts[args[0]].varying || f->insts[args[1]].varying;
        u32 img = load_descriptor(G, var, img_type, tex, f->insts[args[0]].varying,
                                  SpvCapSampledImageArrayNonUniformIndexing);
        u32 svar = sampler_var(G);
        u32 smp = load_descriptor(G, svar, G->sampler_type, smpl, f->insts[args[1]].varying, 0);
        u32 si = op2(G, SpvOpSampledImage, sampled_image_type(G, img_type), img, smp);
        if (varying) SPV(G, &G->annot, SpvOpDecorate, si, SpvDecNonUniform);
        u32 uv = val(G, args[2]), r = spv_id(G);
        switch (in->imm) {
        case B_SAMPLE_CMP:       // OpImageSampleDrefImplicitLod
            SPV(G, &G->code, 89, vt(G, G->t->t_f32, node), r, si, uv, val(G, args[3]));
            return r;
        case B_SAMPLE_CMP_LOD:   // OpImageSampleDrefExplicitLod, Lod
            SPV(G, &G->code, 90, vt(G, G->t->t_f32, node), r, si, uv, val(G, args[3]), 2, val(G, args[4]));
            return r;
        case B_GATHER4_CMP:      // OpImageDrefGather
            SPV(G, &G->code, 97, vt(G, in->type, node), r, si, uv, val(G, args[3]));
            return r;
        default: {               // OpImageGather: the component is a constant
            if (f->insts[args[3]].op != IR_CONST) { spv_fail(G, node, "gather4 with a component that is not a constant"); return 0; }
            SPV(G, &G->code, 96, image_vec4(G, ti), r, si, uv, val(G, args[3]));
            TexInfo four = ti;
            four.comps = 4;
            four.texel = in->type;
            return texel_from_vec4(G, four, r);
        }
        }
    }
    default:
        spv_fail(G, node, "%s in GPU code", builtin_info[in->imm].name);
        return 0;
    }
}

// Whether a mask is every lane, in function `fi` (f: it, or its GPU copy).
static bool mask_is_full(SpvGen *G, IrFunc *f, u32 fi, IrValue mask) {
    return !mask || (f->insts[mask].op == IR_ENTRY_MASK && (fk_entry(f->kind) || f->is_simt || !G->some_off[fi]));
}

// The pointer an address is a fixed number of bytes (*off) into.
static IrValue address_root(IrFunc *f, IrValue a, u64 *off) {
    *off = 0;
    for (; f->insts[a].op == IR_FIELD_ADDR; a = f->insts[a].a) *off += (u64)f->insts[a].imm;
    return a;
}

// Where the first block, which always runs, first loads through pointer `root` with every lane on
// (an index into the block; UINT32_MAX: nowhere). Such a pointer is a valid one.
static u32 when_read(SpvGen *G, IrFunc *f, u32 fi, IrValue root) {
    // (cached while this holds: whether the function's own mask may leave lanes off)
    u32 *at = G->first_reads[fi], state = 1 + G->some_off[fi];
    if (!at) at = G->first_reads[fi] = arena_array(G->arena, u32, f->inst_count + 1);
    if (at[0] != state) {
        memset(at, 0, sizeof(u32) * (f->inst_count + 1));
        at[0] = state;
        IrBlock *b = &f->blocks[0];
        for (u32 i = 0; i < b->count; i++) {
            IrInst *in = &f->insts[b->insts[i]];
            if (in->op != IR_LOAD || !mask_is_full(G, f, fi, in->c)) continue;
            u64 off;
            IrValue r = address_root(f, in->a, &off);
            if (!at[r]) at[r] = i + 1;
        }
    }
    return at[root] ? at[root] - 1 : UINT32_MAX;
}

// Whether every lane may read `size` bytes at uniform address `a` where instruction `v` is: they
// are inside the one value a pointer points to, and the pointer is valid (every lane has read
// through it by then, here or in every caller). A null check, or an index that is only in bounds
// under a condition, proves nothing here.
static bool address_valid(SpvGen *G, IrFunc *f, u32 fi, IrValue a, u64 size, IrValue v) {
    u64 off, whole, align;
    IrValue root = address_root(f, a, &off);
    IrInst *r = &f->insts[root];
    if (r->varying || type_kind(G->t, r->type) != TY_PTR || type_get(G->t, r->type)->elem == G->t->t_void) return false;
    type_layout(G->c, type_get(G->t, r->type)->elem, &whole, &align);
    if (off + size > whole) return false;
    if (r->op == IR_PARAM && !fk_entry(f->kind) && r->imm < 64 && !(G->unread_params[fi] >> r->imm & 1)) return true;
    u32 first = when_read(G, f, fi, root);
    if (first == UINT32_MAX) return false;
    IrBlock *b = &f->blocks[0];
    for (u32 i = 0; i <= first && i < b->count; i++) if (b->insts[i] == v) return false;   // (v comes before it)
    return true;
}

static void mark_deciding(IrFunc *f, u8 *mark, IrValue v) {
    if (!v || mark[v]) return;
    mark[v] = 1;
    IrInst *in = &f->insts[v];
    switch (in->op) {
    case IR_AND: case IR_OR: case IR_XOR: case IR_EQ: case IR_NE: case IR_LT: case IR_LE: case IR_GT: case IR_GE:
    case IR_ADD: case IR_SUB: case IR_MUL: case IR_DIV: case IR_REM: case IR_SHL: case IR_SHR: case IR_EXTRACT_DYN:
        mark_deciding(f, mark, in->b);
        // fall through
    case IR_NOT: case IR_NEG: case IR_CONVERT: case IR_BITCAST: case IR_EXTRACT: case IR_SWIZZLE: case IR_BITS_GET:
        mark_deciding(f, mark, in->a);
        return;
    case IR_PHI: {
        u32 *items = ir_list_items(f, in->list), n = ir_list_count(f, in->list);
        for (u32 i = 0; i < n; i++) mark_deciding(f, mark, items[i]);
        return;
    }
    default: return;
    }
}

// Whether a branch depends on a load. In `if (lit) { if (frame.shadows == 1) { ... } }` with a
// varying `lit`, a gang without a lit lane still comes to the inner if, which is a branch. As its
// load leaves out lanes that are off, such a gang does not find the flag set, and skips the work.
static bool decides_branch(SpvGen *G, IrFunc *f, u32 fi, IrValue v) {
    u8 *mark = G->deciding[fi];
    if (!mark) {
        mark = G->deciding[fi] = arena_array(G->arena, u8, f->inst_count + 1);
        for (u32 b = 0; b < f->block_count; b++) {
            IrBlock *bl = &f->blocks[b];
            IrInst *t = bl->count ? &f->insts[bl->insts[bl->count - 1]] : NULL;
            if (t && t->op == IR_BRANCH) mark_deciding(f, mark, t->a);
        }
    }
    return mark[v] != 0;
}

// Whether a load leaves out the lanes that are off: where it has to, or had better.
static bool load_masked(SpvGen *G, IrFunc *f, u32 fi, IrValue v) {
    IrInst *in = &f->insts[v];
    if (mask_is_full(G, f, fi, in->c)) return false;
    if (in->varying || f->insts[in->a].varying || decides_branch(G, f, fi, v)) return true;
    u64 size, align;
    type_layout(G->c, in->type, &size, &align);
    return !address_valid(G, f, fi, in->a, size, v);
}

// Whether a lane that is off can hold any bits as this value: one of its own (varying), or a
// uniform one that comes from a load under a mask, here or in a caller (gen_load).
static bool value_unsure(SpvGen *G, IrFunc *f, u32 fi, IrValue v, u32 depth) {
    IrInst *in = &f->insts[v];
    if (in->varying || depth > 16) return true;
    switch (in->op) {
    case IR_CONST: case IR_GROUP_ID: case IR_GROUP_COUNT: return false;
    case IR_PARAM:
        return !fk_entry(f->kind) && (in->imm >= 64 || (G->unsure_params[fi] >> in->imm & 1));
    case IR_LOAD: return load_masked(G, f, fi, v) || value_unsure(G, f, fi, in->a, depth + 1);
    case IR_CONVERT: case IR_BITCAST: case IR_EXTRACT: case IR_SWIZZLE: case IR_SPLAT: case IR_NEG: case IR_NOT:
    case IR_SLICE_PTR: case IR_SLICE_LEN: case IR_FIELD_ADDR: case IR_BITS_GET:
        return value_unsure(G, f, fi, in->a, depth + 1) || (in->op == IR_BITS_GET && value_unsure(G, f, fi, in->b, depth + 1));
    case IR_ADD: case IR_SUB: case IR_MUL: case IR_DIV: case IR_REM: case IR_AND: case IR_OR: case IR_XOR: case IR_SHL:
    case IR_SHR: case IR_EQ: case IR_NE: case IR_LT: case IR_LE: case IR_GT: case IR_GE: case IR_ELEM_ADDR:
    case IR_SLICE_MAKE: case IR_EXTRACT_DYN: case IR_INSERT:
        return value_unsure(G, f, fi, in->a, depth + 1) || value_unsure(G, f, fi, in->b, depth + 1);
    case IR_SELECT:
        return value_unsure(G, f, fi, in->a, depth + 1) || value_unsure(G, f, fi, in->b, depth + 1) || value_unsure(G, f, fi, in->c, depth + 1);
    case IR_MAKE: case IR_CONCAT: {
        u32 *items = ir_list_items(f, in->list), n = ir_list_count(f, in->list);
        for (u32 i = 0; i < n; i++) if (value_unsure(G, f, fi, items[i], depth + 1)) return true;
        return false;
    }
    default: return true;   // (a phi, a call: a guard too many is only slower)
    }
}

static bool handle_unsure(SpvGen *G, IrValue h) { return value_unsure(G, G->f, G->fi, h, 0); }

// Texture operations under a mask. A lane that is off may hold a handle that is no texture's,
// and a GPU that reads such a descriptor faults. So lanes that are off stay out of the operation,
// except where the level of detail comes from the quad: there they take part with the first
// lane's handle that is on. With uniform handles every lane takes part as it is.
static u32 gen_texture(SpvGen *G, IrInst *in) {
    IrFunc *f = G->f;
    u32 *args = ir_list_items(f, in->list);
    if (in->imm == B_DDX || in->imm == B_DDY || in->imm == B_FWIDTH) return texture_op(G, in, 0, 0);
    bool sampled = in->imm != B_LOAD && in->imm != B_STORE;
    bool unsure[2] = { handle_unsure(G, args[0]), sampled && handle_unsure(G, args[1]) };
    u32 h[2] = { val(G, args[0]), sampled ? val(G, args[1]) : 0 };
    if (!needs_guard(G, in->c) || !(unsure[0] || unsure[1])) return texture_op(G, in, h[0], h[1]);
    u32 on = val(G, in->c), ty = in->imm == B_STORE ? 0 : vt(G, in->type, in->node);
    if (in->imm == B_SAMPLE || in->imm == B_SAMPLE_CMP) {
        // The first lane and whether there is one, from one ballot: they agree about helpers.
        u32 b = ballot_raw(G, on), u32t = spv_int(G, 32), sg = spv_const_u32(G, SpvScopeSubgroup);
        u32 bits = 0, first = spv_id(G);
        for (u32 i = 0; i < 4; i++) {
            u32 w = spv_id(G);
            SPV(G, &G->code, SpvOpCompositeExtract, u32t, w, b, i);
            bits = bits ? op2(G, SpvOpBitwiseOr, u32t, bits, w) : w;
        }
        SPV(G, &G->code, SpvOpGroupNonUniformBallotFindLSB, u32t, first, sg, b);
        u32 before = G->cur_label, after, any = op2(G, SpvOpINotEqual, spv_bool(G), bits, spv_const_u32(G, 0));
        begin_guard(G, any, &after);
        for (u32 i = 0; i < 2; i++) {
            if (!unsure[i]) continue;
            u32 one = spv_id(G), hty = vt(G, f->insts[args[i]].type, in->node);
            SPV(G, &G->code, 337, hty, one, sg, h[i], first);   // OpGroupNonUniformBroadcast
            h[i] = op3(G, SpvOpSelect, hty, on, h[i], one);
        }
        return guarded(G, texture_op(G, in, h[0], h[1]), ty, before, after);
    }
    u32 before = G->cur_label, after;
    begin_guard(G, on, &after);
    return guarded(G, texture_op(G, in, h[0], h[1]), ty, before, after);
}

// ---------------------------------------------------------------------------
// Ray queries (std/gpu/ray.lane). Every gpu.ray_query is an OpVariable of its function
// (gen_function declares them), and an operand of the others: a query stays in its `let`,
// so they name that instruction directly. Only lanes that are on take part: a lane whose
// trace is over must not step it again, though its gang's loop still runs.

enum {
    SpvOpConvertUToAccel = 4447, SpvOpRayQueryInitialize = 4473, SpvOpRayQueryTerminate = 4474,
    SpvOpRayQueryConfirm = 4476, SpvOpRayQueryProceed = 4477, SpvOpRayQueryGetType = 4479, SpvOpRayQueryGetT = 6018,
    SpvOpRayQueryGetCustomIndex = 6019, SpvOpRayQueryGetInstance = 6020, SpvOpRayQueryGetGeometry = 6022,
    SpvOpRayQueryGetPrimitive = 6023, SpvOpRayQueryGetBarycentrics = 6024, SpvOpRayQueryGetFrontFace = 6025,
    SpvOpRayQueryGetObjectToWorld = 6031, SpvOpRayQueryGetWorldToObject = 6032,
};

static u32 null_const(SpvGen *G, u32 ty) {
    u32 id = spv_id(G);
    SPV(G, &G->globals, 46, ty, id);   // OpConstantNull
    return id;
}

static u32 struct_member(SpvGen *G, TypeId type, u32 value, const char *name) {
    Symbol *s = G->c->syms[type_get(G->t, type)->decl];
    for (u32 i = 0; i < s->field_count; i++) {
        if (!str_eq(s->fields[i].name, (Str){ name, (i64)strlen(name) })) continue;
        u32 id = spv_id(G);
        SPV(G, &G->code, SpvOpCompositeExtract, mt(G, s->fields[i].type, 0), id, value, i);
        return from_mem(G, s->fields[i].type, id);
    }
    spv_fail(G, 0, "std.gpu's Ray without a field '%s'", name);
    return 0;
}

// A gpu.Hit from the query's candidate (which: 0) or committed intersection (1).
static u32 gen_hit(SpvGen *G, TypeId H, u32 query, u32 which, u32 node) {
    static const struct { const char *name; u16 op; } gets[] = {
        { "front", SpvOpRayQueryGetFrontFace }, { "distance", SpvOpRayQueryGetT }, { "instance", SpvOpRayQueryGetInstance },
        { "id", SpvOpRayQueryGetCustomIndex }, { "geometry", SpvOpRayQueryGetGeometry },
        { "triangle", SpvOpRayQueryGetPrimitive }, { "barycentrics", SpvOpRayQueryGetBarycentrics },
        { "object_to_world", SpvOpRayQueryGetObjectToWorld }, { "world_to_object", SpvOpRayQueryGetWorldToObject },
    };
    Symbol *s = G->c->syms[type_get(G->t, H)->decl];
    u32 words[2 + 64] = { vt(G, H, node), spv_id(G) };
    u32 w = spv_const_u32(G, which);
    for (u32 i = 0; i < s->field_count; i++) {
        Field *fd = &s->fields[i];
        u32 x = 0;
        if (str_eq(fd->name, STR("hit"))) x = spv_const_bool(G, true);
        for (u32 k = 0; k < ARRAY_COUNT(gets); k++) {
            if (str_eq(fd->name, (Str){ gets[k].name, (i64)strlen(gets[k].name) })) x = op2(G, gets[k].op, vt(G, fd->type, node), query, w);
        }
        if (!x) { spv_fail(G, node, "std.gpu's Hit with a field '%.*s'", (int)fd->name.len, fd->name.ptr); return 0; }
        words[2 + i] = to_mem(G, fd->type, x);
    }
    spv_emitv(G, &G->code, SpvOpCompositeConstruct, words, 2 + s->field_count);
    return words[1];
}

static u32 gen_ray(SpvGen *G, IrValue v, IrInst *in) {
    IrFunc *f = G->f;
    u32 *args = ir_list_items(f, in->list);
    u32 node = in->node, bt = spv_bool(G);
    bool start = in->imm == B_GPU_RAY_QUERY, value = in->imm == B_GPU_PROCEED || in->imm == B_GPU_CANDIDATE || in->imm == B_GPU_COMMITTED;
    IrValue qv = start ? v : args[0];
    if (f->insts[qv].op != IR_INTRINSIC || f->insts[qv].imm != B_GPU_RAY_QUERY) {
        spv_fail(G, node, "%s of a ray query other than the one a 'let' names", builtin_info[in->imm].name);
        return 0;
    }
    u32 query = val(G, qv);
    u32 ty = value ? vt(G, in->type, node) : 0;
    if (G->failed) return 0;
    u32 after = 0, before = G->cur_label;
    if (needs_guard(G, in->c)) begin_guard(G, val(G, in->c), &after);
    u32 r = 0;
    switch (in->imm) {
    case B_GPU_RAY_QUERY: {
        if (!G->t_accel) {
            G->t_accel = spv_id(G);
            SPV(G, &G->globals, 5341, G->t_accel);   // OpTypeAccelerationStructureKHR
        }
        TypeId R = f->insts[args[1]].type;
        u32 ray = val(G, args[1]), u32t = spv_int(G, 32);
        u32 scene = op1(G, SpvOpConvertUToAccel, G->t_accel, val(G, args[0]));
        // gpu.RayFlags has SPIR-V's bits; the two spare fields are not flags.
        u32 flags = op2(G, SpvOpBitwiseAnd, u32t, struct_member(G, R, ray, "flags"), spv_const_u32(G, 0xF7));
        u32 mask = op2(G, SpvOpBitwiseAnd, u32t, struct_member(G, R, ray, "mask"), spv_const_u32(G, 0xFF));
        u32 origin = struct_member(G, R, ray, "origin"), t_min = struct_member(G, R, ray, "t_min");
        u32 direction = struct_member(G, R, ray, "direction"), t_max = struct_member(G, R, ray, "t_max");
        SPV(G, &G->code, SpvOpRayQueryInitialize, query, scene, flags, mask, origin, t_min, direction, t_max);
    } break;
    case B_GPU_PROCEED: r = op1(G, SpvOpRayQueryProceed, bt, query); break;
    case B_GPU_ACCEPT: SPV(G, &G->code, SpvOpRayQueryConfirm, query); break;
    case B_GPU_STOP: SPV(G, &G->code, SpvOpRayQueryTerminate, query); break;
    case B_GPU_CANDIDATE: r = gen_hit(G, in->type, query, 0, node); break;
    default: {   // committed: its parts exist only when there is a hit
        u32 kind = op2(G, SpvOpRayQueryGetType, spv_int(G, 32), query, spv_const_u32(G, 1));
        u32 hit = op2(G, SpvOpINotEqual, bt, kind, spv_const_u32(G, 0)), done, from = G->cur_label;
        begin_guard(G, hit, &done);
        u32 h = gen_hit(G, in->type, query, 1, node), inner = G->cur_label;
        end_guard(G, done);
        r = spv_id(G);
        SPV(G, &G->code, SpvOpPhi, ty, r, h, inner, null_const(G, ty), from);
    } break;
    }
    if (after) {
        // Lanes that are off: no candidate, no hit.
        u32 inner = G->cur_label;
        end_guard(G, after);
        if (value) {
            u32 phi = spv_id(G);
            SPV(G, &G->code, SpvOpPhi, ty, phi, r, inner, null_const(G, ty), before);
            r = phi;
        }
    }
    return start ? query : r;
}

// ---------------------------------------------------------------------------
// Stages: their inputs and outputs are Input and Output variables, one per
// field of the struct the stage takes (fragment) or returns.

enum { SpvStorageOutput = 3, SpvDecLocation = 30, SpvDecFlat = 14, SpvDecNoPerspective = 13 };

// Code that depends on a fixed gang size cannot run in a stage, whose
// subgroup size the GPU picks.
static bool stage_refuses(SpvGen *G, u32 node, const char *what) {
    if (G->stage != FK_VERTEX && G->stage != FK_FRAGMENT) return false;
    spv_fail(G, node, "%s in code a vertex or fragment stage runs (a stage's gang size is not fixed)", what);
    return true;
}

static u32 io_var(SpvGen *G, u32 storage, u32 ty, Str name) {
    u32 id = spv_id(G);
    SPV(G, &G->globals, SpvOpVariable, spv_ptr(G, storage, ty), id, storage);
    spv_name(G, id, name);
    G->interface[G->interface_count++] = id;
    return id;
}

// A @clip_distance field's variable: an array of f32, BuiltIn ClipDistance, one per
// component of the field (Input in a fragment stage, Output in a vertex stage).
static SpvIo clip_var(SpvGen *G, u32 storage, Field *fd) {
    Types *t = G->t;
    u32 count = type_kind(t, fd->type) == TY_VECTOR ? (u32)type_get(t, fd->type)->count : 1;
    u32 arr = spv_id(G);
    SPV(G, &G->globals, SpvOpTypeArray, arr, vt(G, t->t_f32, 0), spv_const_u32(G, count));
    u32 id = io_var(G, storage, arr, fd->name);
    SPV(G, &G->annot, SpvOpDecorate, id, SpvDecBuiltIn, 3);   // ClipDistance
    spv_cap(G, SpvCapClipDistance);
    return (SpvIo){ id, vt(G, fd->type, 0), arr, count };
}

static void decorate_interp(SpvGen *G, u32 id, Field *fd) {
    if (fd->interp == FINTERP_FLAT) SPV(G, &G->annot, SpvOpDecorate, id, SpvDecFlat);
    if (fd->interp == FINTERP_NOPERSPECTIVE) SPV(G, &G->annot, SpvOpDecorate, id, SpvDecNoPerspective);
}

// The entry's Input and Output variables. Locations count the struct's fields
// in order, skipping @position, so a vertex stage's outputs meet its fragment
// stage's inputs. Returns whether a fragment stage writes depth.
static bool stage_interface(SpvGen *G, IrFunc *k) {
    Types *t = G->t;
    bool depth = false;
    G->output_type = k->ret;
    Symbol *os = G->c->syms[type_get(t, k->ret)->decl];
    if (os->field_count > 32) { spv_fail(G, 0, "stage outputs with more than 32 fields"); return false; }
    u32 loc = 0;
    for (u32 i = 0; i < os->field_count; i++) {
        Field *fd = &os->fields[i];
        if (fd->io == FIO_CLIP) {
            G->outputs[i] = clip_var(G, SpvStorageOutput, fd);
            continue;
        }
        u32 ty = vt(G, fd->type, 0);
        u32 id = io_var(G, SpvStorageOutput, ty, fd->name);
        if (fd->io == FIO_POSITION) SPV(G, &G->annot, SpvOpDecorate, id, SpvDecBuiltIn, 0);         // Position
        else if (fd->io == FIO_DEPTH) { SPV(G, &G->annot, SpvOpDecorate, id, SpvDecBuiltIn, 22); depth = true; }   // FragDepth
        else if (fd->io == FIO_TARGET) SPV(G, &G->annot, SpvOpDecorate, id, SpvDecLocation, (u32)fd->target);
        else {
            SPV(G, &G->annot, SpvOpDecorate, id, SpvDecLocation, loc++);
            decorate_interp(G, id, fd);
        }
        G->outputs[i] = (SpvIo){ id, ty, 0, 0 };
    }
    if (k->kind == FK_FRAGMENT) {
        G->input_param = k->param_count - 1;
        G->input_type = k->param_types[k->param_count - 1];
        Symbol *is = G->c->syms[type_get(t, G->input_type)->decl];
        if (is->field_count > 32) { spv_fail(G, 0, "stage inputs with more than 32 fields"); return false; }
        loc = 0;
        for (u32 i = 0; i < is->field_count; i++) {
            Field *fd = &is->fields[i];
            if (fd->io == FIO_POSITION) {            // the fragment's own position: FragCoord
                G->inputs[i] = (SpvIo){ builtin_var(G, BV_SPV_FRAG_COORD), builtin_type(G, BV_SPV_FRAG_COORD), 0, 0 };
                continue;
            }
            if (fd->io == FIO_CLIP) {                // the interpolated distances: ClipDistance
                G->inputs[i] = clip_var(G, SpvStorageInput, fd);
                continue;
            }
            u32 ty = vt(G, fd->type, 0);
            u32 id = io_var(G, SpvStorageInput, ty, fd->name);
            SPV(G, &G->annot, SpvOpDecorate, id, SpvDecLocation, loc++);
            decorate_interp(G, id, fd);
            G->inputs[i] = (SpvIo){ id, ty, 0, 0 };
        }
    }
    return depth;
}

// A fragment stage's inputs, as one value of its input struct.
static u32 load_inputs(SpvGen *G, u32 node) {
    Symbol *is = G->c->syms[type_get(G->t, G->input_type)->decl];
    u32 words[2 + 32] = { vt(G, G->input_type, node), spv_id(G) };
    for (u32 i = 0; i < is->field_count; i++) {
        SpvIo io = G->inputs[i];
        if (!io.array) {
            words[2 + i] = op1(G, SpvOpLoad, io.type, io.var);
            continue;
        }
        // @clip_distance: the array, as the field's f32 or vector
        u32 arr = op1(G, SpvOpLoad, io.array, io.var), f32t = vt(G, G->t->t_f32, 0);
        if (io.count == 1) {
            u32 x = spv_id(G);
            SPV(G, &G->code, SpvOpCompositeExtract, f32t, x, arr, 0);
            words[2 + i] = x;
            continue;
        }
        u32 parts[2 + 4] = { io.type, spv_id(G) };
        for (u32 k = 0; k < io.count; k++) {
            parts[2 + k] = spv_id(G);
            SPV(G, &G->code, SpvOpCompositeExtract, f32t, parts[2 + k], arr, k);
        }
        spv_emitv(G, &G->code, SpvOpCompositeConstruct, parts, 2 + io.count);
        words[2 + i] = parts[1];
    }
    spv_emitv(G, &G->code, SpvOpCompositeConstruct, words, 2 + is->field_count);
    return words[1];
}

// A stage's return: each field of the value to its Output variable.
static void store_outputs(SpvGen *G, u32 value) {
    Symbol *os = G->c->syms[type_get(G->t, G->output_type)->decl];
    for (u32 i = 0; i < os->field_count; i++) {
        SpvIo io = G->outputs[i];
        u32 x = spv_id(G);
        SPV(G, &G->code, SpvOpCompositeExtract, io.type, x, value, i);
        if (io.array) {
            // @clip_distance: the f32 or vector, as the variable's array
            u32 parts[2 + 4] = { io.array, spv_id(G) };
            u32 f32t = vt(G, G->t->t_f32, 0);
            for (u32 k = 0; k < io.count; k++) {
                if (io.count == 1) { parts[2] = x; break; }
                parts[2 + k] = spv_id(G);
                SPV(G, &G->code, SpvOpCompositeExtract, f32t, parts[2 + k], x, k);
            }
            spv_emitv(G, &G->code, SpvOpCompositeConstruct, parts, 2 + io.count);
            x = parts[1];
        }
        SPV(G, &G->code, SpvOpStore, io.var, x);
    }
}

static SpvBuiltinVar stage_builtin(u32 bv) {
    switch (bv) {
    case BV_VERTEX_ID:    return BV_SPV_VERTEX_INDEX;
    case BV_INSTANCE_ID:  return BV_SPV_INSTANCE_INDEX;
    case BV_DRAW_ID:      return BV_SPV_DRAW_INDEX;
    case BV_FRAG_COORD:   return BV_SPV_FRAG_COORD;
    case BV_FRONT_FACING: return BV_SPV_FRONT_FACING;
    default:              return BV_SPV_SAMPLE_ID;
    }
}

// Generates one IR instruction and returns its SPIR-V value (0 for none).
static u32 gen_inst(SpvGen *G, IrValue v, IrInst *in) {
    IrFunc *f = G->f;
    u32 node = in->node;
    bool has_value = in->type && in->type != G->t->t_void && in->op != IR_STORE && in->op != IR_SHARED_ADDR;
    u32 ty = has_value ? vt(G, in->type, node) : 0;
    if (has_value && !ty) return 0;
    switch ((IrOp)in->op) {
    case IR_NOP: case IR_BOUNDS: case IR_EXPECT: case IR_PHI: return 0;
    case IR_CONST:
        if (type_kind(G->t, in->type) == TY_BOOL) return spv_const_bool(G, f->consts[in->imm] != 0);
        return spv_const_of(G, in->type, f->consts[in->imm]);
    case IR_UNDEF: {
        if (!ty) return 0;   // what a void expression leaves (static_assert)
        u32 id = spv_id(G);
        SPV(G, &G->globals, SpvOpUndef, ty, id);
        return id;
    }
    case IR_PARAM: {
        if (G->stage == FK_FRAGMENT && in->imm == G->input_param) return load_inputs(G, node);
        u32 mty = mt(G, in->type, node);
        u32 p = op2(G, SpvOpAccessChain, spv_ptr(G, SpvStoragePushConstant, mty), G->push_var, spv_const_u32(G, in->imm));
        note_narrow_access(G, in->type, true);
        return from_mem(G, in->type, op1(G, SpvOpLoad, mty, p));
    }
    case IR_ENTRY_MASK:
        // (in a GPU copy, the lanes that run are the lanes on: a call's mask is the invocation running)
        // (so is an spmd fn's that is only called with every lane on)
        if (fk_entry(f->kind) || f->is_simt || !G->some_off[G->fi]) { G->known_true[v] = 1; return spv_const_bool(G, true); }
        return G->mask_param;
    case IR_LANE_ID:      if (stage_refuses(G, node, "lane_id")) return 0; return load_builtin(G, BV_SPV_LANE_ID);
    case IR_LANE_COUNT:   if (stage_refuses(G, node, "lane_count")) return 0; return spv_const_u32(G, G->lanes);
    case IR_STAGE_IN:     return load_builtin(G, stage_builtin(in->imm));
    case IR_DEMOTE: {
        // The lanes in the mask become helpers: they keep running for their
        // neighbors' derivatives, and write nothing.
        if (G->stage != FK_FRAGMENT) { spv_fail(G, node, "discard outside a fragment stage"); return 0; }
        spv_cap(G, 5379);                                   // DemoteToHelperInvocation
        if (!needs_guard(G, in->a)) { SPV0(G, &G->code, 5380); return 0; }   // OpDemoteToHelperInvocation
        u32 after;
        begin_guard(G, val(G, in->a), &after);
        SPV0(G, &G->code, 5380);
        end_guard(G, after);
        return 0;
    }
    case IR_GLOBAL_ID:    return load_builtin(G, BV_SPV_GLOBAL_ID);
    case IR_LOCAL_ID:     return load_builtin(G, BV_SPV_LOCAL_ID);
    case IR_GROUP_ID:     return load_builtin(G, BV_SPV_GROUP_ID);
    case IR_GROUP_COUNT:  return load_builtin(G, BV_SPV_GROUP_COUNT);
    case IR_SUBGROUP_ID:  return load_builtin(G, BV_SPV_SUBGROUP_ID);
    case IR_ADD: case IR_SUB: case IR_MUL: case IR_DIV: case IR_REM: case IR_AND: case IR_OR: case IR_XOR:
    case IR_SHL: case IR_SHR: case IR_SAT_ADD: case IR_SAT_SUB: case IR_SAT_MUL: {
        u32 a = val(G, in->a), b = val(G, in->b);
        if (is_float_t(G, in->type)) {
            if (type_kind(G->t, in->type) == TY_MATRIX) { spv_fail(G, node, "element-wise matrix arithmetic"); return 0; }
            u16 o = in->op == IR_ADD ? SpvOpFAdd : in->op == IR_SUB ? SpvOpFSub : in->op == IR_MUL ? SpvOpFMul
                  : in->op == IR_DIV ? SpvOpFDiv : SpvOpFRem;
            return op2(G, o, ty, a, b);
        }
        if (is_bool_t(G, in->type)) {
            u16 o = in->op == IR_AND ? SpvOpLogicalAnd : in->op == IR_OR ? SpvOpLogicalOr : SpvOpLogicalNotEqual;
            return op2(G, o, ty, a, b);
        }
        return int_binary(G, in, a, b);
    }
    case IR_EQ: case IR_NE: case IR_LT: case IR_LE: case IR_GT: case IR_GE:
        return compare(G, in, val(G, in->a), val(G, in->b));
    case IR_NEG:
        if (is_float_t(G, in->type)) {
            // An f32 times -1, where no denormal can show: AMD's compiler follows an OpFNegate with
            // a step that flushes them (an instruction the fused a * b - c * d would pay for its
            // sign, and a product no longer seen to be one the code has), and makes a -1 a sign alone.
            if (type_kind(G->t, in->type) == TY_MATRIX || type_get(G->t, scalar_of_t(G, in->type))->bits != 32) {
                return op1(G, SpvOpFNegate, ty, val(G, in->a));
            }
            if (f->insts[in->a].op == IR_CONST) return spv_const_of(G, in->type, (u32)f->consts[f->insts[in->a].imm] ^ 0x80000000u);
            if (G->raw_use[v] && !never_denormal(G, in->a, 0)) return op1(G, SpvOpFNegate, ty, val(G, in->a));
            return op2(G, SpvOpFMul, ty, val(G, in->a), spv_const_of(G, in->type, 0xBF800000u));
        }
        return normalize(G, in->type, op1(G, SpvOpSNegate, ty, val(G, in->a)));
    case IR_NOT:
        if (is_bool_t(G, in->type)) return op1(G, SpvOpLogicalNot, ty, val(G, in->a));
        return normalize(G, in->type, op1(G, SpvOpNot, ty, val(G, in->a)));
    case IR_MATMUL: {
        // Element (r, c) = sum over j of A(r, j) * B(j, c), from 0.0 in order of
        // j, every step rounded, as the interpreter does; the built-in products
        // may reorder or fuse.
        TypeId at = f->insts[in->a].type, bt = f->insts[in->b].type;
        const Type ta = *type_get(G->t, at), tb = *type_get(G->t, bt), tr = *type_get(G->t, in->type);
        u32 ety = vt(G, ta.elem, node);
        u32 a_rows = ta.kind == TY_MATRIX ? ta.bits : 1, a_cols = (u32)ta.count;
        u32 b_cols = tb.kind == TY_MATRIX ? (u32)tb.count : 1;
        u32 A = val(G, in->a), B = val(G, in->b);
        u32 results[16];
        for (u32 c = 0; c < b_cols; c++) {
            for (u32 r = 0; r < a_rows; r++) {
                u32 acc = spv_const_of(G, ta.elem, 0);
                for (u32 j = 0; j < a_cols; j++) {
                    u32 x = spv_id(G), y = spv_id(G);
                    if (ta.kind == TY_MATRIX) SPV(G, &G->code, SpvOpCompositeExtract, ety, x, A, j, r);
                    else SPV(G, &G->code, SpvOpCompositeExtract, ety, x, A, j);
                    if (tb.kind == TY_MATRIX) SPV(G, &G->code, SpvOpCompositeExtract, ety, y, B, c, j);
                    else SPV(G, &G->code, SpvOpCompositeExtract, ety, y, B, j);
                    acc = op2(G, SpvOpFAdd, ety, acc, op2(G, SpvOpFMul, ety, x, y));
                }
                results[c * a_rows + r] = acc;
            }
        }
        u32 id = spv_id(G);
        if (tr.kind == TY_VECTOR) {
            u32 words[18] = { ty, id };
            for (u32 i = 0; i < tr.count; i++) words[2 + i] = results[i];
            spv_emitv(G, &G->code, SpvOpCompositeConstruct, words, 2 + (u32)tr.count);
            return id;
        }
        u32 col_ty = vt(G, type_vector(G->t, tr.elem, tr.bits), node);
        u32 cols[4];
        for (u32 c = 0; c < tr.count; c++) {
            cols[c] = spv_id(G);
            u32 words[6] = { col_ty, cols[c] };
            for (u32 r = 0; r < tr.bits; r++) words[2 + r] = results[c * tr.bits + r];
            spv_emitv(G, &G->code, SpvOpCompositeConstruct, words, 2 + tr.bits);
        }
        u32 words[6] = { ty, id };
        for (u32 c = 0; c < tr.count; c++) words[2 + c] = cols[c];
        spv_emitv(G, &G->code, SpvOpCompositeConstruct, words, 2 + (u32)tr.count);
        return id;
    }
    case IR_CONVERT:
        return convert(G, f->insts[in->a].type, in->type, val(G, in->a), in->imm, node);
    case IR_BITCAST: {
        TypeId from = f->insts[in->a].type;
        u32 a = val(G, in->a);
        if (G->logical[in->a]) { spv_fail(G, node, "casting a group_shared address"); return 0; }
        TypeKind fk = type_kind(G->t, from), tk_ = type_kind(G->t, in->type);
        if (fk == TY_PTR && tk_ == TY_PTR) return a;
        bool index_like = fk == TY_TEXTURE || fk == TY_SAMPLER || tk_ == TY_TEXTURE || tk_ == TY_SAMPLER;
        if (index_like) return a;   // u32 <-> texture or sampler: the same index
        if (fk == TY_BOOL || tk_ == TY_BOOL) return convert(G, from, in->type, a, CONV_EXACT, node);
        if (vt(G, from, node) == ty) return normalize(G, in->type, a);   // same container: re-wrap the sign
        return normalize(G, in->type, op1(G, SpvOpBitcast, ty, a));
    }
    case IR_SPLAT: {
        const Type *tt = type_get(G->t, in->type);
        if (tt->kind == TY_MATRIX) { spv_fail(G, node, "splatting into a matrix"); return 0; }
        u32 a = val(G, in->a);
        u32 id = spv_id(G);
        u32 words[18] = { ty, id };
        for (u32 i = 0; i < tt->count; i++) words[2 + i] = a;
        spv_emitv(G, &G->code, SpvOpCompositeConstruct, words, 2 + (u32)tt->count);
        return id;
    }
    case IR_BITS_GET: case IR_BITS_SET: {
        bool get = in->op == IR_BITS_GET;
        TypeId bt = f->insts[in->a].type;
        IrValue offv = get ? in->b : in->c;
        TypeId ot = f->insts[offv].type;
        IntT bi = int_t(G, bt), oi = int_t(G, ot);
        u32 bty = vt(G, bt, node);
        u64 wmask = in->imm >= 64 ? ~0ull : (1ull << in->imm) - 1;
        u32 base = val(G, in->a);
        if (bi.sg) base = op2(G, SpvOpBitwiseAnd, bty, base, c_int(G, bt, bi.bits >= 64 ? ~0ull : (1ull << bi.bits) - 1));
        TypeId offt = type_int(G->t, bi.cbits, false);
        u32 off = val(G, offv);
        if (oi.cbits != bi.cbits) off = op1(G, SpvOpUConvert, vt(G, offt, node), off);
        else offt = ot;
        u32 big = op2(G, SpvOpUGreaterThanEqual, spv_bool(G), off, c_int(G, offt, bi.bits));
        u32 safe = op3(G, SpvOpSelect, vt(G, offt, node), big, c_int(G, offt, 0), off);
        if (get) {
            u32 r = op2(G, SpvOpBitwiseAnd, bty, op2(G, SpvOpShiftRightLogical, bty, base, safe), c_int(G, bt, wmask));
            r = op3(G, SpvOpSelect, bty, big, c_int(G, bt, 0), r);   // bits past the width read as 0
            if (int_t(G, in->type).cbits != bi.cbits) r = op1(G, SpvOpUConvert, ty, r);
            return r;
        }
        TypeId xt = f->insts[in->b].type;
        u32 x = val(G, in->b);
        if (int_t(G, xt).cbits != bi.cbits) x = op1(G, SpvOpUConvert, bty, x);
        x = op2(G, SpvOpBitwiseAnd, bty, x, c_int(G, bt, wmask));
        u32 m = op2(G, SpvOpShiftLeftLogical, bty, c_int(G, bt, wmask), safe);
        u32 cleared = op2(G, SpvOpBitwiseAnd, bty, val(G, in->a), op1(G, SpvOpNot, bty, m));
        u32 r = normalize(G, bt, op2(G, SpvOpBitwiseOr, bty, cleared, op2(G, SpvOpShiftLeftLogical, bty, x, safe)));
        return op3(G, SpvOpSelect, bty, big, val(G, in->a), r);
    }
    case IR_CONCAT: {
        u32 *items = ir_list_items(f, in->list);
        u32 n = ir_list_count(f, in->list);
        IntT ri = int_t(G, in->type);
        u32 r = c_int(G, in->type, 0);
        for (u32 i = 0; i < n; i++) {
            TypeId pt = f->insts[items[i]].type;
            IntT pi = int_t(G, pt);
            u32 x = val(G, items[i]);
            if (pi.sg) x = op2(G, SpvOpBitwiseAnd, vt(G, pt, node), x, c_int(G, pt, (1ull << pi.bits) - 1));
            if (pi.cbits != ri.cbits) x = op1(G, SpvOpUConvert, ty, x);
            r = op2(G, SpvOpBitwiseOr, ty, op2(G, SpvOpShiftLeftLogical, ty, r, spv_const_u32(G, pi.bits)), x);
        }
        return r;
    }
    case IR_EXTRACT: {
        bool mem = member_in_memory(G, f->insts[in->a].type);
        u32 id = spv_id(G);
        SPV(G, &G->code, SpvOpCompositeExtract, mem ? mt(G, in->type, node) : ty, id, val(G, in->a), in->imm);
        return mem ? from_mem(G, in->type, id) : id;
    }
    case IR_INSERT: {
        u32 x = val(G, in->b);
        if (member_in_memory(G, in->type)) x = to_mem(G, f->insts[in->b].type, x);
        u32 id = spv_id(G);
        SPV(G, &G->code, SpvOpCompositeInsert, ty, id, x, val(G, in->a), in->imm);
        return id;
    }
    case IR_EXTRACT_DYN: case IR_INSERT_DYN: {
        TypeId at = f->insts[in->a].type;
        if (type_kind(G->t, at) == TY_VECTOR) {
            if (in->op == IR_EXTRACT_DYN) return op2(G, SpvOpVectorExtractDynamic, ty, val(G, in->a), val(G, in->b));
            return op3(G, SpvOpVectorInsertDynamic, ty, val(G, in->a), val(G, in->c), val(G, in->b));
        }
        // An array value (or a matrix's columns): every member, chosen by the index with
        // selects. (Its bounds are checked before; an index out of range picks member 0.)
        const Type *aty = type_get(G->t, at);
        u32 n = (u32)aty->count;
        if (n > 64) { spv_fail(G, node, "indexing an array value of more than 64 members at run time"); return 0; }
        bool mem = member_in_memory(G, at);
        TypeId et = aty->kind == TY_MATRIX ? type_vector(G->t, aty->elem, aty->bits) : aty->elem;
        u32 ety = mem ? mt(G, et, node) : vt(G, et, node);
        if (!ety) return 0;
        u32 a = val(G, in->a), idx = val(G, in->b);
        TypeId it = f->insts[in->b].type;
        u32 bt = spv_bool(G);
        if (in->op == IR_EXTRACT_DYN) {
            u32 r = spv_id(G);
            SPV(G, &G->code, SpvOpCompositeExtract, ety, r, a, 0);
            for (u32 k = 1; k < n; k++) {
                u32 e = spv_id(G);
                SPV(G, &G->code, SpvOpCompositeExtract, ety, e, a, k);
                r = op3(G, SpvOpSelect, ety, op2(G, SpvOpIEqual, bt, idx, spv_const_of(G, it, k)), e, r);
            }
            return mem ? from_mem(G, et, r) : r;
        }
        u32 x = val(G, in->c);
        if (mem) x = to_mem(G, et, x);
        u32 words[2 + 64] = { ty, spv_id(G) };
        for (u32 k = 0; k < n; k++) {
            u32 e = spv_id(G);
            SPV(G, &G->code, SpvOpCompositeExtract, ety, e, a, k);
            words[2 + k] = op3(G, SpvOpSelect, ety, op2(G, SpvOpIEqual, bt, idx, spv_const_of(G, it, k)), x, e);
        }
        spv_emitv(G, &G->code, SpvOpCompositeConstruct, words, 2 + n);
        return words[1];
    }
    case IR_MAKE: {
        u32 *items = ir_list_items(f, in->list);
        u32 n = ir_list_count(f, in->list);
        if (n > 64) { spv_fail(G, node, "aggregates with more than 64 members"); return 0; }
        bool mem = member_in_memory(G, in->type);
        u32 id = spv_id(G);
        u32 words[70] = { ty, id };
        for (u32 i = 0; i < n; i++) {
            u32 x = val(G, items[i]);
            words[2 + i] = mem ? to_mem(G, f->insts[items[i]].type, x) : x;
        }
        spv_emitv(G, &G->code, SpvOpCompositeConstruct, words, 2 + n);
        return id;
    }
    case IR_SWIZZLE: {
        u32 count = in->imm & 15;
        u32 a = val(G, in->a);
        u32 id = spv_id(G);
        u32 words[8] = { ty, id, a, a };
        for (u32 i = 0; i < count; i++) words[4 + i] = (in->imm >> (4 + 2 * i)) & 3;
        spv_emitv(G, &G->code, SpvOpVectorShuffle, words, 4 + count);
        return id;
    }
    case IR_SELECT:
        return op3(G, SpvOpSelect, ty, val(G, in->a), val(G, in->b), val(G, in->c));
    case IR_SLICE_MAKE: {
        u32 id = spv_id(G);
        SPV(G, &G->code, SpvOpCompositeConstruct, ty, id, val(G, in->a), val(G, in->b));
        return id;
    }
    case IR_SLICE_PTR: case IR_SLICE_LEN: {
        u32 id = spv_id(G);
        SPV(G, &G->code, SpvOpCompositeExtract, spv_int(G, 64), id, val(G, in->a), in->op == IR_SLICE_LEN ? 1u : 0u);
        return id;
    }
    case IR_ELEM_ADDR: {
        TypeId it = f->insts[in->b].type;
        u32 idx = val(G, in->b);
        if (G->logical[in->a]) {
            TypeId elem = type_get(G->t, in->type)->elem;
            G->logical[v] = 1;
            return op2(G, SpvOpAccessChain, spv_ptr(G, SpvStorageWorkgroup, plain_type(G, elem, node)), val(G, in->a), idx);
        }
        u32 u64t = spv_int(G, 64);
        IntT ii = int_t(G, it);
        if (ii.cbits != 64) idx = op1(G, ii.sg ? SpvOpSConvert : SpvOpUConvert, u64t, idx);
        u64 es = type_size(G->c, type_get(G->t, in->type)->elem);
        return op2(G, SpvOpIAdd, u64t, val(G, in->a), op2(G, SpvOpIMul, u64t, idx, spv_const(G, u64t, es, 2)));
    }
    case IR_FIELD_ADDR: {
        if (G->logical[in->a]) { spv_fail(G, node, "fields of group_shared structs"); return 0; }
        u32 u64t = spv_int(G, 64);
        return op2(G, SpvOpIAdd, u64t, val(G, in->a), spv_const(G, u64t, in->imm, 2));
    }
    case IR_LOAD:  return gen_load(G, v, in);
    case IR_STORE: gen_store(G, in); return 0;
    case IR_ATOMIC: return gen_atomic(G, in);
    case IR_SHARED_ADDR:
        G->logical[v] = 1;
        return shared_var(G, in);
    case IR_ALLOCA:      spv_fail(G, node, "local arrays, or locals whose address is taken, in GPU code"); return 0;
    case IR_GLOBAL_ADDR: spv_fail(G, node, "module variables, or constants that are not numbers, in GPU code"); return 0;
    case IR_DATA_ADDR:   spv_fail(G, node, "string and array constants in GPU code"); return 0;
    case IR_MATH: return gen_math(G, in);
    case IR_ANY: case IR_ALL: case IR_NONE: {
        spv_cap(G, SpvCapGroupNonUniformVote);
        u32 a = val(G, in->a), m = mask_or_true(G, in->c);
        u32 bt = spv_bool(G);
        u32 pred = in->op == IR_ALL ? op2(G, SpvOpLogicalOr, bt, op1(G, SpvOpLogicalNot, bt, m), a)
                                    : op2(G, SpvOpLogicalAnd, bt, a, m);
        u32 id = spv_id(G);
        SPV(G, &G->code, in->op == IR_ALL ? SpvOpGroupNonUniformAll : SpvOpGroupNonUniformAny, bt, id,
            spv_const_u32(G, SpvScopeSubgroup), pred);
        return in->op == IR_NONE ? op1(G, SpvOpLogicalNot, bt, id) : id;
    }
    case IR_BALLOT:
        if (stage_refuses(G, node, "ballot")) return 0;
        return ballot_u64(G, op2(G, SpvOpLogicalAnd, spv_bool(G), val(G, in->a), mask_or_true(G, in->c)));
    case IR_REDUCE: {
        if (stage_refuses(G, node, "a reduction")) return 0;
        // A butterfly: after the step with distance s, every lane holds the
        // combination of its aligned block of 2s lanes, the lower half on the
        // left, which is the interpreter's tree.
        u32 x = op3(G, SpvOpSelect, ty, mask_or_true(G, in->c), val(G, in->a), identity(G, in->imm, in->type));
        for (u32 s = 1; s < G->lanes; s *= 2) {
            u32 other = shuffle(G, in->type, x, spv_const_u32(G, s), true);
            u32 lane = load_builtin(G, BV_SPV_LANE_ID);
            u32 upper = op2(G, SpvOpINotEqual, spv_bool(G),
                            op2(G, SpvOpBitwiseAnd, spv_int(G, 32), lane, spv_const_u32(G, s)), spv_const_u32(G, 0));
            u32 left = op3(G, SpvOpSelect, ty, upper, other, x), right = op3(G, SpvOpSelect, ty, upper, x, other);
            x = combine(G, in->imm, in->type, left, right);
        }
        return x;
    }
    case IR_PREFIX_ADD: {
        if (stage_refuses(G, node, "prefix_add")) return 0;
        u32 x = op3(G, SpvOpSelect, ty, mask_or_true(G, in->c), val(G, in->a), identity(G, RED_ADD, in->type));
        if (!is_float_t(G, in->type)) {
            spv_cap(G, SpvCapGroupNonUniformArithmetic);
            u32 id = spv_id(G);
            SPV(G, &G->code, SpvOpGroupNonUniformIAdd, ty, id, spv_const_u32(G, SpvScopeSubgroup), 2, x);   // ExclusiveScan
            return normalize(G, in->type, id);
        }
        // Floats: add lane by lane in lane order, like the interpreter.
        u32 lane = load_builtin(G, BV_SPV_LANE_ID);
        u32 acc = identity(G, RED_ADD, in->type);
        for (u32 k = 0; k + 1 < G->lanes; k++) {
            u32 from = shuffle(G, in->type, x, spv_const_u32(G, k), false);
            u32 sum = op2(G, SpvOpFAdd, ty, acc, from);
            acc = op3(G, SpvOpSelect, ty, op2(G, SpvOpUGreaterThan, spv_bool(G), lane, spv_const_u32(G, k)), sum, acc);
        }
        return acc;
    }
    case IR_BROADCAST_FIRST: {
        if (stage_refuses(G, node, "broadcast_first")) return 0;
        u32 b = ballot_raw(G, mask_or_true(G, in->c));
        u32 first = spv_id(G);
        SPV(G, &G->code, SpvOpGroupNonUniformBallotFindLSB, spv_int(G, 32), first, spv_const_u32(G, SpvScopeSubgroup), b);
        spv_cap(G, SpvCapGroupNonUniformVote);
        u32 any = spv_id(G);
        SPV(G, &G->code, SpvOpGroupNonUniformAny, spv_bool(G), any, spv_const_u32(G, SpvScopeSubgroup), mask_or_true(G, in->c));
        u32 lane = op3(G, SpvOpSelect, spv_int(G, 32), any, first, spv_const_u32(G, 0));
        return shuffle(G, in->type, val(G, in->a), lane, false);
    }
    case IR_EXTRACT_LANE: case IR_SHUFFLE: case IR_ROTATE: {
        if (stage_refuses(G, node, "a shuffle")) return 0;
        u32 idx = val(G, in->b);
        if (int_t(G, f->insts[in->b].type).cbits != 32) idx = op1(G, SpvOpUConvert, spv_int(G, 32), idx);
        if (in->op == IR_ROTATE) idx = op2(G, SpvOpIAdd, spv_int(G, 32), load_builtin(G, BV_SPV_LANE_ID), idx);
        idx = op2(G, SpvOpBitwiseAnd, spv_int(G, 32), idx, spv_const_u32(G, G->lanes - 1));
        return shuffle(G, in->type, val(G, in->a), idx, false);
    }
    case IR_ACTIVE_COUNT: case IR_FIRST_ACTIVE: {
        if (stage_refuses(G, node, "active_count or first_active")) return 0;
        u32 b = ballot_raw(G, mask_or_true(G, in->c));
        u32 id = spv_id(G);
        if (in->op == IR_ACTIVE_COUNT) {
            SPV(G, &G->code, SpvOpGroupNonUniformBallotBitCount, spv_int(G, 32), id, spv_const_u32(G, SpvScopeSubgroup), 0, b);
            return id;
        }
        SPV(G, &G->code, SpvOpGroupNonUniformBallotFindLSB, spv_int(G, 32), id, spv_const_u32(G, SpvScopeSubgroup), b);
        spv_cap(G, SpvCapGroupNonUniformVote);
        u32 any = spv_id(G);
        SPV(G, &G->code, SpvOpGroupNonUniformAny, spv_bool(G), any, spv_const_u32(G, SpvScopeSubgroup), mask_or_true(G, in->c));
        return op3(G, SpvOpSelect, spv_int(G, 32), any, id, spv_const_u32(G, G->lanes));
    }
    case IR_CALL: {
        IrFunc *g = G->m->fns[in->imm];
        if (fk_entry(g->kind)) { spv_fail(G, node, "calling a kernel or a stage"); return 0; }
        u32 *items = ir_list_items(f, in->list);
        u32 n = ir_list_count(f, in->list);
        u32 words[70] = { ty ? ty : spv_void(G), spv_id(G), fn_id_for(G, in->imm) };
        u32 nw = 3;
        for (u32 i = 0; i < n && nw < 68; i++) words[nw++] = val(G, items[i]);
        if (g->kind == FK_SPMD) words[nw++] = in->c ? val(G, in->c) : spv_const_bool(G, true);
        spv_emitv(G, &G->code, SpvOpFunctionCall, words, nw);
        return ty ? words[1] : 0;
    }
    case IR_BARRIER:
        SPV(G, &G->code, SpvOpControlBarrier, spv_const_u32(G, SpvScopeWorkgroup), spv_const_u32(G, SpvScopeWorkgroup),
            spv_const_u32(G, 0x8 | 0x100));   // AcquireRelease | WorkgroupMemory
        return 0;
    case IR_CALL_EXTERN: spv_fail(G, node, "extern functions in GPU code"); return 0;
    case IR_FN_ADDR: case IR_EXTERN_ADDR: case IR_CALL_PTR: case IR_CALL_C:
        spv_fail(G, node, "function values in GPU code");
        return 0;
    case IR_DISPATCH:    spv_fail(G, node, "cpu.dispatch in GPU code"); return 0;
    case IR_GPU_SPIRV:   spv_fail(G, node, "gpu.spirv in GPU code"); return 0;
    case IR_INTRINSIC: return builtin_traces(in->imm) ? gen_ray(G, v, in) : gen_texture(G, in);
    case IR_JUMP: case IR_BRANCH: case IR_RETURN: case IR_UNREACHABLE: case IR_COUNT:
        return 0;
    }
    return 0;
}

// ---------------------------------------------------------------------------
// Functions

// A phi of an aggregate is a phi per member and the aggregate made again from those: drivers
// keep a phi of a struct whole (AMD's did not split a struct a loop carries), which hides what
// each member is. The members are taken out at the end of each predecessor.
typedef struct SpvLeaves {
    u32 count;
    u32 type[64];                   // SPIR-V types of the phis
    bool byte[64];                  // a bool member, a byte in the aggregate: its phi is an integer
    u8  path[64][6], depth[64];     // member indices from the aggregate
} SpvLeaves;

// An aggregate's members: how many, and the i-th one's type. 0: not one that is split.
static u32 split_members(SpvGen *G, TypeId type, u32 i, TypeId *member) {
    const Type *ty = type_get(G->t, type);
    switch ((TypeKind)ty->kind) {
    case TY_STRUCT: case TY_RESOURCES: {
        Symbol *s = G->c->syms[ty->decl];
        if (member) *member = s->fields[i].type;
        return s->field_count;
    }
    case TY_TUPLE:
        if (member) *member = type_tuple_elem(G->t, type, i);
        return type_tuple_count(G->t, type);
    case TY_ARRAY:
        if (member) *member = ty->elem;
        return ty->count <= 64 ? (u32)ty->count : 0;
    default: return 0;
    }
}

static bool split_walk(SpvGen *G, TypeId type, u8 *path, u32 depth, SpvLeaves *out) {
    u32 n = split_members(G, type, 0, NULL);
    if (!n) {
        if (!depth || out->count == ARRAY_COUNT(out->type)) return false;
        bool byte = out->byte[out->count] = type_kind(G->t, type) == TY_BOOL;
        out->type[out->count] = byte ? spv_int(G, 32) : mt(G, type, 0);
        out->depth[out->count] = (u8)depth;
        memcpy(out->path[out->count++], path, depth);
        return true;
    }
    if (depth == ARRAY_COUNT(out->path[0])) return false;
    for (u32 i = 0; i < n; i++) {
        TypeId m;
        split_members(G, type, i, &m);
        path[depth] = (u8)i;
        if (!split_walk(G, m, path, depth + 1, out)) return false;
    }
    return true;
}

// Whether a phi of this type is split, and into what.
static bool split_leaves(SpvGen *G, TypeId type, SpvLeaves *out) {
    u8 path[8];
    out->count = 0;
    return split_members(G, type, 0, NULL) && split_walk(G, type, path, 0, out);
}

// The id of leaf l of a split phi's operand k is split_base + k * leaves + l: a predecessor
// after the phi (a loop's latch) defines it later.
static u32 split_base(SpvGen *G, IrValue phi, u32 preds, u32 leaves) {
    if (!G->split[phi]) {
        G->split[phi] = G->bound;
        G->bound += preds * leaves;
    }
    return G->split[phi];
}

// At the end of block b: the members of what it passes to its successors' split phis.
static void split_operands(SpvGen *G, u32 b) {
    IrFunc *f = G->f;
    u32 succ[2], ns = ir_successors(f, b, succ);
    if (ns == 2 && succ[0] == succ[1]) ns = 1;
    for (u32 s = 0; s < ns; s++) {
        IrBlock *bl = &f->blocks[succ[s]];
        for (u32 i = 0; i < bl->phi_count; i++) {
            IrInst *in = &f->insts[bl->insts[i]];
            SpvLeaves lv;
            if (!split_leaves(G, in->type, &lv)) continue;
            u32 *ops = ir_list_items(f, in->list);
            u32 base = split_base(G, bl->insts[i], bl->pred_count, lv.count);
            for (u32 k = 0; k < bl->pred_count; k++) {
                if (bl->preds[k] != b) continue;
                for (u32 l = 0; l < lv.count; l++) {
                    u32 id = base + k * lv.count + l;
                    u32 words[3 + 6] = { lv.byte[l] ? spv_int(G, 8) : lv.type[l], lv.byte[l] ? spv_id(G) : id, val(G, ops[k]) };
                    for (u32 d = 0; d < lv.depth[l]; d++) words[3 + d] = lv.path[l][d];
                    spv_emitv(G, &G->code, SpvOpCompositeExtract, words, 3 + lv.depth[l]);
                    if (lv.byte[l]) SPV(G, &G->code, SpvOpUConvert, lv.type[l], id, words[1]);
                }
            }
        }
    }
}

// The aggregate made of its leaves, in order from *leaf; `id` names it.
static void split_join(SpvGen *G, TypeId type, u32 id, u32 *leaf) {
    u32 n = split_members(G, type, 0, NULL);
    u32 words[2 + 64] = { mt(G, type, 0), id };
    for (u32 i = 0; i < n; i++) {
        TypeId m;
        split_members(G, type, i, &m);
        if (split_members(G, m, 0, NULL)) split_join(G, m, words[2 + i] = spv_id(G), leaf);
        else if (type_kind(G->t, m) == TY_BOOL) words[2 + i] = op1(G, SpvOpUConvert, spv_int(G, 8), (*leaf)++);
        else words[2 + i] = (*leaf)++;
    }
    spv_emitv(G, &G->code, SpvOpCompositeConstruct, words, 2 + n);
}

// Emits a phi; operand k's id is ids + k * stride, or val() of the IR operand when ids is 0.
static void gen_phi(SpvGen *G, IrBlock *bl, u8 *reach, u32 *ops, u32 ty, u32 id, u32 ids, u32 stride) {
    u32 words[2 + 2 * 64];
    u32 nw = 0;
    words[nw++] = ty;
    words[nw++] = id;
    u32 start = G->code.n + 1;   // where words[0] will land
    for (u32 k = 0; k < bl->pred_count && nw + 2 <= ARRAY_COUNT(words); k++) {
        u32 p = bl->preds[k];
        if (!G->emitted[p]) continue;
        u32 value;
        if (reach[p]) {
            value = ids ? ids + k * stride : val(G, ops[k]);
        } else {
            value = spv_id(G);
            SPV(G, &G->globals, SpvOpUndef, ty, value);
        }
        words[nw++] = value;
        if (G->patch_count == G->patch_cap) {
            u32 cap = G->patch_cap ? G->patch_cap * 2 : 1024;
            u32 *at = arena_array(G->arena, u32, cap), *block = arena_array(G->arena, u32, cap);
            if (G->patch_count) {
                memcpy(at, G->patch_at, sizeof(u32) * G->patch_count);
                memcpy(block, G->patch_block, sizeof(u32) * G->patch_count);
            }
            G->patch_at = at;
            G->patch_block = block;
            G->patch_cap = cap;
        }
        G->patch_at[G->patch_count] = start + nw;   // filled with the predecessor's last label
        G->patch_block[G->patch_count++] = p;
        words[nw++] = 0;
    }
    spv_emitv(G, &G->code, SpvOpPhi, words, nw);
}

static void gen_function(SpvGen *G, u32 fi) {
    IrFunc *f = G->m->fns[fi];
    if (G->simt && f->simt) f = f->simt;   // the kernel's GPU copy, and those of the functions it calls
    G->f = f;
    G->fi = fi;
    G->vid = arena_array(G->arena, u32, f->inst_count + 1);
    G->logical = arena_array(G->arena, u8, f->inst_count + 1);
    G->known_true = arena_array(G->arena, u8, f->inst_count + 1);
    G->defined = arena_array(G->arena, u8, f->inst_count + 1);
    G->raw_use = arena_array(G->arena, u8, f->inst_count + 1);
    find_raw_uses(G);
    G->split = arena_array(G->arena, u32, f->inst_count + 1);
    G->labels = arena_array(G->arena, u32, f->block_count + 1);
    G->last_labels = arena_array(G->arena, u32, f->block_count + 1);
    G->emitted = arena_array(G->arena, u8, f->block_count + 1);
    G->patch_count = 0;
    bool kernel = fk_entry(f->kind);     // an entry point: no parameters, returns nothing
    if (!f->built || f->broken) { spv_fail(G, 0, "function '%.*s' has no IR", (int)f->name.len, f->name.ptr); return; }

    u32 ret = (kernel || !f->ret || f->ret == G->t->t_void) ? spv_void(G) : vt(G, f->ret, 0);
    u32 params[64], np = 0;
    if (!kernel) {
        for (u32 i = 0; i < f->param_count && np < 63; i++) params[np++] = vt(G, f->param_types[i], 0);
        if (f->kind == FK_SPMD) params[np++] = spv_bool(G);
    }
    if (G->failed) return;
    u32 fty = spv_fn_type(G, ret, params, np);
    u32 fid = fn_id_for(G, fi);
    SPV(G, &G->code, SpvOpFunction, ret, fid, 0, fty);
    spv_name(G, fid, f->name);
    u32 param_ids[64];
    for (u32 i = 0; i < np; i++) {
        param_ids[i] = spv_id(G);
        SPV(G, &G->code, SpvOpFunctionParameter, params[i], param_ids[i]);
    }
    G->mask_param = f->kind == FK_SPMD ? param_ids[np - 1] : 0;

    // The blocks: those reachable, plus the merge and continue targets they
    // name, which structured control flow needs even when nothing reaches them.
    u8 *reach = arena_array(G->arena, u8, f->block_count + 1);
    u32 *order = arena_array(G->arena, u32, f->block_count + 1);
    u32 norder = ir_block_order(f, reach, order);
    u32 *loop_of = arena_array(G->arena, u32, f->block_count + 1);
    for (u32 b = 0; b < f->block_count; b++) {
        if (!reach[b]) continue;
        G->emitted[b] = 1;
        IrBlock *bl = &f->blocks[b];
        if (bl->merge) G->emitted[bl->merge - 1] = 1;
        if (bl->cont) { G->emitted[bl->cont - 1] = 1; loop_of[bl->cont - 1] = b + 1; }
    }
    for (u32 b = 0; b < f->block_count; b++) if (G->emitted[b]) G->labels[b] = spv_id(G);

    // Reachable blocks in reverse postorder, then the merge and continue
    // targets nothing reaches.
    for (u32 b = 0; b < f->block_count; b++) if (G->emitted[b] && !reach[b]) order[norder++] = b;
    for (u32 oi = 0; oi < norder && !G->failed; oi++) {
        u32 b = order[oi];
        IrBlock *bl = &f->blocks[b];
        SPV(G, &G->code, SpvOpLabel, G->labels[b]);
        G->cur_label = G->labels[b];
        // The function's variables: its ray queries.
        for (u32 q = 1; !oi && q < f->inst_count; q++) {
            IrInst *qi = &f->insts[q];
            if (qi->op != IR_INTRINSIC || qi->imm != B_GPU_RAY_QUERY || qi->removed || !reach[qi->block]) continue;
            SPV(G, &G->code, SpvOpVariable, spv_ptr(G, SpvStorageFunction, vt(G, qi->type, qi->node)), val(G, q), SpvStorageFunction);
        }
        if (!reach[b]) {
            // Nothing reaches it: a continue target still branches back to
            // its header; a merge block is unreachable.
            if (loop_of[b]) SPV(G, &G->code, SpvOpBranch, G->labels[loop_of[b] - 1]);
            else SPV0(G, &G->code, SpvOpUnreachable);
            G->last_labels[b] = G->cur_label;
            continue;
        }
        u32 *joined = NULL;     // per phi: the first of its members' phis, when it is split
        for (u32 i = 0; i < bl->phi_count; i++) {
            IrValue v = bl->insts[i];
            IrInst *in = &f->insts[v];
            u32 ty = vt(G, in->type, in->node);
            u32 *ops = ir_list_items(f, in->list);
            G->defined[v] = 1;
            SpvLeaves lv;
            if (!split_leaves(G, in->type, &lv)) {
                gen_phi(G, bl, reach, ops, ty, val(G, v), 0, 0);
                continue;
            }
            u32 base = split_base(G, v, bl->pred_count, lv.count);
            if (!joined) joined = arena_array(G->arena, u32, bl->phi_count);
            joined[i] = G->bound;
            G->bound += lv.count;
            for (u32 l = 0; l < lv.count; l++) gen_phi(G, bl, reach, ops, lv.type[l], joined[i] + l, base + l, lv.count);
        }
        for (u32 i = 0; joined && i < bl->phi_count; i++) {
            u32 leaf = joined[i];
            if (leaf) split_join(G, f->insts[bl->insts[i]].type, val(G, bl->insts[i]), &leaf);
        }
        for (u32 i = bl->phi_count; i < bl->count && !G->failed; i++) {
            IrValue v = bl->insts[i];
            IrInst *in = &f->insts[v];
            if (in->op == IR_JUMP || in->op == IR_BRANCH) split_operands(G, b);
            switch (in->op) {
            case IR_JUMP:
                if (bl->construct == CONSTRUCT_LOOP) {
                    SPV(G, &G->code, SpvOpLoopMerge, G->labels[bl->merge - 1], G->labels[bl->cont - 1], 0);
                }
                SPV(G, &G->code, SpvOpBranch, G->labels[in->imm]);
                break;
            case IR_BRANCH:
                if (bl->construct == CONSTRUCT_LOOP) {
                    SPV(G, &G->code, SpvOpLoopMerge, G->labels[bl->merge - 1], G->labels[bl->cont - 1], 0);
                } else if (bl->construct == CONSTRUCT_SELECTION) {
                    SPV(G, &G->code, SpvOpSelectionMerge, G->labels[bl->merge - 1], 0);
                }
                SPV(G, &G->code, SpvOpBranchConditional, val(G, in->a), G->labels[in->imm], G->labels[in->imm2]);
                break;
            case IR_RETURN:
                if (in->a && !kernel) SPV(G, &G->code, SpvOpReturnValue, val(G, in->a));
                else {
                    if (in->a && fk_stage(f->kind)) store_outputs(G, val(G, in->a));
                    SPV0(G, &G->code, SpvOpReturn);
                }
                break;
            case IR_UNREACHABLE:
                SPV0(G, &G->code, SpvOpUnreachable);
                break;
            default: {
                u32 r;
                if (in->op == IR_PARAM && !kernel) r = param_ids[in->imm];
                else r = gen_inst(G, v, in);
                if (r && in->op != IR_STORE) define(G, v, r, vt(G, in->type, in->node));
            } break;
            }
        }
        G->last_labels[b] = G->cur_label;
    }
    // An id nothing defines makes a module drivers crash on: refuse it here.
    for (IrValue v = 1; v < f->inst_count && !G->failed; v++) {
        if (G->vid[v] && !G->defined[v]) {
            spv_fail(G, f->insts[v].node, "a value of '%.*s' is used but never defined (%s %%%u; a compiler bug)",
                     (int)f->name.len, f->name.ptr, ir_op_names[f->insts[v].op], v);
        }
    }
    for (u32 i = 0; i < G->patch_count; i++) G->code.w[G->patch_at[i]] = G->last_labels[G->patch_block[i]];
    SPV0(G, &G->code, SpvOpFunctionEnd);
}

// ---------------------------------------------------------------------------
// Modules

typedef struct SpvParam {
    Str    name;
    TypeId type;
    u32    offset, size;
} SpvParam;

typedef struct SpvResult {
    u32     *words;
    u32      count;
    SpvParam params[32];
    u32      param_count;
    u32      push_size;
} SpvResult;

// Marks the spmd fns that `fi` leads to and calls with a mask that may leave lanes off, and the
// uniform arguments those lanes may not have, or that are pointers not known to be valid. The other functions need no guards: drivers do not
// find that out where a mask goes through a ballot. Marks are only added; true when any was.
static bool find_masked_calls(SpvGen *G, u32 fi, u8 *seen) {
    IrFunc *f = G->m->fns[fi];
    if (seen[fi]) return false;
    seen[fi] = 1;
    if (G->simt && f->simt) f = f->simt;
    bool added = false;
    for (u32 v = 1; v < f->inst_count; v++) {
        IrInst *in = &f->insts[v];
        if (in->op != IR_CALL) continue;
        u32 g = (u32)in->imm;
        if (G->m->fns[g]->kind == FK_SPMD && !G->some_off[g] && !mask_is_full(G, f, fi, in->c)) added = G->some_off[g] = 1;
        u32 *items = ir_list_items(f, in->list), n = ir_list_count(f, in->list);
        for (u32 i = 0; i < n && i < 64; i++) {
            u64 bit = (u64)1 << i;
            if (!(G->unsure_params[g] & bit) && value_unsure(G, f, fi, items[i], 0)) { G->unsure_params[g] |= bit; added = true; }
            if (G->unread_params[g] & bit) continue;
            TypeId pt = f->insts[items[i]].type;
            u64 size = 0, align;
            if (type_kind(G->t, pt) == TY_PTR && type_get(G->t, pt)->elem != G->t->t_void) type_layout(G->c, type_get(G->t, pt)->elem, &size, &align);
            if (!size || !address_valid(G, f, fi, items[i], size, v)) { G->unread_params[g] |= bit; added = true; }
        }
        if (find_masked_calls(G, g, seen)) added = true;
    }
    return added;
}

// Generates a module holding one kernel or stage and the spmd fns it calls.
static bool spirv_kernel(Checker *c, IrModule *m, u32 kernel_fi, u32 lanes, SpvResult *out) {
    SpvGen *G = arena_item(c->arena, SpvGen);
    G->c = c;
    G->m = m;
    G->t = &c->types;
    G->arena = c->arena;
    G->lanes = lanes;
    G->bound = 1;
    G->fn_ids = arena_array(c->arena, u32, m->fn_count + 1);
    IrFunc *k = m->fns[kernel_fi];
    Symbol *ks = c->syms[k->sym];
    memset(out, 0, sizeof *out);
    G->kernel_fi = kernel_fi;
    bool votes = false;
    if (!getenv("LANE_GPU_MASKED") && simt_use(&c->types, m, kernel_fi, &votes)) { G->simt = k->simt; G->reconverge = votes; }
    G->some_off = arena_array(c->arena, u8, m->fn_count + 1);
    G->unsure_params = arena_array(c->arena, u64, m->fn_count + 1);
    G->unread_params = arena_array(c->arena, u64, m->fn_count + 1);
    G->first_reads = arena_array(c->arena, u32 *, m->fn_count + 1);
    G->deciding = arena_array(c->arena, u8 *, m->fn_count + 1);
    u8 *seen_calls = arena_array(c->arena, u8, m->fn_count + 1);
    while (find_masked_calls(G, kernel_fi, seen_calls)) memset(seen_calls, 0, m->fn_count + 1);
    SavedCtx saved = ctx_enter(c, k->module, k->unit);
    G->f = k;
    G->stage = k->kind;
    bool stage = fk_stage(k->kind);

    // A gang is a run of consecutive x positions, so the workgroup's x size
    // must be whole gangs (Vulkan requires it for full subgroups too).
    if (!stage && k->group[0] % lanes) {
        Unit *u = &c->modules[k->module]->units[k->unit];
        u32 tok = u->ast.token[ks->node];
        diag_emit(c->diags, DIAG_ERROR, 602, u->file, u->toks.offset[tok], u->toks.length[tok],
                  "kernel '%.*s' has a workgroup %u wide, which is not a whole number of gangs of %u lanes; make the "
                  "first group(...) size a multiple of the GPU lane count", (int)k->name.len, k->name.ptr, k->group[0], lanes);
        ctx_leave(c, saved);
        return false;
    }
    G->glsl = spv_id(G);
    spv_string_op(G, &G->imports, SpvOpExtInstImport, &G->glsl, 1, "GLSL.std.450", 12, NULL, 0);

    // Kernel parameters: one push-constant block in scalar layout, the CPU's.
    // (A fragment stage's last parameter is its inputs, not a push constant.)
    u32 pushed = k->param_count - (k->kind == FK_FRAGMENT && k->param_count ? 1 : 0);
    u32 members[32];
    u32 off = 0;
    for (u32 i = 0; i < pushed && i < 32; i++) {
        u64 size, align;
        type_layout(c, k->param_types[i], &size, &align);
        off = (u32)((off + align - 1) & ~(align - 1));
        members[i] = mt(G, k->param_types[i], ks->node);
        out->params[i] = (SpvParam){ ks->sig.params[i].name, k->param_types[i], off, (u32)size };
        off += (u32)size;
    }
    out->param_count = pushed;
    out->push_size = off;
    if (!G->failed && pushed) {
        G->push_struct = spv_id(G);
        u32 words[34] = { G->push_struct };
        memcpy(&words[1], members, sizeof(u32) * pushed);
        spv_emitv(G, &G->globals, SpvOpTypeStruct, words, 1 + pushed);
        SPV(G, &G->annot, SpvOpDecorate, G->push_struct, SpvDecBlock);
        for (u32 i = 0; i < pushed; i++) {
            SPV(G, &G->annot, SpvOpMemberDecorate, G->push_struct, i, SpvDecOffset, out->params[i].offset);
            u32 pre[2] = { G->push_struct, i };
            spv_string_op(G, &G->names, SpvOpMemberName, pre, 2, out->params[i].name.ptr, (u32)out->params[i].name.len, NULL, 0);
        }
        G->push_var = spv_id(G);
        SPV(G, &G->globals, SpvOpVariable, spv_ptr(G, SpvStoragePushConstant, G->push_struct), G->push_var,
            SpvStoragePushConstant);
        G->interface[G->interface_count++] = G->push_var;
    }

    bool depth = stage && !G->failed ? stage_interface(G, k) : false;
    u32 entry = fn_id_for(G, kernel_fi);
    for (u32 q = 0; q < G->queue_count && !G->failed; q++) {
        IrFunc *f = m->fns[G->queue[q]];
        SavedCtx inner = ctx_enter(c, f->module, f->unit);
        gen_function(G, G->queue[q]);
        ctx_leave(c, inner);
    }
    ctx_leave(c, saved);
    if (G->failed) return false;

    // The header, now that every capability and variable is known.
    spv_cap(G, SpvCapShader);
    spv_cap(G, SpvCapPhysicalStorageBufferAddresses);
    spv_cap(G, SpvCapInt64);
    if (G->uses_f32) spv_cap(G, SpvCapDenormFlushToZero);
    for (u32 i = 0; i < G->cap_count; i++) SPV(G, &G->caps, SpvOpCapability, G->cap_list[i]);
    if (G->ray_queries) spv_string_op(G, &G->caps, 10, NULL, 0, "SPV_KHR_ray_query", 17, NULL, 0);   // OpExtension
    if (G->reconverge) spv_string_op(G, &G->caps, 10, NULL, 0, "SPV_KHR_maximal_reconvergence", 29, NULL, 0);   // OpExtension
    SPV(G, &G->header, SpvOpMemoryModel, 5348, 1);   // PhysicalStorageBuffer64, GLSL450
    u32 model = k->kind == FK_VERTEX ? 0 : k->kind == FK_FRAGMENT ? 4 : 5;   // Vertex, Fragment, GLCompute
    u32 pre[2] = { model, entry };
    spv_string_op(G, &G->header, SpvOpEntryPoint, pre, 2, k->name.ptr, (u32)k->name.len, G->interface, G->interface_count);
    if (!stage) SPV(G, &G->header, SpvOpExecutionMode, entry, 17, k->group[0], k->group[1], k->group[2]);   // LocalSize
    if (k->kind == FK_FRAGMENT) SPV(G, &G->header, SpvOpExecutionMode, entry, 7);         // OriginUpperLeft
    if (depth) SPV(G, &G->header, SpvOpExecutionMode, entry, 12);                         // DepthReplacing
    if (G->uses_f32) SPV(G, &G->header, SpvOpExecutionMode, entry, 4460, 32);   // DenormFlushToZero
    if (G->reconverge) SPV(G, &G->header, SpvOpExecutionMode, entry, 6023);     // MaximallyReconvergesKHR

    SpvBuf all = {0};
    u32 head[5] = { 0x07230203, 0x00010600, 0, G->bound, 0 };   // SPIR-V 1.6, as Vulkan 1.3 accepts
    for (u32 i = 0; i < 5; i++) spv_word(G, &all, head[i]);
    SpvBuf *sections[] = { &G->caps, &G->imports, &G->header, &G->names, &G->annot, &G->globals, &G->code };
    for (u32 s = 0; s < ARRAY_COUNT(sections); s++) {
        for (u32 i = 0; i < sections[s]->n; i++) spv_word(G, &all, sections[s]->w[i]);
    }
    out->words = all.w;
    out->count = all.n;
    return true;
}

// gpu.spirv: a kernel's SPIR-V at `lanes` lanes, made once and kept with it.
static bool kernel_spirv(Checker *c, IrModule *m, u32 kernel_fi, u32 lanes) {
    IrFunc *k = m->fns[kernel_fi];
    if (k->spv_words && k->spv_lanes == lanes) return true;
    SpvResult r;
    if (!spirv_kernel(c, m, kernel_fi, lanes, &r)) return false;
    k->spv_words = r.words;
    k->spv_count = r.count;
    k->spv_lanes = lanes;
    return true;
}
