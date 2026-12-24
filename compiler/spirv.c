// spirv.c: the SPIR-V backend. Each kernel becomes a Vulkan compute shader.
//
// Mapping:
// - One lane is one invocation and a gang is one subgroup. The subgroup size
//   is fixed when the pipeline is created (Vulkan 1.3 subgroupSizeControl),
//   and the workgroup must be a whole number of gangs.
// - Kernel parameters arrive in push constants, in scalar block layout: the
//   same layout the CPU uses. Slices are { u64 address, u64 length } and
//   pointers are u64 device addresses, accessed through PhysicalStorageBuffer
//   pointers.
// - A varying `if` is straight-line code under masks in the IR, so every
//   invocation stays active. Only a masked load or store becomes a branch.
// - Cross-lane operations are subgroup operations. Reductions use a butterfly
//   of shuffles, which computes the interpreter's exact tree order in every lane.
// - Integers whose width is not 8/16/32/64 live in the next container width
//   and are wrapped after each operation. Division by zero, oversized shifts
//   and float-to-int conversions are guarded, so nothing is undefined.
// - Float arithmetic is decorated NoContraction, and f32 denormals flush to zero.

enum {
    SpvOpUndef = 1, SpvOpName = 5, SpvOpMemberName = 6, SpvOpExtInstImport = 11, SpvOpExtInst = 12,
    SpvOpMemoryModel = 14, SpvOpEntryPoint = 15, SpvOpExecutionMode = 16, SpvOpCapability = 17,
    SpvOpTypeVoid = 19, SpvOpTypeBool = 20, SpvOpTypeInt = 21, SpvOpTypeFloat = 22, SpvOpTypeVector = 23,
    SpvOpTypeMatrix = 24, SpvOpTypeArray = 28, SpvOpTypeStruct = 30, SpvOpTypePointer = 32,
    SpvOpTypeFunction = 33, SpvOpConstantTrue = 41, SpvOpConstantFalse = 42, SpvOpConstant = 43,
    SpvOpConstantComposite = 44, SpvOpFunction = 54, SpvOpFunctionParameter = 55, SpvOpFunctionEnd = 56,
    SpvOpFunctionCall = 57, SpvOpVariable = 59, SpvOpLoad = 61, SpvOpStore = 62, SpvOpAccessChain = 65,
    SpvOpDecorate = 71, SpvOpMemberDecorate = 72, SpvOpVectorExtractDynamic = 77, SpvOpVectorInsertDynamic = 78,
    SpvOpVectorShuffle = 79, SpvOpCompositeConstruct = 80, SpvOpCompositeExtract = 81, SpvOpCompositeInsert = 82,
    SpvOpCopyObject = 83, SpvOpConvertFToU = 109, SpvOpConvertFToS = 110, SpvOpConvertSToF = 111,
    SpvOpConvertUToF = 112, SpvOpUConvert = 113, SpvOpSConvert = 114, SpvOpFConvert = 115,
    SpvOpConvertUToPtr = 120, SpvOpBitcast = 124, SpvOpSNegate = 126, SpvOpFNegate = 127, SpvOpIAdd = 128,
    SpvOpFAdd = 129, SpvOpISub = 130, SpvOpFSub = 131, SpvOpIMul = 132, SpvOpFMul = 133, SpvOpUDiv = 134,
    SpvOpSDiv = 135, SpvOpFDiv = 136, SpvOpUMod = 137, SpvOpSRem = 138, SpvOpFRem = 140,
    SpvOpVectorTimesMatrix = 144, SpvOpMatrixTimesVector = 145, SpvOpMatrixTimesMatrix = 146, SpvOpDot = 148,
    SpvOpIsNan = 156, SpvOpLogicalEqual = 164, SpvOpLogicalNotEqual = 165, SpvOpLogicalOr = 166,
    SpvOpLogicalAnd = 167, SpvOpLogicalNot = 168, SpvOpSelect = 169, SpvOpIEqual = 170, SpvOpINotEqual = 171,
    SpvOpUGreaterThan = 172, SpvOpSGreaterThan = 173, SpvOpUGreaterThanEqual = 174, SpvOpSGreaterThanEqual = 175,
    SpvOpULessThan = 176, SpvOpSLessThan = 177, SpvOpULessThanEqual = 178, SpvOpSLessThanEqual = 179,
    SpvOpFOrdEqual = 180, SpvOpFUnordNotEqual = 183, SpvOpFOrdLessThan = 184, SpvOpFOrdGreaterThan = 186,
    SpvOpFOrdLessThanEqual = 188, SpvOpFOrdGreaterThanEqual = 190, SpvOpShiftRightLogical = 194,
    SpvOpShiftRightArithmetic = 195, SpvOpShiftLeftLogical = 196, SpvOpBitwiseOr = 197, SpvOpBitwiseXor = 198,
    SpvOpBitwiseAnd = 199, SpvOpNot = 200, SpvOpBitReverse = 204, SpvOpBitCount = 205,
    SpvOpControlBarrier = 224, SpvOpPhi = 245, SpvOpLoopMerge = 246, SpvOpSelectionMerge = 247,
    SpvOpLabel = 248, SpvOpBranch = 249, SpvOpBranchConditional = 250, SpvOpReturn = 253,
    SpvOpReturnValue = 254, SpvOpUnreachable = 255, SpvOpGroupNonUniformAll = 334,
    SpvOpGroupNonUniformAny = 335, SpvOpGroupNonUniformBallot = 339, SpvOpGroupNonUniformBallotBitCount = 342,
    SpvOpGroupNonUniformBallotFindLSB = 343, SpvOpGroupNonUniformShuffle = 345,
    SpvOpGroupNonUniformShuffleXor = 346, SpvOpGroupNonUniformIAdd = 349,
};

enum {
    SpvCapShader = 1, SpvCapClipDistance = 32, SpvCapFloat16 = 9, SpvCapFloat64 = 10, SpvCapInt64 = 11, SpvCapInt16 = 22, SpvCapInt8 = 39,
    SpvCapGroupNonUniform = 61, SpvCapGroupNonUniformVote = 62, SpvCapGroupNonUniformArithmetic = 63,
    SpvCapGroupNonUniformBallot = 64, SpvCapGroupNonUniformShuffle = 65, SpvCapStorageBuffer16BitAccess = 4433,
    SpvCapStoragePushConstant16 = 4435, SpvCapStorageBuffer8BitAccess = 4448, SpvCapStoragePushConstant8 = 4450,
    SpvCapDenormFlushToZero = 4465, SpvCapPhysicalStorageBufferAddresses = 5347,
};

enum { SpvStorageInput = 1, SpvStorageWorkgroup = 4, SpvStorageFunction = 7, SpvStoragePushConstant = 9, SpvStoragePhysical = 5349 };
enum { SpvDecBlock = 2, SpvDecArrayStride = 6, SpvDecBuiltIn = 11, SpvDecOffset = 35, SpvDecNoContraction = 42 };
enum { SpvScopeWorkgroup = 2, SpvScopeSubgroup = 3 };
enum {
    GLSL_RoundEven = 2, GLSL_FAbs = 4, GLSL_SAbs = 5, GLSL_Floor = 8, GLSL_Ceil = 9, GLSL_Sin = 13, GLSL_Cos = 14,
    GLSL_Pow = 26, GLSL_Exp = 27, GLSL_Log = 28, GLSL_Sqrt = 31, GLSL_FMin = 37, GLSL_UMin = 38, GLSL_SMin = 39,
    GLSL_FMax = 40, GLSL_UMax = 41, GLSL_SMax = 42, GLSL_FClamp = 43, GLSL_UClamp = 44, GLSL_SClamp = 45,
    GLSL_Fma = 50, GLSL_Length = 66, GLSL_Cross = 68, GLSL_Normalize = 69, GLSL_FindILsb = 73, GLSL_FindUMsb = 75,
};

typedef struct SpvBuf {
    u32 *w;
    u32  n, cap;
} SpvBuf;

typedef enum { BV_SPV_GLOBAL_ID, BV_SPV_LOCAL_ID, BV_SPV_GROUP_ID, BV_SPV_GROUP_COUNT, BV_SPV_SUBGROUP_ID,
               BV_SPV_LANE_ID, BV_SPV_VERTEX_INDEX, BV_SPV_INSTANCE_INDEX, BV_SPV_DRAW_INDEX, BV_SPV_FRAG_COORD,
               BV_SPV_FRONT_FACING, BV_SPV_SAMPLE_ID, BV_SPV_COUNT } SpvBuiltinVar;

// A stage's interface: Input and Output variables, one per struct field.
typedef struct SpvIo {
    u32 var;          // the variable (0: none)
    u32 type;         // its value type
    u32 array;        // @clip_distance: the variable's f32 array type (the value is a vector or f32)
    u32 count;        // @clip_distance: its length
} SpvIo;

typedef struct SpvGen {
    IrFunc   *simt;      // the kernel's GPU copy, when it is used (spirv_gen.c, simt_ok)
    u32       pa_key[32], pa_ptr[32], pa_n;   // pointers to runtime arrays of a memory type and stride (elem_ptr)
    u32       kernel_fi;
    bool      reconverge;   // the GPU copy makes votes: ask for maximal reconvergence
    Checker  *c;
    IrModule *m;
    Types    *t;
    Arena    *arena;
    u32       lanes;
    u32       bound;
    u32       slice_type;   // every slice's (address, length): []T passes as []const T unchanged
    SpvBuf    caps, imports, header, annot, names, globals, code;
    u32       cap_list[32], cap_count;
    u32      *vtypes, *mtypes, *ptypes;   // per Lane type: register, memory and plain (workgroup) types
    u32       type_cap;
    u32       t_void, t_bool, t_ints[4], t_floats[3];
    u32       ptr_keys[256][3], ptr_count;   // (storage, pointee, id)
    u64      *const_keys;
    u32      *const_vals, const_cap, const_count;
    u32       glsl;
    u32       builtins[BV_SPV_COUNT];
    u32       interface[64], interface_count;
    u8        stage;                  // the entry's FK_* (FK_KERNEL, FK_VERTEX, FK_FRAGMENT)
    u32       input_param;            // fragment: the IR_PARAM index of the inputs
    TypeId    input_type, output_type;
    SpvIo     inputs[32], outputs[32];   // per field of input_type / output_type
    u32       push_var, push_struct;
    u32       shared_offsets[32], shared_vars[32], shared_count;
    u32       tex_keys[32], tex_images[32], tex_vars[32], tex_count;   // descriptor arrays, by (binding, dim, kind, comps)
    u32       sampler_var, sampler_type, t_sint32;
    u32       sampled_image_types[32];   // OpTypeSampledImage per tex_images entry
    u32      *fn_ids;        // per IR function: SPIR-V function id (0 = not generated)
    u8       *some_off;      // per IR function: a call to it may leave lanes off (find_masked_calls)
    u64      *unread_params; // per IR function: its uniform pointers not known to be valid at every call
    u32     **first_reads;   // per IR function: when_read's table
    u8      **deciding;      // per IR function: decides_branch's table
    u64      *unsure_params; // per IR function: its uniform parameters that lanes that are off may not have
    u32       queue[256], queue_count;
    bool      uses_f32;
    bool      ray_queries;   // SPV_KHR_ray_query
    u32       t_accel;       // OpTypeAccelerationStructureKHR
    bool      failed;
    // The function being generated.
    IrFunc   *f;
    u32       fi;
    u32      *vid;           // per IR value: SPIR-V id
    u8       *logical;       // per IR value: a Workgroup pointer, not an address
    TypeId   *logical_type;  // ... and the Lane type it points to
    u8       *known_true;    // per IR value: a mask that is all lanes
    u8       *defined;       // per IR value: its id has a result (gen_function checks every id used)
    u32      *labels, *last_labels;
    u8       *emitted;
    u32       cur_label;
    u32       mask_param;
    u32      *patch_at, *patch_block, patch_count, patch_cap;   // phi parent labels to fill in
    u8       *raw_use;       // per IR value: a use that sees a denormal as it is (find_raw_uses)
    u32      *split;         // per IR phi of an aggregate: the first id of its operands' members (split_base)
} SpvGen;

static u32 spv_id(SpvGen *G) { return G->bound++; }

static void spv_word(SpvGen *G, SpvBuf *b, u32 x) {
    if (b->n == b->cap) {
        u32 cap = b->cap ? b->cap * 2 : 256;
        u32 *w = arena_array(G->arena, u32, cap);
        if (b->n) memcpy(w, b->w, sizeof(u32) * b->n);
        b->w = w;
        b->cap = cap;
    }
    b->w[b->n++] = x;
}

static void spv_emitv(SpvGen *G, SpvBuf *b, u16 op, const u32 *words, u32 n) {
    spv_word(G, b, ((n + 1) << 16) | op);
    for (u32 i = 0; i < n; i++) spv_word(G, b, words[i]);
}

#define SPV(G, buf, op, ...) spv_emitv((G), (buf), (op), (u32[]){ __VA_ARGS__ }, \
                                       (u32)(sizeof((u32[]){ __VA_ARGS__ }) / sizeof(u32)))
#define SPV0(G, buf, op) spv_emitv((G), (buf), (op), NULL, 0)

static void spv_string_op(SpvGen *G, SpvBuf *b, u16 op, const u32 *pre, u32 npre, const char *s, u32 slen,
                          const u32 *post, u32 npost) {
    u32 sw = slen / 4 + 1;
    spv_word(G, b, ((1 + npre + sw + npost) << 16) | op);
    for (u32 i = 0; i < npre; i++) spv_word(G, b, pre[i]);
    for (u32 i = 0; i < sw; i++) {
        u32 x = 0;
        for (u32 k = 0; k < 4; k++) {
            u32 at = i * 4 + k;
            if (at < slen) x |= (u32)(u8)s[at] << (8 * k);
        }
        spv_word(G, b, x);
    }
    for (u32 i = 0; i < npost; i++) spv_word(G, b, post[i]);
}

static void spv_name(SpvGen *G, u32 id, Str name) {
    spv_string_op(G, &G->names, SpvOpName, &id, 1, name.ptr, (u32)name.len, NULL, 0);
}

static void spv_cap(SpvGen *G, u32 cap) {
    for (u32 i = 0; i < G->cap_count; i++) if (G->cap_list[i] == cap) return;
    if (G->cap_count < ARRAY_COUNT(G->cap_list)) G->cap_list[G->cap_count++] = cap;
}

static void spv_fail(SpvGen *G, u32 node, const char *fmt, ...) {
    char msg[512];
    va_list args;
    va_start(args, fmt);
    vsnprintf(msg, sizeof msg, fmt, args);
    va_end(args);
    if (G->f && node) {
        Unit *u = &G->c->modules[G->f->module]->units[G->f->unit];
        u32 tok = u->ast.token[node];
        diag_emit(G->c->diags, DIAG_ERROR, 601, u->file, u->toks.offset[tok], u->toks.length[tok],
                  "not supported by the SPIR-V backend yet: %s", msg);
    } else {
        fprintf(stderr, "error L0601: not supported by the SPIR-V backend yet: %s\n", msg);
        G->c->diags->error_count++;
    }
    G->failed = true;
}

// ---------------------------------------------------------------------------
// Types

static u32 container_bits(u32 bits) { return bits <= 8 ? 8 : bits <= 16 ? 16 : bits <= 32 ? 32 : 64; }

static u32 spv_int(SpvGen *G, u32 bits) {
    u32 cb = container_bits(bits);
    u32 k = cb == 8 ? 0 : cb == 16 ? 1 : cb == 32 ? 2 : 3;
    if (!G->t_ints[k]) {
        G->t_ints[k] = spv_id(G);
        SPV(G, &G->globals, SpvOpTypeInt, G->t_ints[k], cb, 0);
        if (cb == 8) spv_cap(G, SpvCapInt8);
        if (cb == 16) spv_cap(G, SpvCapInt16);
        if (cb == 64) spv_cap(G, SpvCapInt64);
    }
    return G->t_ints[k];
}

static u32 spv_float(SpvGen *G, u32 bits) {
    u32 k = bits == 16 ? 0 : bits == 32 ? 1 : 2;
    if (!G->t_floats[k]) {
        G->t_floats[k] = spv_id(G);
        SPV(G, &G->globals, SpvOpTypeFloat, G->t_floats[k], bits);
        if (bits == 16) spv_cap(G, SpvCapFloat16);
        if (bits == 64) spv_cap(G, SpvCapFloat64);
        if (bits == 32) G->uses_f32 = true;
    }
    return G->t_floats[k];
}

static u32 spv_bool(SpvGen *G) {
    if (!G->t_bool) {
        G->t_bool = spv_id(G);
        SPV(G, &G->globals, SpvOpTypeBool, G->t_bool);
    }
    return G->t_bool;
}

static u32 spv_void(SpvGen *G) {
    if (!G->t_void) {
        G->t_void = spv_id(G);
        SPV(G, &G->globals, SpvOpTypeVoid, G->t_void);
    }
    return G->t_void;
}

static u32 spv_ptr(SpvGen *G, u32 storage, u32 pointee) {
    for (u32 i = 0; i < G->ptr_count; i++) {
        if (G->ptr_keys[i][0] == storage && G->ptr_keys[i][1] == pointee) return G->ptr_keys[i][2];
    }
    u32 id = spv_id(G);
    SPV(G, &G->globals, SpvOpTypePointer, id, storage, pointee);
    if (G->ptr_count < ARRAY_COUNT(G->ptr_keys)) {
        G->ptr_keys[G->ptr_count][0] = storage;
        G->ptr_keys[G->ptr_count][1] = pointee;
        G->ptr_keys[G->ptr_count][2] = id;
        G->ptr_count++;
    }
    return id;
}

static u32 spv_const_u32(SpvGen *G, u32 v);

static void spv_grow_types(SpvGen *G) {
    if (G->type_cap > G->t->count) return;
    u32 cap = G->t->count + 256;
    u32 *v = arena_array(G->arena, u32, cap), *mm = arena_array(G->arena, u32, cap), *p = arena_array(G->arena, u32, cap);
    if (G->type_cap) {
        memcpy(v, G->vtypes, sizeof(u32) * G->type_cap);
        memcpy(mm, G->mtypes, sizeof(u32) * G->type_cap);
        memcpy(p, G->ptypes, sizeof(u32) * G->type_cap);
    }
    G->vtypes = v;
    G->mtypes = mm;
    G->ptypes = p;
    G->type_cap = cap;
}

// The SPIR-V type of a Lane type. `mem`: as stored in memory or inside an
// aggregate (bool becomes u8). Returns 0 (after reporting) when unsupported.
static u32 spv_type(SpvGen *G, TypeId id, bool mem, u32 node) {
    Types *t = G->t;
    spv_grow_types(G);
    u32 *cache = mem ? G->mtypes : G->vtypes;
    if (cache[id]) return cache[id];
    const Type ty = *type_get(t, id);
    char tn[96];
    u32 r = 0;
    switch ((TypeKind)ty.kind) {
    case TY_VOID: r = spv_void(G); break;
    case TY_BOOL: r = mem ? spv_int(G, 8) : spv_bool(G); break;
    case TY_INT: r = spv_int(G, ty.bits); break;
    case TY_PTR: r = spv_int(G, 64); break;
    case TY_TEXTURE: case TY_SAMPLER: r = spv_int(G, 32); break;   // an index into the descriptor heap
    case TY_ACCEL: r = spv_int(G, 64); break;                      // its device address
    case TY_RAY_QUERY:
        r = spv_id(G);
        SPV(G, &G->globals, 4472, r);   // OpTypeRayQueryKHR
        spv_cap(G, 4472);               // RayQueryKHR
        G->ray_queries = true;
        break;
    case TY_FLOAT:
        if (ty.flags & TF_BF16) { spv_fail(G, node, "bf16"); return 0; }
        r = spv_float(G, ty.bits);
        break;
    case TY_ENUM: case TY_PACKED: r = spv_type(G, G->c->syms[ty.decl]->backing, mem, node); break;
    case TY_VECTOR: {
        if (ty.count > 4) { spv_fail(G, node, "vectors of more than 4 elements (%s)", TN(G->c, id, tn)); return 0; }
        if (mem && type_kind(t, ty.elem) == TY_BOOL) { spv_fail(G, node, "bool vectors in memory"); return 0; }
        if (type_kind(t, ty.elem) == TY_INT && ty_is_signed(t, ty.elem)) {
            // Integers are signless in SPIR-V: i32x4 is u32x4's type (a second
            // OpTypeVector of the same int would be a duplicate type).
            r = spv_type(G, type_vector(t, type_int(t, ty_bits(t, ty.elem), false), (u32)ty.count), mem, node);
            break;
        }
        u32 e = spv_type(G, ty.elem, false, node);
        if (!e) return 0;
        r = spv_id(G);
        SPV(G, &G->globals, SpvOpTypeVector, r, e, (u32)ty.count);
    } break;
    case TY_MATRIX: {
        if (mem) {
            // In memory: an array of its columns (Lane's layout; a matrix type would need a
            // MatrixStride on every struct member and could not be loaded through a pointer).
            // to_mem and from_mem convert.
            u32 col = spv_type(G, type_vector(t, ty.elem, ty.bits), true, node);
            if (!col) return 0;
            r = spv_id(G);
            SPV(G, &G->globals, SpvOpTypeArray, r, col, spv_const_u32(G, (u32)ty.count));
            SPV(G, &G->annot, SpvOpDecorate, r, SpvDecArrayStride, (u32)(type_size(G->c, id) / ty.count));
            break;
        }
        u32 col = spv_type(G, type_vector(t, ty.elem, ty.bits), false, node);
        if (!col) return 0;
        r = spv_id(G);
        SPV(G, &G->globals, SpvOpTypeMatrix, r, col, (u32)ty.count);
    } break;
    case TY_ARRAY: {
        u32 e = spv_type(G, ty.elem, true, node);
        if (!e) return 0;
        r = spv_id(G);
        SPV(G, &G->globals, SpvOpTypeArray, r, e, spv_const_u32(G, (u32)ty.count));
        SPV(G, &G->annot, SpvOpDecorate, r, SpvDecArrayStride, (u32)type_size(G->c, ty.elem));
    } break;
    case TY_SLICE: {
        if (G->slice_type) { r = G->slice_type; break; }
        u32 u64t = spv_int(G, 64);
        r = G->slice_type = spv_id(G);
        SPV(G, &G->globals, SpvOpTypeStruct, r, u64t, u64t);
        SPV(G, &G->annot, SpvOpMemberDecorate, r, 0, SpvDecOffset, 0);
        SPV(G, &G->annot, SpvOpMemberDecorate, r, 1, SpvDecOffset, 8);
    } break;
    case TY_STRUCT: case TY_RESOURCES: case TY_TUPLE: {
        u32 n = ty.kind == TY_TUPLE ? type_tuple_count(t, id) : G->c->syms[ty.decl]->field_count;
        u32 members[64];
        if (n > 64) { spv_fail(G, node, "structs with more than 64 fields"); return 0; }
        type_size(G->c, id);
        for (u32 i = 0; i < n; i++) {
            TypeId mt = ty.kind == TY_TUPLE ? type_tuple_elem(t, id, i) : G->c->syms[ty.decl]->fields[i].type;
            members[i] = spv_type(G, mt, true, node);
            if (!members[i]) return 0;
        }
        r = spv_id(G);
        u32 words[66];
        words[0] = r;
        memcpy(&words[1], members, sizeof(u32) * n);
        spv_emitv(G, &G->globals, SpvOpTypeStruct, words, n + 1);
        for (u32 i = 0; i < n; i++) {
            u64 off = ty.kind == TY_TUPLE ? tuple_offset(G->c, id, i) : G->c->syms[ty.decl]->fields[i].offset;
            SPV(G, &G->annot, SpvOpMemberDecorate, r, i, SpvDecOffset, (u32)off);
        }
        if (ty.kind != TY_TUPLE) spv_name(G, r, G->c->syms[ty.decl]->name);
    } break;
    default:
        spv_fail(G, node, "values of type %s", TN(G->c, id, tn));
        return 0;
    }
    // A bool register type differs from its memory type; everything else is shared.
    cache = mem ? G->mtypes : G->vtypes;
    cache[id] = r;
    if (ty.kind != TY_BOOL && ty.kind != TY_MATRIX && !(ty.kind == TY_VECTOR && type_kind(t, ty.elem) == TY_BOOL)) {
        (mem ? G->vtypes : G->mtypes)[id] = r;
    }
    return r;
}

static u32 vt(SpvGen *G, TypeId id, u32 node) { return spv_type(G, id, false, node); }
static u32 mt(SpvGen *G, TypeId id, u32 node) { return spv_type(G, id, true, node); }

// Workgroup memory has no explicit layout: its own types, without strides.
static u32 plain_type(SpvGen *G, TypeId id, u32 node) {
    spv_grow_types(G);
    if (G->ptypes[id]) return G->ptypes[id];
    const Type ty = *type_get(G->t, id);
    u32 r;
    if (ty.kind == TY_ARRAY) {
        u32 e = plain_type(G, ty.elem, node);
        if (!e) return 0;
        r = spv_id(G);
        SPV(G, &G->globals, SpvOpTypeArray, r, e, spv_const_u32(G, (u32)ty.count));
    } else if (ty.kind == TY_STRUCT || ty.kind == TY_TUPLE || ty.kind == TY_SLICE || ty.kind == TY_RESOURCES) {
        spv_fail(G, node, "structs in group_shared memory");
        return 0;
    } else {
        r = vt(G, id, node);
    }
    G->ptypes[id] = r;
    return r;
}

// SPIR-V allows a function type only once. The types already declared are looked up in the
// module itself, so there is no table that a long signature or a large module can outgrow.
static u32 spv_fn_type(SpvGen *G, u32 ret, const u32 *params, u32 n) {
    const u32 head = ((n + 3) << 16) | SpvOpTypeFunction;
    for (u32 i = 0; i < G->globals.n; i += G->globals.w[i] >> 16) {
        const u32 *w = &G->globals.w[i];   // op, id, ret, params...
        if (w[0] == head && w[2] == ret && !memcmp(&w[3], params, sizeof(u32) * n)) return w[1];
    }
    u32 id = spv_id(G);
    u32 words[70];
    words[0] = id;
    words[1] = ret;
    memcpy(&words[2], params, sizeof(u32) * n);
    spv_emitv(G, &G->globals, SpvOpTypeFunction, words, n + 2);
    return id;
}

// ---------------------------------------------------------------------------
// Constants

static u32 spv_const(SpvGen *G, u32 type, u64 bits, u32 nwords) {
    u64 key = hash_mix(hash_mix(0, type), bits) | 1;
    if ((G->const_count + 1) * 2 > G->const_cap) {
        u32 cap = G->const_cap ? G->const_cap * 2 : 256;
        u64 *keys = arena_array(G->arena, u64, cap * 2);
        u32 *vals = arena_array(G->arena, u32, cap);
        for (u32 i = 0; i < G->const_cap; i++) {
            if (!G->const_keys[2 * i]) continue;
            u32 j = (u32)(G->const_keys[2 * i] & (cap - 1));
            while (keys[2 * j]) j = (j + 1) & (cap - 1);
            keys[2 * j] = G->const_keys[2 * i];
            keys[2 * j + 1] = G->const_keys[2 * i + 1];
            vals[j] = G->const_vals[i];
        }
        G->const_keys = keys;
        G->const_vals = vals;
        G->const_cap = cap;
    }
    u64 exact = ((u64)type << 40) ^ bits;
    u32 j = (u32)(key & (G->const_cap - 1));
    while (G->const_keys[2 * j]) {
        if (G->const_keys[2 * j] == key && G->const_keys[2 * j + 1] == exact) return G->const_vals[j];
        j = (j + 1) & (G->const_cap - 1);
    }
    u32 id = spv_id(G);
    if (type == G->t_bool) {
        SPV(G, &G->globals, bits ? SpvOpConstantTrue : SpvOpConstantFalse, type, id);
    } else if (nwords == 2) {
        SPV(G, &G->globals, SpvOpConstant, type, id, (u32)bits, (u32)(bits >> 32));
    } else {
        SPV(G, &G->globals, SpvOpConstant, type, id, (u32)bits);
    }
    G->const_keys[2 * j] = key;
    G->const_keys[2 * j + 1] = exact;
    G->const_vals[j] = id;
    G->const_count++;
    return id;
}

static u32 spv_const_u32(SpvGen *G, u32 v) { return spv_const(G, spv_int(G, 32), v, 1); }
static u32 spv_const_bool(SpvGen *G, bool v) { return spv_const(G, spv_bool(G), v, 1); }

// A scalar constant of a Lane scalar type, or splatted into its vector type.
static u32 spv_const_of(SpvGen *G, TypeId type, u64 bits) {
    const Type *ty = type_get(G->t, type);
    if (ty->kind == TY_VECTOR) {
        u32 e = spv_const_of(G, ty->elem, bits);
        u32 vty = vt(G, type, 0);
        u32 id = spv_id(G);
        u32 words[18] = { vty, id };
        for (u32 i = 0; i < ty->count; i++) words[2 + i] = e;
        spv_emitv(G, &G->globals, SpvOpConstantComposite, words, 2 + (u32)ty->count);
        return id;
    }
    u32 st = vt(G, type, 0);
    if (ty->kind == TY_BOOL) return spv_const_bool(G, bits != 0);
    u32 width = ty->kind == TY_FLOAT ? ty->bits : ty->kind == TY_INT ? container_bits(ty->bits)
              : (ty->kind == TY_TEXTURE || ty->kind == TY_SAMPLER) ? 32 : 64;
    if (ty->kind == TY_ENUM || ty->kind == TY_PACKED) width = container_bits(type_get(G->t, G->c->syms[ty->decl]->backing)->bits);
    if (width < 32) bits &= (1ull << width) - 1;   // narrow constants are zero-extended in the literal word
    return spv_const(G, st, bits, width == 64 ? 2 : 1);
}

// ---------------------------------------------------------------------------
// Values

static u32 val(SpvGen *G, IrValue v) {
    if (!G->vid[v]) G->vid[v] = spv_id(G);
    return G->vid[v];
}

// Binds the result of an IR instruction. If a phi already referred to it,
// the id is joined with a copy.
static void define(SpvGen *G, IrValue v, u32 id, u32 type) {
    G->defined[v] = 1;
    if (!G->vid[v]) { G->vid[v] = id; return; }
    if (G->vid[v] == id) return;
    SPV(G, &G->code, SpvOpCopyObject, type, G->vid[v], id);
}

static u32 op1(SpvGen *G, u16 op, u32 type, u32 a) {
    u32 id = spv_id(G);
    SPV(G, &G->code, op, type, id, a);
    return id;
}

static u32 op2(SpvGen *G, u16 op, u32 type, u32 a, u32 b) {
    u32 id = spv_id(G);
    SPV(G, &G->code, op, type, id, a, b);
    if (op == SpvOpFAdd || op == SpvOpFSub || op == SpvOpFMul || op == SpvOpFDiv || op == SpvOpFRem) {
        SPV(G, &G->annot, SpvOpDecorate, id, SpvDecNoContraction);
    }
    return id;
}

static u32 op3(SpvGen *G, u16 op, u32 type, u32 a, u32 b, u32 c) {
    u32 id = spv_id(G);
    SPV(G, &G->code, op, type, id, a, b, c);
    return id;
}

static u32 ext1(SpvGen *G, u32 type, u32 inst, u32 a) {
    u32 id = spv_id(G);
    SPV(G, &G->code, SpvOpExtInst, type, id, G->glsl, inst, a);
    return id;
}

static u32 ext2(SpvGen *G, u32 type, u32 inst, u32 a, u32 b) {
    u32 id = spv_id(G);
    SPV(G, &G->code, SpvOpExtInst, type, id, G->glsl, inst, a, b);
    return id;
}

static u32 ext3(SpvGen *G, u32 type, u32 inst, u32 a, u32 b, u32 c) {
    u32 id = spv_id(G);
    SPV(G, &G->code, SpvOpExtInst, type, id, G->glsl, inst, a, b, c);
    return id;
}

static TypeId scalar_of_t(SpvGen *G, TypeId id) {
    TypeKind k = type_kind(G->t, id);
    return (k == TY_VECTOR || k == TY_MATRIX) ? type_get(G->t, id)->elem : id;
}

// Integer facts about a scalar or vector Lane type (enums and packed structs
// count as their backing integer).
typedef struct IntT {
    u32  bits, cbits;
    bool sg;
} IntT;

static IntT int_t(SpvGen *G, TypeId id) {
    TypeId s = scalar_of_t(G, id);
    const Type *ty = type_get(G->t, s);
    if (ty->kind == TY_ENUM || ty->kind == TY_PACKED) ty = type_get(G->t, G->c->syms[ty->decl]->backing);
    if (ty->kind == TY_PTR || ty->kind == TY_ACCEL) return (IntT){ 64, 64, false };
    if (ty->kind == TY_TEXTURE || ty->kind == TY_SAMPLER) return (IntT){ 32, 32, false };   // indices
    return (IntT){ ty->bits, container_bits(ty->bits), (ty->flags & TF_SIGNED) != 0 };
}

static u32 c_int(SpvGen *G, TypeId type, u64 v) { return spv_const_of(G, type, v); }

// Wraps an odd-width integer to its width after an operation.
static u32 normalize(SpvGen *G, TypeId type, u32 id) {
    IntT it = int_t(G, type);
    if (it.bits == it.cbits) return id;
    u32 ty = vt(G, type, 0);
    if (!it.sg) return op2(G, SpvOpBitwiseAnd, ty, id, c_int(G, type, (1ull << it.bits) - 1));
    u32 sh = c_int(G, type, it.cbits - it.bits);
    return op2(G, SpvOpShiftRightArithmetic, ty, op2(G, SpvOpShiftLeftLogical, ty, id, sh), sh);
}

static bool is_float_t(SpvGen *G, TypeId id) { return type_kind(G->t, scalar_of_t(G, id)) == TY_FLOAT; }
static bool is_bool_t(SpvGen *G, TypeId id) { return type_kind(G->t, scalar_of_t(G, id)) == TY_BOOL; }

static TypeId bool_like_t(SpvGen *G, TypeId id) {
    const Type *ty = type_get(G->t, id);
    return ty->kind == TY_VECTOR ? type_vector(G->t, G->t->t_bool, (u32)ty->count) : G->t->t_bool;
}

// A matrix's columns, rebuilt as `to` (the matrix, or its memory form: an array of columns).
static u32 matrix_columns(SpvGen *G, TypeId type, u32 id, u32 to) {
    const Type *ty = type_get(G->t, type);
    u32 col = vt(G, type_vector(G->t, ty->elem, ty->bits), 0);
    u32 words[2 + 4] = { to, spv_id(G) };
    for (u32 c = 0; c < ty->count && c < 4; c++) {
        words[2 + c] = spv_id(G);
        SPV(G, &G->code, SpvOpCompositeExtract, col, words[2 + c], id, c);
    }
    spv_emitv(G, &G->code, SpvOpCompositeConstruct, words, 2 + (u32)ty->count);
    return words[1];
}

// Register <-> memory: bools (u8 in memory) and matrices (arrays of columns) differ.
static u32 to_mem(SpvGen *G, TypeId type, u32 id) {
    if (type_kind(G->t, type) == TY_MATRIX) return matrix_columns(G, type, id, mt(G, type, 0));
    if (type_kind(G->t, type) != TY_BOOL) return id;
    return op3(G, SpvOpSelect, spv_int(G, 8), id, spv_const(G, spv_int(G, 8), 1, 1), spv_const(G, spv_int(G, 8), 0, 1));
}

static u32 from_mem(SpvGen *G, TypeId type, u32 id) {
    if (type_kind(G->t, type) == TY_MATRIX) return matrix_columns(G, type, id, vt(G, type, 0));
    if (type_kind(G->t, type) != TY_BOOL) return id;
    return op2(G, SpvOpINotEqual, spv_bool(G), id, spv_const(G, spv_int(G, 8), 0, 1));
}

// ---------------------------------------------------------------------------
// Control flow inside one IR block: masked memory operations branch.

static u32 begin_guard(SpvGen *G, u32 mask, u32 *after) {
    u32 doit = spv_id(G);
    *after = spv_id(G);
    SPV(G, &G->code, SpvOpSelectionMerge, *after, 0);
    SPV(G, &G->code, SpvOpBranchConditional, mask, doit, *after);
    SPV(G, &G->code, SpvOpLabel, doit);
    G->cur_label = doit;
    return doit;
}

static void end_guard(SpvGen *G, u32 after) {
    SPV(G, &G->code, SpvOpBranch, after);
    SPV(G, &G->code, SpvOpLabel, after);
    G->cur_label = after;
}

static bool needs_guard(SpvGen *G, IrValue mask) { return mask && !G->known_true[mask]; }

static u32 builtin_type(SpvGen *G, SpvBuiltinVar which) {
    if (which <= BV_SPV_GROUP_COUNT) return vt(G, G->t->t_u32x3, 0);
    if (which == BV_SPV_FRAG_COORD) return vt(G, type_vector(G->t, G->t->t_f32, 4), 0);
    if (which == BV_SPV_FRONT_FACING) return spv_bool(G);
    return spv_int(G, 32);
}

static u32 builtin_var(SpvGen *G, SpvBuiltinVar which) {
    if (G->builtins[which]) return G->builtins[which];
    // GlobalInvocationId, LocalInvocationId, WorkgroupId, NumWorkgroups, SubgroupId, SubgroupLocalInvocationId,
    // VertexIndex, InstanceIndex, DrawIndex, FragCoord, FrontFacing, SampleId
    static const u32 builtin_ids[] = { 28, 27, 26, 24, 40, 41, 42, 43, 4426, 15, 17, 18 };
    u32 ty = builtin_type(G, which);
    u32 id = spv_id(G);
    SPV(G, &G->globals, SpvOpVariable, spv_ptr(G, SpvStorageInput, ty), id, SpvStorageInput);
    SPV(G, &G->annot, SpvOpDecorate, id, SpvDecBuiltIn, builtin_ids[which]);
    if (which == BV_SPV_SUBGROUP_ID || which == BV_SPV_LANE_ID) spv_cap(G, SpvCapGroupNonUniform);
    if (which == BV_SPV_DRAW_INDEX) spv_cap(G, 4427);        // DrawParameters
    if (which == BV_SPV_SAMPLE_ID) spv_cap(G, 35);           // SampleRateShading
    if (which == BV_SPV_SAMPLE_ID) SPV(G, &G->annot, SpvOpDecorate, id, 14);   // Flat: fragment integer inputs need it
    G->builtins[which] = id;
    G->interface[G->interface_count++] = id;
    return id;
}

static u32 load_builtin(SpvGen *G, SpvBuiltinVar which) {
    return op1(G, SpvOpLoad, builtin_type(G, which), builtin_var(G, which));
}

static u32 fn_id_for(SpvGen *G, u32 fi) {
    if (!G->fn_ids[fi]) {
        G->fn_ids[fi] = spv_id(G);
        if (G->queue_count < ARRAY_COUNT(G->queue)) G->queue[G->queue_count++] = fi;
    }
    return G->fn_ids[fi];
}

static u32 shared_var(SpvGen *G, IrInst *in) {
    for (u32 i = 0; i < G->shared_count; i++) if (G->shared_offsets[i] == in->imm) return G->shared_vars[i];
    TypeId pointee = type_get(G->t, in->type)->elem;
    u32 ty = plain_type(G, pointee, in->node);
    if (!ty || G->shared_count == ARRAY_COUNT(G->shared_vars)) return 0;
    u32 id = spv_id(G);
    SPV(G, &G->globals, SpvOpVariable, spv_ptr(G, SpvStorageWorkgroup, ty), id, SpvStorageWorkgroup);
    G->shared_offsets[G->shared_count] = in->imm;
    G->shared_vars[G->shared_count++] = id;
    G->interface[G->interface_count++] = id;
    return id;
}

// ---------------------------------------------------------------------------
// Subgroup operations. Values are combined with shuffles so the result does
// not depend on which invocations the hardware groups together.

static u32 combine(SpvGen *G, u32 kind, TypeId type, u32 a, u32 b) {
    u32 ty = vt(G, type, 0);
    if (is_float_t(G, type)) {
        if (kind == RED_ADD) return op2(G, SpvOpFAdd, ty, a, b);
        // As float min/max (spirv_gen.c): a NaN operand gives the other one.
        u32 bty = vt(G, bool_like_t(G, type), 0);
        u32 better = op2(G, kind == RED_MIN ? SpvOpFOrdLessThan : SpvOpFOrdGreaterThan, bty, b, a);
        u32 r = op3(G, SpvOpSelect, ty, better, b, a);
        return op3(G, SpvOpSelect, ty, op1(G, SpvOpIsNan, bty, a), b, r);
    }
    if (is_bool_t(G, type)) return op2(G, kind == RED_AND ? SpvOpLogicalAnd : SpvOpLogicalOr, ty, a, b);
    IntT it = int_t(G, type);
    switch (kind) {
    case RED_ADD: return normalize(G, type, op2(G, SpvOpIAdd, ty, a, b));
    case RED_MIN: return ext2(G, ty, it.sg ? GLSL_SMin : GLSL_UMin, a, b);
    case RED_MAX: return ext2(G, ty, it.sg ? GLSL_SMax : GLSL_UMax, a, b);
    case RED_AND: return op2(G, SpvOpBitwiseAnd, ty, a, b);
    default:      return op2(G, SpvOpBitwiseOr, ty, a, b);
    }
}

static u32 identity(SpvGen *G, u32 kind, TypeId type) {
    if (is_float_t(G, type)) {
        TypeId s = scalar_of_t(G, type);
        u32 bits = type_get(G->t, s)->bits;
        double d = kind == RED_ADD ? 0.0 : kind == RED_MIN ? INFINITY : -INFINITY;
        u64 raw;
        if (bits == 64) memcpy(&raw, &d, 8);
        else { float x = (float)d; u32 r32; memcpy(&r32, &x, 4); raw = r32; }
        return spv_const_of(G, type, raw);
    }
    if (is_bool_t(G, type)) return spv_const_of(G, type, kind == RED_AND);
    IntT it = int_t(G, type);
    u64 v = 0;
    if (kind == RED_AND) v = ~0ull;
    if (kind == RED_MIN) v = it.sg ? (it.bits >= 64 ? (u64)INT64_MAX : (1ull << (it.bits - 1)) - 1) : ~0ull;
    if (kind == RED_MAX) v = it.sg ? (u64)(-(i64)(1ull << (it.bits - 1))) : 0;
    if (it.bits < 64 && !(it.sg && (kind == RED_MAX || kind == RED_AND))) v &= (1ull << it.bits) - 1;
    return spv_const_of(G, type, v);
}

static u32 shuffle(SpvGen *G, TypeId type, u32 v, u32 lane, bool xor_) {
    spv_cap(G, SpvCapGroupNonUniformShuffle);
    u32 ty = vt(G, type, 0);
    if (is_bool_t(G, type)) {
        // Shuffles move numbers: send bools as u32.
        TypeId ut = type_kind(G->t, type) == TY_VECTOR ? type_vector(G->t, G->t->t_u32, (u32)type_get(G->t, type)->count) : G->t->t_u32;
        u32 asu = op3(G, SpvOpSelect, vt(G, ut, 0), v, c_int(G, ut, 1), c_int(G, ut, 0));
        u32 moved = shuffle(G, ut, asu, lane, xor_);
        return op2(G, SpvOpINotEqual, ty, moved, c_int(G, ut, 0));
    }
    u32 id = spv_id(G);
    SPV(G, &G->code, xor_ ? SpvOpGroupNonUniformShuffleXor : SpvOpGroupNonUniformShuffle, ty, id,
        spv_const_u32(G, SpvScopeSubgroup), v, lane);
    return id;
}

static u32 ballot_u64(SpvGen *G, u32 pred) {
    spv_cap(G, SpvCapGroupNonUniformBallot);
    u32 u32t = spv_int(G, 32), u64t = spv_int(G, 64);
    u32 uvec4 = vt(G, type_vector(G->t, G->t->t_u32, 4), 0);
    u32 b = spv_id(G);
    SPV(G, &G->code, SpvOpGroupNonUniformBallot, uvec4, b, spv_const_u32(G, SpvScopeSubgroup), pred);
    u32 x = spv_id(G);
    SPV(G, &G->code, SpvOpCompositeExtract, u32t, x, b, 0);
    u32 y = spv_id(G);
    SPV(G, &G->code, SpvOpCompositeExtract, u32t, y, b, 1);
    u32 x64 = op1(G, SpvOpUConvert, u64t, x), y64 = op1(G, SpvOpUConvert, u64t, y);
    return op2(G, SpvOpBitwiseOr, u64t, x64, op2(G, SpvOpShiftLeftLogical, u64t, y64, spv_const_u32(G, 32)));
}

static u32 ballot_raw(SpvGen *G, u32 pred) {
    spv_cap(G, SpvCapGroupNonUniformBallot);
    u32 uvec4 = vt(G, type_vector(G->t, G->t->t_u32, 4), 0);
    u32 b = spv_id(G);
    SPV(G, &G->code, SpvOpGroupNonUniformBallot, uvec4, b, spv_const_u32(G, SpvScopeSubgroup), pred);
    return b;
}

static u32 mask_or_true(SpvGen *G, IrValue mask) { return mask ? val(G, mask) : spv_const_bool(G, true); }

// ---------------------------------------------------------------------------
// Textures and samplers: runtime arrays in descriptor set 0, indexed by the
// texture's value. Binding 0 holds sampled images, binding 1 storage images
// and binding 2 samplers; one variable per image type aliases each binding.

enum {
    SpvOpTypeSampler = 26, SpvOpTypeSampledImage = 27, SpvOpTypeRuntimeArray = 29, SpvOpTypeImage = 25,
    SpvOpSampledImage = 86, SpvOpImageSampleExplicitLod = 88, SpvOpImageFetch = 95, SpvOpImageRead = 98,
    SpvOpImageWrite = 99, SpvOpImageQuerySizeLod = 103, SpvOpImageQuerySize = 104, SpvOpAll = 155,
};
enum { SpvStorageUniformConstant = 0, SpvDecBinding = 33, SpvDecDescriptorSet = 34, SpvDecNonUniform = 5300 };
enum {
    SpvCapSampled1D = 43, SpvCapImage1D = 44, SpvCapStorageImageExtendedFormats = 49, SpvCapImageQuery = 50,
    SpvCapShaderNonUniform = 5301, SpvCapRuntimeDescriptorArray = 5302,
    SpvCapSampledImageArrayNonUniformIndexing = 5307, SpvCapStorageImageArrayNonUniformIndexing = 5309,
};

typedef struct TexInfo {
    u32  dim;        // TEX_*
    bool storage;
    u32  kind;       // 0 float, 1 unsigned, 2 signed
    u32  comps;
    TypeId texel;
} TexInfo;

static TexInfo tex_info(SpvGen *G, TypeId tex, bool storage) {
    const Type *tt = type_get(G->t, tex);
    TypeId es = type_kind(G->t, tt->elem) == TY_VECTOR ? type_get(G->t, tt->elem)->elem : tt->elem;
    u32 kind = type_kind(G->t, es) == TY_FLOAT ? 0 : (type_get(G->t, es)->flags & TF_SIGNED) ? 2 : 1;
    u32 comps = type_kind(G->t, tt->elem) == TY_VECTOR ? (u32)type_get(G->t, tt->elem)->count : 1;
    return (TexInfo){ tt->bits, storage, kind, comps, tt->elem };
}

// The scalar type images of this kind hold (signedness matters to Vulkan).
static u32 image_scalar(SpvGen *G, TexInfo ti) {
    if (ti.kind == 0) return spv_float(G, 32);
    if (ti.kind == 1) return spv_int(G, 32);
    if (!G->t_sint32) {
        G->t_sint32 = spv_id(G);
        SPV(G, &G->globals, SpvOpTypeInt, G->t_sint32, 32, 1);
    }
    return G->t_sint32;
}

static u32 image_vec4(SpvGen *G, TexInfo ti) {
    u32 sc = image_scalar(G, ti);
    if (ti.kind != 2) return vt(G, type_vector(G->t, ti.kind == 0 ? G->t->t_f32 : G->t->t_u32, 4), 0);
    for (u32 i = 0; i < G->ptr_count; i++) if (G->ptr_keys[i][0] == 0xFFFF && G->ptr_keys[i][1] == sc) return G->ptr_keys[i][2];
    u32 id = spv_id(G);
    SPV(G, &G->globals, SpvOpTypeVector, id, sc, 4);
    if (G->ptr_count < ARRAY_COUNT(G->ptr_keys)) {
        G->ptr_keys[G->ptr_count][0] = 0xFFFF;
        G->ptr_keys[G->ptr_count][1] = sc;
        G->ptr_keys[G->ptr_count][2] = id;
        G->ptr_count++;
    }
    return id;
}

// The image type and descriptor-array variable for a texture type.
static u32 tex_var(SpvGen *G, TexInfo ti, u32 *image_type, u32 node) {
    if (ti.dim == TEX_CUBE && ti.storage) { spv_fail(G, node, "storage access to cube textures"); return 0; }
    // A sampled image's type does not depend on its components (its format is
    // Unknown), so tex2d<f32x2> and tex2d<f32x4> share one type and array.
    u32 key = (ti.storage ? 1u : 0u) | ti.dim << 1 | ti.kind << 4 | (ti.storage ? ti.comps << 6 : 0u);
    for (u32 i = 0; i < G->tex_count; i++) {
        if (G->tex_keys[i] == key) { *image_type = G->tex_images[i]; return G->tex_vars[i]; }
    }
    if (G->tex_count == ARRAY_COUNT(G->tex_keys)) { spv_fail(G, node, "this many texture kinds in one kernel"); return 0; }
    u32 dim = ti.dim == TEX_1D ? 0 : ti.dim == TEX_2D ? 1 : ti.dim == TEX_3D ? 2 : 3;
    u32 format = 0;   // Unknown: sampled images
    if (ti.storage) {
        static const u32 formats[3][5] = {   // [kind][comps]
            { 0, 3, 6, 0, 1 },     // R32f, Rg32f, Rgba32f
            { 0, 33, 35, 0, 30 },  // R32ui, Rg32ui, Rgba32ui
            { 0, 24, 25, 0, 21 },  // R32i, Rg32i, Rgba32i
        };
        format = formats[ti.kind][ti.comps];
        if (ti.comps == 2) spv_cap(G, SpvCapStorageImageExtendedFormats);
    }
    if (dim == 0) spv_cap(G, ti.storage ? SpvCapImage1D : SpvCapSampled1D);
    u32 img = spv_id(G);
    SPV(G, &G->globals, SpvOpTypeImage, img, image_scalar(G, ti), dim, 0, 0, 0, ti.storage ? 2u : 1u, format);
    u32 arr = spv_id(G);
    SPV(G, &G->globals, SpvOpTypeRuntimeArray, arr, img);
    u32 var = spv_id(G);
    SPV(G, &G->globals, SpvOpVariable, spv_ptr(G, SpvStorageUniformConstant, arr), var, SpvStorageUniformConstant);
    SPV(G, &G->annot, SpvOpDecorate, var, SpvDecDescriptorSet, 0);
    SPV(G, &G->annot, SpvOpDecorate, var, SpvDecBinding, ti.storage ? 1u : 0u);
    spv_cap(G, SpvCapRuntimeDescriptorArray);
    G->tex_keys[G->tex_count] = key;
    G->tex_images[G->tex_count] = img;
    G->tex_vars[G->tex_count++] = var;
    G->interface[G->interface_count++] = var;
    *image_type = img;
    return var;
}

static u32 sampler_var(SpvGen *G) {
    if (G->sampler_var) return G->sampler_var;
    u32 st = spv_id(G);
    SPV(G, &G->globals, SpvOpTypeSampler, st);
    G->sampler_type = st;
    u32 arr = spv_id(G);
    SPV(G, &G->globals, SpvOpTypeRuntimeArray, arr, st);
    u32 var = spv_id(G);
    SPV(G, &G->globals, SpvOpVariable, spv_ptr(G, SpvStorageUniformConstant, arr), var, SpvStorageUniformConstant);
    SPV(G, &G->annot, SpvOpDecorate, var, SpvDecDescriptorSet, 0);
    SPV(G, &G->annot, SpvOpDecorate, var, SpvDecBinding, 2);
    spv_cap(G, SpvCapRuntimeDescriptorArray);
    G->sampler_var = var;
    G->interface[G->interface_count++] = var;
    return var;
}

static u32 sampled_image_type(SpvGen *G, u32 image_type) {
    for (u32 i = 0; i < G->tex_count; i++) {
        if (G->tex_images[i] != image_type) continue;
        if (!G->sampled_image_types[i]) {
            G->sampled_image_types[i] = spv_id(G);
            SPV(G, &G->globals, SpvOpTypeSampledImage, G->sampled_image_types[i], image_type);
        }
        return G->sampled_image_types[i];
    }
    return 0;
}

// Loads descriptor `index` of an array; a varying index is NonUniform.
static u32 load_descriptor(SpvGen *G, u32 var, u32 type, u32 index, bool varying, u32 nonuniform_cap) {
    u32 p = op2(G, SpvOpAccessChain, spv_ptr(G, SpvStorageUniformConstant, type), var, index);
    u32 d = op1(G, SpvOpLoad, type, p);
    if (varying) {
        // The access and the descriptor it loads are NonUniform (the index
        // itself may be shared by several accesses, and is not decorated).
        spv_cap(G, SpvCapShaderNonUniform);
        if (nonuniform_cap) spv_cap(G, nonuniform_cap);
        SPV(G, &G->annot, SpvOpDecorate, p, SpvDecNonUniform);
        SPV(G, &G->annot, SpvOpDecorate, d, SpvDecNonUniform);
    }
    return d;
}

// vec4 texel <-> the Lane texel type.
static u32 texel_from_vec4(SpvGen *G, TexInfo ti, u32 v4) {
    u32 ty = vt(G, ti.texel, 0);
    if (ti.kind == 2) v4 = op1(G, SpvOpBitcast, vt(G, type_vector(G->t, G->t->t_u32, 4), 0), v4);
    if (ti.comps == 4) return v4;
    u32 id = spv_id(G);
    if (ti.comps == 1) { SPV(G, &G->code, SpvOpCompositeExtract, ty, id, v4, 0); return id; }
    SPV(G, &G->code, SpvOpVectorShuffle, ty, id, v4, v4, 0, 1);
    return id;
}

static u32 texel_to_vec4(SpvGen *G, TexInfo ti, u32 x) {
    u32 v4 = image_vec4(G, ti);
    TypeId sc = ti.kind == 0 ? G->t->t_f32 : G->t->t_u32;
    u32 u4 = vt(G, type_vector(G->t, sc, 4), 0);
    u32 parts[4];
    for (u32 i = 0; i < 4; i++) {
        if (i >= ti.comps) { parts[i] = spv_const_of(G, sc, 0); continue; }
        if (ti.comps == 1) { parts[i] = x; continue; }
        parts[i] = spv_id(G);
        SPV(G, &G->code, SpvOpCompositeExtract, vt(G, sc, 0), parts[i], x, i);
    }
    u32 id = spv_id(G);
    SPV(G, &G->code, SpvOpCompositeConstruct, u4, id, parts[0], parts[1], parts[2], parts[3]);
    return ti.kind == 2 ? op1(G, SpvOpBitcast, v4, id) : id;
}

// Are integer coordinates inside the image? (A negative i32 is a huge u32.)
static u32 coords_in_range(SpvGen *G, TexInfo ti, u32 img, TypeId coord_type, u32 coords) {
    spv_cap(G, SpvCapImageQuery);
    u32 cty = vt(G, coord_type, 0);
    u32 size = spv_id(G);
    if (ti.storage) SPV(G, &G->code, SpvOpImageQuerySize, cty, size, img);
    else SPV(G, &G->code, SpvOpImageQuerySizeLod, cty, size, img, spv_const_u32(G, 0));
    u32 n = type_kind(G->t, coord_type) == TY_VECTOR ? (u32)type_get(G->t, coord_type)->count : 1;
    u32 lt = op2(G, SpvOpULessThan, vt(G, bool_like_t(G, coord_type), 0), coords, size);
    return n == 1 ? lt : op1(G, SpvOpAll, spv_bool(G), lt);
}
