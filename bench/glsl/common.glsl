// What every GLSL kernel shares: buffers are device addresses in push
// constants (scalar layout), so a kernel's parameters are laid out as Lane's.
#extension GL_EXT_buffer_reference : require
#extension GL_EXT_scalar_block_layout : require
#extension GL_EXT_shader_explicit_arithmetic_types_int64 : require

layout(buffer_reference, scalar) buffer F32 { float v[]; };
layout(buffer_reference, scalar) readonly buffer F32R { float v[]; };
layout(buffer_reference, scalar) buffer U32 { uint v[]; };
layout(buffer_reference, scalar) readonly buffer U32R { uint v[]; };
