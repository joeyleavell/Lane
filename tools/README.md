# tools

Offline generators. The compiler never parses C headers itself (spec §12). Bindings are generated here and checked into the repository.

- **vkgen**: reads the Khronos registry (`vk.xml`, shipped with the Vulkan SDK under `share/vulkan/registry`) and emits:
  - Lane `extern "C"` declarations, structs, enums with exact backing types, and bitflags;
  - a C loader table for `runtime/gpu`.
- **cbindgen** (later): a libclang-based tool for other C headers, such as Win32.
