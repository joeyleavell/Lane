# tools

Offline generators. The compiler never parses C headers itself (spec §12). Bindings are generated here and checked into the repository.

- **vkgen** (`python tools/vkgen/vkgen.py [vk.xml]`): reads the Khronos registry (`vk.xml`, by default the one in the SDK named by `VULKAN_SDK`) and writes:
  - `std/vk/vk.lane`: Vulkan 1.0 to 1.3 core and the extensions listed in `EXTENSIONS`, with C's names: `@link("vulkan-1")` externs, structs (`sType` defaults to the struct's value), handles as `u64`, enums and flags as integer types with constants (spec §9.2);
  - `tests/run/vk_layout.lane`: every struct's size and alignment, as `static_assert`s;
  - `tools/vkgen/layout_check.c`: the same sizes for a C compiler (`clang-cl /I%VULKAN_SDK%\Include layout_check.c`), which checks vkgen's layout against `vulkan.h`. With header 1.4.357, all 293 structs match.
- **cbindgen** (later): a libclang-based tool for other C headers, such as Win32.
