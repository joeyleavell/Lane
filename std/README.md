# std

The standard library, written in Lane. Planned modules:

| Module | Contents |
|---|---|
| `std.mem` | `Arena`, `alloc`, fixed-capacity containers |
| `std.math` | scalar and vector math with defined precision on every target |
| `std.reduce` | deterministic reductions in canonical 64-element blocks |
| `std.cpu` | `Pool`, `dispatch` |
| `std.time` | `now_ns`: a monotonic clock |
| `std.str` | `Builder` (arena-backed), `append_int`/`append_float`/`append_fixed`, `parse_int`/`parse_uint`/`parse_float`, `equal`, `find`, `trim`, `split`, `lines`, `words` |
| `std.fs` | `read_file`, `write_file`: whole files, UTF-8 paths, `fs.Error` codes |
| `std.os` | `args`: the command line after the program's name; `env`: environment variables |
| `std.io` | `print`, `print_int`, `print_uint`, `print_float` (standard output) |
| `std.gpu` | device, heap, frame graph, `run`/`submit` (wraps `runtime/gpu`) |
| `std.build` | `Project` and output and target descriptions for `project.lane` |
| `std.spirv` | `extern spirv` declarations for common instructions not covered by built-ins |
