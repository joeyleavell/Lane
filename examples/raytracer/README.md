# raytracer

A ray tracer written in Lane: it reads a scene file, renders it on every core
(or on the GPU, through Vulkan called from Lane) and writes a PPM image.

![spheres.scene at 1280x720, 16 samples per pixel](spheres.png)

```
lane build examples/raytracer
examples\raytracer\lane-out\raytracer\raytracer.exe examples\raytracer\scenes\spheres.scene out.ppm 1280 720 16
examples\raytracer\lane-out\raytracer\raytracer.exe examples\raytracer\scenes\spheres.scene out.ppm 1280 720 16 --gpu
```

- `scene.lane`: the scene format (see the comment at its top) and its parser,
  plain `fn` code.
- `render.lane`: the `shade` kernel, one lane per pixel. Each lane traces
  jittered rays through its pixel; a ray bounces up to 4 times off reflective
  surfaces, and every hit is lit by the sun (with a shadow ray) and the sky.
  `encode` turns linear colors into bytes.
- `vulkan.lane`: the `--gpu` path, every step explicit with `std.vk`: the
  instance and device, one host-visible allocation holding one buffer, the
  pipeline from `gpu.spirv(shade)` and `gpu.kernel_info(shade)`, a command
  buffer with `gpu.push_constants`, the dispatch and a barrier, a timeline
  semaphore. The SPIR-V is part of the executable.
- `main.lane`: arguments, the scene file, the dispatches, the PPM.
  `--gpu-check` renders on both and compares.

On a Ryzen 9 5900X (24 threads) the image above takes about 150 ms. On an
RX 7900 XTX `shade` takes 3 ms (submit to signal); setting Vulkan up takes
80-160 ms, most of it in `vkCreateInstance`.

The image depends only on the scene and the arguments. `test.bat` renders a
small one as an executable and with `lane run` and requires the same bytes,
and the `test` block in `render.lane` runs `shade` at lane counts 4 to 64,
natively (`lane test --native`, bit for bit) and on the GPU (`lane test
--gpu`, within 1e-3). With a GPU, it also runs `--gpu-check` as an
executable and with `lane run`: fewer than 1% of the pixels may differ by
more than 0.01 (rounding moves the edges of spheres and shadows; at
1280x720x16 it is 0.2%).

## What writing it showed

The first program of this size written in Lane (about 450 lines, written from
`spec/SKILL.md`). It type-checked on the first `lane check`, and the
executable rendered correctly the first time. What got in the way:

1. **Float constants were not constants.** `const EPS: f32 = 0.001;` was
   loaded from a module variable on every use, and so failed in GPU kernels
   (L0601). Fixed in the compiler: a float constant is now an immediate, like
   an integer one.
2. **No character literals.** The first version wrote `const HASH: u8 =
   "#"[0];`. Lane now has them: `'#'` is an integer constant, ASCII only.
3. **No string building or number formatting**, and
4. **no number parsing:** the first version hand-wrote `put`/`put_uint` for
   the PPM header, a float parser for scene files, and 15 `io.print` calls
   for one status line. Now there is `std.str` (a builder, formatting,
   parsing, `lines`/`words`), and the ray tracer shrank from 559 to 447
   lines. Writing `std.str` turned up one more gap, now fixed: a slice type
   could not be a type argument (`mem.alloc(a, []const u8, n)`).
5. **Testing on the GPU wants float outputs.** The first kernel wrote packed
   bytes; GPU results within 1e-3 of the CPU can still round a byte
   differently, so the kernel was split into `shade` (compared within the
   tolerance) and `encode`.
6. **Smaller things:** tuple returns with an error enum work well but each
   error message is several calls; no shadowing means names like `ok_w`,
   `ok_h`; `if (none(alive)) { break; }` is a good idiom for leaving a
   uniform bounce loop when every lane is done.
7. **Driving Vulkan wanted C's shapes.** `vulkan.lane` needed type aliases,
   `null`, `*void`, field defaults (`sType`), `..` in struct literals,
   `s.ptr`, NUL-terminated literals, `@link` and calls with 10 arguments;
   all are in the language now. The scene's spheres moved out of `Scene`
   into a kernel parameter of their own: a struct holding a slice cannot be
   pushed from the CPU, since its address means nothing on the GPU.
