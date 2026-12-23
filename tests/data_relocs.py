"""Run with python tests/data_relocs.py [lane.exe] after build.bat: a DLL whose module variables hold
pointers can be moved in memory, in whatever order its code uses them."""
from pathlib import Path
import os
import shutil
import struct
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
COMPILER = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "bin/lane.exe"
VARIABLES = 12

PROJECT = """import std.build;
pub const project = build.Project{
    name = "relocs",
    outputs = [build.dll("game", "game"), build.exe("host", "host")],
    cpu_targets = [build.avx2],
    gpu_lane_count = 32,
};
"""
# Each variable is half a page and holds a pointer. Variables are numbered as the functions using
# them stand in the source, and placed breadth first from the exports: the two orders are opposite.
GAME = "struct Block\n{\n    name: []const u8,\n    room: [2048]u8,\n}\n\n" + "".join(
    f'var block_{i}: Block = {{ name = "block {i}", .. }};\n' for i in range(VARIABLES)
) + "".join(
    f"\nfn length_{i}(n: u64) -> u64\n{{\n    var sum: u64 = 0;\n"
    + "".join(f"    sum += length_{k}(n + 1);\n" for k in (2 * i + 1, 2 * i + 2) if k < VARIABLES)
    + f"    if (n > 90) {{ block_{i}.name = \"\"; }}\n    return sum + len(block_{i}.name);\n}}\n"
    for i in reversed(range(VARIABLES))
) + "\n@export pub fn length() -> u64 { return length_0(0); }\n"
HOST = """import std.io;
import std.lib;

pub fn main() -> i32
{
    let (a, a_ok) = lib.open("lane-out/game/copy1.dll");
    let (b, b_ok) = lib.open("lane-out/game/copy2.dll");
    if (!a_ok || !b_ok) { io.print(f"loaded {a_ok} {b_ok}\\n"); return 1; }
    var l = b;
    let (length, ok) = lib.symbol(fn () -> u64, &l, "length");
    if (!ok) { return 2; }
    io.print(f"length {length()}\\n");
    return 0;
}
"""


def wrong_relocations(path):
    """Base relocations that are not a 64-bit address inside the image, or padding."""
    d = path.read_bytes()
    pe = struct.unpack_from("<I", d, 0x3C)[0]
    count, optional = struct.unpack_from("<H", d, pe + 6)[0], struct.unpack_from("<H", d, pe + 20)[0]
    size_of_image = struct.unpack_from("<I", d, pe + 24 + 56)[0]
    table, size = struct.unpack_from("<II", d, pe + 24 + 152)
    for i in range(count):
        va, raw_size, raw = struct.unpack_from("<III", d, pe + 24 + optional + 40 * i + 12)
        if va <= table < va + raw_size:
            at = table - va + raw
    end, wrong = at + size, []
    while at < end:
        page, block = struct.unpack_from("<II", d, at)
        for (v,) in struct.iter_unpack("<H", d[at + 8:at + block]):
            if v >> 12 not in (0, 10) or (v >> 12 == 10 and page + (v & 4095) + 8 > size_of_image):
                wrong.append((hex(page), v >> 12))
        at += block
    return wrong


def test(p, *flags):
    for name in ("lane.exe", "lane_cpu.obj"):
        shutil.copyfile(COMPILER.parent / name, p / name)
    for name, text in {"project.lane": PROJECT, "game/game.lane": GAME, "host/main.lane": HOST}.items():
        (p / name).parent.mkdir(parents=True, exist_ok=True)
        (p / name).write_text(text)
    r = subprocess.run([p / "lane.exe", "build", p, *flags], text=True, capture_output=True,
                       env=dict(os.environ, LANE_STD=str(ROOT / "std")), cwd=p)
    assert r.returncode == 0, r.stdout + r.stderr
    dll = p / "lane-out/game/game.dll"
    for copy in ("copy1.dll", "copy2.dll"):
        shutil.copyfile(dll, dll.parent / copy)
    r = subprocess.run([p / "lane-out/host/host.exe"], text=True, capture_output=True, cwd=p)
    wrong = wrong_relocations(dll)
    said = " ".join(r.stdout.split())
    expected = sum(len(f"block {i}") for i in range(VARIABLES))
    assert not wrong and said == f"length {expected}", (flags, "wrong relocations", wrong, "host says", said)


for flags in ((), ("--release",)):
    with tempfile.TemporaryDirectory() as d:
        test(Path(d), *flags)
print("data relocs: ok")
