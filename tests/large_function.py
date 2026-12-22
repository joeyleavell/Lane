"""Run with python tests/large_function.py after build.bat: a function of many locals, each
live across every branch after it, compiles in a moment (a table that ignored a key's block
once made 500 of them take minutes)."""
from pathlib import Path
import subprocess
import tempfile

ROOT = Path(__file__).resolve().parents[1]
COUNT = 500


def main():
    lines = ["import std.io;", "fn next(k: u32) -> u32 { return k * 3; }", "pub fn main() -> i32", "{", "    var h: u32 = 0;"]
    lines += [f"    let v{i} = next({i}); if (h % 7 == {i % 7}) {{ h += v{i}; }}" for i in range(COUNT)]
    lines += [f"    h += v{i};" for i in range(COUNT)]
    lines += ['    io.print(f"{h}\\n");', "    return 0;", "}"]
    h = 0
    for i in range(COUNT):
        if h % 7 == i % 7:
            h += i * 3
    h += sum(i * 3 for i in range(COUNT))
    with tempfile.TemporaryDirectory() as d:
        p = Path(d) / "main.lane"
        p.write_text("\n".join(lines) + "\n")
        r = subprocess.run([ROOT / "bin/lane.exe", "run", p], text=True, capture_output=True, timeout=20)
        assert r.returncode == 0 and r.stdout.strip() == str(h), (h, r.stdout, r.stderr)
    print("a function of 500 locals across 500 branches: ok")


if __name__ == "__main__":
    main()
