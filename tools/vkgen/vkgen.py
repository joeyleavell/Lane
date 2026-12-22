"""vkgen: Lane bindings for Vulkan, from the Khronos registry (vk.xml).

    python tools/vkgen/vkgen.py [path/to/vk.xml]

Writes std/vk/vk.lane (the bindings) and tests/run/vk_layout.lane (every
struct's size and alignment, as C has them). With no path it reads the
registry of the Vulkan SDK in VULKAN_SDK.

What it covers: Vulkan 1.0 to 1.3 core, and the extensions in EXTENSIONS. Every
name is spelled as in C (vkCreateBuffer, VkBufferCreateInfo,
VK_FORMAT_R8G8B8A8_UNORM); a member or parameter whose name is a Lane keyword
gets a trailing underscore (type_). Shapes:

    handles             pub type VkBuffer = u64;
    enums, flag bits    pub type VkFormat = i32;  pub const VK_FORMAT_...: VkFormat = 37;
    flags               pub type VkBufferUsageFlags = u32;
    structs             C layout; sType defaults to the struct's own value
    unions              a struct holding the largest member
    function pointers   *const void
    commands            @link("vulkan-1") pub extern "C" fn vkCreateBuffer(...) -> VkResult;
    bit fields          one u32 for each 32 bits, named after its fields: instanceCustomIndex_mask

The Vulkan loader exports only the core and the window-system commands. The commands of the
other extensions (LOADED) get a function type instead, for a pointer from vkGetDeviceProcAddr:

    pub type PFN_vkCreateAccelerationStructureKHR = extern "C" fn(...) -> VkResult;
"""

import os
import re
import subprocess
import sys
import xml.etree.ElementTree as ET

MAX_VERSION = (1, 3)
LOADED = ["VK_KHR_deferred_host_operations", "VK_KHR_acceleration_structure", "VK_KHR_ray_query"]
EXTENSIONS = ["VK_KHR_surface", "VK_KHR_swapchain", "VK_KHR_win32_surface"] + LOADED

LANE_KEYWORDS = set("""fn spmd kernel struct packed enum resources const let var if else for while foreach in
switch case default break continue return defer uniform varying comptime import as pub extern group_shared
true false type undefined fast test bench null""".split())

C_TYPES = {
    "void": "void", "char": "u8", "float": "f32", "double": "f64", "int": "i32",
    "int8_t": "i8", "uint8_t": "u8", "int16_t": "i16", "uint16_t": "u16", "int32_t": "i32", "uint32_t": "u32",
    "int64_t": "i64", "uint64_t": "u64", "size_t": "u64",
}
SIZES = {"void": (0, 1), "u8": (1, 1), "i8": (1, 1), "u16": (2, 2), "i16": (2, 2), "u32": (4, 4), "i32": (4, 4),
         "f32": (4, 4), "u64": (8, 8), "i64": (8, 8), "f64": (8, 8)}
# Platform types the included extensions use.
PLATFORM = {"HINSTANCE": "*void", "HWND": "*void", "HMONITOR": "*void", "HANDLE": "*void", "DWORD": "u32",
            "LPCWSTR": "*const u16", "SECURITY_ATTRIBUTES": None}


def wants_api(el):
    api = el.get("api")
    return api is None or "vulkan" in api.split(",")


def text_of(el):
    """An element's text, without its <comment>s."""
    parts = [el.text or ""]
    for ch in el:
        if ch.tag != "comment":
            parts.append("".join(ch.itertext()))
        parts.append(ch.tail or "")
    return "".join(parts)


def ident(name):
    return name + "_" if name in LANE_KEYWORDS else name


class Registry:
    def __init__(self, path):
        self.root = ET.parse(path).getroot()
        self.types = {}      # name -> element
        for t in self.root.find("types"):
            if t.tag != "type" or not wants_api(t):
                continue
            nm = t.find("name") if t.find("name") is not None else t.find("proto/name")
            name = t.get("name") or (nm.text if nm is not None else None)
            if name:
                self.types[name] = t
        self.commands = {}
        for c in self.root.find("commands"):
            if not wants_api(c):
                continue
            if c.get("alias"):
                self.commands[c.get("name")] = c
            else:
                self.commands[c.find("proto/name").text] = c
        self.enum_blocks = {}
        self.constants = {}  # API constants: name -> element
        for e in self.root.findall("enums"):
            if e.get("name") == "API Constants":
                for v in e.findall("enum"):
                    self.constants[v.get("name")] = v
            else:
                self.enum_blocks[e.get("name")] = e

        self.want_types, self.want_commands, self.want_enums = [], [], []
        self.loaded = set()      # commands the loader does not export
        self.extra_values = {}   # enum type -> [(name, value or alias)]
        for f in self.root.findall("feature"):
            if not wants_api(f):
                continue
            number = tuple(int(x) for x in f.get("number").split("."))
            if number > MAX_VERSION:
                continue
            self.take(f, None)
        for x in self.root.find("extensions"):
            if x.get("name") in EXTENSIONS:
                self.take(x, int(x.get("number")), x.get("name") in LOADED)

    def take(self, block, extnumber, loaded=False):
        for req in block.findall("require"):
            if not wants_api(req):
                continue
            for el in req:
                if not wants_api(el):
                    continue
                name = el.get("name")
                if el.tag == "type":
                    self.want_types.append(name)
                elif el.tag == "command":
                    self.want_commands.append(name)
                    if loaded:
                        self.loaded.add(name)
                elif el.tag == "enum":
                    ext = el.get("extends")
                    if ext:
                        self.extra_values.setdefault(ext, []).append(self.enum_value(el, extnumber))
                    elif name in self.constants:
                        self.want_enums.append(name)
                    elif el.get("value") is not None:   # an extension's own constant: *_SPEC_VERSION, *_EXTENSION_NAME
                        self.want_enums.append((name, el.get("value")))

    def enum_value(self, el, extnumber):
        name = el.get("name")
        if el.get("alias"):
            return (name, None, el.get("alias"))
        if el.get("bitpos") is not None:
            return (name, 1 << int(el.get("bitpos")), None)
        if el.get("value") is not None:
            return (name, int(el.get("value"), 0), None)
        n = int(el.get("extnumber") or extnumber)
        v = 1000000000 + (n - 1) * 1000 + int(el.get("offset"))
        return (name, -v if el.get("dir") == "-" else v, None)


class Gen:
    def __init__(self, reg):
        self.reg = reg
        self.out = []
        self.emitted = set()
        self.layout = {}       # lane type name -> (size, align)
        self.structs = []      # names, in emission order (for the layout test)
        self.type_of_enum = {} # enum type name -> lane backing

    # The Lane spelling of a type named in vk.xml, emitting it first if needed.
    def base(self, name):
        if name in C_TYPES:
            return C_TYPES[name]
        if name in PLATFORM:
            if PLATFORM[name] is None:
                raise SystemExit("vkgen: platform type %s is not supported" % name)
            self.emit_platform(name)
            return name
        self.emit_type(name)
        return name

    def size_of(self, lane):
        if lane.startswith("*"):
            return (8, 8)
        m = re.match(r"\[(\d+)\](.*)", lane)
        if m:
            s, a = self.size_of(m.group(2))
            return (s * int(m.group(1)), a)
        if lane in SIZES:
            return SIZES[lane]
        return self.layout[lane]

    def emit_platform(self, name):
        if name in self.emitted:
            return
        self.emitted.add(name)
        self.out.append("pub type %s = %s;" % (name, PLATFORM[name]))
        self.layout[name] = self.size_of(PLATFORM[name])

    def emit_type(self, name):
        if name in self.emitted:
            return
        t = self.reg.types.get(name)
        if t is None:
            raise SystemExit("vkgen: unknown type " + name)
        self.emitted.add(name)
        cat = t.get("category")
        alias = t.get("alias")
        if alias:
            target = self.base(alias)
            self.out.append("pub type %s = %s;" % (name, target))
            self.layout[name] = self.size_of(target)
            if alias in self.type_of_enum:
                self.type_of_enum[name] = self.type_of_enum[alias]
            return
        if cat == "basetype":
            ty = t.find("type")
            if ty is None:
                raise SystemExit("vkgen: opaque base type " + name)
            text = "".join(t.itertext())
            lane = C_TYPES[ty.text]
            if "*" in text:
                lane = "*void"
            self.out.append("pub type %s = %s;" % (name, lane))
            self.layout[name] = self.size_of(lane)
        elif cat == "bitmask":
            backing = self.base(t.find("type").text)   # VkFlags or VkFlags64
            self.out.append("pub type %s = %s;" % (name, backing))
            self.layout[name] = self.size_of(backing)
            bits = t.get("requires") or t.get("bitvalues")
            if bits:
                self.emit_type(bits)
        elif cat == "handle":
            self.out.append("pub type %s = u64;" % name)
            self.layout[name] = (8, 8)
        elif cat == "enum":
            self.emit_enum(name)
        elif cat == "funcpointer":
            self.out.append("pub type %s = *const void;" % name)
            self.layout[name] = (8, 8)
        elif cat in ("struct", "union"):
            self.emit_struct(t, cat == "union")
        elif cat == "include" or cat == "define" or cat is None:
            if name in C_TYPES:
                return
            raise SystemExit("vkgen: type %s (%s) is not supported" % (name, cat))
        else:
            raise SystemExit("vkgen: category %s (%s) is not supported" % (cat, name))

    def emit_enum(self, name):
        block = self.reg.enum_blocks.get(name)
        wide = block is not None and block.get("bitwidth") == "64"
        backing = "u64" if wide else ("u32" if block is not None and block.get("type") == "bitmask" else "i32")
        self.type_of_enum[name] = backing
        self.out.append("pub type %s = %s;" % (name, backing))
        self.layout[name] = self.size_of(backing)
        values = []
        if block is not None:
            for v in block.findall("enum"):
                if not wants_api(v):
                    continue
                values.append(self.reg.enum_value(v, None))
        seen = set()
        for nm, val, alias in values + self.reg.extra_values.get(name, []):
            if nm in seen:
                continue
            seen.add(nm)
            if alias:
                self.out.append("pub const %s: %s = %s;" % (nm, name, alias))
            else:
                if backing != "i32" and val < 0:
                    val &= (1 << (64 if wide else 32)) - 1
                self.out.append("pub const %s: %s = %s;" % (nm, name, hex(val) if backing != "i32" else val))

    def member_type(self, m):
        ty = m.find("type").text
        name = m.find("name").text
        text = text_of(m)
        after_name = text.split(name, 1)[1] if name in text else ""
        before_name = text.split(name, 1)[0]
        lane = self.base(ty)
        stars = before_name.count("*")
        # const T*        -> *const T;  const char* const* -> *const *const u8
        consts = before_name.replace(ty, "", 1)
        if stars == 1:
            lane = ("*const " if before_name.strip().startswith("const") else "*") + lane
        elif stars == 2:
            inner_const = "const" in before_name.split("*")[0]
            outer_const = "const" in before_name.split("*")[1]
            lane = ("*const " if outer_const else "*") + ("*const " if inner_const else "*") + lane
        elif stars > 2:
            raise SystemExit("vkgen: %s has %d levels of pointer" % (name, stars))
        _ = consts
        dims = re.findall(r"\[([^\]]+)\]", after_name)
        enum = m.find("enum")
        for d in reversed(dims):
            d = d.strip()
            if not d.isdigit():
                c = self.reg.constants[enum.text if enum is not None else d]
                d = c.get("value")
            lane = "[%s]%s" % (d, lane)
        return name, lane

    def emit_struct(self, t, union):
        name = t.get("name")
        members = []
        used = 0     # bits taken of the last member, when it holds bit fields
        for m in t.findall("member"):
            if not wants_api(m):
                continue
            mname, lane = self.member_type(m)
            bits = re.search(r":\s*(\d+)\s*$", text_of(m).strip())
            if bits:    # bit fields: C packs them from the low bits of a 32-bit word
                bits = int(bits.group(1))
                if union or self.size_of(lane) != (4, 4):
                    raise SystemExit("vkgen: bit field %s.%s" % (name, mname))
                if used and used + bits <= 32:
                    members[-1] = (members[-1][0] + "_" + mname, "u32", None)
                    used += bits
                else:
                    members.append((ident(mname), "u32", None))
                    used = bits
                continue
            used = 0
            members.append((ident(mname), lane, m.get("values")))
        size = align = 0
        if union:
            best = max(members, key=lambda x: self.size_of(x[1])[0])
            for _, lane, _ in members:
                s, a = self.size_of(lane)
                size, align = max(size, s), max(align, a)
            members = [best]
            size = (size + align - 1) // align * align
        else:
            for _, lane, _ in members:
                s, a = self.size_of(lane)
                size = (size + a - 1) // a * a + s
                align = max(align, a)
            size = (size + align - 1) // align * align
        self.layout[name] = (size, align)
        self.structs.append(name)
        lines = ["pub struct %s {%s" % (name, "   // a union: its largest member" if union else "")]
        for mname, lane, values in members:
            default = " = %s" % values.split(",")[0] if values and lane == "VkStructureType" else ""
            lines.append("    %s: %s%s," % (mname, lane, default))
        lines.append("}")
        self.out.append("\n".join(lines))

    def emit_constant(self, item):
        if isinstance(item, tuple):   # an extension's own constant
            name, value = item
            if value.startswith('"'):
                self.out.append("pub const %s: []const u8 = %s;" % (name, value))
            else:
                self.out.append("pub const %s: u32 = %s;" % (name, value))
            return
        c = self.reg.constants[item]
        if c.get("alias"):
            self.out.append("pub const %s = %s;" % (item, c.get("alias")))
            return
        ctype = C_TYPES[c.get("type")]
        v = c.get("value").strip("()")
        if v.startswith("~"):
            n = int(v[1:].rstrip("ULL").rstrip("U").rstrip("L"))
            bits = 64 if v.endswith("ULL") else 32
            v = hex(((1 << bits) - 1) ^ n)
        elif v.endswith("F") or v.endswith("f"):
            v = v[:-1]
        elif v.endswith("U"):
            v = v[:-1]
        self.out.append("pub const %s: %s = %s;" % (item, ctype, v))

    def emit_command(self, name):
        c = self.reg.commands[name]
        target = c
        if c.get("alias"):
            target = self.reg.commands[c.get("alias")]
        proto = target.find("proto")
        ret = proto.find("type").text
        params = []
        for p in target.findall("param"):
            if not wants_api(p):
                continue
            pname, lane = self.member_type(p)
            if lane.startswith("["):     # const float blendConstants[4]: a pointer in C
                lane = "*const " + re.sub(r"^\[\d+\]", "", lane)
            params.append("%s: %s" % (ident(pname), lane))
        rlane = "" if ret == "void" else " -> " + self.base(ret)
        if "*" in "".join(proto.itertext()):
            raise SystemExit("vkgen: %s returns a pointer" % name)
        if name in self.reg.loaded:
            types = ", ".join(p.split(": ", 1)[1] for p in params)
            self.out.append('pub type PFN_%s = extern "C" fn (%s)%s;' % (name, types, rlane))
            return
        self.out.append('@link("vulkan-1") pub extern "C" fn %s(%s)%s;' % (name, ", ".join(params), rlane))

    def run(self):
        self.out.append("pub type VkFlags = u32;\npub type VkFlags64 = u64;")
        self.emitted.update(["VkFlags", "VkFlags64"])
        self.layout["VkFlags"] = (4, 4)
        self.layout["VkFlags64"] = (8, 8)
        for item in self.reg.want_enums:
            self.emit_constant(item)
        for t in self.reg.want_types:
            if t in C_TYPES or t in PLATFORM or self.reg.types.get(t) is None:
                continue
            cat = self.reg.types[t].get("category")
            if cat in ("include", "define"):
                continue
            self.emit_type(t)
        for c in self.reg.want_commands:
            if c not in self.emitted:
                self.emitted.add(c)
                self.emit_command(c)


HEADER = """// std.vk: Vulkan 1.3, called directly. Generated by tools/vkgen from vk.xml
// (%s): do not edit.
//
// Names are spelled as in C: vk.vkCreateBuffer, vk.VkBufferCreateInfo,
// vk.VK_FORMAT_R8G8B8A8_UNORM. A member named like a Lane keyword ends in '_'
// (type_). Handles are u64 (VK_NULL_HANDLE is 0); enums and flags are integer
// types with constants. A struct's sType defaults to its own value; end a
// literal with '..' to zero the rest, as C's = { ... } does:
//
//     let info = vk.VkBufferCreateInfo{ size = 1024, usage = vk.VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, .. };
//     var buffer: vk.VkBuffer = 0;
//     let r = vk.vkCreateBuffer(device, &info, null, &buffer);
//
// Executables link vulkan-1.lib (from the SDK in VULKAN_SDK); lane run loads
// vulkan-1.dll. Covered: 1.0 to 1.3 core, %s.
//
// The loader does not export the acceleration structure and ray query commands: they are
// types here (PFN_vkCreateAccelerationStructureKHR), for pointers from vkGetDeviceProcAddr.

pub const VK_NULL_HANDLE: u64 = 0;
pub fn VK_MAKE_API_VERSION(variant: u32, major: u32, minor: u32, patch: u32) -> u32 {
    return (variant << 29) | (major << 22) | (minor << 12) | patch;
}
pub const VK_API_VERSION_1_0: u32 = (1 << 22);
pub const VK_API_VERSION_1_1: u32 = (1 << 22) | (1 << 12);
pub const VK_API_VERSION_1_2: u32 = (1 << 22) | (2 << 12);
pub const VK_API_VERSION_1_3: u32 = (1 << 22) | (3 << 12);
"""


def main():
    path = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.environ["VULKAN_SDK"], "share", "vulkan", "registry", "vk.xml")
    reg = Registry(path)
    g = Gen(reg)
    g.run()
    version = "unknown"
    for t in reg.root.find("types"):
        if t.get("category") == "define" and t.find("name") is not None and t.find("name").text == "VK_HEADER_VERSION":
            version = "header version " + "".join(t.itertext()).split()[-1]
    root = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
    os.makedirs(os.path.join(root, "std", "vk"), exist_ok=True)
    with open(os.path.join(root, "std", "vk", "vk.lane"), "w", newline="\n", encoding="utf-8") as f:
        f.write(HEADER % (version, ",\n// ".join(", ".join(EXTENSIONS[i:i + 3]) for i in range(0, len(EXTENSIONS), 3))))
        f.write("\n".join(g.out))
        f.write("\n")
    with open(os.path.join(root, "tests", "run", "vk_layout.lane"), "w", newline="\n", encoding="utf-8") as f:
        f.write("// Every std.vk struct has C's size and alignment. Generated by tools/vkgen.\n\n")
        f.write("import std.vk;\n\ntest \"C layout\" {\n")
        for s in g.structs:
            size, align = g.layout[s]
            f.write("    static_assert(size_of(vk.%s) == %d && align_of(vk.%s) == %d, \"vk.%s\");\n" % (s, size, s, align, s))
        f.write("}\n")
    with open(os.path.join(root, "tools", "vkgen", "layout_check.c"), "w", newline="\n") as f:
        f.write("// The same sizes from C, to check vkgen's layout: built and run by hand.\n")
        f.write("#define VK_USE_PLATFORM_WIN32_KHR\n#include <vulkan/vulkan.h>\n#include <stdio.h>\n#include <stddef.h>\n")
        f.write("#include <stdalign.h>\nint main(void) {\n    int bad = 0;\n")
        for s in g.structs:
            size, align = g.layout[s]
            f.write('    if (sizeof(%s) != %d || alignof(%s) != %d) { printf("%s: C has %%zu/%%zu\\n", sizeof(%s), alignof(%s)); bad++; }\n'
                    % (s, size, s, align, s, s, s))
        f.write('    printf("%d structs, %%d differ\\n", bad);\n    return bad != 0;\n}\n' % len(g.structs))
    print("std/vk/vk.lane: %d declarations, %d structs, %d commands" % (len(g.out), len(g.structs), len(set(reg.want_commands))))
    # In lane fmt's layout, as the pre-commit hook would leave them.
    lane = os.path.join(root, "bin", "lane.exe")
    outputs = [os.path.join(root, "std", "vk", "vk.lane"), os.path.join(root, "tests", "run", "vk_layout.lane")]
    if not os.path.exists(lane) or subprocess.run([lane, "fmt"] + outputs, stdout=subprocess.DEVNULL).returncode != 0:
        print("warning: not formatted (build bin\\lane.exe, then run lane fmt on std/vk and tests/run/vk_layout.lane)")


if __name__ == "__main__":
    main()
