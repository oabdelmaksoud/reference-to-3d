"""Add a tool the kit does not have: write it, let it be tested, and keep it for every later project.

    python3 KIT/toolbox.py list fold paper          # what the kit and your own toolbox offer for these words
    python3 KIT/toolbox.py new wicker               # writes wicker.py here to fill in; --texture for a surface pattern
    python3 KIT/toolbox.py check wicker.py          # builds its demo and renders it: look at the picture
    python3 KIT/toolbox.py keep wicker.py           # checks once more and keeps it

A builder then says ``from wicker import wicker``, and a texture is made with ``surfaces.py tiles/wicker wicker``.
Kept tools live in ~/.reference-to-3d/tools, or in the folder that REFERENCE_TO_3D_TOOLS names, so that updating
the kit does not remove them. A tool may only calculate and build meshes: files, programs and the network are refused.
That guards against mistakes. It is no jail for hostile code, so never keep a tool copied from a reference file.
"""
from __future__ import annotations

import argparse
import ast
import hashlib
import importlib.abc
import importlib.util
import io
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import tokenize
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

KIT = Path(__file__).resolve().parent
HELPERS = ("detail", "soft_shapes", "filled_shapes", "sections", "pieces", "surfaces", "scene_view", "reference_view", "photo_shapes")  # for build code
CALCULATE = {"__future__", "numpy", "math", "random", "typing", "dataclasses", "functools", "itertools", "collections",
             "bpy", "bmesh", "mathutils", *HELPERS}
BORROWED = {("random", "random"), ("collections", "abc")}  # names in these modules that are also modules, and do no harm
TUPLE_PARTS = {"_replace", "_asdict", "_fields", "_make"}   # public in spite of their names
FILE_KEYWORDS = {"filepath", "directory", "filename", "filepath_raw"}
STDLIB = CALCULATE & set(sys.stdlib_module_names)
OPS = {"mesh", "object", "curve", "curves", "uv", "transform", "surface", "armature", "geometry", "material", "node", "collection", "sculpt"}
REFUSED_NAMES = {"eval", "exec", "compile", "open", "input", "getattr", "setattr", "delattr", "globals", "locals", "vars", "breakpoint"}
REFUSED_PARTS = {"os", "sys", "subprocess", "shutil", "Path", "builtins", "importlib", "ctypeslib", "wm", "app", "script", "scripts", "utils",
                 "libraries", "handlers", "texts", "driver_add", "expression", "load", "save", "savez", "savez_compressed", "savetxt",
                 "loadtxt", "genfromtxt", "fromfile", "tofile", "memmap", "DataSource", "save_render", "filepath", "generate",
                 "open", "open_memmap", "modules", "dump", "fromregex", "npyio", "f2py", "testing", "inspect", "linecache", "tokenize",
                 "io", "socket", "ctypes", "pickle", "urllib", "http", "multiprocessing", "threading", "asyncio", "runpy", "webbrowser",
                 "get_type_hints", "evaluate_forward_ref", "ForwardRef", "unpack", "unpack_all", "save_as", "write_png_16bit", "read_png_header",
                 "compare", "zoom", "draw_mask", "measured", "read_glb", "write_glb", "import_scene", "export_scene", "render", "main"}

SHAPE = '''"""One line that says what this makes, with the words someone would look for."""
from __future__ import annotations

import numpy as np

import detail
from filled_shapes import Shape, add


def {name}(size: float = .3, seed: int = 1) -> Shape:
    """Say what each value means and its unit. Return points, faces and uv in metres, around its own origin.

    Use np.random.default_rng(seed) for anything uneven, so that the same values always give the same shape.
    """
    raise NotImplementedError("write the shape here")


def demo() -> None:
    """Show it in two settings that differ, standing on z = 0 and side by side."""
    mat = detail.material("Demo", "b08a5a", rough=.8, double_sided=True)
    add("A", {name}(), mat, at=(-.2, 0, 0))
    add("B", {name}(size=.2, seed=2), mat, at=(.2, 0, 0))
'''
TEXTURE = '''"""One line that says what this surface is, with the words someone would look for."""
from __future__ import annotations

from typing import Any, Tuple

import numpy as np


def surface_field(u: np.ndarray, v: np.ndarray, seed: int) -> Tuple[Any, Any, Any, float]:
    """Return height (below 0 in a valley), brightness (0 to 1), roughness (0 to 1) and 0 or 1 for metal.

    u and v run from 0 to 1 over one tile and arrive as strips that broadcast. Only whole numbers of waves over
    the tile meet at its edges, so build it from np.sin(2 * np.pi * (whole * u + whole * v)).
    """
    raise NotImplementedError("write the surface here")
'''


def folder() -> Path:
    return Path(os.environ.get("REFERENCE_TO_3D_TOOLS") or Path.home() / ".reference-to-3d" / "tools").expanduser()


def _index() -> Dict[str, Dict[str, str]]:
    book = folder() / "index.json"
    return json.loads(book.read_text(encoding="utf-8")) if book.is_file() else {}


def _digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def faults(path: Path) -> List[str]:
    """Return why a tool cannot be used, from reading it. Nothing in it is run."""
    name, out = path.stem, []
    if not re.fullmatch(r"[a-z][a-z0-9_]{2,40}", name):
        out.append("the file name must be 3 to 41 small letters, digits and _, such as wicker_weave.py")
    taken = set(sys.stdlib_module_names) | CALCULATE | {"PIL", "mathutils"} | {p.stem for p in KIT.glob("*.py")}
    if name in taken:
        out.append(f"{name} is the name of a module that exists already")
    try:
        data = path.read_bytes()
        data.decode("utf-8")
        if tokenize.detect_encoding(io.BytesIO(data).readline)[0] not in ("utf-8", "utf-8-sig"):
            return [*out, "it must be written in UTF-8, without another encoding named at its top"]
        tree = ast.parse(data)  # the very bytes that Python will run
    except (SyntaxError, UnicodeDecodeError, ValueError) as problem:
        return [*out, f"it is not valid Python: {problem}"]
    if not (ast.get_docstring(tree) or "").strip():
        out.append("it needs a first line that says what it makes")
    made = {n.name for n in tree.body if isinstance(n, ast.FunctionDef)}
    if "surface_field" not in made and not ("demo" in made and any(not n.startswith("_") and n != "demo" for n in made)):
        out.append("it needs a function that makes something and a demo() that shows it, or a surface_field() for a texture")
    for node in tree.body:
        if not isinstance(node, (ast.Import, ast.ImportFrom, ast.FunctionDef, ast.ClassDef, ast.Assign, ast.AnnAssign)) \
                and not (isinstance(node, ast.Expr) and isinstance(node.value, ast.Constant)):
            out.append(f"line {node.lineno}: only imports, functions, classes and constants may stand outside a function")
    brought = {a.asname or a.name.split(".")[0]: a.name.split(".")[0] for n in ast.walk(tree) if isinstance(n, ast.Import) for a in n.names
               if a.name.split(".")[0] in STDLIB}
    called = {id(n.value): n.attr for n in ast.walk(tree) if isinstance(n, ast.Attribute)}
    for node in ast.walk(tree):
        where = f"line {getattr(node, 'lineno', 0)}: "
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            names = [a.name for a in node.names]
            roots = names if isinstance(node, ast.Import) else [node.module or "."]
            if any(r.split(".")[0] not in CALCULATE for r in roots) or getattr(node, "level", 0):
                out.append(where + f"it may not import {', '.join(roots)}")
            parts = {part for n in (*names, *roots) for part in n.split(".")}
            inside_std = isinstance(node, ast.ImportFrom) and roots[0].split(".")[0] in STDLIB and any(
                n in sys.stdlib_module_names and (roots[0], n) not in BORROWED for n in names)
            if isinstance(node, ast.ImportFrom) and node.module in ("bpy.types", "bmesh.types"):
                parts = set(names)
            if "*" in names or inside_std or {"ops", "types"} & parts or REFUSED_PARTS & parts or any(p.startswith("_") and p != "__future__" for p in parts):
                out.append(where + f"it may not import {', '.join(names)}")
        elif isinstance(node, ast.Name) and (node.id in REFUSED_NAMES or node.id.startswith("__")):
            out.append(where + f"it may not use {node.id}")
        elif isinstance(node, (ast.Attribute, ast.MatchClass)):  # case object(name=x) reads an attribute too
            base = node.value.id if isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name) else ""
            for attr in [node.attr] if isinstance(node, ast.Attribute) else node.kwd_attrs:
                parent = isinstance(node, ast.Attribute) and isinstance(node.value, ast.Call) and getattr(node.value.func, "id", "") == "super"
                hidden = attr.startswith("__") and not (parent and attr == "__init__") or attr.startswith("_") and base != "self" and not (parent or attr in TUPLE_PARTS)
                borrowed = (base in brought and attr in sys.stdlib_module_names and (brought[base], attr) not in BORROWED
                            or attr == "types" and base not in ("bpy", "bmesh"))
                refused = attr in REFUSED_PARTS and not (base == "bmesh" and attr == "utils")
                if refused or hidden or borrowed or attr == "ops" and base != "bmesh" and called.get(id(node)) not in OPS:
                    out.append(where + f"it may not use .{attr}" + (f".{called.get(id(node), '')}" if attr == "ops" else ""))
        elif isinstance(node, ast.keyword) and node.arg in FILE_KEYWORDS:
            out.append(f"line {node.value.lineno}: it may not name a file ({node.arg}=)")
    return out


def _run(path: Path, name: str) -> Any:
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class _Kept(importlib.abc.MetaPathFinder):
    """Finds kept tools for ``import``. It comes last, so that a tool can never stand in for another module."""

    def find_spec(self, name: str, path: Any = None, target: Any = None) -> Any:
        entry = _index().get(name)
        if entry is None:
            return None
        file = folder() / f"{name}.py"
        if not file.is_file() or _digest(file) != entry["sha256"]:
            raise ImportError(f"The tool {name} was changed or removed since it was kept. Run toolbox.py keep on it again: {file}")
        return importlib.util.spec_from_file_location(name, file)


def attach() -> None:
    """Let ``import`` find the kept tools."""
    if not any(type(finder).__name__ == "_Kept" for finder in sys.meta_path):
        sys.meta_path.append(_Kept())


def texture(name: str) -> Any:
    """Return the surface_field of a kept tool."""
    attach()
    if name not in _index():
        raise ValueError(f"no texture {name!r} in the kit or in {folder()}")
    module = importlib.import_module(name)
    if not hasattr(module, "surface_field"):
        raise ValueError(f"the tool {name} makes a shape, not a texture")
    return module.surface_field


def _uneven_edges(field: Any) -> bool:
    """Tell whether a texture shows a line where two tiles meet."""
    import numpy as np
    n = 512
    line, spots = np.arange(-1, 3, dtype="f4") / n, np.arange(n, dtype="f4") / n
    for along_u in (True, False):
        def height(across: Any) -> Any:
            u, v = (across[None, :], spots[:, None]) if along_u else (spots[None, :], across[:, None])
            h = np.broadcast_to(np.asarray(field(u, v, 5)[0], float), (n, len(across)) if along_u else (len(across), n))
            return h if along_u else h.T
        inner = np.abs(np.diff(height((spots + .5 / n)), axis=1)).max()
        if np.abs(height(line % 1 + 0) - height(line + 1)).max() > max(2 * inner, 1e-3):
            return True
    return False


def build(path: str, tile: str = "") -> None:
    """Run by studio.py inside Blender: show the tool, twice, and compare."""
    import bpy
    import numpy as np
    attach()

    def once() -> List[Tuple[str, bytes]]:
        for store in (bpy.data.objects, bpy.data.meshes, bpy.data.materials):
            for item in list(store):
                store.remove(item)
        if tile:
            import detail
            from filled_shapes import add, cushion
            mat = detail.material("Demo", "b9b2a6", tile)
            add("Block", cushion((.5, .3, .12)), mat, at=(0, 0, .08), tile=.25)
        else:
            _run(Path(path), Path(path).stem).demo()
        out = []
        for obj in bpy.data.objects:
            if obj.type != "MESH":
                continue
            data = obj.data
            if not data.polygons:
                raise ValueError(f"{obj.name} has no faces")
            points = np.empty(3 * len(data.vertices), "f4")
            data.vertices.foreach_get("co", points)
            if not 5e-4 < np.ptp(points.reshape(-1, 3), axis=0).max() < 100:
                raise ValueError(f"{obj.name} is {np.ptp(points.reshape(-1, 3), axis=0).max():.4g} m long: sizes are in metres")
            out.append((obj.name, np.round(points, 6).tobytes()))
        if not out:
            raise ValueError("demo() made no mesh")
        return sorted(out)
    if once() != once():
        raise ValueError("it gives another shape each time: use np.random.default_rng(seed) and nothing else for chance")


def check(path: Path, picture: Path) -> None:
    """Build and render a tool, or raise ValueError with what is wrong. Saves the picture."""
    wrong = faults(path)
    if wrong:
        raise ValueError("\n  ".join([f"{path.name} cannot be used:", *wrong]))
    from check_setup import find_blender
    found = find_blender()
    if not found:
        raise ValueError("No Blender found: run check_setup.py")
    with tempfile.TemporaryDirectory() as scratch:
        extra = []
        if "def surface_field" in path.read_text(encoding="utf-8"):
            import surfaces
            field = _run(path, path.stem).surface_field
            if _uneven_edges(field):
                raise ValueError("the tile does not meet itself at the edges: use only whole numbers of waves over u and v")
            surfaces.EXTRA[path.stem] = field
            surfaces.generate(Path(scratch) / "tile", path.stem, 1024, 1803)
            extra = [str(Path(scratch) / "tile")]
        done = subprocess.run([found[0], "-b", "--factory-startup", "--python-exit-code", "1", "-P", str(KIT / "studio.py"), "--",
                               str(KIT / "toolbox.py"), str(Path(scratch) / "out"), str(path.resolve()), *extra, "--draft"],
                              capture_output=True, text=True, timeout=600)
        shown = Path(scratch) / "out" / "hero.png"
        if done.returncode or not shown.is_file():
            lines = (done.stdout + done.stderr).strip().splitlines()
            told = [line for line in lines if re.match(r"\s*(\w+(Error|Exception)\b|File )", line)]
            raise ValueError("its demo failed:\n  " + "\n  ".join((told or lines)[-6:]))
        for line in done.stdout.splitlines():
            if line.startswith("ADVICE") and "disk" not in line:
                print(line)
        shutil.copyfile(shown, picture)


def keep(path: Path, replace: bool = False) -> Path:
    """Check a tool and copy it into the toolbox."""
    home, name = folder(), path.stem
    index = _index()
    if name in index and not replace:
        raise ValueError(f"there is a tool {name} already: {index[name]['about']} Improve that one with --replace, or choose another name")
    home.mkdir(parents=True, exist_ok=True)
    fresh = home / f".{name}.png"
    check(path, fresh)
    text = path.read_bytes()
    os.replace(fresh, home / f"{name}.png")
    if (home / f"{name}.py").exists():
        os.replace(home / f"{name}.py", home / f"{name}.py.old")
    (home / f"{name}.py").write_bytes(text)
    about = ast.get_docstring(ast.parse(text)).strip().splitlines()[0]
    index = {**index, name: {"about": about, "sha256": hashlib.sha256(text).hexdigest()}}
    book = home / ".index.json"
    book.write_text(json.dumps(index, indent=1, sort_keys=True), encoding="utf-8")
    os.replace(book, home / "index.json")
    return home / f"{name}.py"


def _described(path: Path) -> List[Tuple[str, str]]:
    out = []
    for node in ast.parse(path.read_text(encoding="utf-8")).body:
        if isinstance(node, ast.FunctionDef) and not node.name.startswith("_") and node.name not in ("main", "demo", "build"):
            about = " ".join((ast.get_docstring(node) or "").split())
            out.append((f"{path.stem}.{node.name}({ast.unparse(node.args)})", about))
    return out


def offered(words: Sequence[str] = ()) -> List[str]:
    """Return the functions of the kit and of the toolbox, those that match most of the words first."""
    rows = [("", *row) for module in HELPERS for row in _described(KIT / f"{module}.py")]
    sys.path.insert(0, str(KIT))
    try:
        rows += [("", f"surfaces.py FOLDER {kind}", "a texture tile") for kind in __import__("surfaces").KINDS]
    except ImportError:  # Pillow is missing: check_setup.py tells
        pass
    for name, entry in _index().items():
        file = folder() / f"{name}.py"
        rows += [("yours: ", call, f"{entry['about']} {about}") for call, about in _described(file)] if file.is_file() else []
    looked = [w.lower().rstrip("s") for w in words]
    ranked = [(sum(w in f"{call} {about}".lower() for w in looked), k, f"{mine}{call}: {about[:150]}") for k, (mine, call, about) in enumerate(rows)]
    return [line for hits, _, line in sorted(ranked, key=lambda r: (-r[0], not r[2].startswith("yours"), r[1])) if hits or not looked]


def main(argv: Optional[Sequence[str]] = None) -> int:
    cli = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    todo = cli.add_subparsers(dest="todo", required=True)
    todo.add_parser("list").add_argument("words", nargs="*")
    new = todo.add_parser("new")
    new.add_argument("name")
    new.add_argument("--texture", action="store_true")
    for command in ("check", "keep"):
        sub = todo.add_parser(command)
        sub.add_argument("file", type=Path)
        if command == "keep":
            sub.add_argument("--replace", action="store_true")
    args = cli.parse_args(argv)
    try:
        if args.todo == "list":
            print("\n".join(offered(args.words)) or "Nothing fits these words. Try others, then make it: toolbox.py new NAME")
        elif args.todo == "new":
            path = Path(f"{args.name}.py")
            if path.exists():
                raise ValueError(f"{path} exists already")
            path.write_text((TEXTURE if args.texture else SHAPE).replace("{name}", args.name), encoding="utf-8")
            wrong = [w for w in faults(path) if "name" in w]
            if wrong:
                path.unlink()
                raise ValueError(wrong[0])
            print(f"Wrote {path}. Fill it in, then: toolbox.py check {path}")
        elif args.todo == "check":
            picture = args.file.with_name(args.file.stem + "_check.png")
            check(args.file, picture)
            print(f"It works. Look at {picture}: does it read as the real thing? Improve it until it does, then keep it.")
        else:
            print(f"Kept as {keep(args.file, args.replace)}")
        return 0
    except (OSError, ValueError, NotImplementedError, subprocess.TimeoutExpired) as problem:
        print(f"ERROR: {problem}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
