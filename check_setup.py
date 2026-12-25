"""Check that this computer can run the kit, and print the commands to use. Changes nothing.

    python3 check_setup.py
"""
from __future__ import annotations

import importlib.util
import os
import platform
import re
import shlex
import shutil
import subprocess
import sys
from pathlib import Path
from typing import List, Optional, Tuple

KIT = Path(__file__).resolve().parent
OLDEST, NEWEST_TESTED = (4, 2), (5, 3)
FREE_GB = 5
USUAL_PLACES = (
    "/Applications/Blender*.app/Contents/MacOS/Blender",
    str(Path.home() / "Applications/Blender*.app/Contents/MacOS/Blender"),
    "/snap/bin/blender",
    "/opt/blender*/blender",
    "C:/Program Files/Blender Foundation/Blender*/blender.exe",
)


def on_path(name: str) -> Optional[str]:
    """Find a program in the absolute folders of PATH, never in the current folder, which Windows also searches."""
    folders = [f for f in os.environ.get("PATH", "").split(os.pathsep) if os.path.isabs(f)]
    found = shutil.which(name, path=os.pathsep.join(folders)) if folders else None
    if not found or not os.path.isabs(found):
        return None
    listed = {os.path.normcase(os.path.realpath(f)) for f in folders}
    return found if os.path.normcase(os.path.realpath(os.path.dirname(found))) in listed else None


def find_blender() -> List[str]:
    """Return the Blender programs on this computer, the one to prefer first."""
    found = [os.environ.get("BLENDER"), on_path("blender")]
    for pattern in USUAL_PLACES:
        root = Path(Path(pattern).anchor)
        if root.exists():
            found += sorted((str(p) for p in root.glob(str(Path(pattern).relative_to(root)))), reverse=True)
    return list(dict.fromkeys(p for p in found if p and Path(p).is_file()))


def command(*parts: str, windows: bool = os.name == "nt") -> str:
    """Return a command line to paste: into PowerShell on Windows, into any shell elsewhere."""
    if any(ord(c) < 32 for p in parts for c in p):
        raise ValueError("A path with a line break or control character cannot be pasted safely")
    if not windows:
        return " ".join(shlex.quote(p) for p in parts)
    return "& " + " ".join(p if re.fullmatch(r"[\w\-.,:/\\=]+", p) and "," not in p else "'" + re.sub("(['\u2018\u2019\u201a\u201b])", r"\1\1", p) + "'"
                           for p in parts)


def parse_version(text: str) -> Optional[Tuple[int, int]]:
    match = re.search(r"Blender (\d+)\.(\d+)", text)
    return (int(match[1]), int(match[2])) if match else None


def blender_version(program: str) -> Optional[Tuple[int, int]]:
    try:
        shown = subprocess.run([program, "--version"], capture_output=True, text=True, timeout=60)
    except (OSError, subprocess.TimeoutExpired):
        return None
    return parse_version(shown.stdout)


def main() -> int:
    problems, notes = [], []
    if sys.version_info < (3, 11):
        problems.append(f"Python {sys.version_info.major}.{sys.version_info.minor} is too old: use 3.11 or newer.")
    missing = [pip for pip, module in (("numpy", "numpy"), ("pillow", "PIL")) if not importlib.util.find_spec(module)]
    if missing:
        problems.append(f"Missing {' and '.join(missing)}. In a virtual environment, run: "
                        + command(sys.executable, "-m", "pip", "install", "-r", str(KIT / "requirements.txt")))
    checked = [(program, blender_version(program)) for program in find_blender()]
    usable = [(p, v) for p, v in checked if v and v >= OLDEST]
    if not usable:
        seen = "; ".join(f"{p} is {'.'.join(map(str, v)) if v else 'not working'}" for p, v in checked)
        problems.append(f"No Blender {OLDEST[0]}.{OLDEST[1]} or newer found{f' ({seen})' if seen else ''}. "
                        "Get it from blender.org, or set BLENDER to its path.")
    elif usable[0][1] > NEWEST_TESTED:
        notes.append(f"Blender {'.'.join(map(str, usable[0][1]))} is newer than the versions this kit was tested on.")
    free = shutil.disk_usage(Path.cwd()).free / 1e9
    if free < FREE_GB:
        notes.append(f"Only {free:.1f} GB of disk is free here: enough for 1024 tiles, not for 8K.")
    if not shutil.which("ffmpeg"):
        notes.append("ffmpeg is missing: rigging works, but may make no video reel.")

    from_system = sys.platform == "darwin" and int((platform.mac_ver()[0] or "0").split(".")[0]) >= 14
    if from_system and not shutil.which("xcrun"):
        notes.append("The Xcode command line tools are missing: objects are cut out of pictures by color, which is less exact on busy backdrops.")

    for text in problems:
        print("PROBLEM:", text)
    for text in notes:
        print("Note:", text)
    if usable:
        program, version = usable[0]
        run = (program, "-b", "--factory-startup", "--python-exit-code", "1", "-P")
        print(f"\nBlender {version[0]}.{version[1]}. Commands for this computer:")
        print("  build  ", command(*run, str(KIT / "studio.py"), "--", "my_builder.py", "out/v01", "--match-view", "0,0,50"))
        print("  check  ", command(sys.executable, str(KIT / "multiview_qa.py"), "reference.png", "out/v01/matched.png",
                                   "out/v01/audit.png", "--minimum", "0.86"))
        print("  fit    ", command(sys.executable, str(KIT / "shape_fit.py"), "out/v01/model.glb", "out/v01/fitted.glb", "--sheet", "sheet.jpg", "--grid", "2x4"))
        print("  tiles  ", command(sys.executable, str(KIT / "soft_tiles.py"), "tiles", "knit", "leather", "--size", "1024"))
        print("  rig    ", command(*run, str(KIT / "auto_rig.py"), "--", "out/v01/model.glb", "out/rigged.glb",
                                   "--clips", "idle,walk"))
    print("\nNot ready." if problems else "\nReady.")
    return 1 if problems else 0


if __name__ == "__main__":
    raise SystemExit(main())
