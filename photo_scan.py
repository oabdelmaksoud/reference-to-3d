"""Turn many photos or a video of a real thing into a textured model: a scan, not a guess. Needs a Mac.

    python3 photo_scan.py photos/ scan.glb                  # a folder of 20 to 200 overlapping photos
    python3 photo_scan.py walk.mov scan.glb --frames 120    # a slow video, cut into that many pictures
    python3 photo_scan.py photos/ scan.glb --scene          # keep the surroundings too

Everything stays on this computer: Apple's Object Capture does the work, which comes with macOS and is free. It needs
Apple silicon and the Xcode command line tools. A scan has true shapes on all sides that the photos show, but it is one
skin in no real size: scale it by something you know, and cut it into pieces afterward if parts must come off.
Elsewhere, COLMAP with OpenMVS or Meshroom do the same work; bring their GLB or OBJ into Blender.
"""
from __future__ import annotations

import argparse
import platform
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import List

from check_setup import find_blender

PICTURES = {".jpg", ".jpeg", ".heic", ".heif", ".png", ".tif", ".tiff", ".dng"}
VIDEOS = {".mov", ".mp4", ".m4v"}
DETAILS = ("preview", "reduced", "medium", "full", "raw")
FEWEST, GOOD = 10, 20
CONVERT = """
import sys, bpy
source, out = sys.argv[-2:]
bpy.ops.wm.read_factory_settings(use_empty=True)
bpy.ops.wm.usd_import(filepath=source)
if not any(o.type == "MESH" for o in bpy.data.objects):
    raise SystemExit("the scan holds no surface")
bpy.ops.export_scene.gltf(filepath=out, export_format="GLB")
"""


def _run(command: List[str], what: str) -> str:
    done = subprocess.run(command, capture_output=True, text=True)
    if done.returncode:
        lines = [line for line in (done.stderr.strip() or done.stdout).splitlines() if line.strip()]
        raise RuntimeError(f"{what} failed: " + " ".join(lines[-3:]))
    return done.stdout


def _capture_tool(folder: Path) -> str:
    """Compile the small Swift program beside this file."""
    if platform.system() != "Darwin" or platform.machine() != "arm64":
        raise RuntimeError("Object Capture needs a Mac with Apple silicon. On other computers use COLMAP with OpenMVS, or Meshroom")
    if not shutil.which("xcrun"):
        raise RuntimeError("The Xcode command line tools are missing. Install them with: xcode-select --install")
    tool = str(folder / "photo_scan")
    _run(["xcrun", "swiftc", "-O", str(Path(__file__).with_name("photo_scan.swift")), "-o", tool], "Compiling the capture tool")
    if _run([tool, "check"], "Checking this Mac").strip() != "yes":
        raise RuntimeError("This Mac cannot run Object Capture")
    return tool


def pictures_in(folder: Path) -> List[Path]:
    return sorted(p for p in folder.iterdir() if p.suffix.lower() in PICTURES and not p.name.startswith("."))


def scan(source: Path, out: Path, detail: str = "medium", frames: int = 80, scene: bool = False) -> int:
    """Make ``out`` from a folder of photos or a video, and return how many pictures were used."""
    if out.suffix.lower() != ".glb":
        raise ValueError("The output must end in .glb")
    if out.exists():
        raise FileExistsError(f"{out} exists already")
    video = source.is_file() and source.suffix.lower() in VIDEOS
    if not video and not source.is_dir():
        raise ValueError(f"{source} is neither a folder of photos nor a video ({', '.join(sorted(VIDEOS))})")
    if detail not in DETAILS:
        raise ValueError(f"The detail must be one of {', '.join(DETAILS)}")
    found = frames if video else len(pictures_in(source))
    if found < FEWEST:
        raise ValueError(f"{found} pictures are too few for a scan. Take at least {GOOD} that overlap by two thirds, from all sides")
    programs = find_blender()
    if not programs:
        raise RuntimeError("Blender was not found: run check_setup.py")
    with tempfile.TemporaryDirectory(prefix="photo-scan-") as made:
        work = Path(made)
        tool = _capture_tool(work)
        photos = work / "photos"
        photos.mkdir()
        if video:
            _run([tool, "frames", str(source), str(photos), str(frames)], "Cutting the video into pictures")
        else:  # links, so that other files in the folder do not disturb the scan
            for picture in pictures_in(source):
                (photos / picture.name).symlink_to(picture.resolve())
        said = _run([tool, "scan", str(photos), str(work / "scan.usdz"), detail, "ordered" if video else "unordered",
                     "scene" if scene else "object"], "The scan")
        for line in said.splitlines():
            if line.startswith("SKIPPED"):
                print(line)
        (work / "convert.py").write_text(CONVERT)
        out.parent.mkdir(parents=True, exist_ok=True)
        _run([programs[0], "-b", "--factory-startup", "--python-exit-code", "1", "-P", str(work / "convert.py"), "--",
              str(work / "scan.usdz"), str(out.resolve())], "Making the GLB")
    return found


def main() -> None:
    cli = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    cli.add_argument("source", type=Path, help="a folder of photos, or a video")
    cli.add_argument("out", type=Path, help="the GLB to write")
    cli.add_argument("--detail", choices=DETAILS, default="medium")
    cli.add_argument("--frames", type=int, default=80, help="pictures to take from a video")
    cli.add_argument("--scene", action="store_true", help="keep what is around the object")
    args = cli.parse_args()
    try:
        used = scan(args.source, args.out, args.detail, args.frames, args.scene)
    except (RuntimeError, ValueError, OSError) as problem:
        raise SystemExit(f"ERROR: {problem}")
    print(f"{args.out} was made from {used} pictures. It has no real size yet: scale it by something you know.")


if __name__ == "__main__":
    main()
