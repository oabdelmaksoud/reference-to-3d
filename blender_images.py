"""Label and join rendered images using only Blender and NumPy.

Official Blender builds do not include Pillow, so code that runs inside Blender
uses these helpers instead.
"""
from pathlib import Path
from typing import Any, Optional, Sequence

import numpy as np

_STAMP_FIELDS = (
    "camera", "date", "filename", "frame", "frame_range", "hostname", "lens", "marker",
    "memory", "render_time", "scene", "sequencer_strip", "time",
)


def set_render_label(scene: Any, text: Optional[str], font_size: int = 14) -> None:
    """Burn ``text`` into later renders of ``scene``; ``None`` turns the label off."""
    render = scene.render
    render.use_stamp = text is not None
    if text is None:
        return
    for name in _STAMP_FIELDS:
        if hasattr(render, f"use_stamp_{name}"):
            setattr(render, f"use_stamp_{name}", False)
    render.use_stamp_labels = False
    render.use_stamp_note = True
    render.stamp_note_text = text
    render.stamp_font_size = int(font_size)
    render.stamp_foreground = (0.96, 0.94, 0.92, 1.0)
    render.stamp_background = (0.03, 0.03, 0.04, 1.0)


def _read_pixels(path: Any) -> np.ndarray:
    import bpy

    image = bpy.data.images.load(str(path), check_existing=False)
    try:
        width, height = image.size
        if not width or not height:
            raise ValueError(f"Cannot read image {path}")
        flat = np.empty(width * height * 4, dtype=np.float32)
        image.pixels.foreach_get(flat)
        return flat.reshape(height, width, 4)
    finally:
        bpy.data.images.remove(image)


def stitch_horizontal(paths: Sequence[Any], out_path: Any) -> Path:
    """Join equally tall images from left to right and save one PNG."""
    import bpy

    if not paths:
        raise ValueError("No images to join")
    strip = np.concatenate([_read_pixels(p) for p in paths], axis=1)
    height, width = strip.shape[:2]
    out = Path(out_path)
    image = bpy.data.images.new("_stitched", width, height, alpha=True)
    try:
        image.pixels.foreach_set(strip.ravel())
        image.filepath_raw = str(out)
        image.file_format = "PNG"
        image.save()
    finally:
        bpy.data.images.remove(image)
    return out
