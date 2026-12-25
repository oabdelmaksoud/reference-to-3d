"""Label and join rendered images using only Blender and NumPy.

Official Blender builds do not include Pillow, so code that runs inside Blender
uses these helpers instead.
"""
from pathlib import Path
import struct
import tempfile
from typing import Any, List, Optional, Sequence, Tuple
import zlib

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


OUTLINES = "outlines"  # the folder beside the pictures that holds the exact outline of the model in each


FAINT = 0.15  # less cover than this is loose fuzz or noise


def outline_from_cover(cover: np.ndarray) -> np.ndarray:
    """Return which pixels show the model, from how much of each it covers.

    Half covered is the edge of a solid part. Glass, and a wire thinner than a pixel, never get that far: they count
    too, unless they are only the soft rim between something solid and nothing.
    """
    def widened(mask: np.ndarray, by: int = 2) -> np.ndarray:
        for _ in range(by):
            wide = mask.copy()
            wide[1:] |= mask[:-1]
            wide[:-1] |= mask[1:]
            wide[:, 1:] |= mask[:, :-1]
            wide[:, :-1] |= mask[:, 1:]
            mask = wide
        return mask

    solid, some = cover >= 0.5, cover > FAINT
    core = ~widened(~solid)  # solid all around, not just a grain of glass
    beside = widened(core, 6)  # as far as the rim of a corner
    apart = some & ~beside
    return solid | (some & (~widened(~some, 3) | apart | widened(apart, 6)))


def render_with_outline(scene: Any, out_path: Any) -> Path:
    """Render the model on white, and save its exact outline as outlines/NAME beside the picture.

    Finding the outline again by color loses a pale model on a pale backdrop.
    """
    import bpy

    out, render = Path(out_path), scene.render
    files = render.image_settings
    before = render.film_transparent, files.color_mode, render.filepath
    render.film_transparent, files.color_mode, render.filepath = True, "RGBA", str(out)
    try:
        bpy.ops.render.render(write_still=True)
    finally:
        render.film_transparent, files.color_mode, render.filepath = before
    pixels = _read_pixels(out)[::-1]  # from the top down
    solid = pixels[..., 3:]
    out.with_name(OUTLINES).mkdir(exist_ok=True)
    for path, picture in ((out, pixels[..., :3] * solid + 1 - solid), (out.with_name(OUTLINES) / out.name, outline_from_cover(solid[..., 0])[..., None].repeat(3, axis=2))):
        height, width = picture.shape[:2]
        png = PngRows(path, width, height)
        png.add((np.clip(picture, 0, 1) * 255 + 0.5).astype(np.uint8))
        png.close()
    return out


def frame_tightly(low: Sequence[float], high: Sequence[float], margin: float = 0.05) -> Tuple[float, float, float, float]:
    """Fit a picture around a subject without moving the camera, which keeps its perspective.

    ``low`` and ``high`` are the subject's edges as slopes from the camera's axis (across, up).
    Returns the width of the view as a slope, the two lens shifts, and height divided by width.
    """
    wide, tall = ((high[k] - low[k]) * (1 + 2 * margin) for k in (0, 1))
    if not (wide > 0 and tall > 0):
        raise ValueError("The subject has no size in this view")
    longest = max(wide, tall)
    return longest, (low[0] + high[0]) / 2 / longest, (low[1] + high[1]) / 2 / longest, tall / wide


class PngRows:
    """Write an 8-bit RGB PNG from the top down, a few rows at a time, so a huge picture never sits in memory."""

    def __init__(self, path: Any, width: int, height: int) -> None:
        self.width, self.height, self.written = int(width), int(height), 0
        self._file = open(path, "wb")
        self._pack = zlib.compressobj(4)
        self._file.write(b"\x89PNG\r\n\x1a\n")
        self._chunk(b"IHDR", struct.pack(">IIBBBBB", self.width, self.height, 8, 2, 0, 0, 0))

    def _chunk(self, tag: bytes, payload: bytes) -> None:
        self._file.write(struct.pack(">I", len(payload)) + tag + payload
                         + struct.pack(">I", zlib.crc32(tag + payload) & 0xFFFFFFFF))

    def add(self, rows: np.ndarray) -> None:
        rows = np.ascontiguousarray(rows, dtype=np.uint8)
        if rows.shape[1:] != (self.width, 3):
            raise ValueError(f"Expected rows of {self.width} RGB pixels, got {rows.shape}")
        # Each row as its difference from the pixel before it, which packs far smaller.
        left = np.concatenate((np.zeros_like(rows[:, :1]), rows[:, :-1]), axis=1)
        lines = np.empty((len(rows), 1 + 3 * self.width), dtype=np.uint8)
        lines[:, 0], lines[:, 1:] = 1, (rows - left).reshape(len(rows), -1)
        self._chunk(b"IDAT", self._pack.compress(lines.tobytes()))
        self.written += len(rows)

    def close(self) -> None:
        try:
            self._chunk(b"IDAT", self._pack.flush())
            self._chunk(b"IEND", b"")
        finally:
            self._file.close()
        if self.written != self.height:
            raise ValueError(f"The picture has {self.written} of its {self.height} rows")


def tile_spans(length: int, tile: int, margin: int) -> List[Tuple[int, int, int, int]]:
    """Cut ``length`` pixels into tiles: (first and end pixel to keep, first and end pixel to render)."""
    return [(a, min(a + tile, length), max(a - margin, 0), min(a + tile + margin, length))
            for a in range(0, length, tile)]


def render_in_tiles(scene: Any, out_path: Any, width: int, height: int, tile: int = 1536, margin: int = 32) -> Path:
    """Render the scene's camera at any size, piece by piece.

    Blender keeps a whole frame of every pass on disk, which takes many gigabytes at 8K. Each piece is
    rendered with a margin around it, so that denoising leaves no seams.
    """
    import bpy

    render, out = scene.render, Path(out_path)
    names = ("resolution_x", "resolution_y", "resolution_percentage", "use_border", "use_crop_to_border",
             "border_min_x", "border_max_x", "border_min_y", "border_max_y", "use_persistent_data", "use_stamp",
             "filepath")
    unfinished = out.with_name(out.name + ".part")  # nobody should open half a picture
    picture = PngRows(unfinished, width, height)
    before = {name: getattr(render, name) for name in names}
    files = render.image_settings
    # media_type, which Blender 5 added, decides which file formats may be chosen.
    kinds = [name for name in ("media_type", "file_format", "color_mode", "color_depth") if hasattr(files, name)]
    before_files = {name: getattr(files, name) for name in kinds}
    try:
        render.resolution_x, render.resolution_y, render.resolution_percentage = int(width), int(height), 100
        render.use_border = render.use_crop_to_border = render.use_persistent_data = True
        render.use_stamp = False  # it would show in every piece
        for name, value in (("media_type", "IMAGE"), ("file_format", "PNG"), ("color_mode", "RGB"), ("color_depth", "8")):
            if name in kinds:
                setattr(files, name, value)
        with tempfile.TemporaryDirectory() as folder:
            piece = Path(folder) / "piece.png"
            for top, bottom, y0, y1 in tile_spans(height, tile, margin):
                band = np.empty((bottom - top, width, 3), dtype=np.uint8)
                for left, right, x0, x1 in tile_spans(width, tile, margin):
                    # The middle of a pixel, so that rounding cannot move the edge by one.
                    render.border_min_x, render.border_max_x = (x0 + 0.01) / width, (x1 + 0.01) / width
                    render.border_min_y, render.border_max_y = 1 - (y1 - 0.01) / height, 1 - (y0 - 0.01) / height
                    render.filepath = str(piece)
                    bpy.ops.render.render(write_still=True, scene=scene.name)
                    pixels = _read_pixels(piece)[::-1, :, :3]
                    if pixels.shape[:2] != (y1 - y0, x1 - x0):
                        raise RuntimeError(f"Blender rendered {pixels.shape[:2]} instead of {(y1 - y0, x1 - x0)}")
                    keep = pixels[top - y0:bottom - y0, left - x0:right - x0]
                    band[:, left:right] = np.clip(keep * 255 + 0.5, 0, 255).astype(np.uint8)
                picture.add(band)
        picture.close()
        unfinished.replace(out)
    except BaseException:
        picture._file.close()
        unfinished.unlink(missing_ok=True)
        raise
    finally:
        for name, value in before.items():
            setattr(render, name, value)
        for name, value in before_files.items():
            setattr(files, name, value)
    return out
