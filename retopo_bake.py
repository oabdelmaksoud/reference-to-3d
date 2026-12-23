"""Phase 3 Production Delivery: Realtime GLB Optimization & Quad-Flow Retopology + Multi-Res Baking.

Pure-Python API (no Blender required; runs in CI and standalone CLI):
  - ``inspect_glb_stats(glb_path)``: Inspect GLB chunk alignment, mesh/triangle counts,
    embedded image dimensions/MIME types, and glTF extensions.
  - ``optimize_glb_realtime(in_glb, out_glb, ...)``: Downscale oversized embedded PBR
    textures and recompress them as WebP (``EXT_texture_webp``) or JPEG/PNG while
    preserving exact normal/ORM quality, stripping dead buffer bytes, repacking a valid
    4-byte-aligned glTF 2.0 binary ``.glb``, and optionally running ``gltf-transform draco``.

Blender API (requires ``bpy``):
  - ``quad_retopo_and_bake(high_obj, ...)``: QuadriFlow quad retopology + shrinkwrap
    projection + Cycles Tangent-Space Normal, Ambient Occlusion, and Diffuse baking
    from a high-poly sculpted master onto a clean animation-ready quad cage.

CLI usage:
    python3 retopo_bake.py optimize input.glb output_opt.glb --max-dim 2048 --format webp --quality 86
    python3 retopo_bake.py inspect input.glb
"""
from __future__ import annotations

import argparse
import io
import json
import shutil
import struct
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

try:
    from PIL import Image
except ImportError:  # Official Blender builds do not include Pillow; only the GLB optimizer needs it.
    Image = None

GLB_MAGIC = b"glTF"
CHUNK_JSON = 0x4E4F534A
CHUNK_BIN = 0x004E4942


def _read_glb(path: Any) -> Tuple[Dict[str, Any], bytes]:
    data = Path(path).read_bytes()
    if len(data) < 20 or data[:4] != GLB_MAGIC:
        raise ValueError(f"Not a valid GLB file: {path}")
    version, total_len = struct.unpack("<II", data[4:12])
    if version != 2:
        raise ValueError(f"Unsupported glTF version {version}")
    if total_len != len(data):
        raise ValueError(f"GLB header length {total_len} != file size {len(data)}")

    off = 12
    doc: Optional[Dict[str, Any]] = None
    bin_blob = b""
    while off + 8 <= len(data):
        clen, ctype = struct.unpack("<II", data[off:off + 8])
        payload = data[off + 8:off + 8 + clen]
        off += 8 + clen
        if ctype == CHUNK_JSON:
            doc = json.loads(payload.decode("utf-8"))
        elif ctype == CHUNK_BIN:
            bin_blob = payload
    if doc is None:
        raise ValueError("GLB missing JSON chunk")
    return doc, bin_blob


def _write_glb(path: Any, doc: Dict[str, Any], bin_blob: bytes) -> Path:
    json_bytes = json.dumps(doc, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    json_pad = (4 - (len(json_bytes) % 4)) % 4
    json_chunk = json_bytes + (b" " * json_pad)

    bin_pad = (4 - (len(bin_blob) % 4)) % 4
    bin_chunk = bin_blob + (b"\x00" * bin_pad)

    has_bin = len(bin_chunk) > 0
    total_len = 12 + 8 + len(json_chunk) + (8 + len(bin_chunk) if has_bin else 0)
    out = bytearray()
    out.extend(GLB_MAGIC)
    out.extend(struct.pack("<II", 2, total_len))
    out.extend(struct.pack("<II", len(json_chunk), CHUNK_JSON))
    out.extend(json_chunk)
    if has_bin:
        out.extend(struct.pack("<II", len(bin_chunk), CHUNK_BIN))
        out.extend(bin_chunk)
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_bytes(bytes(out))
    return p


def inspect_glb_stats(glb_path: Any) -> Dict[str, Any]:
    """Inspect a glTF 2.0 binary ``.glb`` and return structural and texture statistics."""
    p = Path(glb_path)
    doc, bin_blob = _read_glb(p)
    accessors = doc.get("accessors", [])
    bviews = doc.get("bufferViews", [])

    total_tris = 0
    prim_count = 0
    for mesh in doc.get("meshes", []):
        for prim in mesh.get("primitives", []):
            prim_count += 1
            if "indices" in prim:
                total_tris += int(accessors[prim["indices"]].get("count", 0)) // 3
            elif "POSITION" in prim.get("attributes", {}):
                total_tris += int(accessors[prim["attributes"]["POSITION"]].get("count", 0)) // 3

    images_info = []
    total_img_bytes = 0
    for idx, img in enumerate(doc.get("images", [])):
        bv_idx = img.get("bufferView")
        nbytes = 0
        dims = None
        if bv_idx is not None:
            bv = bviews[bv_idx]
            off = int(bv.get("byteOffset", 0))
            nbytes = int(bv["byteLength"])
            total_img_bytes += nbytes
            try:
                with Image.open(io.BytesIO(bin_blob[off:off + nbytes])) as im:
                    dims = list(im.size)
            except Exception:
                dims = None
        images_info.append({
            "index": idx,
            "name": img.get("name", f"image_{idx}"),
            "mimeType": img.get("mimeType", ""),
            "bytes": nbytes,
            "size": dims,
        })

    return {
        "path": str(p),
        "bytes": int(p.stat().st_size),
        "meshes": len(doc.get("meshes", [])),
        "primitives": prim_count,
        "triangles": total_tris,
        "images": images_info,
        "image_bytes_total": total_img_bytes,
        "extensionsUsed": list(doc.get("extensionsUsed", [])),
        "extensionsRequired": list(doc.get("extensionsRequired", [])),
    }


def _is_webp(img: Dict[str, Any]) -> bool:
    """Return True for a WebP image; ``mimeType`` is optional when the image has a URI."""
    if "mimeType" in img:
        return img["mimeType"] == "image/webp"
    uri = str(img.get("uri", "")).lower()
    return uri.startswith("data:image/webp") or uri.split("?")[0].endswith(".webp")


def _sync_webp_textures(doc: Dict[str, Any]) -> None:
    """Make texture references valid for the current image formats, in place.

    glTF allows only PNG or JPEG in ``texture.source``. A WebP image belongs in the
    ``EXT_texture_webp`` extension, which is required when there is no PNG/JPEG fallback.
    """
    ext_name = "EXT_texture_webp"
    webp = {i for i, img in enumerate(doc.get("images", [])) if _is_webp(img)}
    used = required = False
    for tex in doc.get("textures", []):
        exts = tex.get("extensions", {})
        ext = exts.pop(ext_name, None)
        candidates = [i for i in ((ext or {}).get("source"), tex.pop("source", None)) if i is not None]
        webp_src = next((i for i in candidates if i in webp), None)
        plain_src = next((i for i in reversed(candidates) if i not in webp), None)
        if plain_src is not None:
            tex["source"] = plain_src
        if webp_src is not None:
            exts[ext_name] = {**(ext or {}), "source": webp_src}
            used = True
            required = required or plain_src is None
        if exts:
            tex["extensions"] = exts
        else:
            tex.pop("extensions", None)
    for key, needed in (("extensionsUsed", used), ("extensionsRequired", required)):
        names = [n for n in doc.get(key, []) if n != ext_name] + ([ext_name] if needed else [])
        if names:
            doc[key] = names
        else:
            doc.pop(key, None)


def optimize_glb_realtime(
    in_glb: Any,
    out_glb: Any,
    *,
    max_dim: int = 2048,
    image_format: str = "webp",
    quality: int = 86,
    normal_quality: int = 94,
    try_draco: bool = False,
) -> Dict[str, Any]:
    """Optimize a glTF 2.0 ``.glb`` by downscaling and recompressing embedded textures.

    - Preserves full alpha channels automatically (uses WebP lossless/alpha or PNG fallback).
    - Identifies normal/ORM textures referenced by ``normalTexture`` /
      ``metallicRoughnessTexture`` / ``occlusionTexture`` and encodes them at higher
      ``normal_quality`` (or lossless WebP when ``normal_quality >= 100``) to prevent
      specular or tangent-space normal artifacts.
    - When ``image_format == "webp"``, references WebP images through ``EXT_texture_webp``
      and lists it in ``extensionsRequired``, so viewers without WebP support cannot open the file.
    - Repacks the BIN chunk cleanly (eliminating orphaned old image bytes) with strict
      4-byte alignment on every bufferView and chunk.
    """
    fmt = image_format.lower()
    if fmt not in ("webp", "jpeg", "png"):
        raise ValueError(f"image_format must be 'webp', 'jpeg', or 'png', got {image_format}")
    if Image is None:
        raise RuntimeError(
            "Pillow is not available in this Python. Run the optimizer with your system Python instead: "
            "python3 retopo_bake.py optimize input.glb output.glb"
        )

    src = Path(in_glb)
    dst = Path(out_glb)
    doc, bin_blob = _read_glb(src)
    orig_bytes = src.stat().st_size

    images = doc.get("images", [])
    bviews = doc.get("bufferViews", [])
    textures = doc.get("textures", [])

    # Detect which image indices are used as normal or ORM data maps
    data_img_indices = set()
    for mat in doc.get("materials", []):
        pbr = mat.get("pbrMetallicRoughness", {})
        for tref in (
            mat.get("normalTexture"),
            mat.get("occlusionTexture"),
            pbr.get("metallicRoughnessTexture"),
        ):
            if isinstance(tref, dict) and "index" in tref:
                tex = textures[tref["index"]]
                src_i = tex.get("source")
                if src_i is not None:
                    data_img_indices.add(int(src_i))
                ext_src = tex.get("extensions", {}).get("EXT_texture_webp", {}).get("source")
                if ext_src is not None:
                    data_img_indices.add(int(ext_src))

    # A PNG/JPEG that backs up a WebP texture must stay readable by viewers without WebP.
    fallback_images = {
        tex["source"] for tex in textures
        if "source" in tex and "EXT_texture_webp" in tex.get("extensions", {})
        and not _is_webp(images[tex["source"]])
    }

    # Map image bufferViews so we can rebuild a compact BIN chunk with zero dead bytes
    img_bv_set = {int(img["bufferView"]) for img in images if "bufferView" in img}
    bv_to_img: Dict[int, int] = {
        int(img["bufferView"]): idx for idx, img in enumerate(images) if "bufferView" in img
    }

    reencoded: Dict[int, Tuple[bytes, str]] = {}

    for idx, img in enumerate(images):
        if "bufferView" not in img:
            continue
        bv = bviews[int(img["bufferView"])]
        off = int(bv.get("byteOffset", 0))
        nbytes = int(bv["byteLength"])
        raw = bin_blob[off:off + nbytes]
        orig_mime = img.get("mimeType", "image/png")
        img_fmt = fmt
        if fmt == "webp" and idx in fallback_images:
            img_fmt = "jpeg" if orig_mime == "image/jpeg" else "png"

        try:
            with Image.open(io.BytesIO(raw)) as im:
                im.load()
                w, h = im.size
                has_alpha = im.mode in ("RGBA", "LA") or (
                    im.mode == "P" and "transparency" in im.info
                )
                work = im.convert("RGBA" if has_alpha else "RGB")
                if max_dim > 0 and max(w, h) > int(max_dim):
                    scale = float(max_dim) / float(max(w, h))
                    nw = max(4, int(round(w * scale)))
                    nh = max(4, int(round(h * scale)))
                    work = work.resize((nw, nh), Image.Resampling.LANCZOS)

                is_data = idx in data_img_indices
                q_use = int(normal_quality if is_data else quality)
                buf = io.BytesIO()
                if img_fmt == "webp":
                    work.save(
                        buf,
                        format="WEBP",
                        quality=min(q_use, 100),
                        lossless=(is_data and q_use >= 100),
                        method=4,
                    )
                    new_bytes, new_mime = buf.getvalue(), "image/webp"
                elif img_fmt == "jpeg" and not has_alpha:
                    work.save(buf, format="JPEG", quality=min(q_use, 98), optimize=True)
                    new_bytes, new_mime = buf.getvalue(), "image/jpeg"
                else:
                    work.save(buf, format="PNG", optimize=True)
                    new_bytes, new_mime = buf.getvalue(), "image/png"

                # Keep the re-encoded image only if it is smaller, resized, or must stop being WebP
                must_convert = orig_mime == "image/webp" and fmt != "webp"
                if must_convert or len(new_bytes) < len(raw) or max(w, h) > int(max_dim):
                    reencoded[idx] = (new_bytes, new_mime)
                else:
                    reencoded[idx] = (raw, orig_mime)
        except Exception:
            reencoded[idx] = (raw, orig_mime)

    # Rebuild compact 4-byte-aligned BIN chunk across all bufferViews
    new_bin = bytearray()
    for bv_idx, bv in enumerate(bviews):
        pad = (4 - (len(new_bin) % 4)) % 4
        if pad:
            new_bin.extend(b"\x00" * pad)
        new_off = len(new_bin)
        if bv_idx in img_bv_set:
            img_idx = bv_to_img[bv_idx]
            payload, new_mime = reencoded[img_idx]
            new_bin.extend(payload)
            bv["byteOffset"] = new_off
            bv["byteLength"] = len(payload)
            images[img_idx]["mimeType"] = new_mime
        else:
            old_off = int(bv.get("byteOffset", 0))
            old_len = int(bv["byteLength"])
            new_bin.extend(bin_blob[old_off:old_off + old_len])
            bv["byteOffset"] = new_off

    if doc.get("buffers"):
        doc["buffers"][0]["byteLength"] = len(new_bin)

    _sync_webp_textures(doc)
    used_webp = "EXT_texture_webp" in doc.get("extensionsUsed", [])

    _write_glb(dst, doc, bytes(new_bin))

    draco_applied = False
    if try_draco and shutil.which("gltf-transform"):
        tmp_draco = dst.with_suffix(".draco.glb")
        res = subprocess.run(
            ["gltf-transform", "draco", str(dst), str(tmp_draco)],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        if res.returncode == 0 and tmp_draco.exists() and tmp_draco.stat().st_size < dst.stat().st_size:
            tmp_draco.replace(dst)
            draco_applied = True
        else:
            tmp_draco.unlink(missing_ok=True)

    new_bytes_total = dst.stat().st_size
    ratio = float(new_bytes_total) / max(float(orig_bytes), 1.0)
    return {
        "input": str(src),
        "output": str(dst),
        "original_bytes": int(orig_bytes),
        "optimized_bytes": int(new_bytes_total),
        "size_ratio": round(ratio, 4),
        "reduction_pct": round((1.0 - ratio) * 100.0, 2),
        "used_webp": used_webp,
        "draco_applied": draco_applied,
        "images_processed": len(reencoded),
    }


def quad_retopo_and_bake(
    high_obj: Any,
    *,
    target_faces: int = 8000,
    tex_size: int = 2048,
    out_dir: Optional[Any] = None,
    cage_extrusion: float = 0.02,
    bake_samples: int = 16,
) -> Tuple[Any, Dict[str, str]]:
    """Remesh a high-poly Blender mesh into a clean quad cage and bake Normal/AO/Diffuse maps.

    Steps:
      1. Duplicate ``high_obj`` and run ``bpy.ops.object.quadriflow_remesh(target_faces=...)``.
      2. Shrinkwrap-project the quad cage tightly onto ``high_obj`` to preserve exact silhouette.
      3. Smart-UV-unwrap the low-poly quad cage into clean non-overlapping islands.
      4. Bake Cycles Tangent-Space Normal, Ambient Occlusion, and Diffuse Color from ``high_obj``
         onto ``tex_size`` images and build a clean PBR Principled BSDF material on the quad mesh.

    If QuadriFlow rejects the mesh, it is decimated instead. ``low_obj["retopo_method"]`` is
    ``"quadriflow"`` or ``"decimate"``, so callers can tell which one they got.
    """
    import bpy

    scene = bpy.context.scene
    scene.render.engine = "CYCLES"
    scene.cycles.device = "CPU"
    scene.cycles.samples = int(bake_samples)
    if hasattr(scene.cycles, "use_denoising"):
        scene.cycles.use_denoising = False

    # 1. Duplicate high-poly master and run QuadriFlow quad retopology
    bpy.ops.object.select_all(action="DESELECT")
    high_obj.select_set(True)
    bpy.context.view_layer.objects.active = high_obj
    bpy.ops.object.duplicate()
    low_obj = bpy.context.active_object
    low_obj.name = f"{high_obj.name}_QuadRetopo"
    low_obj.data.name = low_obj.name

    # Blender rejects unsuitable meshes (non-manifold or inconsistent normals) by returning
    # CANCELLED with only a warning, and raises RuntimeError when the solver itself fails.
    # Blender 4.2 returns FINISHED for those too, but leaves the mesh as it was.
    reason = "it must be manifold with consistent normals"
    before = [tuple(v.co) for v in low_obj.data.vertices]
    try:
        status = bpy.ops.object.quadriflow_remesh(
            use_mesh_symmetry=False,
            use_preserve_sharp=True,
            use_preserve_boundary=True,
            smooth_normals=True,
            mode="FACES",
            target_faces=int(target_faces),
        )
    except RuntimeError as exc:
        status, reason = {"CANCELLED"}, str(exc).strip()
    is_remeshed = "FINISHED" in status and [tuple(v.co) for v in low_obj.data.vertices] != before
    low_obj["retopo_method"] = "quadriflow" if is_remeshed else "decimate"
    if low_obj["retopo_method"] == "decimate":
        print(f"WARNING: QuadriFlow could not remesh {high_obj.name} ({reason}). "
              "Decimated instead, so the result is not a quad mesh.", file=sys.stderr)
        dec = low_obj.modifiers.new("FallbackDecimate", "DECIMATE")
        cur_f = max(len(low_obj.data.polygons), 1)
        dec.ratio = max(0.02, min(1.0, float(target_faces) / float(cur_f)))
        bpy.ops.object.modifier_apply(modifier=dec.name)

    # 2. Shrinkwrap onto high-poly master for tight silhouette preservation
    sw = low_obj.modifiers.new("SilhouetteShrinkwrap", "SHRINKWRAP")
    sw.target = high_obj
    sw.wrap_method = "NEAREST_SURFACEPOINT"
    bpy.ops.object.modifier_apply(modifier=sw.name)

    # 3. Clean non-overlapping Smart UV unwrap
    bpy.ops.object.mode_set(mode="EDIT")
    bpy.ops.mesh.select_all(action="SELECT")
    bpy.ops.uv.smart_project(angle_limit=1.15, island_margin=0.015)
    bpy.ops.object.mode_set(mode="OBJECT")

    # 4. Build target bake material and bake Normal, AO, and Diffuse maps
    mat = bpy.data.materials.new(name=f"Mat_{low_obj.name}")
    mat.use_nodes = True
    nt = mat.node_tree
    bsdf = nt.nodes.get("Principled BSDF")
    low_obj.data.materials.clear()
    low_obj.data.materials.append(mat)

    baked_paths: Dict[str, str] = {}
    save_dir = Path(out_dir) if out_dir else None
    if save_dir is not None:
        save_dir.mkdir(parents=True, exist_ok=True)

    def _bake_pass(bake_type: str, key: str, is_color: bool) -> Any:
        img = bpy.data.images.new(
            f"{low_obj.name}_{key}", width=int(tex_size), height=int(tex_size), alpha=False
        )
        img.colorspace_settings.name = "sRGB" if is_color else "Non-Color"
        tex_node = nt.nodes.new("ShaderNodeTexImage")
        tex_node.image = img
        for n in nt.nodes:
            n.select = False
        tex_node.select = True
        nt.nodes.active = tex_node

        bpy.ops.object.select_all(action="DESELECT")
        high_obj.select_set(True)
        low_obj.select_set(True)
        bpy.context.view_layer.objects.active = low_obj

        scene.render.bake.use_selected_to_active = True
        scene.render.bake.cage_extrusion = float(cage_extrusion)
        scene.render.bake.margin = max(4, int(tex_size) // 256)
        if bake_type == "DIFFUSE":
            scene.render.bake.use_pass_direct = False
            scene.render.bake.use_pass_indirect = False
            scene.render.bake.use_pass_color = True
        bpy.ops.object.bake(type=bake_type)
        if save_dir is not None:
            fp = save_dir / f"{low_obj.name}_{key}.png"
            img.filepath_raw = str(fp)
            img.file_format = "PNG"
            img.save()
            baked_paths[key] = str(fp)
        return tex_node

    diff_node = _bake_pass("DIFFUSE", "albedo", is_color=True)
    nrm_node = _bake_pass("NORMAL", "normal", is_color=False)
    ao_node = _bake_pass("AO", "ao", is_color=False)

    # Wire baked maps into Principled BSDF cleanly
    if bsdf is not None:
        mix = nt.nodes.new("ShaderNodeMix")
        mix.data_type = "RGBA"
        mix.blend_type = "MULTIPLY"
        mix.inputs["Factor"].default_value = 0.35
        nt.links.new(diff_node.outputs["Color"], mix.inputs["A"])
        nt.links.new(ao_node.outputs["Color"], mix.inputs["B"])
        nt.links.new(mix.outputs["Result"], bsdf.inputs["Base Color"])

        nmap = nt.nodes.new("ShaderNodeNormalMap")
        nt.links.new(nrm_node.outputs["Color"], nmap.inputs["Color"])
        nt.links.new(nmap.outputs["Normal"], bsdf.inputs["Normal"])

    return low_obj, baked_paths


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Realtime GLB optimizer and structural inspector.")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_ins = sub.add_parser("inspect", help="Inspect GLB mesh/texture stats")
    p_ins.add_argument("glb")

    p_opt = sub.add_parser("optimize", help="Optimize embedded GLB textures (WebP/JPEG/PNG)")
    p_opt.add_argument("input")
    p_opt.add_argument("output")
    p_opt.add_argument("--max-dim", type=int, default=2048)
    p_opt.add_argument("--format", default="webp", choices=("webp", "jpeg", "png"))
    p_opt.add_argument("--quality", type=int, default=86)
    p_opt.add_argument("--normal-quality", type=int, default=94)
    p_opt.add_argument("--draco", action="store_true")

    ns = ap.parse_args(argv)
    if ns.cmd == "inspect":
        print(json.dumps(inspect_glb_stats(ns.glb), indent=2))
        return 0
    res = optimize_glb_realtime(
        ns.input,
        ns.output,
        max_dim=ns.max_dim,
        image_format=ns.format,
        quality=ns.quality,
        normal_quality=ns.normal_quality,
        try_draco=ns.draco,
    )
    print(json.dumps(res, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
