"""Declarative Blender procedural Shader Node DSL, validator, compiler, and swatch renderer.

Adapted from VAST-AI-Research/ShaderAgent (MIT License, source code only;
no third-party .blend assets are included—preview scenes are built procedurally).

Syntax example:
    node tc ShaderNodeTexCoord
    node noise ShaderNodeTexNoise
    prop noise_type='MULTIFRACTAL'
    in Scale=14.0
    in Detail=8.0
    node ramp ShaderNodeValToRGB
    ramp_prop interpolation='EASE'
    ramp_elem 0.25 (0.12, 0.28, 0.20, 1.0)
    ramp_elem 0.80 (0.34, 0.56, 0.42, 1.0)
    node bsdf ShaderNodeBsdfPrincipled
    in Roughness=0.18
    in IOR=1.52
    node out ShaderNodeOutputMaterial
    link tc.Object -> noise.Vector
    link noise.Fac -> ramp.Fac
    link ramp.Color -> bsdf.Base Color
    link bsdf.BSDF -> out.Surface
"""
from __future__ import annotations

import ast
import math
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

# Blender 3.x -> 4.0+ Principled BSDF socket aliases so DSL graphs remain portable.
_PRINCIPLED_SOCKET_ALIASES = {
    "Specular": "Specular IOR Level",
    "Subsurface": "Subsurface Weight",
    "Sheen": "Sheen Weight",
    "Clearcoat": "Coat Weight",
    "Clearcoat Roughness": "Coat Roughness",
    "Coat": "Coat Weight",
    "Transmission": "Transmission Weight",
    "Emission": "Emission Color",
}

_ALLOWED_OUTPUT_NODES = {
    "ShaderNodeOutputMaterial",
    "ShaderNodeOutputWorld",
    "ShaderNodeOutputLight",
    "NodeGroupOutput",
}

# Whitelist of well-known Blender shader node bl_idnames for pre-Blender static validation.
KNOWN_SHADER_NODES: Set[str] = {
    "ShaderNodeOutputMaterial",
    "ShaderNodeOutputWorld",
    "ShaderNodeOutputLight",
    "NodeGroupOutput",
    "ShaderNodeBsdfPrincipled",
    "ShaderNodeBsdfDiffuse",
    "ShaderNodeBsdfGlossy",
    "ShaderNodeBsdfGlass",
    "ShaderNodeBsdfTranslucent",
    "ShaderNodeBsdfTransparent",
    "ShaderNodeBsdfRefraction",
    "ShaderNodeBsdfVelvet",
    "ShaderNodeBsdfSheen",
    "ShaderNodeEmission",
    "ShaderNodeMixShader",
    "ShaderNodeAddShader",
    "ShaderNodeTexCoord",
    "ShaderNodeMapping",
    "ShaderNodeNewGeometry",
    "ShaderNodeLayerWeight",
    "ShaderNodeFresnel",
    "ShaderNodeAmbientOcclusion",
    "ShaderNodeBevel",
    "ShaderNodeObjectInfo",
    "ShaderNodeVertexColor",
    "ShaderNodeAttribute",
    "ShaderNodeTexNoise",
    "ShaderNodeTexVoronoi",
    "ShaderNodeTexWave",
    "ShaderNodeTexMusgrave",
    "ShaderNodeTexMagic",
    "ShaderNodeTexBrick",
    "ShaderNodeTexChecker",
    "ShaderNodeTexGradient",
    "ShaderNodeTexWhiteNoise",
    "ShaderNodeTexImage",
    "ShaderNodeValToRGB",
    "ShaderNodeRGBCurve",
    "ShaderNodeFloatCurve",
    "ShaderNodeMapRange",
    "ShaderNodeClamp",
    "ShaderNodeMath",
    "ShaderNodeVectorMath",
    "ShaderNodeMix",
    "ShaderNodeMixRGB",
    "ShaderNodeHueSaturation",
    "ShaderNodeBrightContrast",
    "ShaderNodeGamma",
    "ShaderNodeInvert",
    "ShaderNodeRGBToBW",
    "ShaderNodeSeparateColor",
    "ShaderNodeCombineColor",
    "ShaderNodeSeparateXYZ",
    "ShaderNodeCombineXYZ",
    "ShaderNodeBump",
    "ShaderNodeNormalMap",
    "ShaderNodeDisplacement",
    "ShaderNodeVectorDisplacement",
    "ShaderNodeVectorRotate",
    "ShaderNodeValue",
    "ShaderNodeRGB",
}


def _strip_comment(line: str) -> str:
    """Strip any trailing ``# ...`` comment outside quotes in O(n) time.

    Uses a linear scan instead of a nested regex to avoid catastrophic
    backtracking on unbalanced quotes emitted by LLM agents.
    """
    quote: Optional[str] = None
    for i, ch in enumerate(line):
        if quote is not None:
            if ch == quote:
                quote = None
        elif ch in "\"'":
            quote = ch
        elif ch == "#":
            return line[:i]
    return line


def _is_tunable(val: Any) -> bool:
    """Return True if *val* is a numeric, boolean, or 1..4D numeric tuple parameter."""
    if isinstance(val, bool):
        return True
    if isinstance(val, (int, float)):
        return True
    if isinstance(val, tuple) and 0 < len(val) <= 4:
        return all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in val)
    return False


def _parse_literal(raw: str) -> Any:
    raw = raw.strip()
    if raw in ("True", "False", "None"):
        return ast.literal_eval(raw)
    try:
        return ast.literal_eval(raw)
    except Exception:
        return raw.strip("'\"")


def _split_kv(text: str) -> Tuple[str, Optional[Any]]:
    """Split ``key=value`` keeping spaces in key names like ``Base Color=(...)``."""
    quote: Optional[str] = None
    depth = 0
    for i, ch in enumerate(text):
        if quote is not None:
            if ch == quote:
                quote = None
        elif ch in "\"'":
            quote = ch
        elif ch in "([{":
            depth += 1
        elif ch in ")]}":
            depth = max(0, depth - 1)
        elif ch == "=" and depth == 0:
            key = text[:i].strip().strip("'\"")
            val = _parse_literal(text[i + 1:])
            return key, val
    return text.strip().strip("'\""), None


def _format_val(val: Any) -> str:
    return f"'{val}'" if isinstance(val, str) else repr(val)


@dataclass
class NodeInput:
    default: Optional[Any] = None


@dataclass
class ParamRef:
    node_id: str
    name: str
    kind: str  # "input" or "prop"
    value: Any


@dataclass
class ShaderLink:
    source_node: str
    source_output: str
    target_node: str
    target_input: str

    def to_dsl(self) -> str:
        return f"link {self.source_node}.{self.source_output} -> {self.target_node}.{self.target_input}"


@dataclass
class ShaderNode:
    id: str
    node_type: str
    props: Dict[str, Any] = field(default_factory=dict)
    inputs: Dict[str, NodeInput] = field(default_factory=dict)
    input_slots: List[Tuple[str, NodeInput]] = field(default_factory=list)
    ramp_props: Dict[str, Any] = field(default_factory=dict)
    ramp_elements: List[Tuple[float, Tuple[float, ...]]] = field(default_factory=list)
    curve_points: List[Tuple[str, float, float]] = field(default_factory=list)

    def __post_init__(self) -> None:
        if not re.match(r"^[a-zA-Z0-9_]+$", self.id):
            raise ValueError(f"Invalid node id '{self.id}': use letters, digits, and underscores.")
        if not re.match(r"^[a-zA-Z0-9_]+$", self.node_type):
            raise ValueError(f"Invalid node type '{self.node_type}'.")

    def to_dsl(self) -> str:
        lines = [f"node {self.id} {self.node_type}"]
        for k, v in self.props.items():
            lines.append(f"prop {k}={_format_val(v)}")
        slots = self.input_slots if self.input_slots else list(self.inputs.items())
        for k, inp in slots:
            if inp.default is not None:
                lines.append(f"in {k}={_format_val(inp.default)}")
            else:
                lines.append(f"in {k}")
        for ch, x, y in self.curve_points:
            lines.append(f"point '{ch}' {x} {y}")
        for k, v in self.ramp_props.items():
            lines.append(f"ramp_prop {k}={_format_val(v)}")
        for pos, col in self.ramp_elements:
            lines.append(f"ramp_elem {pos} {col}")
        return "\n".join(lines)


class ShaderGraph:
    """Validated declarative Blender shader node graph."""

    def __init__(self) -> None:
        self.nodes: Dict[str, ShaderNode] = {}
        self.links: List[ShaderLink] = []
        self.material_props: Dict[str, Any] = {}
        self.errors: List[str] = []

    def record_error(self, msg: str) -> None:
        self.errors.append(msg)

    def register_node(self, node: ShaderNode) -> None:
        if node.id in self.nodes:
            self.record_error(f"Duplicate node ID '{node.id}'.")
        self.nodes[node.id] = node

    def add_link(self, link: ShaderLink) -> None:
        if link.source_node not in self.nodes:
            self.record_error(f"Link references unknown source node '{link.source_node}'.")
        if link.target_node not in self.nodes:
            self.record_error(f"Link references unknown target node '{link.target_node}'.")
        self.links.append(link)

    def get_linked_inputs(self) -> Set[Tuple[str, str]]:
        return {(lk.target_node, lk.target_input) for lk in self.links}

    def collect_tunable_params(self) -> List[ParamRef]:
        """Return every unlinked numeric/bool parameter suitable for lookdev tuning."""
        linked = self.get_linked_inputs()
        params: List[ParamRef] = []
        for nid, node in self.nodes.items():
            slots = node.input_slots if node.input_slots else list(node.inputs.items())
            for name, inp in slots:
                if (nid, name) in linked:
                    continue
                if inp.default is not None and _is_tunable(inp.default):
                    params.append(ParamRef(nid, name, "input", inp.default))
            for pname, pval in node.props.items():
                if _is_tunable(pval):
                    params.append(ParamRef(nid, pname, "prop", pval))
        return params

    def rename(self, prefix: str) -> "ShaderGraph":
        """Return a copy with all node IDs prefixed for safe subgraph compositing."""
        out = ShaderGraph()
        out.material_props = dict(self.material_props)
        id_map = {nid: f"{prefix}{nid}" for nid in self.nodes}
        for node in self.nodes.values():
            out.register_node(
                ShaderNode(
                    id=id_map[node.id],
                    node_type=node.node_type,
                    props=dict(node.props),
                    inputs={k: NodeInput(v.default) for k, v in node.inputs.items()},
                    input_slots=[(k, NodeInput(v.default)) for k, v in node.input_slots],
                    ramp_props=dict(node.ramp_props),
                    ramp_elements=list(node.ramp_elements),
                    curve_points=list(node.curve_points),
                )
            )
        for lk in self.links:
            out.add_link(
                ShaderLink(
                    source_node=id_map[lk.source_node],
                    source_output=lk.source_output,
                    target_node=id_map[lk.target_node],
                    target_input=lk.target_input,
                )
            )
        return out

    def to_dsl(self) -> str:
        blocks: List[str] = []
        for k, v in self.material_props.items():
            blocks.append(f"material_prop {k}={_format_val(v)}")
        for node in self.nodes.values():
            blocks.append(node.to_dsl())
        if self.links:
            blocks.append("\n".join(lk.to_dsl() for lk in self.links))
        return "\n\n".join(blocks)

    def _validate_acyclic(self) -> None:
        adj: Dict[str, List[str]] = {}
        for lk in self.links:
            adj.setdefault(lk.source_node, []).append(lk.target_node)
        visiting: Set[str] = set()
        visited: Set[str] = set()

        def dfs(nid: str) -> None:
            if nid in visiting:
                self.record_error(f"Cycle detected involving node '{nid}'.")
                return
            if nid in visited:
                return
            visiting.add(nid)
            for nb in adj.get(nid, []):
                dfs(nb)
            visiting.discard(nid)
            visited.add(nid)

        for nid in self.nodes:
            if nid not in visited:
                dfs(nid)

    def _validate_structure(self, strict_node_types: bool = True) -> None:
        if not self.nodes:
            self.record_error("Shader graph contains no nodes.")
            return
        if strict_node_types:
            for node in self.nodes.values():
                if node.node_type not in KNOWN_SHADER_NODES:
                    self.record_error(f"Unknown Blender shader node type '{node.node_type}' on '{node.id}'.")
        outputs = [n for n in self.nodes.values() if n.node_type in _ALLOWED_OUTPUT_NODES]
        if not outputs:
            self.record_error("Shader graph is missing a Material Output node (ShaderNodeOutputMaterial).")
        out_deg = {nid: 0 for nid in self.nodes}
        for lk in self.links:
            if lk.source_node in out_deg:
                out_deg[lk.source_node] += 1
        for nid, deg in out_deg.items():
            if deg == 0 and self.nodes[nid].node_type not in _ALLOWED_OUTPUT_NODES:
                self.record_error(
                    f"Dangling node '{nid}' ({self.nodes[nid].node_type}) has no outgoing links."
                )

    def validate(self, strict_node_types: bool = True) -> List[str]:
        """Run full pre-Blender static validation and return list of error strings."""
        self._validate_acyclic()
        self._validate_structure(strict_node_types=strict_node_types)
        return list(self.errors)

    @classmethod
    def from_dsl(
        cls,
        dsl_text: str,
        *,
        validate: bool = True,
        strict_node_types: bool = True,
    ) -> "ShaderGraph":
        """Parse a Shader DSL string into a validated ShaderGraph."""
        graph = cls()
        current: Optional[ShaderNode] = None
        pending_links: List[Tuple[int, str]] = []

        for lineno, raw_line in enumerate(dsl_text.splitlines(), 1):
            line = _strip_comment(raw_line).strip()
            if not line:
                continue

            if line.startswith("material_prop "):
                k, v = _split_kv(line[len("material_prop "):])
                graph.material_props[k] = v
                continue

            if line.startswith("link "):
                pending_links.append((lineno, line[len("link "):].strip()))
                continue

            if line.startswith("node "):
                parts = line.split()
                if len(parts) != 3:
                    graph.record_error(f"Line {lineno}: expected 'node <id> <NodeType>', got '{line}'.")
                    current = None
                    continue
                try:
                    current = ShaderNode(id=parts[1], node_type=parts[2])
                    graph.register_node(current)
                except ValueError as exc:
                    graph.record_error(f"Line {lineno}: {exc}")
                    current = None
                continue

            if current is None:
                graph.record_error(f"Line {lineno}: directive '{line}' appeared before any 'node' declaration.")
                continue

            if line.startswith("prop "):
                k, v = _split_kv(line[len("prop "):])
                current.props[k] = v
            elif line.startswith("in "):
                k, v = _split_kv(line[len("in "):])
                ni = NodeInput(default=v)
                current.inputs[k] = ni
                current.input_slots.append((k, ni))
            elif line.startswith("ramp_prop "):
                k, v = _split_kv(line[len("ramp_prop "):])
                current.ramp_props[k] = v
            elif line.startswith("ramp_elem "):
                rest = line[len("ramp_elem "):].strip()
                m = re.match(r"^([0-9eE.+-]+)\s+(.+)$", rest)
                if not m:
                    graph.record_error(f"Line {lineno}: invalid ramp_elem '{line}'.")
                    continue
                pos = float(m.group(1))
                col = _parse_literal(m.group(2))
                if not isinstance(col, tuple) or len(col) not in (3, 4):
                    graph.record_error(f"Line {lineno}: ramp_elem color must be RGB/RGBA tuple, got {col!r}.")
                    continue
                if len(col) == 3:
                    col = (*col, 1.0)
                current.ramp_elements.append((pos, tuple(float(c) for c in col)))
            elif line.startswith("point "):
                rest = line[len("point "):].strip()
                m = re.match(r"^['\"]?([A-Za-z]+)['\"]?\s+([0-9eE.+-]+)\s+([0-9eE.+-]+)$", rest)
                if not m:
                    graph.record_error(f"Line {lineno}: invalid curve point '{line}'.")
                    continue
                current.curve_points.append((m.group(1), float(m.group(2)), float(m.group(3))))
            else:
                graph.record_error(f"Line {lineno}: unrecognized DSL directive '{line}'.")

        for lineno, body in pending_links:
            if "->" not in body:
                graph.record_error(f"Line {lineno}: link missing '->': '{body}'.")
                continue
            lhs, rhs = [s.strip() for s in body.split("->", 1)]
            if "." not in lhs or "." not in rhs:
                graph.record_error(f"Line {lineno}: link endpoints must be 'node.socket': '{body}'.")
                continue
            sn, so = [s.strip().strip("'\"") for s in lhs.split(".", 1)]
            tn, ti = [s.strip().strip("'\"") for s in rhs.split(".", 1)]
            graph.add_link(ShaderLink(sn, so, tn, ti))

        if validate:
            errs = graph.validate(strict_node_types=strict_node_types)
            if errs:
                raise ValueError("Invalid ShaderGraph DSL:\n  - " + "\n  - ".join(errs))
        return graph

    def to_bpy(self, material_or_name: Any) -> Any:
        """Compile this validated ShaderGraph into a Blender Material node tree."""
        import bpy

        if isinstance(material_or_name, str):
            mat = bpy.data.materials.new(material_or_name)
        else:
            mat = material_or_name
        mat.use_nodes = True
        nt = mat.node_tree
        nt.nodes.clear()

        for mk, mv in self.material_props.items():
            if hasattr(mat, mk):
                setattr(mat, mk, mv)

        bpy_nodes: Dict[str, Any] = {}
        # Deterministic left-to-right node layout for readability inside Blender Shader Editor.
        for idx, (nid, snode) in enumerate(self.nodes.items()):
            bn = nt.nodes.new(snode.node_type)
            bn.name = nid
            bn.label = nid
            bn.location = (idx * 240.0, 0.0)

            for pk, pv in snode.props.items():
                if hasattr(bn, pk):
                    try:
                        setattr(bn, pk, pv)
                    except Exception:
                        pass

            if snode.node_type == "ShaderNodeValToRGB":
                cr = bn.color_ramp
                for rk, rv in snode.ramp_props.items():
                    if hasattr(cr, rk):
                        setattr(cr, rk, rv)
                if snode.ramp_elements:
                    elems = sorted(snode.ramp_elements, key=lambda e: e[0])
                    while len(cr.elements) > 2:
                        cr.elements.remove(cr.elements[-1])
                    cr.elements[0].position = elems[0][0]
                    cr.elements[0].color = elems[0][1]
                    if len(elems) == 1:
                        cr.elements[1].position = min(1.0, elems[0][0] + 0.01)
                        cr.elements[1].color = elems[0][1]
                    else:
                        cr.elements[1].position = elems[-1][0]
                        cr.elements[1].color = elems[-1][1]
                        for pos, col in elems[1:-1]:
                            el = cr.elements.new(pos)
                            el.color = col

            if snode.curve_points and hasattr(bn, "mapping"):
                ch_map = {"C": 3, "R": 0, "G": 1, "B": 2, "X": 0}
                for ch, cx, cy in snode.curve_points:
                    ci = ch_map.get(ch.upper(), 0)
                    if ci < len(bn.mapping.curves):
                        bn.mapping.curves[ci].points.new(cx, cy)
                bn.mapping.update()

            slots = snode.input_slots if snode.input_slots else list(snode.inputs.items())
            for sk, inp in slots:
                if inp.default is None:
                    continue
                sock = _resolve_socket(bn, snode.node_type, sk, is_output=False)
                if sock is None:
                    continue
                val = inp.default
                if hasattr(sock, "default_value"):
                    dv = sock.default_value
                    if isinstance(val, tuple) and hasattr(dv, "__len__"):
                        if len(dv) == 4 and len(val) == 3:
                            val = (*val, 1.0)
                        elif len(dv) == 3 and len(val) == 4:
                            val = val[:3]
                    sock.default_value = val

            bpy_nodes[nid] = bn

        for lk in self.links:
            s_bn = bpy_nodes[lk.source_node]
            t_bn = bpy_nodes[lk.target_node]
            s_sock = _resolve_socket(s_bn, self.nodes[lk.source_node].node_type, lk.source_output, is_output=True)
            t_sock = _resolve_socket(t_bn, self.nodes[lk.target_node].node_type, lk.target_input, is_output=False)
            if s_sock is None:
                raise KeyError(f"Output socket '{lk.source_output}' not found on node '{lk.source_node}' ({s_bn.bl_idname}).")
            if t_sock is None:
                raise KeyError(f"Input socket '{lk.target_input}' not found on node '{lk.target_node}' ({t_bn.bl_idname}).")
            nt.links.new(s_sock, t_sock)

        return mat


def _resolve_socket(bpy_node: Any, node_type: str, key: str, is_output: bool) -> Any:
    """Resolve socket by exact name, Blender 4.0 alias, or integer index (e.g. '6' or 'Value[1]')."""
    coll = bpy_node.outputs if is_output else bpy_node.inputs
    if key.isdigit():
        idx = int(key)
        return coll[idx] if 0 <= idx < len(coll) else None

    m = re.match(r"^(.+)\[(\d+)\]$", key)
    if m:
        base_name, occ = m.group(1).strip(), int(m.group(2))
        matches = [s for s in coll if s.name == base_name]
        return matches[occ] if occ < len(matches) else None

    if key in coll:
        return coll[key]

    if not is_output and node_type == "ShaderNodeBsdfPrincipled" and key in _PRINCIPLED_SOCKET_ALIASES:
        aliased = _PRINCIPLED_SOCKET_ALIASES[key]
        if aliased in coll:
            return coll[aliased]

    # Blender 4.0 ShaderNodeMix RGBA socket fallback (Factor / A / B / Result)
    if node_type == "ShaderNodeMix":
        data_type = getattr(bpy_node, "data_type", "FLOAT")
        if data_type == "RGBA":
            if not is_output and key in ("Color1", "A"):
                return coll[6] if len(coll) > 6 else None
            if not is_output and key in ("Color2", "B"):
                return coll[7] if len(coll) > 7 else None
            if is_output and key in ("Color", "Result"):
                return coll[2] if len(coll) > 2 else None
    return None


def validate_dsl(dsl_text: str, strict_node_types: bool = True) -> Tuple[bool, List[str]]:
    """Validate a Shader DSL string without opening Blender."""
    graph = ShaderGraph.from_dsl(dsl_text, validate=False)
    errs = graph.validate(strict_node_types=strict_node_types)
    return (len(errs) == 0), errs


# Curated editable procedural material presets complementing surfaces.py's 10 NumPy tiles.
PRESETS: Dict[str, str] = {
    "porcelain_glaze": """
node tc ShaderNodeTexCoord
node noise ShaderNodeTexNoise
in Scale=26.0
in Detail=6.0
in Roughness=0.55
node bump ShaderNodeBump
in Strength=0.03
in Distance=0.001
node bsdf ShaderNodeBsdfPrincipled
in Base Color=(0.91, 0.89, 0.84, 1.0)
in Roughness=0.09
in IOR=1.52
in Coat Weight=0.85
in Coat Roughness=0.03
in Subsurface Weight=0.18
node out ShaderNodeOutputMaterial
link tc.Object -> noise.Vector
link noise.Fac -> bump.Height
link bump.Normal -> bsdf.Normal
link bsdf.BSDF -> out.Surface
""",
    "patinated_brass": """
node tc ShaderNodeTexCoord
node noise ShaderNodeTexNoise
in Scale=14.0
in Detail=9.0
in Roughness=0.65
node ramp_col ShaderNodeValToRGB
ramp_prop interpolation='EASE'
ramp_elem 0.28 (0.20, 0.14, 0.06, 1.0)
ramp_elem 0.65 (0.64, 0.45, 0.16, 1.0)
ramp_elem 0.90 (0.82, 0.64, 0.28, 1.0)
node ramp_r ShaderNodeValToRGB
ramp_elem 0.25 (0.58, 0.58, 0.58, 1.0)
ramp_elem 0.78 (0.22, 0.22, 0.22, 1.0)
node bump ShaderNodeBump
in Strength=0.12
in Distance=0.0015
node bsdf ShaderNodeBsdfPrincipled
in Metallic=0.96
node out ShaderNodeOutputMaterial
link tc.Object -> noise.Vector
link noise.Fac -> ramp_col.Fac
link noise.Fac -> ramp_r.Fac
link noise.Fac -> bump.Height
link ramp_col.Color -> bsdf.Base Color
link ramp_r.Color -> bsdf.Roughness
link bump.Normal -> bsdf.Normal
link bsdf.BSDF -> out.Surface
""",
    "translucent_jade": """
node tc ShaderNodeTexCoord
node noise ShaderNodeTexNoise
in Scale=6.5
in Detail=7.0
in Roughness=0.58
node ramp ShaderNodeValToRGB
ramp_prop interpolation='EASE'
ramp_elem 0.22 (0.07, 0.24, 0.15, 1.0)
ramp_elem 0.62 (0.19, 0.46, 0.30, 1.0)
ramp_elem 0.90 (0.48, 0.68, 0.52, 1.0)
node bsdf ShaderNodeBsdfPrincipled
in Roughness=0.16
in IOR=1.61
in Subsurface Weight=0.65
in Transmission Weight=0.22
in Coat Weight=0.45
in Coat Roughness=0.06
node out ShaderNodeOutputMaterial
link tc.Object -> noise.Vector
link noise.Fac -> ramp.Fac
link ramp.Color -> bsdf.Base Color
link bsdf.BSDF -> out.Surface
""",
    "frosted_glass": """
node tc ShaderNodeTexCoord
node noise ShaderNodeTexNoise
in Scale=120.0
in Detail=5.0
node bump ShaderNodeBump
in Strength=0.08
in Distance=0.0008
node bsdf ShaderNodeBsdfPrincipled
in Base Color=(0.94, 0.97, 0.99, 1.0)
in Roughness=0.24
in IOR=1.50
in Transmission Weight=0.92
node out ShaderNodeOutputMaterial
link tc.Object -> noise.Vector
link noise.Fac -> bump.Height
link bump.Normal -> bsdf.Normal
link bsdf.BSDF -> out.Surface
""",
    "velvet_plush": """
node tc ShaderNodeTexCoord
node lw ShaderNodeLayerWeight
in Blend=0.38
node noise ShaderNodeTexNoise
in Scale=48.0
in Detail=8.0
in Roughness=0.72
node mix_col ShaderNodeMix
prop data_type='RGBA'
in A=(0.24, 0.04, 0.07, 1.0)
in B=(0.54, 0.14, 0.19, 1.0)
node bump ShaderNodeBump
in Strength=0.16
in Distance=0.0012
node bsdf ShaderNodeBsdfPrincipled
in Roughness=0.88
in Specular IOR Level=0.18
in Sheen Weight=1.0
in Sheen Roughness=0.48
node out ShaderNodeOutputMaterial
link tc.Object -> noise.Vector
link lw.Facing -> mix_col.Factor
link mix_col.Result -> bsdf.Base Color
link noise.Fac -> bump.Height
link bump.Normal -> bsdf.Normal
link bsdf.BSDF -> out.Surface
""",
    "weathered_copper": """
node tc ShaderNodeTexCoord
node noise ShaderNodeTexNoise
in Scale=9.0
in Detail=10.0
in Roughness=0.68
node ramp_c ShaderNodeValToRGB
ramp_elem 0.30 (0.18, 0.44, 0.38, 1.0)
ramp_elem 0.56 (0.58, 0.28, 0.15, 1.0)
ramp_elem 0.85 (0.82, 0.44, 0.26, 1.0)
node ramp_m ShaderNodeValToRGB
ramp_elem 0.32 (0.15, 0.15, 0.15, 1.0)
ramp_elem 0.58 (0.95, 0.95, 0.95, 1.0)
node ramp_r ShaderNodeValToRGB
ramp_elem 0.32 (0.82, 0.82, 0.82, 1.0)
ramp_elem 0.72 (0.28, 0.28, 0.28, 1.0)
node bump ShaderNodeBump
in Strength=0.18
in Distance=0.002
node bsdf ShaderNodeBsdfPrincipled
node out ShaderNodeOutputMaterial
link tc.Object -> noise.Vector
link noise.Fac -> ramp_c.Fac
link noise.Fac -> ramp_m.Fac
link noise.Fac -> ramp_r.Fac
link noise.Fac -> bump.Height
link ramp_c.Color -> bsdf.Base Color
link ramp_m.Color -> bsdf.Metallic
link ramp_r.Color -> bsdf.Roughness
link bump.Normal -> bsdf.Normal
link bsdf.BSDF -> out.Surface
""",
}


def preset(name: str) -> ShaderGraph:
    """Return a validated ShaderGraph from the built-in procedural preset library."""
    if name not in PRESETS:
        raise KeyError(f"Unknown shader preset '{name}'. Available: {sorted(PRESETS)}")
    return ShaderGraph.from_dsl(PRESETS[name])


def render_swatch(
    dsl_or_graph: Any,
    out_dir: Any,
    *,
    name: str = "swatch",
    size: int = 320,
    samples: int = 24,
) -> Dict[str, Path]:
    """Render canonical 3-view lookdev swatches (plane, bright_ball, dark_ball) in Blender.

    Builds all preview geometry procedurally (no external .blend files required)
    and stitches a 3-panel contact strip at ``<out_dir>/<name>_strip.png``.
    """
    import bpy
    from mathutils import Vector
    from PIL import Image

    graph = (
        dsl_or_graph
        if isinstance(dsl_or_graph, ShaderGraph)
        else ShaderGraph.from_dsl(str(dsl_or_graph))
    )
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    scene.render.engine = "CYCLES"
    scene.cycles.device = "CPU"
    scene.cycles.samples = int(samples)
    scene.cycles.use_denoising = False
    scene.render.resolution_x = int(size)
    scene.render.resolution_y = int(size)
    try:
        scene.view_settings.view_transform = "AgX"
        scene.view_settings.look = "AgX - Medium High Contrast"
    except Exception:
        pass

    mat = graph.to_bpy(f"Mat_{name}")

    # Procedural studio lights
    def _aim(obj: Any, target: Vector) -> None:
        obj.rotation_euler = (target - obj.location).to_track_quat("-Z", "Y").to_euler()

    origin = Vector((0.0, 0.0, 0.0))
    for loc, energy, lsize, col in (
        ((-2.2, -2.4, 2.6), 240.0, 1.4, (1.0, 0.97, 0.92)),
        ((2.6, -2.0, 1.2), 65.0, 2.2, (0.90, 0.95, 1.0)),
        ((1.2, 2.6, 2.2), 180.0, 1.1, (1.0, 0.96, 0.88)),
    ):
        bpy.ops.object.light_add(type="AREA", location=loc)
        l = bpy.context.object
        l.data.energy = energy
        l.data.size = lsize
        l.data.color = col
        _aim(l, origin)

    bpy.ops.object.camera_add(location=(0.0, -2.4, 0.35))
    cam = scene.camera = bpy.context.object
    cam.data.lens = 55.0
    _aim(cam, origin)

    # Build procedural sphere and plane targets
    bpy.ops.mesh.primitive_uv_sphere_add(segments=48, ring_count=24, radius=0.72, location=(0, 0, 0))
    ball = bpy.context.object
    ball.name = "SwatchBall"
    bpy.ops.object.shade_smooth()
    ball.data.materials.append(mat)

    bpy.ops.mesh.primitive_plane_add(size=1.45, location=(0, 0, 0), rotation=(math.radians(78.0), 0.0, 0.0))
    plane = bpy.context.object
    plane.name = "SwatchPlane"
    plane.data.materials.append(mat)

    world = bpy.data.worlds.new("SwatchWorld")
    world.use_nodes = True
    bg = world.node_tree.nodes["Background"]
    scene.world = world

    outputs: Dict[str, Path] = {}
    views = [
        ("plane", True, False, (0.72, 0.72, 0.72, 1.0), 0.55),
        ("bright_ball", False, True, (0.86, 0.85, 0.82, 1.0), 0.75),
        ("dark_ball", False, True, (0.04, 0.04, 0.05, 1.0), 0.25),
    ]
    imgs = []
    for vname, show_plane, show_ball, wcol, wstr in views:
        plane.hide_render = not show_plane
        ball.hide_render = not show_ball
        bg.inputs["Color"].default_value = wcol
        bg.inputs["Strength"].default_value = wstr
        fp = out_path / f"{name}_{vname}.png"
        scene.render.filepath = str(fp)
        bpy.ops.render.render(write_still=True)
        outputs[vname] = fp
        imgs.append(Image.open(fp).convert("RGB"))

    strip = Image.new("RGB", (size * 3, size))
    for i, im in enumerate(imgs):
        strip.paste(im, (i * size, 0))
    strip_path = out_path / f"{name}_strip.png"
    strip.save(strip_path)
    outputs["strip"] = strip_path
    return outputs
