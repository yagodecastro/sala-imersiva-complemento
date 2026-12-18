"""Viewport RenderEngine using the GPU point-cloud + mesh renderer."""
from __future__ import annotations

import math
import struct
from collections.abc import Iterable
from dataclasses import dataclass, field

import bpy
import gpu
import numpy as np
from mathutils import Matrix, Vector

from . import dados

_DEFORM_MODIFIERS = {
    "NODES",
    "ARMATURE",
    "DISPLACE",
    "WAVE",
    "SIMPLE_DEFORM",
    "CURVE",
    "LATTICE",
    "SHRINKWRAP",
    "HOOK",
    "CAST",
    "SURFACE_DEFORM",
    "MESH_DEFORM",
    "CLOTH",
    "SOFT_BODY",
}

_GPU_PARAMS_TYPEDEF = """
struct GpuParams {
    vec4 sky_fog;
    vec4 sun_dir_fog;
    vec4 sun_col_exp;
    vec4 shadow_params;
    vec4 ssao_params;
    vec4 post_params;
    vec4 point_params;
    vec4 texel_params;
    vec4 ground_col;
    vec4 zenith_col;
    vec4 ambient_col;
    vec4 light_params;
};
"""

_SKY_VIEW_TYPEDEF = """
struct SkyView {
    mat4 sky_vp;
};
"""

_SKY_SAMPLE_GLSL = """
float sample_sky(vec4 sp) {
    if (u_params.light_params.w < 0.5) return 1.0;
    vec3 ndc = sp.xyz / max(sp.w, 0.0001);
    vec2 uv = ndc.xy * 0.5 + 0.5;
    if (uv.x < 0.0 || uv.x > 1.0 || uv.y < 0.0 || uv.y > 1.0) return 1.0;
    float ref = ndc.z * 0.5 + 0.5 - u_params.shadow_params.y;
    return ref <= texture(u_sky_map, uv).r ? 1.0 : u_params.light_params.x;
}
"""

_INST_BATCH_CAP = 254
_INST_MATRICES_TYPEDEF = """
struct InstanceMatrices {
    mat4 vp;
    mat4 light_vp;
    mat4 model[254];
};
"""

_POINT_LIGHTS_CAP = 64
_POINT_LIGHTS_TYPEDEF = """
struct PointLights {
    vec4 pos_radius[64];
    vec4 col_energy[64];
    vec4 count;
};
"""


@dataclass(frozen=True)
class _GeometryBatch:
    kind: str
    batch: gpu.types.GPUBatch
    bbox_min: Vector
    bbox_max: Vector
    element_count: int


@dataclass(frozen=True)
class _SceneDrawable:
    matrix_world: Matrix
    geom: _GeometryBatch
    dynamic: bool


@dataclass
class _GeometryCache:
    pt_fmt: gpu.types.GPUVertFormat
    mesh_fmt: gpu.types.GPUVertFormat
    points: dict[bpy.types.ID, list[_GeometryBatch]] = field(default_factory=dict)
    meshes: dict[bpy.types.ID, _GeometryBatch | None] = field(default_factory=dict)
    dynamic_objs: set[bpy.types.Object] = field(default_factory=set)
    static_ready: bool = False
    static_pt_draws: list[_SceneDrawable] = field(default_factory=list)
    static_mesh_draws: list[_SceneDrawable] = field(default_factory=list)
    static_pt_bmins: np.ndarray = field(default_factory=lambda: np.zeros((0, 3), dtype=np.float32))
    static_pt_bmaxs: np.ndarray = field(default_factory=lambda: np.zeros((0, 3), dtype=np.float32))
    static_m_bmins: np.ndarray = field(default_factory=lambda: np.zeros((0, 3), dtype=np.float32))
    static_m_bmaxs: np.ndarray = field(default_factory=lambda: np.zeros((0, 3), dtype=np.float32))
    animated_objs: set[bpy.types.Object] = field(default_factory=set)
    animated_has_instancers: bool = False


def _batch_bbox_in_frustum(vp: np.ndarray, bmins: np.ndarray, bmaxs: np.ndarray) -> np.ndarray:
    n = len(bmins)
    if n == 0:
        return np.zeros(0, dtype=bool)
    xs = np.stack((bmins[:, 0], bmaxs[:, 0]), axis=1)
    ys = np.stack((bmins[:, 1], bmaxs[:, 1]), axis=1)
    zs = np.stack((bmins[:, 2], bmaxs[:, 2]), axis=1)
    corners = np.empty((n, 8, 4), dtype=np.float32)
    idx = 0
    for ix in (0, 1):
        for iy in (0, 1):
            for iz in (0, 1):
                corners[:, idx, 0] = xs[:, ix]
                corners[:, idx, 1] = ys[:, iy]
                corners[:, idx, 2] = zs[:, iz]
                corners[:, idx, 3] = 1.0
                idx += 1
    clip = corners @ vp.T
    w = clip[:, :, 3]
    x, y, z = clip[:, :, 0], clip[:, :, 1], clip[:, :, 2]
    outside = (
        np.all(x < -w, axis=1) | np.all(x > w, axis=1)
        | np.all(y < -w, axis=1) | np.all(y > w, axis=1)
        | np.all(z < -w, axis=1) | np.all(z > w, axis=1)
        | np.all(w <= 0.0, axis=1)
    )
    return ~outside


def _world_aabb(mat: Matrix, bmin: Vector, bmax: Vector) -> tuple[tuple[float, float, float], tuple[float, float, float]]:
    pts = [
        mat @ Vector((x, y, z))
        for x in (bmin.x, bmax.x)
        for y in (bmin.y, bmax.y)
        for z in (bmin.z, bmax.z)
    ]
    return (
        (min(p.x for p in pts), min(p.y for p in pts), min(p.z for p in pts)),
        (max(p.x for p in pts), max(p.y for p in pts), max(p.z for p in pts)),
    )


def _ortho_matrix(half_extent: float, near: float, far: float) -> Matrix:
    inv_e = 1.0 / half_extent
    inv_fn = 1.0 / (far - near)
    return Matrix((
        (inv_e, 0.0, 0.0, 0.0),
        (0.0, inv_e, 0.0, 0.0),
        (0.0, 0.0, -2.0 * inv_fn, -(far + near) * inv_fn),
        (0.0, 0.0, 0.0, 1.0),
    ))


def _point_format() -> gpu.types.GPUVertFormat:
    fmt = gpu.types.GPUVertFormat()
    fmt.attr_add(id="pos", comp_type="F32", len=3, fetch_mode="FLOAT")
    fmt.attr_add(id="col", comp_type="F32", len=4, fetch_mode="FLOAT")
    fmt.attr_add(id="rad", comp_type="F32", len=1, fetch_mode="FLOAT")
    fmt.attr_add(id="glow", comp_type="F32", len=1, fetch_mode="FLOAT")
    return fmt


def _mesh_format() -> gpu.types.GPUVertFormat:
    fmt = gpu.types.GPUVertFormat()
    fmt.attr_add(id="pos", comp_type="F32", len=3, fetch_mode="FLOAT")
    fmt.attr_add(id="nor", comp_type="F32", len=3, fetch_mode="FLOAT")
    fmt.attr_add(id="col", comp_type="F32", len=4, fetch_mode="FLOAT")
    return fmt


def passo_do_modo_leve(opcoes: dados.MotorGpu) -> int:
    """Stride used when light mode is enabled (`1` keeps all points)."""
    if not opcoes.modo_leve or opcoes.fracao_leve >= 1.0:
        return 1
    return max(1, round(1.0 / opcoes.fracao_leve))


def _build_point_batches(
    pc: bpy.types.PointCloud,
    fmt: gpu.types.GPUVertFormat,
    default_radius: float,
    max_pontos_vbo: int,
    passo: int = 1,
) -> list[_GeometryBatch]:
    n = len(pc.points)
    if n == 0:
        return []
    pos = np.empty(n * 3, dtype=np.float32)
    pc.points.foreach_get("co", pos)
    pos_3d = pos.reshape(n, 3)

    rad = np.empty(n, dtype=np.float32)
    if "radius" in pc.attributes:
        pc.attributes["radius"].data.foreach_get("value", rad)
    else:
        rad.fill(default_radius)

    col_4d = np.ones((n, 4), dtype=np.float32)
    col_attr = pc.attributes.get("Color") or pc.attributes.get("color") or pc.attributes.get("Col")
    if col_attr is not None:
        buf = np.empty(n * 4, dtype=np.float32)
        col_attr.data.foreach_get("color", buf)
        col_4d = buf.reshape(n, 4)

    glow = np.zeros(n, dtype=np.float32)
    if "glow" in pc.attributes:
        pc.attributes["glow"].data.foreach_get("value", glow)

    if passo > 1:
        pos_3d = np.ascontiguousarray(pos_3d[::passo])
        rad = np.ascontiguousarray(rad[::passo])
        col_4d = np.ascontiguousarray(col_4d[::passo])
        glow = np.ascontiguousarray(glow[::passo])
        n = len(pos_3d)
        if n == 0:
            return []

    batches: list[_GeometryBatch] = []
    for start in range(0, n, max_pontos_vbo):
        end = min(start + max_pontos_vbo, n)
        chunk_pos = pos_3d[start:end]
        vbo = gpu.types.GPUVertBuf(fmt, len=end - start)
        vbo.attr_fill(id="pos", data=chunk_pos)
        vbo.attr_fill(id="col", data=col_4d[start:end])
        vbo.attr_fill(id="rad", data=rad[start:end])
        vbo.attr_fill(id="glow", data=glow[start:end])
        batches.append(
            _GeometryBatch(
                kind="POINTS",
                batch=gpu.types.GPUBatch(type="POINTS", buf=vbo),
                bbox_min=Vector(chunk_pos.min(axis=0).tolist()),
                bbox_max=Vector(chunk_pos.max(axis=0).tolist()),
                element_count=end - start,
            )
        )
    return batches


def _is_volume_only_material(mat: bpy.types.Material | None) -> bool:
    if mat is None or not mat.use_nodes or mat.node_tree is None:
        return False
    out = next((n for n in mat.node_tree.nodes if n.type == "OUTPUT_MATERIAL"), None)
    if out is None:
        return False
    return bool(out.inputs["Volume"].is_linked and not out.inputs["Surface"].is_linked)


def _material_base_color(mat: bpy.types.Material | None, fallback: tuple[float, float, float, float]) -> tuple[float, float, float, float]:
    if mat is None:
        return fallback
    if mat.use_nodes and mat.node_tree is not None:
        for node in mat.node_tree.nodes:
            if node.type == "BSDF_PRINCIPLED":
                c = node.inputs["Base Color"].default_value
                return (float(c[0]), float(c[1]), float(c[2]), float(c[3]))
    c = mat.diffuse_color
    return (float(c[0]), float(c[1]), float(c[2]), float(c[3]))


def _build_mesh_batch(mesh: bpy.types.Mesh, obj: bpy.types.Object, fmt: gpu.types.GPUVertFormat) -> _GeometryBatch | None:
    if len(mesh.polygons) == 0 or len(mesh.vertices) == 0:
        return None
    if len(mesh.materials) > 0 and all(_is_volume_only_material(m) for m in mesh.materials):
        return None
    mesh.calc_loop_triangles()
    n_tris = len(mesh.loop_triangles)
    if n_tris == 0:
        return None
    n_verts = len(mesh.vertices)
    vert_pos = np.empty(n_verts * 3, dtype=np.float32)
    mesh.vertices.foreach_get("co", vert_pos)
    vert_pos = vert_pos.reshape(n_verts, 3)

    vert_nor = np.empty(n_verts * 3, dtype=np.float32)
    mesh.vertices.foreach_get("normal", vert_nor)
    vert_nor = vert_nor.reshape(n_verts, 3)

    tri_verts = np.empty(n_tris * 3, dtype=np.int32)
    mesh.loop_triangles.foreach_get("vertices", tri_verts)
    pos_3d = vert_pos[tri_verts]
    nor_3d = vert_nor[tri_verts]

    col_attr = mesh.attributes.get("Col") or mesh.attributes.get("Color") or mesh.attributes.get("color")
    if col_attr is not None and col_attr.domain == "POINT":
        v_col = np.empty(n_verts * 4, dtype=np.float32)
        col_attr.data.foreach_get("color", v_col)
        col_4d = v_col.reshape(n_verts, 4)[tri_verts]
    elif col_attr is not None and col_attr.domain == "CORNER":
        l_col = np.empty(len(mesh.loops) * 4, dtype=np.float32)
        col_attr.data.foreach_get("color", l_col)
        tri_loops = np.empty(n_tris * 3, dtype=np.int32)
        mesh.loop_triangles.foreach_get("loops", tri_loops)
        col_4d = l_col.reshape(len(mesh.loops), 4)[tri_loops]
    else:
        mat_colors = [
            _material_base_color(m, tuple(map(float, obj.color)))
            for m in (mesh.materials if len(mesh.materials) > 0 else [None])
        ]
        mat_arr = np.asarray(mat_colors, dtype=np.float32)
        tri_mats = np.empty(n_tris, dtype=np.int32)
        mesh.loop_triangles.foreach_get("material_index", tri_mats)
        tri_mats = np.clip(tri_mats, 0, len(mat_arr) - 1)
        col_4d = np.repeat(mat_arr[tri_mats], 3, axis=0)

    vbo = gpu.types.GPUVertBuf(fmt, len=n_tris * 3)
    vbo.attr_fill(id="pos", data=pos_3d)
    vbo.attr_fill(id="nor", data=nor_3d)
    vbo.attr_fill(id="col", data=col_4d)
    return _GeometryBatch(
        kind="TRIS",
        batch=gpu.types.GPUBatch(type="TRIS", buf=vbo),
        bbox_min=Vector(vert_pos.min(axis=0).tolist()),
        bbox_max=Vector(vert_pos.max(axis=0).tolist()),
        element_count=n_tris * 3,
    )


def _has_dynamic_geometry(obj: bpy.types.Object) -> bool:
    orig = obj.original
    data = orig.data
    if getattr(data, "shape_keys", None) and data.shape_keys.animation_data is not None:
        return True
    if not orig.modifiers:
        return False
    if any(m.type in _DEFORM_MODIFIERS for m in orig.modifiers):
        return True
    anim = orig.animation_data
    if anim is not None:
        if anim.drivers and any("modifiers[" in d.data_path for d in anim.drivers):
            return True
    return False


def _has_animated_transform(obj: bpy.types.Object) -> bool:
    cur: bpy.types.Object | None = obj.original
    while cur is not None:
        if cur.animation_data is not None or len(cur.constraints) > 0:
            return True
        cur = cur.parent.original if cur.parent is not None else None
    return False


def _aabbs_array(draws: list[_SceneDrawable]) -> tuple[np.ndarray, np.ndarray]:
    if not draws:
        return np.zeros((0, 3), dtype=np.float32), np.zeros((0, 3), dtype=np.float32)
    boxes = [_world_aabb(d.matrix_world, d.geom.bbox_min, d.geom.bbox_max) for d in draws]
    return np.array([b[0] for b in boxes], dtype=np.float32), np.array([b[1] for b in boxes], dtype=np.float32)


def _append_eval_drawables(
    eval_obj: bpy.types.Object,
    matrix_world: Matrix,
    cache: _GeometryCache,
    opcoes: dados.MotorGpu,
    is_dyn: bool,
    pt_out: list[_SceneDrawable],
    mesh_out: list[_SceneDrawable],
) -> None:
    passo = passo_do_modo_leve(opcoes)
    if is_dyn and opcoes.geometria_dinamica:
        if eval_obj.type == "POINTCLOUD":
            for geom in _build_point_batches(eval_obj.data, cache.pt_fmt, opcoes.raio_padrao, opcoes.max_pontos_vbo, passo):
                pt_out.append(_SceneDrawable(matrix_world=matrix_world.copy(), geom=geom, dynamic=True))
        else:
            geom = _build_mesh_batch(eval_obj.data, eval_obj, cache.mesh_fmt)
            if geom is not None:
                mesh_out.append(_SceneDrawable(matrix_world=matrix_world.copy(), geom=geom, dynamic=True))
        return

    key = eval_obj.data.original
    if eval_obj.type == "POINTCLOUD":
        if key not in cache.points:
            cache.points[key] = _build_point_batches(
                eval_obj.data, cache.pt_fmt, opcoes.raio_padrao, opcoes.max_pontos_vbo, passo
            )
        for geom in cache.points[key]:
            pt_out.append(_SceneDrawable(matrix_world=matrix_world.copy(), geom=geom, dynamic=False))
    else:
        if key not in cache.meshes:
            cache.meshes[key] = _build_mesh_batch(eval_obj.data, eval_obj, cache.mesh_fmt)
        geom = cache.meshes[key]
        if geom is not None:
            mesh_out.append(_SceneDrawable(matrix_world=matrix_world.copy(), geom=geom, dynamic=False))


def _collect_scene_batches(
    depsgraph: bpy.types.Depsgraph,
    cache: _GeometryCache,
    opcoes: dados.MotorGpu,
) -> tuple[list[_SceneDrawable], np.ndarray, np.ndarray, list[_SceneDrawable], np.ndarray, np.ndarray, bool]:
    allowed_types = {"POINTCLOUD", "MESH"} if opcoes.malhas else {"POINTCLOUD"}
    if not cache.static_ready:
        cache.static_pt_draws.clear()
        cache.static_mesh_draws.clear()
        cache.animated_objs.clear()
        cache.animated_has_instancers = False
        dyn_pt: list[_SceneDrawable] = []
        dyn_mesh: list[_SceneDrawable] = []

        for inst in depsgraph.object_instances:
            eval_obj = inst.object
            if eval_obj.type not in allowed_types:
                continue
            orig = eval_obj.original
            is_dyn = orig in cache.dynamic_objs or _has_dynamic_geometry(eval_obj)
            anim_xform = _has_animated_transform(eval_obj) or (
                inst.is_instance and inst.parent is not None and _has_animated_transform(inst.parent)
            )
            if is_dyn or anim_xform:
                if is_dyn and opcoes.geometria_dinamica:
                    cache.dynamic_objs.add(orig)
                else:
                    cache.animated_objs.add(orig)
                if inst.is_instance:
                    cache.animated_has_instancers = True
                if not eval_obj.hide_viewport:
                    _append_eval_drawables(eval_obj, inst.matrix_world, cache, opcoes, is_dyn, dyn_pt, dyn_mesh)
            elif not eval_obj.hide_viewport:
                _append_eval_drawables(
                    eval_obj, inst.matrix_world, cache, opcoes, False, cache.static_pt_draws, cache.static_mesh_draws
                )

        cache.static_pt_bmins, cache.static_pt_bmaxs = _aabbs_array(cache.static_pt_draws)
        cache.static_m_bmins, cache.static_m_bmaxs = _aabbs_array(cache.static_mesh_draws)
        cache.static_ready = True
    else:
        dyn_pt = []
        dyn_mesh = []
        if cache.animated_has_instancers:
            tracked = cache.dynamic_objs | cache.animated_objs
            for inst in depsgraph.object_instances:
                eval_obj = inst.object
                if eval_obj.hide_viewport or eval_obj.type not in allowed_types:
                    continue
                orig = eval_obj.original
                if orig not in tracked and not (inst.is_instance and inst.parent is not None and inst.parent.original in tracked):
                    continue
                _append_eval_drawables(eval_obj, inst.matrix_world, cache, opcoes, orig in cache.dynamic_objs, dyn_pt, dyn_mesh)
        else:
            for orig in cache.dynamic_objs | cache.animated_objs:
                eval_obj = orig.evaluated_get(depsgraph)
                if eval_obj.hide_viewport or eval_obj.type not in allowed_types:
                    continue
                _append_eval_drawables(eval_obj, eval_obj.matrix_world, cache, opcoes, orig in cache.dynamic_objs, dyn_pt, dyn_mesh)

    has_dynamic = bool(dyn_pt or dyn_mesh)
    if dyn_pt:
        dp_min, dp_max = _aabbs_array(dyn_pt)
        pts_list = cache.static_pt_draws + dyn_pt
        pt_bmins = np.concatenate((cache.static_pt_bmins, dp_min), axis=0) if len(cache.static_pt_draws) else dp_min
        pt_bmaxs = np.concatenate((cache.static_pt_bmaxs, dp_max), axis=0) if len(cache.static_pt_draws) else dp_max
    else:
        pts_list = cache.static_pt_draws
        pt_bmins = cache.static_pt_bmins
        pt_bmaxs = cache.static_pt_bmaxs

    if dyn_mesh:
        dm_min, dm_max = _aabbs_array(dyn_mesh)
        mesh_list = cache.static_mesh_draws + dyn_mesh
        m_bmins = np.concatenate((cache.static_m_bmins, dm_min), axis=0) if len(cache.static_mesh_draws) else dm_min
        m_bmaxs = np.concatenate((cache.static_m_bmaxs, dm_max), axis=0) if len(cache.static_mesh_draws) else dm_max
    else:
        mesh_list = cache.static_mesh_draws
        m_bmins = cache.static_m_bmins
        m_bmaxs = cache.static_m_bmaxs

    return pts_list, pt_bmins, pt_bmaxs, mesh_list, m_bmins, m_bmaxs, has_dynamic


def _find_color_ramp(socket: bpy.types.NodeSocket, depth: int = 0) -> bpy.types.Node | None:
    if not socket.is_linked or depth > 6:
        return None
    for link in socket.links:
        node = link.from_node
        if node.type == "VALTORGB":
            return node
        for inp in node.inputs:
            found = _find_color_ramp(inp, depth + 1)
            if found is not None:
                return found
    return None


def _world_colors(world: bpy.types.World | None) -> tuple[tuple[float, float, float], tuple[float, float, float], tuple[float, float, float], tuple[float, float, float]]:
    default = (0.0, 0.0, 0.0)
    if world is None:
        return default, default, default, default
    if not (world.use_nodes and world.node_tree is not None):
        c = world.color
        col = (float(c[0]), float(c[1]), float(c[2]))
        return col, col, col, col

    out = next((n for n in world.node_tree.nodes if n.type == "OUTPUT_WORLD"), None)
    cam_bg = amb_bg = None
    if out is not None and out.inputs["Surface"].is_linked:
        surf = out.inputs["Surface"].links[0].from_node
        if surf.type == "MIX_SHADER":
            inps = [s for s in surf.inputs if s.type == "SHADER" and s.is_linked]
            if len(inps) == 2:
                n0, n1 = inps[0].links[0].from_node, inps[1].links[0].from_node
                if n0.type == "BACKGROUND" and n1.type == "BACKGROUND":
                    cam_bg, amb_bg = n1, n0
        elif surf.type == "BACKGROUND":
            cam_bg = amb_bg = surf
    if cam_bg is None:
        bgs = [n for n in world.node_tree.nodes if n.type == "BACKGROUND"]
        if not bgs:
            return default, default, default, default
        cam_bg = bgs[0]
        amb_bg = bgs[1] if len(bgs) > 1 else bgs[0]

    strength = float(cam_bg.inputs["Strength"].default_value)
    cr = _find_color_ramp(cam_bg.inputs["Color"])
    if cr is not None:
        g = cr.color_ramp.evaluate(0.0)
        z = cr.color_ramp.evaluate(1.0)
        mid = min(cr.color_ramp.elements, key=lambda e: abs(e.position - 0.505))
        h = mid.color if 0.45 <= mid.position <= 0.65 else cr.color_ramp.evaluate(0.505)
        ground = (float(g[0]) * strength, float(g[1]) * strength, float(g[2]) * strength)
        horizon = (float(h[0]) * strength, float(h[1]) * strength, float(h[2]) * strength)
        zenith = (float(z[0]) * strength, float(z[1]) * strength, float(z[2]) * strength)
    else:
        c = cam_bg.inputs["Color"].default_value
        col = (float(c[0]) * strength, float(c[1]) * strength, float(c[2]) * strength)
        ground = horizon = zenith = col

    if amb_bg is not None and not amb_bg.inputs["Color"].is_linked:
        ac = amb_bg.inputs["Color"].default_value
        ast = float(amb_bg.inputs["Strength"].default_value)
        ambient = (float(ac[0]) * ast, float(ac[1]) * ast, float(ac[2]) * ast)
    else:
        ambient = horizon
    return horizon, ground, zenith, ambient


def _pack_params(
    scene: bpy.types.Scene,
    texel: tuple[float, float],
    opcoes: dados.MotorGpu,
) -> tuple[bytes, bool, tuple[float, float, float], tuple[float, float, float]]:
    horizon, ground, zenith, ambient = _world_colors(scene.world)
    fog_density = 0.0
    if opcoes.neblina and scene.world is not None and scene.world.mist_settings.use_mist and scene.world.mist_settings.depth > 0.0:
        fog_density = 1.0 / float(scene.world.mist_settings.depth)
    sun_dir = (0.4, 0.4, 0.8)
    sun_col = (0.0, 0.0, 0.0)
    suns = [o for o in scene.objects if o.type == "LIGHT" and o.data.type == "SUN" and not o.hide_viewport]
    if suns:
        sun = max(suns, key=lambda o: float(o.data.energy) * max(o.data.color))
        to_light = -(sun.matrix_world.to_3x3() @ Vector((0.0, 0.0, -1.0))).normalized()
        sun_dir = (float(to_light.x), float(to_light.y), float(to_light.z))
        sun_col = tuple(sum(float(o.data.color[i]) * float(o.data.energy) for o in suns) for i in range(3))
    exposure = float(math.pow(2.0, scene.view_settings.exposure))
    has_shadow = opcoes.sombras and any(c > 0.0 for c in sun_col)
    use_sky_map = 1.0 if opcoes.sombras else 0.0
    packed = struct.pack(
        "48f",
        horizon[0], horizon[1], horizon[2], fog_density,
        sun_dir[0], sun_dir[1], sun_dir[2], opcoes.neblina_maxima,
        sun_col[0], sun_col[1], sun_col[2], exposure,
        1.0 if has_shadow else 0.0, opcoes.vies_sombra, opcoes.sombra_pontos, opcoes.sombra_malhas,
        1.0 if opcoes.ssao else 0.0, opcoes.ssao_limiar_min, opcoes.ssao_limiar_max, opcoes.ssao_forca,
        1.0 if opcoes.tone_mapping else 0.0, opcoes.luz_minima_malhas, opcoes.fator_brilho, 1.0 if opcoes.lod_por_distancia else 0.0,
        opcoes.ponto_min_px, opcoes.ponto_max_px, opcoes.ponto_sombra_max_px, 1.0 if opcoes.ponto_redondo else 0.0,
        texel[0], texel[1], opcoes.lod_distancia_m, opcoes.lod_minimo,
        ground[0], ground[1], ground[2], 0.0,
        zenith[0], zenith[1], zenith[2], 0.0,
        ambient[0], ambient[1], ambient[2], 0.0,
        opcoes.ceu_coberto, opcoes.cosseno_do_sol_nos_pontos, opcoes.ganho_lampadas, use_sky_map,
    )
    return packed, has_shadow, sun_dir, sun_col


def _pack_point_lights(lights: Iterable[tuple[tuple[float, float, float], float, tuple[float, float, float], float]], cam_center: Vector) -> bytes:
    ranked: list[tuple[float, tuple[float, float, float], float, tuple[float, float, float], float]] = []
    cx, cy, cz = float(cam_center.x), float(cam_center.y), float(cam_center.z)
    for pos, radius, col, energy in lights:
        if energy <= 0.0:
            continue
        dx, dy, dz = pos[0] - cx, pos[1] - cy, pos[2] - cz
        ranked.append((dx * dx + dy * dy + dz * dz, pos, radius, col, energy))
    ranked.sort(key=lambda item: item[0])
    chosen = ranked[:_POINT_LIGHTS_CAP]
    pos_data: list[float] = []
    col_data: list[float] = []
    inv_lambert = 1.0 / (8.0 * math.pi * math.pi)
    for _, pos, radius, col, energy in chosen:
        pos_data.extend((pos[0], pos[1], pos[2], max(radius, 0.25)))
        col_data.extend((col[0], col[1], col[2], energy * inv_lambert))
    pad = _POINT_LIGHTS_CAP - len(chosen)
    if pad > 0:
        pos_data.extend((0.0, 0.0, 0.0, 1.0) * pad)
        col_data.extend((0.0, 0.0, 0.0, 0.0) * pad)
    return struct.pack(f"{_POINT_LIGHTS_CAP * 4}f{_POINT_LIGHTS_CAP * 4}f4f", *pos_data, *col_data, float(len(chosen)), 0.0, 0.0, 0.0)


def _create_shaders(ponto_redondo: bool) -> tuple[gpu.types.GPUShader, gpu.types.GPUShader, gpu.types.GPUShader, gpu.types.GPUShader, gpu.types.GPUShader, gpu.types.GPUShader]:
    def _shadow(kind: str) -> gpu.types.GPUShader:
        info = gpu.types.GPUShaderCreateInfo()
        if kind == "POINTS":
            info.typedef_source(_GPU_PARAMS_TYPEDEF + "\n" + _INST_MATRICES_TYPEDEF)
            info.uniform_buf(0, "GpuParams", "u_params")
            info.uniform_buf(1, "InstanceMatrices", "u_inst")
            info.vertex_in(0, "VEC3", "pos")
            info.vertex_in(1, "FLOAT", "rad")
            info.push_constant("FLOAT", "u_point_scale")
        else:
            info.typedef_source(_GPU_PARAMS_TYPEDEF)
            info.uniform_buf(0, "GpuParams", "u_params")
            info.vertex_in(0, "VEC3", "pos")
            info.push_constant("MAT4", "u_mvp")
        iface = gpu.types.GPUStageInterfaceInfo(f"vp_sh_{kind}")
        iface.smooth("FLOAT", "v_depth")
        info.vertex_out(iface)
        info.fragment_out(0, "VEC4", "fragColor")
        if kind == "POINTS":
            info.vertex_source(
                """
                void main() {
                    vec4 wp = u_inst.model[gl_InstanceID] * vec4(pos, 1.0);
                    gl_Position = u_inst.vp * wp;
                    gl_PointSize = clamp(rad * u_point_scale, u_params.point_params.x, u_params.point_params.z);
                    v_depth = gl_Position.z * 0.5 + 0.5;
                }
                """
            )
        else:
            info.vertex_source(
                """
                void main() {
                    gl_Position = u_mvp * vec4(pos, 1.0);
                    v_depth = gl_Position.z * 0.5 + 0.5;
                }
                """
            )
        info.fragment_source("void main() { fragColor = vec4(v_depth, 0.0, 0.0, 1.0); }")
        return gpu.shader.create_from_info(info)

    pt_info = gpu.types.GPUShaderCreateInfo()
    pt_info.typedef_source(_GPU_PARAMS_TYPEDEF + "\n" + _INST_MATRICES_TYPEDEF + "\n" + _POINT_LIGHTS_TYPEDEF + "\n" + _SKY_VIEW_TYPEDEF)
    pt_info.uniform_buf(0, "GpuParams", "u_params")
    pt_info.uniform_buf(1, "InstanceMatrices", "u_inst")
    pt_info.uniform_buf(2, "PointLights", "u_lights")
    pt_info.uniform_buf(3, "SkyView", "u_sky")
    pt_info.vertex_in(0, "VEC3", "pos")
    pt_info.vertex_in(1, "VEC4", "col")
    pt_info.vertex_in(2, "FLOAT", "rad")
    pt_info.vertex_in(3, "FLOAT", "glow")
    pt_info.push_constant("FLOAT", "u_point_scale")
    pt_info.sampler(0, "FLOAT_2D", "u_shadow_map")
    pt_info.sampler(1, "FLOAT_2D", "u_sky_map")
    pt_iface = gpu.types.GPUStageInterfaceInfo("vp_pt_iface")
    pt_iface.smooth("VEC4", "v_col")
    pt_iface.smooth("VEC4", "v_shadow_pos")
    pt_iface.smooth("VEC4", "v_sky_pos")
    pt_iface.smooth("VEC3", "v_point_light")
    pt_iface.smooth("FLOAT", "v_depth")
    pt_iface.smooth("FLOAT", "v_glow")
    pt_info.vertex_out(pt_iface)
    pt_info.fragment_out(0, "VEC4", "fragColor")
    pt_info.vertex_source(
        """
        void main() {
            vec4 wp = u_inst.model[gl_InstanceID] * vec4(pos, 1.0);
            gl_Position = u_inst.vp * wp;
            float w = max(gl_Position.w, 0.001);
            if (u_params.post_params.w > 0.5) {
                float lod_dist = max(u_params.texel_params.z, 0.001);
                if (w > lod_dist) {
                    float keep = clamp(lod_dist / w, clamp(u_params.texel_params.w, 0.01, 1.0), 1.0);
                    uint h = uint(gl_VertexID) * 747796405u + 2891336453u;
                    h = ((h >> ((h >> 28u) + 4u)) ^ h) * 277803737u;
                    float r = float((h >> 22u) ^ h) * (1.0 / 4294967296.0);
                    if (r > keep) {
                        gl_Position = vec4(2.0, 2.0, 2.0, 1.0);
                        gl_PointSize = 0.0;
                        return;
                    }
                }
            }
            vec3 pl = vec3(0.0);
            int n_lights = int(u_lights.count.x + 0.5);
            for (int i = 0; i < n_lights; i++) {
                vec4 pr = u_lights.pos_radius[i];
                vec3 diff = pr.xyz - wp.xyz;
                float d2 = dot(diff, diff);
                if (d2 < 225.0) {
                    float d = sqrt(d2);
                    float fade = clamp(1.0 - d / 15.0, 0.0, 1.0);
                    vec4 ce = u_lights.col_energy[i];
                    pl += ce.rgb * (ce.a * fade / (d2 + pr.w * pr.w));
                }
            }
            gl_PointSize = clamp(rad * u_point_scale / w, u_params.point_params.x, u_params.point_params.y);
            v_col = col;
            v_depth = w;
            v_glow = glow;
            v_point_light = pl;
            v_shadow_pos = u_inst.light_vp * wp;
            v_sky_pos = u_sky.sky_vp * wp;
        }
        """
    )
    discard_line = "vec2 d = gl_PointCoord - vec2(0.5); if (dot(d, d) > 0.25) discard;\n            " if ponto_redondo else ""
    pt_info.fragment_source(
        _SKY_SAMPLE_GLSL + f"""
        float sample_shadow(vec4 sp) {{
            if (u_params.shadow_params.x < 0.5) return 1.0;
            vec3 ndc = sp.xyz / max(sp.w, 0.0001);
            vec2 uv = ndc.xy * 0.5 + 0.5;
            if (uv.x < 0.0 || uv.x > 1.0 || uv.y < 0.0 || uv.y > 1.0) return 1.0;
            float ref = ndc.z * 0.5 + 0.5 - u_params.shadow_params.y;
            float d = texture(u_shadow_map, uv).r;
            return ref <= d ? 1.0 : u_params.shadow_params.z;
        }}
        void main() {{
            {discard_line}vec3 sky = u_params.ambient_col.rgb * sample_sky(v_sky_pos);
            vec3 sun = u_params.sun_col_exp.rgb * (u_params.light_params.y / 3.14159265) * sample_shadow(v_shadow_pos);
            vec3 lamps = v_point_light * u_params.light_params.z;
            vec3 rgb = v_col.rgb * (sky + sun + lamps + vec3(v_glow * u_params.post_params.z));
            fragColor = vec4(rgb, v_depth);
        }}
        """
    )

    mesh_info = gpu.types.GPUShaderCreateInfo()
    mesh_info.typedef_source(_GPU_PARAMS_TYPEDEF + "\n" + _POINT_LIGHTS_TYPEDEF + "\n" + _SKY_VIEW_TYPEDEF)
    mesh_info.uniform_buf(0, "GpuParams", "u_params")
    mesh_info.uniform_buf(2, "PointLights", "u_lights")
    mesh_info.uniform_buf(3, "SkyView", "u_sky")
    mesh_info.vertex_in(0, "VEC3", "pos")
    mesh_info.vertex_in(1, "VEC3", "nor")
    mesh_info.vertex_in(2, "VEC4", "col")
    mesh_info.push_constant("MAT4", "u_mvp")
    mesh_info.push_constant("MAT4", "u_model")
    mesh_info.push_constant("MAT4", "u_light_mvp")
    mesh_info.sampler(0, "FLOAT_2D", "u_shadow_map")
    mesh_info.sampler(1, "FLOAT_2D", "u_sky_map")
    m_iface = gpu.types.GPUStageInterfaceInfo("vp_mesh_iface")
    m_iface.smooth("VEC4", "v_col")
    m_iface.smooth("VEC3", "v_nor")
    m_iface.smooth("VEC4", "v_shadow_pos")
    m_iface.smooth("VEC4", "v_sky_pos")
    m_iface.smooth("VEC3", "v_point_light")
    m_iface.smooth("FLOAT", "v_depth")
    mesh_info.vertex_out(m_iface)
    mesh_info.fragment_out(0, "VEC4", "fragColor")
    mesh_info.vertex_source(
        """
        void main() {
            vec4 wp = u_model * vec4(pos, 1.0);
            gl_Position = u_mvp * vec4(pos, 1.0);
            vec3 pl = vec3(0.0);
            int n_lights = int(u_lights.count.x + 0.5);
            for (int i = 0; i < n_lights; i++) {
                vec4 pr = u_lights.pos_radius[i];
                vec3 diff = pr.xyz - wp.xyz;
                float d2 = dot(diff, diff);
                if (d2 < 225.0) {
                    float d = sqrt(d2);
                    float fade = clamp(1.0 - d / 15.0, 0.0, 1.0);
                    vec4 ce = u_lights.col_energy[i];
                    pl += ce.rgb * (ce.a * fade / (d2 + pr.w * pr.w));
                }
            }
            v_col = col;
            v_nor = normalize(mat3(u_model) * nor);
            v_depth = max(gl_Position.w, 0.001);
            v_point_light = pl;
            v_shadow_pos = u_light_mvp * vec4(pos, 1.0);
            v_sky_pos = u_sky.sky_vp * wp;
        }
        """
    )
    mesh_info.fragment_source(
        _SKY_SAMPLE_GLSL + """
        float sample_shadow(vec4 sp) {
            if (u_params.shadow_params.x < 0.5) return 1.0;
            vec3 ndc = sp.xyz / max(sp.w, 0.0001);
            vec2 uv = ndc.xy * 0.5 + 0.5;
            if (uv.x < 0.0 || uv.x > 1.0 || uv.y < 0.0 || uv.y > 1.0) return 1.0;
            float ref = ndc.z * 0.5 + 0.5 - u_params.shadow_params.y;
            float d = texture(u_shadow_map, uv).r;
            return ref <= d ? 1.0 : u_params.shadow_params.w;
        }
        void main() {
            float ndl = max(dot(normalize(v_nor), normalize(u_params.sun_dir_fog.xyz)), 0.0);
            float sh = sample_shadow(v_shadow_pos);
            vec3 light = u_params.ambient_col.rgb * sample_sky(v_sky_pos)
                + u_params.sun_col_exp.rgb * (ndl * sh / 3.14159265)
                + v_point_light * u_params.light_params.z;
            fragColor = vec4(v_col.rgb * max(light, vec3(u_params.post_params.y)), v_depth);
        }
        """
    )

    sky_info = gpu.types.GPUShaderCreateInfo()
    sky_info.typedef_source(_GPU_PARAMS_TYPEDEF)
    sky_info.uniform_buf(0, "GpuParams", "u_params")
    sky_info.vertex_in(0, "VEC2", "pos")
    sky_info.vertex_in(1, "VEC2", "uv")
    sky_info.push_constant("MAT4", "u_inv_vp")
    sky_info.push_constant("VEC4", "u_cam_pos")
    s_iface = gpu.types.GPUStageInterfaceInfo("vp_sky_iface")
    s_iface.smooth("VEC2", "v_ndc")
    sky_info.vertex_out(s_iface)
    sky_info.fragment_out(0, "VEC4", "fragColor")
    sky_info.vertex_source("void main() { gl_Position = vec4(pos, 0.0, 1.0); v_ndc = pos; }")
    sky_info.fragment_source(
        """
        void main() {
            vec4 wp = u_inv_vp * vec4(v_ndc, 1.0, 1.0);
            vec3 dir = normalize(wp.xyz / wp.w - u_cam_pos.xyz);
            float z = dir.z;
            vec3 below = mix(u_params.ground_col.rgb, u_params.sky_fog.rgb, smoothstep(-0.02, 0.005, z));
            vec3 above = mix(u_params.sky_fog.rgb, u_params.zenith_col.rgb, smoothstep(0.005, 0.45, z));
            fragColor = vec4(z < 0.005 ? below : above, 0.0);
        }
        """
    )

    post_info = gpu.types.GPUShaderCreateInfo()
    post_info.typedef_source(_GPU_PARAMS_TYPEDEF)
    post_info.uniform_buf(0, "GpuParams", "u_params")
    post_info.vertex_in(0, "VEC2", "pos")
    post_info.vertex_in(1, "VEC2", "uv")
    post_info.sampler(0, "FLOAT_2D", "u_hdr_tex")
    p_iface = gpu.types.GPUStageInterfaceInfo("vp_post_iface")
    p_iface.smooth("VEC2", "v_uv")
    post_info.vertex_out(p_iface)
    post_info.fragment_out(0, "VEC4", "fragColor")
    post_info.vertex_source("void main() { gl_Position = vec4(pos, 0.0, 1.0); v_uv = uv; }")
    post_info.fragment_source(
        """
        vec3 agx_map(vec3 val) {
            const mat3 agx_mat = mat3(
                0.842479062253094, 0.0423282422610123, 0.0423756549057051,
                0.0784335999999992, 0.878468636469772, 0.0784336,
                0.0792237451477643, 0.0791661274605434, 0.879142973793104
            );
            const float min_ev = -12.47393;
            const float max_ev = 4.026069;
            val = agx_mat * max(val, vec3(1e-6));
            val = clamp(log2(val), min_ev, max_ev);
            val = (val - min_ev) / (max_ev - min_ev);
            vec3 x2 = val * val;
            vec3 x4 = x2 * x2;
            val = 15.5 * x4 * x2 - 40.14 * x4 * val + 31.96 * x4 - 6.868 * x2 * val + 0.4298 * x2 + 0.1191 * val - 0.00232;
            const mat3 agx_mat_inv = mat3(
                1.19687900512017, -0.0528968517574562, -0.0529716355144438,
                -0.0980208811401368, 1.15190312990417, -0.0980434501171241,
                -0.0990297440797205, -0.0989611768448433, 1.15107367264116
            );
            vec3 srgb_out = clamp(agx_mat_inv * val, 0.0, 1.0);
            return pow(srgb_out, vec3(2.2));
        }
        vec3 linear_to_srgb(vec3 c) {
            vec3 lo = c * 12.92;
            vec3 hi = 1.055 * pow(max(c, vec3(0.0)), vec3(1.0 / 2.4)) - 0.055;
            return mix(lo, hi, step(vec3(0.0031308), c));
        }
        void main() {
            vec4 center = texture(u_hdr_tex, v_uv);
            float d = center.a;
            vec3 rgb = center.rgb;
            if (d > 0.0) {
                if (u_params.ssao_params.x > 0.5) {
                    float occ = 0.0;
                    vec2 offs[8] = vec2[8](
                        vec2(-2.0, 0.0), vec2(2.0, 0.0), vec2(0.0, -2.0), vec2(0.0, 2.0),
                        vec2(-1.5, -1.5), vec2(1.5, -1.5), vec2(-1.5, 1.5), vec2(1.5, 1.5)
                    );
                    for (int i = 0; i < 8; i++) {
                        float nd = texture(u_hdr_tex, v_uv + offs[i] * u_params.texel_params.xy).a;
                        if (nd > 0.0) {
                            float diff = d - nd;
                            if (diff > u_params.ssao_params.y && diff < u_params.ssao_params.z) occ += 1.0;
                        }
                    }
                    rgb *= mix(1.0, u_params.ssao_params.w, occ / 8.0);
                }
                if (u_params.sky_fog.a > 0.0) {
                    float fog = 1.0 - exp(-d * u_params.sky_fog.a);
                    rgb = mix(rgb, u_params.sky_fog.rgb, clamp(fog, 0.0, u_params.sun_dir_fog.w));
                }
            }
            fragColor = vec4(rgb * u_params.sun_col_exp.a, 1.0);
        }
        """
    )
    return (
        _shadow("POINTS"),
        _shadow("TRIS"),
        gpu.shader.create_from_info(pt_info),
        gpu.shader.create_from_info(mesh_info),
        gpu.shader.create_from_info(sky_info),
        gpu.shader.create_from_info(post_info),
    )


def _fullscreen_quad() -> gpu.types.GPUBatch:
    fmt = gpu.types.GPUVertFormat()
    fmt.attr_add(id="pos", comp_type="F32", len=2, fetch_mode="FLOAT")
    fmt.attr_add(id="uv", comp_type="F32", len=2, fetch_mode="FLOAT")
    vbo = gpu.types.GPUVertBuf(fmt, len=4)
    vbo.attr_fill(id="pos", data=[(-1.0, -1.0), (1.0, -1.0), (1.0, 1.0), (-1.0, 1.0)])
    vbo.attr_fill(id="uv", data=[(0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)])
    return gpu.types.GPUBatch(type="TRI_FAN", buf=vbo)


def _draw_points_instanced(
    shader: gpu.types.GPUShader,
    inst_ubo: gpu.types.GPUUniformBuf,
    inst_buf: np.ndarray,
    vp_t: np.ndarray,
    lvp_t: np.ndarray,
    pts_list: list[_SceneDrawable],
    vis: np.ndarray,
) -> None:
    groups: dict[int, tuple[gpu.types.GPUBatch, list[Matrix]]] = {}
    for d, ok in zip(pts_list, vis):
        if not ok:
            continue
        bid = id(d.geom.batch)
        entry = groups.get(bid)
        if entry is None:
            groups[bid] = (d.geom.batch, [d.matrix_world])
        else:
            entry[1].append(d.matrix_world)
    if not groups:
        return
    inst_buf[0] = vp_t
    inst_buf[1] = lvp_t
    for batch, mats in groups.values():
        total = len(mats)
        for start in range(0, total, _INST_BATCH_CAP):
            chunk = mats[start:start + _INST_BATCH_CAP]
            k = len(chunk)
            inst_buf[2:2 + k] = np.asarray(chunk, dtype=np.float32).swapaxes(-1, -2)
            inst_ubo.update(inst_buf.tobytes())
            shader.uniform_block("u_inst", inst_ubo)
            batch.draw_instanced(shader, instance_count=k)


def _draw_depth_map(
    target: gpu.types.GPUOffScreen,
    direction: Vector,
    center: Vector,
    opcoes: dados.MotorGpu,
    shaders: tuple[gpu.types.GPUShader, gpu.types.GPUShader],
    ubo: gpu.types.GPUUniformBuf,
    inst: tuple[gpu.types.GPUUniformBuf, np.ndarray],
    points: tuple[list[_SceneDrawable], np.ndarray, np.ndarray],
    meshes: tuple[list[_SceneDrawable], np.ndarray, np.ndarray],
) -> Matrix:
    size = opcoes.tamanho_sombra
    rotation = direction.to_track_quat("Z", "Y").to_matrix().to_4x4()
    view = (Matrix.Translation(center + direction * opcoes.distancia_luz) @ rotation).inverted()
    view_proj = _ortho_matrix(opcoes.extensao_luz, 1.0, opcoes.alcance_luz) @ view
    as_np = np.asarray(view_proj, dtype=np.float32)
    point_shader, mesh_shader = shaders
    pts_list, pt_bmins, pt_bmaxs = points
    mesh_list, m_bmins, m_bmaxs = meshes
    with target.bind():
        fb = gpu.state.active_framebuffer_get()
        gpu.state.depth_test_set("LESS_EQUAL")
        gpu.state.depth_mask_set(True)
        gpu.state.program_point_size_set(True)
        gpu.state.scissor_test_set(False)
        gpu.state.viewport_set(0, 0, size, size)
        fb.clear(color=(1.0, 0.0, 0.0, 1.0), depth=1.0)
        if pts_list:
            point_shader.bind()
            point_shader.uniform_block("u_params", ubo)
            point_shader.uniform_float("u_point_scale", size / (2.0 * opcoes.extensao_luz))
            vis = _batch_bbox_in_frustum(as_np, pt_bmins, pt_bmaxs)
            _draw_points_instanced(point_shader, inst[0], inst[1], as_np.T, as_np.T, pts_list, vis)
        if mesh_list:
            mesh_shader.bind()
            mesh_shader.uniform_block("u_params", ubo)
            vis = _batch_bbox_in_frustum(as_np, m_bmins, m_bmaxs)
            for d, ok in zip(mesh_list, vis):
                if not ok:
                    continue
                mesh_shader.uniform_float("u_mvp", view_proj @ d.matrix_world)
                d.geom.batch.draw(mesh_shader)
    return view_proj


class _ViewportGpuState:
    """Holds GPU resources and caches for one RenderEngine instance."""

    def __init__(self, opcoes: dados.MotorGpu) -> None:
        self.opcoes = opcoes
        self.ponto_redondo = opcoes.ponto_redondo
        self.malhas = opcoes.malhas
        self.passo_leve = passo_do_modo_leve(opcoes)
        self.cache = _GeometryCache(pt_fmt=_point_format(), mesh_fmt=_mesh_format())
        self.sh_pt_shader, self.sh_mesh_shader, self.pt_shader, self.mesh_shader, self.sky_shader, self.post_shader = _create_shaders(
            ponto_redondo=opcoes.ponto_redondo
        )
        self.quad = _fullscreen_quad()
        self.shadow_size = opcoes.tamanho_sombra
        self.shadow_off = gpu.types.GPUOffScreen(self.shadow_size, self.shadow_size, format="RGBA16F")
        self.sky_off = gpu.types.GPUOffScreen(self.shadow_size, self.shadow_size, format="RGBA16F")
        self.hdr_off: gpu.types.GPUOffScreen | None = None
        self.hdr_size = (0, 0)
        self.ubo = gpu.types.GPUUniformBuf(b"\x00" * 192)
        self.sky_ubo = gpu.types.GPUUniformBuf(b"\x00" * 64)
        self.inst_buf = np.zeros((256, 4, 4), dtype=np.float32)
        self.inst_ubo = gpu.types.GPUUniformBuf(self.inst_buf.tobytes())
        self.lights_ubo = gpu.types.GPUUniformBuf(b"\x00" * ((_POINT_LIGHTS_CAP * 2 + 1) * 16))
        self.last_light_vp = Matrix.Identity(4)
        self.last_shadow_center: Vector | None = None
        self.last_sun_dir: tuple[float, float, float] | None = None
        self.last_dyn_sig: tuple[tuple[int, bytes], ...] | None = None
        self.last_sky_center: Vector | None = None
        self.last_sky_static: tuple[int, int] | None = None

    def ensure_hdr(self, w: int, h: int) -> gpu.types.GPUOffScreen:
        if self.hdr_off is None or self.hdr_size != (w, h):
            if self.hdr_off is not None:
                self.hdr_off.free()
            self.hdr_off = gpu.types.GPUOffScreen(w, h, format="RGBA16F")
            self.hdr_size = (w, h)
        return self.hdr_off

    def free(self) -> None:
        if self.hdr_off is not None:
            self.hdr_off.free()
            self.hdr_off = None
        self.shadow_off.free()
        self.sky_off.free()


class SALA_PT_RenderEngine(bpy.types.RenderEngine):
    """Experimental GPU point-cloud RenderEngine for interactive 3D View navigation."""

    bl_idname = "SALA_GPU_PONTOS"
    bl_label = "Aracaty"
    bl_use_preview = False
    bl_use_shading_nodes_custom = False

    def __del__(self) -> None:
        state = getattr(self, "_gpu_state", None)
        if state is not None:
            state.free()
            self._gpu_state = None

    def view_update(self, context: bpy.types.Context, depsgraph: bpy.types.Depsgraph) -> None:
        state: _ViewportGpuState | None = getattr(self, "_gpu_state", None)
        if state is None:
            return
        for upd in depsgraph.updates:
            if isinstance(upd.id, bpy.types.Object):
                orig = upd.id.original
                if upd.is_updated_geometry:
                    state.cache.dynamic_objs.add(orig)
                    state.cache.points.pop(orig.data, None)
                    state.cache.meshes.pop(orig.data, None)
                    state.cache.static_ready = False
                elif upd.is_updated_transform:
                    state.cache.static_ready = False

    def _draw_scene(
        self,
        depsgraph: bpy.types.Depsgraph,
        w: int,
        h: int,
        view: Matrix,
        proj: Matrix,
        vx: int = 0,
        vy: int = 0,
        point_scale_height: float | None = None,
    ) -> None:
        state: _ViewportGpuState | None = getattr(self, "_gpu_state", None)
        opcoes = _opcoes_da_cena(depsgraph.scene)
        passo_leve = passo_do_modo_leve(opcoes)
        if state is None:
            state = _ViewportGpuState(opcoes)
            self._gpu_state = state
        else:
            state.opcoes = opcoes
            if opcoes.ponto_redondo != state.ponto_redondo:
                (
                    state.sh_pt_shader,
                    state.sh_mesh_shader,
                    state.pt_shader,
                    state.mesh_shader,
                    state.sky_shader,
                    state.post_shader,
                ) = _create_shaders(ponto_redondo=opcoes.ponto_redondo)
                state.ponto_redondo = opcoes.ponto_redondo
            if opcoes.malhas != state.malhas:
                state.cache.static_ready = False
                state.malhas = opcoes.malhas
            if passo_leve != state.passo_leve:
                state.cache.points.clear()
                state.cache.static_ready = False
                state.passo_leve = passo_leve
        pts_list, pt_bmins, pt_bmaxs, mesh_list, m_bmins, m_bmaxs, geom_changed = _collect_scene_batches(
            depsgraph, state.cache, opcoes
        )
        scene = depsgraph.scene
        packed, has_shadow, sun_dir, _ = _pack_params(scene, (1.0 / w, 1.0 / h), opcoes)
        state.ubo.update(packed)

        cam_center = view.inverted().translation

        point_lights = [
            (
                (float(o.matrix_world.translation.x), float(o.matrix_world.translation.y), float(o.matrix_world.translation.z)),
                float(o.data.shadow_soft_size),
                (float(o.data.color[0]), float(o.data.color[1]), float(o.data.color[2])),
                float(o.data.energy),
            )
            for o in scene.objects
            if o.type == "LIGHT" and o.data.type == "POINT" and not o.hide_viewport
        ]
        state.lights_ubo.update(_pack_point_lights(point_lights, cam_center))

        if opcoes.sombras:
            dyn_sig = tuple(
                (id(d.geom), np.asarray(d.matrix_world, dtype=np.float32).tobytes())
                for d in pts_list + mesh_list
                if d.dynamic
            )
            if has_shadow:
                need_shadow = (
                    geom_changed
                    or state.last_shadow_center is None
                    or state.last_sun_dir != sun_dir
                    or state.last_dyn_sig != dyn_sig
                    or (cam_center - state.last_shadow_center).length > opcoes.extensao_luz * opcoes.limiar_reuso_sombra
                )
                if need_shadow:
                    state.last_light_vp = _draw_depth_map(
                        state.shadow_off,
                        Vector(sun_dir).normalized(),
                        cam_center,
                        opcoes,
                        (state.sh_pt_shader, state.sh_mesh_shader),
                        state.ubo,
                        (state.inst_ubo, state.inst_buf),
                        (pts_list, pt_bmins, pt_bmaxs),
                        (mesh_list, m_bmins, m_bmaxs),
                    )
                    state.last_shadow_center = cam_center.copy()
                    state.last_sun_dir = sun_dir
                    state.last_dyn_sig = dyn_sig

            static_sig = (len(state.cache.static_pt_draws), len(state.cache.static_mesh_draws))
            need_sky = (
                state.last_sky_center is None
                or state.last_sky_static != static_sig
                or (cam_center - state.last_sky_center).length > opcoes.extensao_luz * opcoes.limiar_reuso_sombra
            )
            if need_sky:
                sky_vp = _draw_depth_map(
                    state.sky_off,
                    Vector((0.0, 0.0, 1.0)),
                    cam_center,
                    opcoes,
                    (state.sh_pt_shader, state.sh_mesh_shader),
                    state.ubo,
                    (state.inst_ubo, state.inst_buf),
                    (pts_list, pt_bmins, pt_bmaxs),
                    (mesh_list, m_bmins, m_bmaxs),
                )
                state.sky_ubo.update(np.asarray(sky_vp, dtype=np.float32).T.tobytes())
                state.last_sky_center = cam_center.copy()
                state.last_sky_static = static_sig

        hdr_off = state.ensure_hdr(w, h)
        vp = proj @ view
        vp_np = np.asarray(vp, dtype=np.float32)
        lvp_t_cur = np.asarray(state.last_light_vp, dtype=np.float32).T

        with hdr_off.bind():
            fb = gpu.state.active_framebuffer_get()
            gpu.state.depth_test_set("NONE")
            gpu.state.depth_mask_set(False)
            gpu.state.blend_set("NONE")
            gpu.state.scissor_test_set(False)
            gpu.state.viewport_set(0, 0, w, h)
            fb.clear(color=(0.0, 0.0, 0.0, 0.0), depth=1.0)

            state.sky_shader.bind()
            state.sky_shader.uniform_block("u_params", state.ubo)
            state.sky_shader.uniform_float("u_inv_vp", vp.inverted())
            state.sky_shader.uniform_float("u_cam_pos", (cam_center.x, cam_center.y, cam_center.z, 1.0))
            state.quad.draw(state.sky_shader)

            gpu.state.depth_test_set("LESS_EQUAL")
            gpu.state.depth_mask_set(True)
            gpu.state.program_point_size_set(True)

            if mesh_list:
                state.mesh_shader.bind()
                state.mesh_shader.uniform_block("u_params", state.ubo)
                state.mesh_shader.uniform_block("u_lights", state.lights_ubo)
                state.mesh_shader.uniform_block("u_sky", state.sky_ubo)
                state.mesh_shader.uniform_sampler("u_shadow_map", state.shadow_off.texture_color)
                state.mesh_shader.uniform_sampler("u_sky_map", state.sky_off.texture_color)
                vis = _batch_bbox_in_frustum(vp_np, m_bmins, m_bmaxs)
                for d, ok in zip(mesh_list, vis):
                    if not ok:
                        continue
                    state.mesh_shader.uniform_float("u_mvp", vp @ d.matrix_world)
                    state.mesh_shader.uniform_float("u_model", d.matrix_world)
                    state.mesh_shader.uniform_float("u_light_mvp", state.last_light_vp @ d.matrix_world)
                    d.geom.batch.draw(state.mesh_shader)

            if pts_list:
                state.pt_shader.bind()
                state.pt_shader.uniform_block("u_params", state.ubo)
                state.pt_shader.uniform_block("u_lights", state.lights_ubo)
                state.pt_shader.uniform_block("u_sky", state.sky_ubo)
                state.pt_shader.uniform_sampler("u_shadow_map", state.shadow_off.texture_color)
                state.pt_shader.uniform_sampler("u_sky_map", state.sky_off.texture_color)
                state.pt_shader.uniform_float("u_point_scale", proj[1][1] * (h if point_scale_height is None else point_scale_height))
                vis = _batch_bbox_in_frustum(vp_np, pt_bmins, pt_bmaxs)
                _draw_points_instanced(state.pt_shader, state.inst_ubo, state.inst_buf, vp_np.T, lvp_t_cur, pts_list, vis)

            gpu.state.program_point_size_set(False)

        gpu.state.depth_test_set("NONE")
        gpu.state.depth_mask_set(False)
        gpu.state.viewport_set(vx, vy, w, h)
        state.post_shader.bind()
        state.post_shader.uniform_block("u_params", state.ubo)
        state.post_shader.uniform_sampler("u_hdr_tex", hdr_off.texture_color)
        state.quad.draw(state.post_shader)

    def view_draw(self, context: bpy.types.Context, depsgraph: bpy.types.Depsgraph) -> None:
        region = context.region
        rv3d = context.region_data
        if region is None or rv3d is None:
            return
        vx, vy, w, h = gpu.state.viewport_get()
        if w <= 0 or h <= 0:
            return
        self._draw_scene(depsgraph, w, h, rv3d.view_matrix, rv3d.window_matrix, vx=vx, vy=vy, point_scale_height=region.height)

    def render(self, depsgraph: bpy.types.Depsgraph) -> None:
        scene = depsgraph.scene
        cam = scene.camera
        if cam is None:
            return
        scale = scene.render.resolution_percentage / 100.0
        w = max(1, round(scene.render.resolution_x * scale))
        h = max(1, round(scene.render.resolution_y * scale))
        view = cam.matrix_world.inverted()
        proj = cam.calc_matrix_camera(depsgraph, x=w, y=h)
        off = gpu.types.GPUOffScreen(w, h)
        try:
            with off.bind():
                self._draw_scene(depsgraph, w, h, view, proj)
            buf = off.texture_color.read()
            pixels = np.asarray(buf, dtype=np.float32).reshape(w * h, 4) / 255.0 if str(buf.format) == "UBYTE" else np.asarray(buf, dtype=np.float32).reshape(w * h, 4)
        finally:
            off.free()
        result = self.begin_result(0, 0, w, h)
        result.layers[0].passes["Combined"].rect.foreach_set(pixels.ravel())
        self.end_result(result)


_PADRAO = dados.motor_gpu()


def _opcoes_da_cena(scene: bpy.types.Scene) -> dados.MotorGpu:
    pg = getattr(scene, "sala_gpu_pontos", None)
    if pg is None:
        return _PADRAO
    return dados.MotorGpu(
        malhas=bool(pg.malhas),
        sombras=bool(pg.sombras),
        ssao=bool(pg.ssao),
        neblina=bool(pg.neblina),
        tone_mapping=_PADRAO.tone_mapping,
        geometria_dinamica=_PADRAO.geometria_dinamica,
        tamanho_sombra=_PADRAO.tamanho_sombra,
        distancia_luz=_PADRAO.distancia_luz,
        extensao_luz=_PADRAO.extensao_luz,
        alcance_luz=_PADRAO.alcance_luz,
        vies_sombra=_PADRAO.vies_sombra,
        sombra_pontos=float(pg.sombra_pontos),
        sombra_malhas=float(pg.sombra_malhas),
        luz_minima_malhas=float(pg.luz_minima_malhas),
        fator_brilho=float(pg.fator_brilho),
        ssao_limiar_min=_PADRAO.ssao_limiar_min,
        ssao_limiar_max=_PADRAO.ssao_limiar_max,
        ssao_forca=float(pg.ssao_forca),
        neblina_maxima=float(pg.neblina_maxima),
        ponto_min_px=float(pg.ponto_min_px),
        ponto_max_px=float(pg.ponto_max_px),
        ponto_sombra_max_px=_PADRAO.ponto_sombra_max_px,
        raio_padrao=_PADRAO.raio_padrao,
        limiar_reuso_sombra=_PADRAO.limiar_reuso_sombra,
        max_pontos_vbo=_PADRAO.max_pontos_vbo,
        lod_por_distancia=bool(pg.lod_por_distancia),
        lod_distancia_m=float(pg.lod_distancia_m),
        lod_minimo=float(pg.lod_minimo),
        modo_leve=bool(pg.modo_leve),
        fracao_leve=float(pg.fracao_leve),
        ponto_redondo=bool(pg.ponto_redondo),
        ceu_coberto=float(pg.ceu_coberto),
        cosseno_do_sol_nos_pontos=float(pg.cosseno_do_sol_nos_pontos),
        ganho_lampadas=float(pg.ganho_lampadas),
    )


class SALA_PG_motor_gpu(bpy.types.PropertyGroup):
    lod_por_distancia: bpy.props.BoolProperty(name="LOD por distância", default=_PADRAO.lod_por_distancia)
    lod_distancia_m: bpy.props.FloatProperty(name="Distância cheia do LOD (m)", default=_PADRAO.lod_distancia_m, min=1.0, max=500.0)
    lod_minimo: bpy.props.FloatProperty(name="Fração mínima do LOD", default=_PADRAO.lod_minimo, min=0.01, max=1.0)
    modo_leve: bpy.props.BoolProperty(name="Modo leve (fração de pontos)", default=_PADRAO.modo_leve)
    fracao_leve: bpy.props.FloatProperty(name="Fração no modo leve", default=_PADRAO.fracao_leve, min=0.01, max=1.0, subtype="FACTOR")
    ponto_min_px: bpy.props.FloatProperty(name="Tamanho mínimo do ponto (px)", default=_PADRAO.ponto_min_px, min=0.5, max=32.0)
    ponto_max_px: bpy.props.FloatProperty(name="Tamanho máximo do ponto (px)", default=_PADRAO.ponto_max_px, min=1.0, max=128.0)
    ponto_redondo: bpy.props.BoolProperty(name="Pontos redondos (sem Early-Z)", default=_PADRAO.ponto_redondo)
    malhas: bpy.props.BoolProperty(name="Desenhar malhas", default=_PADRAO.malhas)
    sombras: bpy.props.BoolProperty(name="Sombras do sol", default=_PADRAO.sombras)
    sombra_pontos: bpy.props.FloatProperty(name="Luz na sombra dos pontos", default=_PADRAO.sombra_pontos, min=0.0, max=1.0)
    sombra_malhas: bpy.props.FloatProperty(name="Luz na sombra das malhas", default=_PADRAO.sombra_malhas, min=0.0, max=1.0)
    luz_minima_malhas: bpy.props.FloatProperty(name="Luz mínima das malhas", default=_PADRAO.luz_minima_malhas, min=0.0, max=1.0)
    fator_brilho: bpy.props.FloatProperty(name="Fator de brilho (glow)", default=_PADRAO.fator_brilho, min=0.0, max=10.0)
    ceu_coberto: bpy.props.FloatProperty(name="Céu coberto", default=_PADRAO.ceu_coberto, min=0.0, max=1.0)
    cosseno_do_sol_nos_pontos: bpy.props.FloatProperty(name="Cosseno do sol nos pontos", default=_PADRAO.cosseno_do_sol_nos_pontos, min=0.0, max=2.0)
    ganho_lampadas: bpy.props.FloatProperty(name="Ganho das lâmpadas", default=_PADRAO.ganho_lampadas, min=0.0, max=5.0)
    ssao: bpy.props.BoolProperty(name="Oclusão ambiente (SSAO)", default=_PADRAO.ssao)
    ssao_forca: bpy.props.FloatProperty(name="Intensidade do SSAO", default=_PADRAO.ssao_forca, min=0.0, max=1.0)
    neblina: bpy.props.BoolProperty(name="Neblina do World", default=_PADRAO.neblina)
    neblina_maxima: bpy.props.FloatProperty(name="Opacidade máxima da neblina", default=_PADRAO.neblina_maxima, min=0.0, max=1.0)


class SALA_OT_restaurar_motor_gpu(bpy.types.Operator):
    bl_idname = "sala.restaurar_motor_gpu"
    bl_label = "Restaurar padrão"
    bl_description = "Volta todas as opções do Aracaty para os valores de dados.json"

    def execute(self, context: bpy.types.Context) -> set[str]:
        pg = getattr(context.scene, "sala_gpu_pontos", None)
        if pg is None:
            return {"CANCELLED"}
        padrao = dados.motor_gpu()
        for campo in (
            "lod_por_distancia", "lod_distancia_m", "lod_minimo", "modo_leve", "fracao_leve",
            "ponto_min_px", "ponto_max_px", "ponto_redondo",
            "malhas", "sombras", "sombra_pontos", "sombra_malhas", "luz_minima_malhas", "fator_brilho",
            "ceu_coberto", "cosseno_do_sol_nos_pontos", "ganho_lampadas",
            "ssao", "ssao_forca", "neblina", "neblina_maxima",
        ):
            setattr(pg, campo, getattr(padrao, campo))
        return {"FINISHED"}


class _PainelMotorGpu(bpy.types.Panel):
    bl_space_type = "PROPERTIES"
    bl_region_type = "WINDOW"
    bl_context = "render"
    COMPAT_ENGINES = {"SALA_GPU_PONTOS"}

    @classmethod
    def poll(cls, context: bpy.types.Context) -> bool:
        return context.engine in cls.COMPAT_ENGINES


class SALA_PT_gpu_pontos_lod(_PainelMotorGpu):
    bl_label = "Pontos e LOD"

    def draw(self, context: bpy.types.Context) -> None:
        pg = context.scene.sala_gpu_pontos
        col = self.layout.column(align=True)
        col.prop(pg, "modo_leve")
        sub_leve = col.column(align=True)
        sub_leve.enabled = pg.modo_leve
        sub_leve.prop(pg, "fracao_leve")
        col.separator()
        col.prop(pg, "lod_por_distancia")
        sub = col.column(align=True)
        sub.enabled = pg.lod_por_distancia
        sub.prop(pg, "lod_distancia_m")
        sub.prop(pg, "lod_minimo")
        col.separator()
        col.prop(pg, "ponto_min_px")
        col.prop(pg, "ponto_max_px")
        col.prop(pg, "ponto_redondo")


class SALA_PT_gpu_pontos_luz(_PainelMotorGpu):
    bl_label = "Iluminação e Sombra"

    def draw(self, context: bpy.types.Context) -> None:
        pg = context.scene.sala_gpu_pontos
        col = self.layout.column(align=True)
        col.prop(pg, "malhas")
        col.prop(pg, "sombras")
        sub = col.column(align=True)
        sub.enabled = pg.sombras
        sub.prop(pg, "sombra_pontos")
        sub.prop(pg, "sombra_malhas")
        col.prop(pg, "luz_minima_malhas")
        col.prop(pg, "fator_brilho")
        col.separator()
        col.prop(pg, "ceu_coberto")
        col.prop(pg, "cosseno_do_sol_nos_pontos")
        col.prop(pg, "ganho_lampadas")


class SALA_PT_gpu_pontos_pos(_PainelMotorGpu):
    bl_label = "Pós-processo"

    def draw(self, context: bpy.types.Context) -> None:
        pg = context.scene.sala_gpu_pontos
        col = self.layout.column(align=True)
        col.prop(pg, "ssao")
        sub_ssao = col.column(align=True)
        sub_ssao.enabled = pg.ssao
        sub_ssao.prop(pg, "ssao_forca")
        col.prop(pg, "neblina")
        sub_neb = col.column(align=True)
        sub_neb.enabled = pg.neblina
        sub_neb.prop(pg, "neblina_maxima")
        col.separator()
        col.operator("sala.restaurar_motor_gpu", icon="LOOP_BACK")


_CLASSES = (
    SALA_PG_motor_gpu,
    SALA_OT_restaurar_motor_gpu,
    SALA_PT_RenderEngine,
    SALA_PT_gpu_pontos_lod,
    SALA_PT_gpu_pontos_luz,
    SALA_PT_gpu_pontos_pos,
)


def register() -> None:
    for cls in _CLASSES:
        bpy.utils.register_class(cls)
    bpy.types.Scene.sala_gpu_pontos = bpy.props.PointerProperty(type=SALA_PG_motor_gpu)


def unregister() -> None:
    del bpy.types.Scene.sala_gpu_pontos
    for cls in reversed(_CLASSES):
        bpy.utils.unregister_class(cls)
