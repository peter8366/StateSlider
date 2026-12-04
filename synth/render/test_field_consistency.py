"""Unit test: the susceptibility field evaluated by Cycles (shader) == the one used for equalisation (GN + numpy).

Bakes the aged / moss (/ paint / burn / frost / patina) equalised field U(p) with Cycles (CPU) to a per-vertex colour
attribute (through the renderer's own Fields.sh_U) and compares it with the numpy evaluation from Geometry-Nodes samples
taken exactly at the vertices.
usage: blender -b --factory-startup -t 16 --python test_field_consistency.py -- --obj NAME [--seed 11] [--edits paint]
       (--edits containing 'paint' adds the paint field; its offsets use the same separate rng stream as the renderer;
        --edits burn,frost,patina adds the multi-stage fields (own rng streams, burn geometry attributes))
"""
import os, sys
import numpy as np
import bpy

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import render_group as rg  # noqa: E402


def gn_at_vertices(ob, fields):
    """Evaluate the field components at the mesh vertices with GN (no distribution)."""
    ng = bpy.data.node_groups.new('GS_vsample', 'GeometryNodeTree')
    ng.interface.new_socket('Geometry', in_out='INPUT', socket_type='NodeSocketGeometry')
    ng.interface.new_socket('Geometry', in_out='OUTPUT', socket_type='NodeSocketGeometry')
    gi, go = ng.nodes.new('NodeGroupInput'), ng.nodes.new('NodeGroupOutput')
    geo = gi.outputs[0]
    pos = ng.nodes.new('GeometryNodeInputPosition').outputs[0]
    for k in fields.comps():
        st = ng.nodes.new('GeometryNodeStoreNamedAttribute'); st.data_type = 'FLOAT'; st.domain = 'POINT'
        st.inputs['Name'].default_value = 'v_' + k
        rg.L(ng, geo, st.inputs['Geometry']); rg.L(ng, fields.raw(ng, pos, k), rg.enabled(st.inputs, 'Value'))
        geo = st.outputs['Geometry']
    rg.L(ng, geo, go.inputs[0])
    mod = ob.modifiers.new('GS_vs', 'NODES'); mod.node_group = ng
    em = ob.evaluated_get(bpy.context.evaluated_depsgraph_get()).to_mesh()
    n = len(em.vertices)
    smp = {}
    for k in fields.comps() + fields.attrs():
        name = 'v_' + k if k in fields.comps() else k
        arr = np.empty(n, np.float32); em.attributes[name].data.foreach_get('value', arr); smp[k] = arr.astype(np.float64)
    ob.evaluated_get(bpy.context.evaluated_depsgraph_get()).to_mesh_clear()
    ob.modifiers.remove(mod)
    return smp


def bake_U(ob, fields, kind, scene):
    """Bake U (equalised field) with Cycles into a POINT float-colour attribute; return per-vertex values."""
    mat = bpy.data.materials.new('bake_' + kind); mat.use_nodes = True
    nt = mat.node_tree; nt.nodes.clear()
    out = nt.nodes.new('ShaderNodeOutputMaterial')
    em = nt.nodes.new('ShaderNodeEmission')
    pos = nt.nodes.new('ShaderNodeTexCoord').outputs['Object']
    U = fields.sh_U(nt, pos, kind)  # exactly the shader sub-graph the renderer thresholds (s-independent part)
    rg.L(nt, U, em.inputs['Color']); rg.L(nt, em.outputs[0], out.inputs['Surface'])
    ob.data.materials.clear(); ob.data.materials.append(mat)
    ca = ob.data.color_attributes.new('bakeU', 'FLOAT_COLOR', 'POINT')
    ob.data.color_attributes.active_color = ca
    for o in scene.objects:
        o.select_set(o == ob)
    bpy.context.view_layer.objects.active = ob
    scene.cycles.samples = 1
    scene.cycles.use_denoising = False
    scene.render.bake.target = 'VERTEX_COLORS'
    bpy.ops.object.bake(type='EMIT', target='VERTEX_COLORS')
    col = np.empty(len(ob.data.vertices) * 4, np.float32)
    ob.data.color_attributes['bakeU'].data.foreach_get('color', col)
    ob.data.color_attributes.remove(ob.data.color_attributes['bakeU'])
    return col.reshape(-1, 4)[:, 0].astype(np.float64)


def main():
    a = rg.parse()
    rng = np.random.default_rng(a.seed)
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    rg.setup_render(scene, a)
    scene.view_settings.view_transform = 'Standard'
    ob, img, norm = rg.import_object(scene, a)
    uv = ob.data.uv_layers.active.name
    rg.geometry_features(ob)
    fields = rg.Fields(rng)
    if 'paint' in a.edits.split(','):
        fields.init_paint(np.random.default_rng([a.seed, rg.PAINT_RNG_TAG]))
    rg.init_ms_fields(fields, ob, a.edits.split(','), a.seed)
    smp = rg.sample_surface(ob, img, fields, a.nsamp, uv)
    fields.fit(smp)
    vs = gn_at_vertices(ob, fields)
    # where does the bake actually evaluate? bake the Object coordinate and compare with the vertex positions
    mat = bpy.data.materials.new('bake_pos'); mat.use_nodes = True
    nt = mat.node_tree; nt.nodes.clear()
    out = nt.nodes.new('ShaderNodeOutputMaterial'); em = nt.nodes.new('ShaderNodeEmission')
    rg.L(nt, nt.nodes.new('ShaderNodeTexCoord').outputs['Object'], em.inputs['Color']); rg.L(nt, em.outputs[0], out.inputs['Surface'])
    ob.data.materials.clear(); ob.data.materials.append(mat)
    ca = ob.data.color_attributes.new('bakeP', 'FLOAT_COLOR', 'POINT'); ob.data.color_attributes.active_color = ca
    for o in scene.objects:
        o.select_set(o == ob)
    bpy.context.view_layer.objects.active = ob
    scene.cycles.samples = 1; scene.cycles.use_denoising = False
    bpy.ops.object.bake(type='EMIT', target='VERTEX_COLORS')
    col = np.empty(len(ob.data.vertices) * 4, np.float32); ob.data.color_attributes['bakeP'].data.foreach_get('color', col)
    V = np.empty(len(ob.data.vertices) * 3, np.float32); ob.data.vertices.foreach_get('co', V)
    dpos = np.linalg.norm(col.reshape(-1, 4)[:, :3] - V.reshape(-1, 3), axis=1)
    ob.data.color_attributes.remove(ob.data.color_attributes['bakeP'])
    print(f'[test] {a.obj} bake position offset vs vertex: mean={dpos.mean():.2e} max={dpos.max():.2e} (object size 1)', flush=True)
    for kind in fields.kinds():
        U_np = fields.np_equalize(fields.np_F(kind, vs), np.array(fields.knots[kind]))
        U_cy = bake_U(ob, fields, kind, scene)
        d = np.abs(U_np - U_cy)
        print(f'[test] {a.obj} {kind}: n_vert={len(d)} |U_cycles - U_numpy| mean={d.mean():.2e} p99={np.percentile(d, 99):.2e} '
              f'max={d.max():.2e}; area-sample U mean={fields.stats[kind]["U_weighted_mean"]:.3f}', flush=True)


if __name__ == '__main__':
    main()
