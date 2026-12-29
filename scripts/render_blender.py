"""Step 5: the water in Blender (4.2 or newer), rendered with Cycles.
blender -b [your_scene.blend] --python render_blender.py -- SCENE [frames=1-48] [width=960] [samples=64] [blur=1] [example=1] [save=file.blend]
Without example=1 the water is added to the open .blend file and its own camera and lamps are used. The simulation must use the same metres
as the Blender scene; offset=x,y,z moves the water if it does not. Frames without water files are skipped."""
import math, os, sys, time
import bpy
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.dont_write_bytecode = True
from common import options, say, path, load_scene, camera, Ground

folder, O = options()
S = load_scene(folder)
num = lambda k, d: float(O.get(k, d))
rgb = lambda k, d: (*[float(q) for q in O.get(k, d).split(",")], 1)
D, sc = bpy.data, bpy.context.scene
a, b = (O.get("frames", "%d-%d" % (S["first"], S["last"])) + "-").split("-")[:2]
FRAMES = range(int(a), int(b or a) + 1)
OFFSET = [float(q) for q in O.get("offset", "0,0,0").split(",")]


class Nodes:
    """short way to write materials: n('TexNoise', 0, Scale=5.) gives the first output of a new noise node"""

    def __init__(s, name):
        s.m = D.materials.new(name)
        s.m.use_nodes = True
        s.t = s.m.node_tree
        s.t.nodes.clear()

    def __call__(s, kind, out=0, props=None, **i):
        q = s.t.nodes.new("ShaderNode" + kind)
        for k, v in (props or {}).items():
            setattr(q, k, v)
        for k, v in i.items():
            e = q.inputs[int(k[1:])] if k[0] == "_" else q.inputs[k.replace("_", " ")]
            if isinstance(v, bpy.types.NodeSocket):
                s.t.links.new(v, e)
            else:
                e.default_value = v
        return q.outputs[out]

    def math(s, op, a, b=0.0):
        return s("Math", props=dict(operation=op), _0=a, _1=b)

    def ramp(s, v, a, b, c=0.0, d=1.0):
        return s("MapRange", props=dict(interpolation_type="SMOOTHSTEP"), _0=v, _1=a, _2=b, _3=c, _4=d)

    def mix(s, f, a, b):
        return s("Mix", 0, dict(data_type="FLOAT"), _0=f, _2=a, _3=b)

    def attr(s, name, k=2):
        return s("Attribute", k, props=dict(attribute_name=name))

    def end(s, shader):
        s.t.links.new(shader, s.t.nodes.new("ShaderNodeOutputMaterial").inputs[0])
        return s.m


IMG = {}


def water_material():
    """clear green water, milky where bubbles rise, white torn foam from the maps; shadow rays pass"""
    n = Nodes("River water")
    foam, air = [n("TexImage", 0, props=dict(image=IMG[k], interpolation="Cubic" if k == "air" else "Linear", extension="EXTEND"), Vector=n.attr("spot", 1)) for k in ("foam", "air")]
    phase, noise = n.attr("phase"), []
    for scale in (9.0, 38.0, 140.0):  # the fine pattern travels with the water: two copies are carried along for a while, always the fresh one shows
        a, b = [n("TexNoise", 0, props=dict(noise_dimensions="3D"), Vector=n.attr(k, 1), Scale=scale, Detail=5.0, Roughness=0.6) for k in ("flow_a", "flow_b")]
        noise.append(n.mix(phase, a, b))
    bend, web = n.math("MULTIPLY", n.math("SUBTRACT", noise[0], 0.5), 0.16), []
    for scale in (14.0, 45.0):  # holes with thin walls between them: the net that torn foam makes
        a, b = [n("TexVoronoi", 0, props=dict(voronoi_dimensions="3D", feature="DISTANCE_TO_EDGE"), Vector=n("VectorMath", 0, dict(operation="ADD"), _0=n.attr(k, 1), _1=bend), Scale=scale) for k in ("flow_a", "flow_b")]
        web.append(n.ramp(n.mix(n.ramp(phase, 0.3, 0.7), a, b), 0.0, 0.32, 1.0, 0.0))
    lace = n.math("ADD", n.math("ADD", n.math("MULTIPLY", web[0], 0.5), n.math("MULTIPLY", web[1], 0.3)), n.math("MULTIPLY", noise[2], 0.4))
    # on steep water a map seen from above smears: there the foam measured in space counts
    steep = n.ramp(n("SeparateXYZ", 2, _0=n("NewGeometry", 1)), 0.35, 0.85, 1.0, 0.0)
    space = n.attr("foam_in_space")
    part = n.math("MULTIPLY", steep, 0.7)
    dens = n.math("ADD", n.math("MULTIPLY", foam, n.math("SUBTRACT", 1.0, part)), n.math("MULTIPLY", space, part))
    dens = n.math("MULTIPLY", dens, n.ramp(space, 0.02, 0.30))
    cut, soft = num("cut", 0.42), num("soft", 0.10)
    torn = n.math("MULTIPLY", n.math("SUBTRACT", lace, 0.5), n.math("ADD", num("lace", 0.55), n.math("MULTIPLY", steep, 0.6)))
    white = n.ramp(n.math("ADD", dens, torn), cut - soft, cut + soft * 1.5)
    # water: clear glass and dark or milky water, mixed
    bump = n("Bump", 0, Strength=num("ripple", 0.35), Distance=0.012, Height=n.math("ADD", n.math("MULTIPLY", noise[0], 0.8), n.math("MULTIPLY", noise[1], 0.35)))
    clear = n("BsdfPrincipled", 0, Base_Color=(0.62, 0.74, 0.66, 1), Roughness=0.035, IOR=1.333, Transmission_Weight=1.0, Normal=bump)
    tone = n("Mix", 2, dict(data_type="RGBA"), _0=n.ramp(air, 0.05, 0.95), _6=rgb("deep", ".010,.017,.013"), _7=rgb("milk", ".075,.098,.080"))
    milk = n("BsdfPrincipled", 0, Base_Color=tone, Roughness=0.12, IOR=1.333, Normal=bump)
    body = n("MixShader", 0, _0=n.math("MINIMUM", n.math("ADD", num("green", 0.38), n.math("MULTIPLY", air, 0.55)), 1.0), _1=clear, _2=milk)
    # foam: grey where it is thin, white where it is dense
    w = num("white", 0.66)
    tint = n.ramp(n.math("ADD", n.math("MULTIPLY", dens, 0.75), n.math("MULTIPLY", n.math("SUBTRACT", noise[2], 0.5), 1.3)), 0.15, 0.95)
    pale = n("Mix", 2, dict(data_type="RGBA"), _0=tint, _6=(w * 0.46, w * 0.45, w * 0.41, 1), _7=(w, w * 0.975, w * 0.93, 1))
    rough = n("Bump", 0, Strength=1.0, Distance=0.012, Height=n.math("ADD", foam, n.math("MULTIPLY", lace, 0.7)))
    froth = n("MixShader", 0, _0=0.3, _1=n("BsdfPrincipled", 0, Base_Color=pale, Roughness=0.55, Normal=rough), _2=n("BsdfTranslucent", 0, Color=pale))
    s = n("MixShader", 0, _0=n.math("MULTIPLY", white, 0.93), _1=body, _2=froth)
    light = n.math("MULTIPLY", n("LightPath", 1), n.math("SUBTRACT", 1.0, n.math("MULTIPLY", white, 0.8)))
    return n.end(n("MixShader", 0, _0=light, _1=s, _2=n("BsdfTransparent", 0, Color=(0.62, 0.72, 0.66, 1))))


def drop_material(clear):
    n = Nodes("River drops" if clear else "River froth")
    if clear:
        return n.end(n("BsdfPrincipled", 0, Base_Color=(0.93, 0.96, 0.95, 1), Roughness=0.04, IOR=1.333, Transmission_Weight=0.93))
    return n.end(n("BsdfPrincipled", 0, Base_Color=(0.60, 0.64, 0.62, 1), Roughness=0.4, IOR=1.333, Transmission_Weight=0.25))


def plain(name, colour, rough):
    n = Nodes(name)
    return n.end(n("BsdfPrincipled", 0, Base_Color=(*colour, 1), Roughness=rough))


def attribute(me, name, kind, a):
    q = me.attributes.new(name, kind, "POINT")
    q.data.foreach_set("value" if kind == "FLOAT" else "vector", np.ascontiguousarray(a, np.float32).ravel())


def mesh(name, p, t, mat, move=True):
    me = D.meshes.new(name)
    me.vertices.add(len(p))
    me.vertices.foreach_set("co", p.astype(np.float32).ravel())
    if t is not None:
        me.loops.add(t.size)
        me.loops.foreach_set("vertex_index", t.astype(np.int32).ravel())
        me.polygons.add(len(t))
        me.polygons.foreach_set("loop_start", np.arange(0, t.size, 3, dtype=np.int32))
        me.polygons.foreach_set("use_smooth", np.ones(len(t), bool))
    me.update(calc_edges=False)
    me.materials.append(mat)
    o = D.objects.new(name, me)
    sc.collection.objects.link(o)
    if move:
        o.location = OFFSET
    return o


def points(name, p, rad, v, mat):
    """real spheres (point cloud), far lighter than small meshes"""
    o = mesh(name, p, None, mat)
    attribute(o.data, "radius_m", "FLOAT", rad)
    attribute(o.data, "velocity", "FLOAT_VECTOR", v)
    g = D.node_groups.get("River points " + mat.name)
    if g is None:
        g = D.node_groups.new("River points " + mat.name, "GeometryNodeTree")
        for way in ("INPUT", "OUTPUT"):
            g.interface.new_socket("G", in_out=way, socket_type="NodeSocketGeometry")
        i, e = g.nodes.new("NodeGroupInput"), g.nodes.new("NodeGroupOutput")
        r = g.nodes.new("GeometryNodeInputNamedAttribute")
        r.data_type = "FLOAT"
        r.inputs["Name"].default_value = "radius_m"
        k, s = g.nodes.new("GeometryNodeMeshToPoints"), g.nodes.new("GeometryNodeSetMaterial")
        s.inputs["Material"].default_value = mat
        g.links.new(i.outputs[0], k.inputs["Mesh"])
        g.links.new(r.outputs[0], k.inputs["Radius"])
        g.links.new(k.outputs[0], s.inputs[0])
        g.links.new(s.outputs[0], e.inputs[0])
    o.modifiers.new("points", "NODES").node_group = g
    return o


def picture(name, a, n):
    """a NEW image for every frame: Cycles keeps the pixels of an image it already knows, so an updated one would show the first frame for ever"""
    was = IMG.get(name)
    i = IMG[name] = D.images.new("River_%s_%d" % (name, n), a.shape[0], a.shape[1], float_buffer=True, is_data=True)
    q = np.ones((a.shape[1], a.shape[0], 4), np.float32)
    q[..., :3] = a.T[..., None]
    i.pixels.foreach_set(q.ravel())
    i.update()
    if O.get("save"):
        i.pack()
    if was:
        for m in D.materials:
            for k in m.node_tree.nodes if m.node_tree else ():
                if k.type == "TEX_IMAGE" and k.image == was:
                    k.image = i
        D.images.remove(was)


def blur(a, n):
    for _ in range(n):
        for ax in (0, 1):
            a = 0.5 * a + 0.25 * (np.roll(a, 1, ax) + np.roll(a, -1, ax))
    return a


def loose(P, T, V, F, f, big=0.12):
    """small pieces of skin that hang alone in the air become drops: as skin they look like lumps of jelly"""
    n = len(P)
    lab = np.arange(n)
    c = T.T
    for _ in range(14):
        m, old = np.minimum(np.minimum(lab[c[0]], lab[c[1]]), lab[c[2]]), lab
        lab = lab.copy()
        for q in c:
            np.minimum.at(lab, old[q], m)
            np.minimum.at(lab, q, m)
        for _ in range(3):
            lab = lab[lab]
        if (old == lab).all():
            break
    ok = np.ones(n, bool)
    d = (lab[c[0]] != lab[c[1]]) | (lab[c[1]] != lab[c[2]])
    for q in c:
        ok[lab[q[d]]] = False  # not finished = part of the river
    count = np.bincount(lab, minlength=n)
    small = ok & (count > 0) & (count < 6000)
    idx = np.flatnonzero(small[lab])
    size = np.zeros(n, np.float32)
    for ax in range(3):
        lo, hi = np.full(n, 1e9, np.float32), np.full(n, -1e9, np.float32)
        np.minimum.at(lo, lab[idx], P[idx, ax])
        np.maximum.at(hi, lab[idx], P[idx, ax])
        size = np.maximum(size, np.where(small, hi - lo, 0))
    gone = small & (size < big)
    idx = np.flatnonzero(gone[lab])
    rg = np.random.default_rng(f)
    pick = idx[rg.random(len(idx)) < np.minimum(1, 14.0 / count[lab[idx]])]
    T = T[~gone[lab[c[0]]]]
    use = np.zeros(n, bool)
    use[T] = True
    return P[use], (np.cumsum(use) - 1)[T], V[use], F[use], (P[pick], 0.0016 + 0.0034 * rg.random(len(pick)) ** 2, V[pick])


MAT = {}


def water(f, n):
    fn = next((q for q in (path(folder, k, f) for k in ("j", "w")) if os.path.exists(q)), None)
    if fn is None:
        return None
    q = np.load(fn)
    P, T, V, X, K, lo, hi = q["P"], q["T"], q["V"].astype(np.float32), q["X"], q["K"], q["lo"], q["hi"]
    W, L, I = q["W"].astype(np.float32), q["L"].astype(np.float32), q["I"].astype(np.int64)
    M = q["M"].astype(np.float32) if "M" in q.files else np.ones(len(X), np.float32)
    M = M * np.clip(L / 1.2, 0, 1)  # old foam fades
    cell, spot = num("foamcell", 0.012), 3.6e-5 * num("foam", 2.5) * (float(q["dx"]) / 0.035) ** 2  # one particle stands for this much foam (m2)
    size = tuple(int((hi[i] - lo[i]) / cell) + 1 for i in (0, 1))
    for name, k, weight, soft in (("foam", 1, 0.75, 1), ("air", 2, 0.8, 12)):  # maps seen from above
        i = np.floor((X[K == k][:, :2] - lo[:2]) / cell).astype(int)
        ok = ((i >= 0) & (i < size)).all(1)
        a = np.bincount(i[ok, 0] * size[1] + i[ok, 1], M[K == k][ok], size[0] * size[1]).reshape(size)
        picture(name, (1 - np.exp(-blur(a, soft) * weight * spot / cell**2)).astype(np.float32), n)
    # foam in space, 5 cm cells, read at every point of the skin
    vx = 0.05
    g = np.array([int((hi[i] - lo[i]) / vx) + 2 for i in range(3)])
    i = np.floor((X[K == 1] - lo) / vx).astype(np.int64)
    ok = ((i >= 0) & (i < g)).all(1)
    a = np.bincount((i[ok, 0] * g[1] + i[ok, 1]) * g[2] + i[ok, 2], M[K == 1][ok], g.prod()).reshape(g)
    a = 1 - np.exp(-a * spot * 1.6 / vx**2)
    e = (P - lo) / vx - 0.5
    i = np.floor(e).astype(np.int64)
    e, F = e - i, np.zeros(len(P))
    for c in np.ndindex(2, 2, 2):
        k = (i + c).clip(0, g - 1)
        F += np.prod(np.where(np.array(c) == 1, e, 1 - e), 1) * a[k[:, 0], k[:, 1], k[:, 2]]
    P, T, V, F, lumps = loose(P, T, V, F, f)
    # the pattern is carried by the water, each place at its own time, so nothing pulses
    turn = num("turn", 12)
    s = f / turn + 0.35 * np.sin(0.9 * P[:, 0] + 0.5 * P[:, 1]) + 0.30 * np.sin(0.4 * P[:, 0] - 1.1 * P[:, 1] + 1.7)
    cw = 0.2  # smooth speed: 20 cm cells
    g2 = [int((hi[i] - lo[i]) / cw) + 2 for i in (0, 1)]
    e = (P[:, :2] - lo[:2]) / cw - 0.5
    i = np.floor(e).astype(np.int64).clip(0, np.array(g2) - 2)
    e, at = (e - i).clip(0, 1), i[:, 0] * g2[1] + i[:, 1]
    many = np.maximum(blur(np.bincount(at, minlength=g2[0] * g2[1]).reshape(g2).astype(float), 1), 1e-3)
    Vs = np.zeros_like(V)
    for ax in range(3):
        m = (blur(np.bincount(at, V[:, ax], g2[0] * g2[1]).reshape(g2), 1) / many).ravel()
        Vs[:, ax] = (m[at] * (1 - e[:, 0]) + m[at + g2[1]] * e[:, 0]) * (1 - e[:, 1]) + (m[at + 1] * (1 - e[:, 0]) + m[at + g2[1] + 1] * e[:, 0]) * e[:, 1]
    flow = []
    for t in (s, s + 0.5):
        k = np.floor(t)
        flow.append(P - Vs * ((t - k - 0.5) * turn / 24)[:, None] + np.stack([0.37 * (k % 17), 0.71 * (k % 13), 0 * k], 1))
    uv = np.zeros((len(P), 3))
    uv[:, :2] = (P[:, :2] - lo[:2]) / (np.array(size) * cell)
    MAT.setdefault("water", None) or MAT.update(water=water_material(), drops=drop_material(True), froth=drop_material(False))
    o = mesh("River_water", P, T, MAT["water"])
    for name, a in (("phase", np.abs(2 * (s - np.floor(s)) - 1)), ("foam_in_space", F)):
        attribute(o.data, name, "FLOAT", a)
    for name, a in (("spot", uv), ("flow_a", flow[0]), ("flow_b", flow[1]), ("velocity", V)):
        attribute(o.data, name, "FLOAT_VECTOR", a)
    made, r = [o], (I * 1597334677 % 2**32) / 2.0**32
    spray, froth = K == 0, (K == 1) & (r < num("froth", 0.25))
    for name, k, rad, mat in (("River_spray", spray, 0.0009 + 0.0030 * r**3, "drops"), ("River_froth", froth, 0.0008 + 0.0016 * (r * 7 % 1) ** 2, "froth")):
        if k.any():
            made.append(points(name, X[k], rad[k], W[k], MAT[mat]))
    if len(lumps[0]):
        made.append(points("River_lumps", *lumps, MAT["drops"]))
    if os.path.exists(path(folder, "drops", f)):
        d = np.load(path(folder, "drops", f))
        if len(d["X"]):
            made.append(points("Animal_drops", d["X"], d["R"], d["W"] * num("dropblur", 0.45), MAT["drops"]))
    return made, "%.2f million triangles, foam covers %.0f%%" % (len(T) / 1e6, 100 * np.mean(F > 0.3))


ANIMAL = None
if O.get("example") == "1":  # the small test scene: ground, animal, sky and camera from the scene folder
    for o in list(D.objects):
        D.objects.remove(o, do_unlink=True)
    g = Ground(folder)
    nx, ny = g.H.shape
    x, y = np.meshgrid(g.corner[0] + g.cell * np.arange(nx), g.corner[1] + g.cell * np.arange(ny), indexing="ij")
    k = (np.arange(nx - 1)[:, None] * ny + np.arange(ny - 1)[None]).ravel()
    n = Nodes("Ground")
    c = n("Mix", 2, dict(data_type="RGBA"), _0=n("TexNoise", 0, Scale=7.0, Detail=9.0, Roughness=0.65), _6=(0.03, 0.028, 0.024, 1), _7=(0.16, 0.145, 0.12, 1))
    rock = n.end(n("BsdfPrincipled", 0, Base_Color=c, Roughness=0.55, Normal=n("Bump", 0, Strength=0.8, Distance=0.02, Height=n("TexNoise", 0, Scale=28.0, Detail=9.0))))
    mesh("Ground", np.stack([x, y, g.H], -1).reshape(-1, 3), np.concatenate([np.stack([k, k + ny, k + ny + 1], 1), np.stack([k, k + ny + 1, k + 1], 1)]), rock, False)
    if os.path.exists(os.path.join(folder, "animal.npz")):
        ANIMAL = np.load(os.path.join(folder, "animal.npz"))
        ANIMAL = int(ANIMAL["first"]), ANIMAL["v"], ANIMAL["t"], plain("Animal", (0.10, 0.055, 0.03), 0.45)
    w = sc.world = D.worlds.new("Sky")
    w.use_nodes = True
    t = w.node_tree
    r, c, m = t.nodes.new("ShaderNodeTexCoord"), t.nodes.new("ShaderNodeSeparateXYZ"), t.nodes.new("ShaderNodeValToRGB")
    t.links.new(r.outputs["Generated"], c.inputs[0])
    t.links.new(c.outputs[2], m.inputs[0])
    t.links.new(m.outputs[0], t.nodes["Background"].inputs[0])
    m.color_ramp.elements[0].color, m.color_ramp.elements[1].color = (0.80, 0.52, 0.32, 1), (0.16, 0.28, 0.46, 1)
    m.color_ramp.elements[1].position = 0.45
    l = D.lights.new("Sun", "SUN")
    l.energy, l.angle, l.color = 4.5, math.radians(1.5), (1, 0.78, 0.55)
    s = D.objects.new("Sun", l)
    s.rotation_euler = (math.radians(68), 0, math.radians(200))
    sc.collection.objects.link(s)
    o, R, lens = camera(S)
    c = D.objects.new("Camera", D.cameras.new("Camera"))
    c.data.lens, c.data.sensor_width = lens * 36, 36
    from mathutils import Matrix

    c.matrix_world = Matrix.LocRotScale(o, Matrix(R.tolist()), None)
    sc.collection.objects.link(c)
    sc.camera = c

r, c = sc.render, sc.cycles
r.engine = "CYCLES"
prefs = bpy.context.preferences.addons["cycles"].preferences
for kind in ("OPTIX", "CUDA"):
    try:
        prefs.compute_device_type = kind
        prefs.get_devices()
        for q in prefs.devices:
            q.use = q.type == kind
        c.device = "GPU"
        break
    except Exception:
        pass
c.samples, c.use_adaptive_sampling, c.adaptive_threshold, c.use_denoising = int(num("samples", 64)), True, num("noise", 0.02), True
c.transparent_max_bounces = 16
r.use_motion_blur, r.motion_blur_shutter = O.get("blur", "1") == "1", num("shutter", 0.5)
if "width" in O or O.get("example") == "1":
    r.resolution_x = int(num("width", 960))
    r.resolution_y, r.resolution_percentage = r.resolution_x * 9 // 16 // 2 * 2, 100
r.image_settings.file_format = "PNG"
os.makedirs(os.path.join(folder, "render"), exist_ok=True)
for n, f in enumerate(FRAMES):
    t = time.time()
    got = water(f, n)
    if got is None:
        say("frame", f, "has no water file")
        continue
    made, told = got
    sc.frame_set(f)
    if ANIMAL:
        first, v, tri, mat = ANIMAL
        k = min(max(f - first, 1), len(v) - 2)
        o = mesh("Animal", v[k], tri, mat, False)
        attribute(o.data, "velocity", "FLOAT_VECTOR", (v[k + 1] - v[k - 1]) * 12.0)
        made.append(o)
    if O.get("save"):
        bpy.ops.wm.save_as_mainfile(filepath=os.path.abspath(O["save"]), compress=True)
    t1 = time.time()
    r.filepath = os.path.abspath(os.path.join(folder, "render", "r_%04d.png" % f))
    bpy.ops.render.render(write_still=True)
    say("frame", f, "|", told, "| water %.1f s, render %.1f s" % (t1 - t, time.time() - t1))
    for o in made:
        d = o.data
        D.objects.remove(o, do_unlink=True)
        D.meshes.remove(d)
say("done")
