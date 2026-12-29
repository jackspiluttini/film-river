"""Your own scene for the simulation: ground.npz and animal.npz from a .blend file.
blender -b your_scene.blend --python export_from_blender.py -- SCENE ground=NAME[,NAME] [animal=NAME[,NAME]] [first=1] [last=100] [cell=.02]
NAME is an object or a collection. SCENE must already hold a scene.json (copy the one of the example and change lo, hi, level, camera).
The river flows towards -y: turn your scene if yours does not. The animal must be closed (no holes) and keep its number of points."""
import os, sys
import bpy
import numpy as np
from mathutils.bvhtree import BVHTree

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import options, say, load_scene

folder, O = options()
S = load_scene(folder)
sc = bpy.context.scene


def find(names):
    out = []
    for q in names.split(","):
        out += list(bpy.data.collections[q].all_objects) if q in bpy.data.collections else [bpy.data.objects[q]]
    return [o for o in out if o.type == "MESH"]


def shape(objects):
    dg = bpy.context.evaluated_depsgraph_get()
    P, T, n = [], [], 0
    for o in objects:
        e = o.evaluated_get(dg)
        m = e.to_mesh()
        m.calc_loop_triangles()
        p, t = np.empty(len(m.vertices) * 3), np.empty(len(m.loop_triangles) * 3, np.int32)
        m.vertices.foreach_get("co", p)
        m.loop_triangles.foreach_get("vertices", t)
        M = np.array(e.matrix_world)
        P.append(p.reshape(-1, 3) @ M[:3, :3].T + M[:3, 3])
        T.append(t.reshape(-1, 3) + n)
        n += len(m.vertices)
        e.to_mesh_clear()
    return np.concatenate(P), np.concatenate(T)


P, T = shape(find(O["ground"]))
tree = BVHTree.FromPolygons(P.tolist(), T.tolist(), all_triangles=True)
cell, lo, hi = float(O.get("cell", 0.02)), S["lo"], S["hi"]
corner = np.array(lo[:2]) - 0.1
nx, ny = [int((hi[i] - lo[i] + 0.8) / cell) for i in (0, 1)]
H, top = np.full((nx, ny), lo[2] - 0.2, np.float32), float(P[:, 2].max()) + 1
for i in range(nx):
    for j in range(ny):
        q = tree.ray_cast((corner[0] + i * cell, corner[1] + j * cell, top), (0, 0, -1))[0]
        if q:
            H[i, j] = max(q.z, lo[2] - 0.2)
np.savez(os.path.join(folder, "ground.npz"), H=H, corner=corner, cell=cell)
say("ground", H.shape, "height %.2f to %.2f" % (H.min(), H.max()))
if "animal" in O:
    first, last, V = int(O.get("first", S["first"])), int(O.get("last", S["last"])) + 1, []
    who = find(O["animal"])
    for f in range(first, last + 1):
        sc.frame_set(f)
        p, t = shape(who)
        assert not V or len(p) == len(V[0]), "the animal changes its number of points at frame %d" % f
        V.append(p.astype(np.float32))
    np.savez(os.path.join(folder, "animal.npz"), first=first, v=np.array(V), t=t)
    say("animal", V[0].shape[0], "points,", len(V), "frames")
