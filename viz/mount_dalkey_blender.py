"""blender -b -P viz/mount_dalkey_blender.py -- DIR out.png SCALE SAMPLES [STRIP OF]

STRIP OF (e.g. 0 8) renders one horizontal strip, to keep memory low; mount_dalkey_label joins them."""
import bpy, json, math, sys, numpy as np
from mathutils import Vector
from bpy_extras.object_utils import world_to_camera_view

D, OUT, SCALE, SAMPLES = sys.argv[sys.argv.index("--") + 1:][:4]
m = json.load(open(f"{D}/meta.json")); h = np.load(f"{D}/h.npy"); land = np.load(f"{D}/land.npy"); alb = np.load(f"{D}/alb.npy")
H, W = h.shape; km = m["px"] / 1000; Z = 6.0 / 1_000_000; SLAB = 0.22   # km of height per euro
bpy.ops.wm.read_factory_settings(use_empty=True); sc = bpy.context.scene
xs = (np.arange(W) - W / 2) * km; ys = (H / 2 - np.arange(H)) * km
X, Y = np.meshgrid(xs, ys)
z = np.where(land, h * Z + SLAB, -0.05)
def mesh(name, co, quads, cols=None):
    me = bpy.data.meshes.new(name); me.vertices.add(len(co)); me.vertices.foreach_set("co", co.astype("f4").ravel())
    me.loops.add(quads.size); me.loops.foreach_set("vertex_index", quads.astype("i4").ravel()); me.polygons.add(len(quads))
    me.polygons.foreach_set("loop_start", np.arange(0, quads.size, 4, dtype="i4")); me.polygons.foreach_set("loop_total", np.full(len(quads), 4, "i4"))
    me.update(calc_edges=True); me.polygons.foreach_set("use_smooth", np.ones(len(quads), bool))
    if cols is not None:
        at = me.color_attributes.new("c", "FLOAT_COLOR", "POINT"); lin = np.where(cols <= .04045, cols / 12.92, ((cols + .055) / 1.055) ** 2.4)
        at.data.foreach_set("color", np.concatenate([lin, np.ones((len(lin), 1))], 1).astype("f4").ravel())
    ob = bpy.data.objects.new(name, me); sc.collection.objects.link(ob); return ob
idx = np.arange(H * W).reshape(H, W)
quads = np.stack([idx[:-1, :-1], idx[1:, :-1], idx[1:, 1:], idx[:-1, 1:]], -1).reshape(-1, 4)
quads = quads[land.ravel()[quads].any(1)]
ob = mesh("land", np.stack([X, Y, z], -1).reshape(-1, 3), quads, alb.reshape(-1, 3))
def mat(name, color=None, rough=.8):
    q = bpy.data.materials.new(name); q.use_nodes = True; b = q.node_tree.nodes["Principled BSDF"]; b.inputs["Roughness"].default_value = rough; b.inputs["Specular IOR Level"].default_value = .25
    if color: b.inputs["Base Color"].default_value = (*color, 1)
    else:
        v = q.node_tree.nodes.new("ShaderNodeVertexColor"); v.layer_name = "c"; q.node_tree.links.new(v.outputs["Color"], b.inputs["Base Color"])
    return q
ob.data.materials.append(mat("land"))
bpy.ops.mesh.primitive_plane_add(size=600); bpy.context.object.data.materials.append(mat("sea", (.90, .87, .80), .9))
bpy.context.object.is_shadow_catcher = True; sc.render.film_transparent = True   # the page colour goes in later, exactly
sun = bpy.data.objects.new("sun", bpy.data.lights.new("sun", "SUN")); sc.collection.objects.link(sun)
sun.data.energy = 3.6; sun.data.angle = math.radians(3); sun.data.color = (1, .95, .87)
az, al = math.radians(150), math.radians(30)   # light from the south-east, low
sun.rotation_euler = Vector((-math.sin(az) * math.cos(al), -math.cos(az) * math.cos(al), -math.sin(al))).to_track_quat("-Z", "Y").to_euler()
w = bpy.data.worlds.new("w"); sc.world = w; w.use_nodes = True; w.node_tree.nodes["Background"].inputs[0].default_value = (.93, .91, .87, 1); w.node_tree.nodes["Background"].inputs[1].default_value = .62
cam = bpy.data.objects.new("cam", bpy.data.cameras.new("cam")); sc.collection.objects.link(cam); sc.camera = cam
cam.location = (40, -15, 37); target = Vector((1.2, -.4, 0)); cam.rotation_euler = (target - cam.location).to_track_quat("-Z", "Y").to_euler(); cam.data.lens = 55
r = sc.render; r.engine = "CYCLES"; r.resolution_x, r.resolution_y = 3000, 3750; r.resolution_percentage = int(float(SCALE) * 100)
cam.data.sensor_fit = "HORIZONTAL"; cam.data.shift_y = 0.045
sc.cycles.samples = int(SAMPLES); sc.cycles.use_denoising = True
p = bpy.context.preferences.addons["cycles"].preferences
for t in ("OPTIX", "CUDA"):
    try:
        p.compute_device_type = t; p.get_devices()
        for dv in p.devices: dv.use = dv.type != "CPU"
        sc.cycles.device = "GPU"; break
    except TypeError: pass
sc.view_settings.view_transform = "Standard"; r.filepath = OUT
bpy.context.view_layer.update()
lab = {}
for n, q in m["places"].items():
    x, y, zz = X[q["row"], q["col"]], Y[q["row"], q["col"]], z[q["row"], q["col"]]
    v = world_to_camera_view(sc, cam, Vector((x, y, zz))); o = Vector((x, y, zz + .03)); dr = cam.location - o; dr.normalize()
    hit = sc.ray_cast(bpy.context.view_layer.depsgraph, o, dr)[0]
    lab[n] = dict(x=v.x, y=1 - v.y, hidden=bool(hit), median=q["median"], summit=q["h"] + 250_000)
json.dump(lab, open(OUT.replace(".png", ".json"), "w"))
extra = sys.argv[sys.argv.index("--") + 5:]
if extra:
    i, n = map(int, extra); hh = r.resolution_y * r.resolution_percentage // 100; pad = 32
    y0, y1 = max(0, hh * i // n - pad), min(hh, hh * (i + 1) // n + pad)      # rows from the top, with some overlap
    r.use_border = r.use_crop_to_border = True; r.border_min_x, r.border_max_x = 0, 1; r.border_min_y, r.border_max_y = 1 - y1 / hh, 1 - y0 / hh
    r.filepath = OUT.replace(".png", f"_{i}.png")
bpy.ops.render.render(write_still=True)
