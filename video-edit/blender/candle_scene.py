"""Candle and spell book, rendered with Blender Cycles.
Usage: python scene.py OUT_DIR WIDTH SAMPLES FRAME[,FRAME...] | START-END"""
import bpy, sys, os, math, time
import numpy as np
from mathutils import Vector
out, width, spp, fr = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), sys.argv[4]
frames = [int(x) for x in fr.split(',')] if '-' not in fr else list(range(int(fr.split('-')[0]), int(fr.split('-')[1]) + 1))
here = os.path.dirname(os.path.abspath(__file__)); FPS, N = 24, 96
bpy.ops.wm.read_factory_settings(use_empty=True)
S = bpy.context.scene; R = np.random.default_rng(7)

# ---------- helpers
def mesh(name, v, f, mats, smooth=True, uv=None, mi=None):
    m = bpy.data.meshes.new(name); m.from_pydata([tuple(map(float, p)) for p in v], [], [tuple(map(int, q)) for q in f]); m.update()
    if smooth: m.polygons.foreach_set('use_smooth', [True] * len(m.polygons))
    if uv is not None:
        l = m.uv_layers.new(); idx = np.empty(len(m.loops), int); m.loops.foreach_get('vertex_index', idx)
        l.data.foreach_set('uv', np.asarray(uv, np.float32)[idx].ravel())
    for k in (mats if isinstance(mats, list) else [mats]): m.materials.append(k)
    if mi is not None: m.polygons.foreach_set('material_index', mi)
    o = bpy.data.objects.new(name, m); S.collection.objects.link(o); return o
def grid(nu, nv, closed=False):
    f = []
    for i in range(nu if closed else nu - 1):
        for j in range(nv - 1): a, b = i * nv, ((i + 1) % nu) * nv; f.append((a + j, b + j, b + j + 1, a + j + 1))
    return f
def lathe(name, prof, mat, n=96, loc=(0, 0, 0)):
    v = [(r * math.cos(t), r * math.sin(t), z) for t in np.linspace(0, 2 * math.pi, n, False) for r, z in prof]
    o = mesh(name, v, grid(n, len(prof), True), mat); o.location = loc; return o
def smoothprof(p, k=8):
    p = np.array(p, float); q = []
    for i in range(len(p) - 1):
        a, b, c, d = p[max(i - 1, 0)], p[i], p[i + 1], p[min(i + 2, len(p) - 1)]
        for t in np.linspace(0, 1, k, False): q.append(.5 * ((2 * b) + (c - a) * t + (2 * a - 5 * b + 4 * c - d) * t * t + (-a + 3 * b - 3 * c + d) * t ** 3))
    q.append(p[-1]); q = np.array(q); q[:, 0] = np.maximum(q[:, 0], 0); return q
def box(name, size, loc, mat, bev=.004, rot=(0, 0, 0), rough=0.):
    x, y, z = np.array(size) / 2
    o = mesh(name, [(a * x, b * y, c * z) for a in (-1, 1) for b in (-1, 1) for c in (-1, 1)],
             [(0, 1, 3, 2), (4, 6, 7, 5), (0, 4, 5, 1), (2, 3, 7, 6), (0, 2, 6, 4), (1, 5, 7, 3)], mat, False)
    o.location = loc; o.rotation_euler = rot
    b = o.modifiers.new('b', 'BEVEL'); b.width = bev; b.segments = 3
    if rough:
        s = o.modifiers.new('s', 'SUBSURF'); s.subdivision_type = 'SIMPLE'; s.levels = s.render_levels = 4
        t = bpy.data.textures.new(name, 'CLOUDS'); t.noise_scale = .07; t.noise_depth = 3
        d = o.modifiers.new('d', 'DISPLACE'); d.texture = t; d.strength = rough; d.texture_coords = 'GLOBAL'
    return o
class Mat:
    def __init__(s, name, **kw):
        s.m = bpy.data.materials.new(name); s.m.use_nodes = True; s.t = s.m.node_tree; s.t.nodes.clear()
        s.o = s.n('OutputMaterial'); s.b = s.n('BsdfPrincipled'); s.l(s.b.outputs[0], s.o.inputs[0])
        for k, v in kw.items(): s.b.inputs[k.replace('_', ' ')].default_value = v
    def n(s, kind, **kw):
        x = s.t.nodes.new('ShaderNode' + kind)
        for k, v in kw.items(): setattr(x, k, v)
        return x
    def l(s, a, b): s.t.links.new(a, b)
    def co(s, scale, kind='Object', rnd=False):
        c = s.n('TexCoord'); mp = s.n('Mapping'); mp.inputs['Scale'].default_value = scale; s.l(c.outputs[kind], mp.inputs[0])
        if rnd:
            i = s.n('ObjectInfo'); q = s.n('Math', operation='MULTIPLY'); q.inputs[1].default_value = 37.; s.l(i.outputs['Random'], q.inputs[0]); s.l(q.outputs[0], mp.inputs['Location'])
        return mp.outputs[0]
    def noise(s, co, scale=1., detail=6., rough=.6, dist=0.):
        x = s.n('TexNoise'); s.l(co, x.inputs['Vector'])
        for k, v in (('Scale', scale), ('Detail', detail), ('Roughness', rough), ('Distortion', dist)): x.inputs[k].default_value = v
        return x.outputs[0]
    def ramp(s, a, stops):
        x = s.n('ValToRGB'); e = x.color_ramp.elements
        while len(e) < len(stops): e.new(.5)
        for q, (p, c) in zip(e, stops): q.position = p; q.color = (*c, 1) if isinstance(c, tuple) else (c, c, c, 1)
        s.l(a, x.inputs[0]); return x.outputs[0]
    def math(s, op, a, b):
        x = s.n('Math', operation=op)
        for i, v in enumerate((a, b)):
            if isinstance(v, (int, float)): x.inputs[i].default_value = v
            else: s.l(v, x.inputs[i])
        return x.outputs[0]
    def bump(s, h, dist, strength=1.):
        x = s.n('Bump'); x.inputs['Strength'].default_value = strength; x.inputs['Distance'].default_value = dist; s.l(h, x.inputs['Height']); s.l(x.outputs[0], s.b.inputs['Normal'])

# ---------- materials
wood = Mat('wood'); c = wood.co((2.2, 26, 26), rnd=True); g1 = wood.noise(c, 1, 8, .62, 1.6); g2 = wood.noise(wood.co((9, 300, 300), rnd=True), 1, 4, .7)
h = wood.math('ADD', wood.math('MULTIPLY', g1, .7), wood.math('MULTIPLY', g2, .3))
wood.l(wood.ramp(h, [(.33, (.012, .006, .003)), (.47, (.055, .026, .012)), (.6, (.12, .06, .027)), (.75, (.2, .11, .055))]), wood.b.inputs['Base Color'])
wood.l(wood.ramp(wood.noise(wood.co((7, 7, 7)), 1, 5), [(.35, .34), (.65, .62)]), wood.b.inputs['Roughness']); wood.bump(h, .0035)
stone = Mat('stone', Roughness=.88); c = stone.co((9, 9, 9), rnd=True); a = stone.noise(c, 1, 10, .68)
stone.l(stone.ramp(a, [(.3, (.05, .046, .042)), (.55, (.15, .138, .12)), (.75, (.25, .23, .2))]), stone.b.inputs['Base Color']); stone.bump(stone.noise(c, 3, 10, .72), .012)
mortar = Mat('mortar', Roughness=.95, Base_Color=(.035, .032, .028, 1))
wax = Mat('wax', Base_Color=(.88, .74, .5, 1), Roughness=.36)
# light glowing through the wax, strongest near the flame
wc = wax.n('TexCoord'); ws = wax.n('SeparateXYZ'); wax.l(wc.outputs['Object'], ws.inputs[0])
wh = wax.math('ADD', wax.math('DIVIDE', ws.outputs[2], .118), wax.math('MULTIPLY', wax.math('SUBTRACT', wax.noise(wax.co((45, 45, 14)), 1, 3), .5), .16))
wax.l(wax.ramp(wh, [(0., (.02, .003, .0)), (.38, (.10, .022, .003)), (.66, (.42, .13, .022)), (.86, (.95, .42, .11)), (1., (1., .62, .25))]), wax.b.inputs['Emission Color'])
wax.b.inputs['Emission Strength'].default_value = 1.; wax.m.cycles.emission_sampling = 'NONE'
wax.bump(wax.noise(wax.co((90, 90, 30)), 1, 4), .0006)
brass = Mat('brass', Metallic=1.); c = brass.co((38, 38, 38)); a = brass.noise(c, 1, 8, .65)
brass.l(brass.ramp(a, [(.35, (.10, .062, .028)), (.5, (.55, .34, .12)), (.68, (.8, .54, .22))]), brass.b.inputs['Base Color']); brass.l(brass.ramp(a, [(.35, .62), (.65, .24)]), brass.b.inputs['Roughness']); brass.bump(brass.noise(c, 2.5, 6), .0006)
wickm = Mat('wick', Base_Color=(.01, .008, .006, 1), Roughness=.9)
leather = Mat('leather', Roughness=.5); c = leather.co((130, 130, 130)); leather.l(leather.ramp(leather.noise(leather.co((14, 14, 14)), 1, 6), [(.3, (.028, .009, .005)), (.7, (.1, .034, .016))]), leather.b.inputs['Base Color'])
vo = leather.n('TexVoronoi'); leather.l(c, vo.inputs['Vector']); vo.inputs['Scale'].default_value = 4.; leather.bump(vo.outputs[0], .0008)
cork = Mat('cork', Roughness=.9); cork.l(cork.ramp(cork.noise(cork.co((220, 220, 220)), 1, 5), [(.4, (.1, .05, .02)), (.62, (.36, .22, .11))]), cork.b.inputs['Base Color'])
edge = Mat('edge', Roughness=.85); c = edge.co((6, 6, 1500)); edge.l(edge.ramp(edge.noise(c, 1, 3), [(.35, (.16, .1, .05)), (.62, (.56, .42, .25))]), edge.b.inputs['Base Color'])
def paper(f):
    p = Mat('paper' + f, Roughness=.78); im = p.n('TexImage'); im.image = bpy.data.images.load(os.path.join(here, f)); p.l(im.outputs[0], p.b.inputs['Base Color'])
    p.bump(p.noise(p.co((60, 60, 60)), 1, 6), .00035)
    tr = p.n('BsdfTranslucent'); p.l(im.outputs[0], tr.inputs[0]); mx = p.n('MixShader'); mx.inputs[0].default_value = .16; p.l(p.b.outputs[0], mx.inputs[1]); p.l(tr.outputs[0], mx.inputs[2]); p.l(mx.outputs[0], p.o.inputs[0]); return p
PL, PR = paper('L.png'), paper('R.png')
def glassy(name, col, rough, ior):
    g = Mat(name); q = g.n('BsdfGlass'); q.inputs['Color'].default_value = (*col, 1); q.inputs['Roughness'].default_value = rough; q.inputs['IOR'].default_value = ior
    t = g.n('BsdfTransparent'); t.inputs[0].default_value = (*[x * .85 for x in col], 1); lp = g.n('LightPath'); mx = g.n('MixShader')
    g.l(lp.outputs['Is Shadow Ray'], mx.inputs[0]); g.l(q.outputs[0], mx.inputs[1]); g.l(t.outputs[0], mx.inputs[2]); g.l(mx.outputs[0], g.o.inputs[0]); return g
glass, potion = glassy('glass', (.86, .95, .88), .015, 1.48), glassy('potion', (.10, .42, .20), .0, 1.33)
flm = Mat('flame'); em = flm.n('Emission'); tr = flm.n('BsdfTransparent'); mx = flm.n('MixShader'); uvn = flm.n('TexCoord'); sx = flm.n('SeparateXYZ'); flm.l(uvn.outputs['UV'], sx.inputs[0]); H_ = sx.outputs[1]
flm.l(flm.ramp(H_, [(0., (.05, .14, 1.)), (.13, (.25, .16, .35)), (.26, (1., .30, .05)), (.5, (1., .55, .16)), (1., (1., .42, .07))]), em.inputs[0])
flm.l(flm.math('MULTIPLY', flm.ramp(H_, [(0., .05), (.16, .06), (.42, 1.), (.75, .85), (1., .25)]), 5.5), em.inputs[1])
lw = flm.n('LayerWeight'); lw.inputs[0].default_value = .5; al = flm.math('POWER', flm.math('SUBTRACT', 1., lw.outputs['Facing']), 1.25)
flm.l(flm.math('MULTIPLY', al, flm.ramp(H_, [(0., .35), (.2, .4), (.45, 1.), (1., .7)])), mx.inputs[0]); flm.l(tr.outputs[0], mx.inputs[1]); flm.l(em.outputs[0], mx.inputs[2]); flm.l(mx.outputs[0], flm.o.inputs[0])

# ---------- table and wall
y = -.62
while y < .5:
    w = R.uniform(.12, .17); box('plank', (2.6, w - .003, .045), (R.uniform(-.2, .2), y + w / 2, -.0225 - R.uniform(0, .002)), wood.m, .0035, (R.normal() * .002, 0, 0)); y += w
yw = .98; mesh('mortar', [(-2, yw + .05, -1), (2, yw + .05, -1), (2, yw + .05, 2), (-2, yw + .05, 2)], [(0, 1, 2, 3)], mortar.m)
z = -.35
while z < 1.1:
    hh = R.uniform(.13, .19); x = -1.5 - R.uniform(0, .3)
    while x < 1.5:
        w = R.uniform(.2, .42); box('stone', (w - .014, .12, hh - .014), (x + w / 2, yw + .04 + R.uniform(-.014, .014), z + hh / 2), stone.m, .013, (0, R.normal() * .006, R.normal() * .012), rough=.028); x += w
    z += hh

# ---------- candle
CX, CY = -.125, .115; HB = .012
lathe('holder', smoothprof([(0, .004), (.03, .0042), (.05, .006), (.062, .015), (.0655, .017), (.0645, .0145), (.053, .003), (.045, .0), (0, 0)], 10), brass.m, 128, (CX, CY, 0))
lathe('cup', smoothprof([(.0245, .003), (.0255, .008), (.0248, .018), (.027, .0225), (.0283, .0215), (.0265, .015), (.0275, .006), (.032, .004)], 8), brass.m, 96, (CX, CY, .002))
bpy.ops.mesh.primitive_torus_add(major_radius=.017, minor_radius=.0028, major_segments=64, minor_segments=20, location=(CX - .073, CY - .035, .017), rotation=(1.35, 0, .45)); t = bpy.context.object; t.data.materials.append(brass.m); t.data.polygons.foreach_set('use_smooth', [True] * len(t.data.polygons))
RC, HC, nt, nz = .0225, .118, 260, 150
th = np.linspace(0, 2 * math.pi, nt, False); drips = [(R.uniform(0, 2 * math.pi), R.uniform(.0025, .0046), R.uniform(.012, .1), R.uniform(.0018, .0042)) for _ in range(17)] + [(4.45, .0044, .03, .0042), (5.1, .0035, .062, .0036), (3.8, .003, .05, .003)]
topz = HC + .0022 * np.sin(th * 2 + 1) + .0013 * np.sin(th * 5) - .005 * np.exp(-((th - 4.45) / .22) ** 2)
v = []
for i, a in enumerate(th):
    for s in np.linspace(0, 1, nz):
        zz = s * topz[i]; r = RC + .0005 * math.sin(a * 3 + zz * 60) + .004 * math.exp(-zz / .006)
        for (ta, w, ze, am) in drips:
            d = (a - ta + math.pi) % (2 * math.pi) - math.pi; d = d * RC + .0012 * math.sin(zz * 70 + ta * 5)
            body = 1 / (1 + math.exp(-(zz - ze) / .0011)); blob = 1 + .75 * math.exp(-((zz - ze - .003) / .0042) ** 2)
            r += am * 1.15 * math.exp(-(d / (w * .62 * (blob ** .4))) ** 2) * body * blob * (1 - .45 * s)
        v.append((r * math.cos(a), r * math.sin(a), zz))
    rr = math.hypot(*v[-1][:2])
    for k, (q, dz) in enumerate(((.965, .0011), (.91, .0013), (.85, .0002), (.79, -.0022), (.7, -.0046), (.5, -.0058), (.25, -.0056), (0.02, -.0052))):
        zz = topz[i] * (1 - k / 7) + HC * (k / 7) + dz; v.append((rr * q * math.cos(a), rr * q * math.sin(a), zz))
o = mesh('candle', v, grid(nt, nz + 8, True), wax.m); o.location = (CX, CY, HB)
WZ = HB + HC - .006
wv = [(.0011 * math.cos(a) + .0035 * s * s, .0011 * math.sin(a), s * .0125) for a in np.linspace(0, 2 * math.pi, 12, False) for s in np.linspace(0, 1, 12)]
o = mesh('wick', wv, grid(12, 12, True), wickm.m); o.location = (CX, CY, WZ)

# ---------- spell book
BX, BY, BR = .085, -.035, math.radians(-9); PW, PH = .148, .207
prof = lambda x: .027 * (1 - np.exp(-x / .011)) * (1 - .30 * (x / PW) ** 2.2) + .0035
def place(o, dz=0): o.location = (BX, BY, dz); o.rotation_euler = (0, 0, BR); return o
nx, ny = 70, 40; X, Y = np.linspace(0, PW, nx), np.linspace(-PH / 2, PH / 2, ny)
for sd, m in ((-1, PL), (1, PR)):
    v, uv = [], []
    for x in X:
        for yy in Y: v.append((sd * x, yy, prof(x) + .0009 * math.sin(yy * 31 + x * 20 * sd) * x / PW)); uv.append(((x / PW) if sd > 0 else 1 - x / PW, yy / PH + .5))
    place(mesh('page', v, grid(nx, ny), m.m, uv=uv), .005)
    v = []
    loop = [(x, -PH / 2) for x in X] + [(PW, yy) for yy in Y[1:]] + [(x, PH / 2) for x in X[::-1][1:]]
    for (x, yy) in loop:
        zt = prof(x) + .0009 * math.sin(yy * 31 + x * 20 * sd) * x / PW
        for s in (0, 1): v.append((sd * (x - (1 - s) * .001), yy, s * zt + (1 - s) * .0005))
    place(mesh('edges', v, grid(len(loop), 2), edge.m, False), .005)
    c = box('cover', (PW + .012, PH + .014, .005), (0, 0, 0), leather.m, .0018); c.parent = place(bpy.data.objects.new('e', None)); S.collection.objects.link(c.parent); c.location = (sd * (PW + .012) / 2, 0, .0027)
NL = 60; Lx = np.linspace(0, PW * .985, NL); luv = [(x / PW, yy / PH + .5) for x in Lx for yy in Y]
leaf = place(mesh('leaf', [(0, 0, 0)] * (NL * ny), grid(NL, ny), PR.m, uv=luv), .005)
def leafshape(t):
    v = np.empty((NL, ny, 3)); u = Lx / PW
    for j, yy in enumerate(Y):
        k = .5 + .5 * (yy / (PH / 2)); lift = (.010 + .017 * (1 - k)) * (1 + .10 * math.sin(t * 2.3) + .05 * math.sin(t * 5.1 + 1))
        v[:, j, 0] = Lx * (1 - .035 * u * (1 - k)); v[:, j, 1] = yy; v[:, j, 2] = prof(Lx) + .0008 + lift * u ** 2.6 + .0009 * np.sin(yy * 31 + Lx * 20) * u
    leaf.data.vertices.foreach_set('co', v.astype(np.float32).ravel()); leaf.data.update()
rb = box('ribbon', (.007, .12, .0006), (0, 0, 0), Mat('ribbon', Base_Color=(.16, .008, .006, 1), Roughness=.6).m, .0002); rb.location = (BX - .034, BY - .155, .0008); rb.rotation_euler = (0, 0, BR - .12)

# ---------- bottle, coins
QX, QY = .235, .175
outer = smoothprof([(0, .001), (.026, .001), (.0335, .004), (.0375, .02), (.036, .045), (.024, .066), (.0125, .078), (.0115, .098), (.0155, .101), (.0155, .106), (.0125, .107)], 9)
inner = smoothprof([(.0095, .1065), (.009, .08), (.0205, .064), (.0325, .044), (.034, .021), (.030, .0075), (0, .006)], 9)
lathe('bottle', np.vstack([outer, inner]), glass.m, 96, (QX, QY, 0))
lathe('potion', smoothprof([(0, .0065), (.0295, .008), (.0335, .021), (.0322, .040), (.029, .0445), (0, .0445)], 9), potion.m, 96, (QX, QY, 0))
lathe('cork', smoothprof([(0, .09), (.0088, .09), (.0098, .106), (.0108, .117), (.0098, .119), (0, .119)], 6), cork.m, 48, (QX, QY, 0))
for (x, yy, zz, rx) in ((-.07, -.135, 0, 0), (-.046, -.148, 0, 0), (-.058, -.139, .0022, .06), (-.115, -.10, 0, 0)):
    o = lathe('coin', smoothprof([(0, .0016), (.0085, .0016), (.0092, .0022), (.0104, .0022), (.0109, .0012), (.0104, .0001), (0, 0)], 5), brass.m, 64, (x, yy, zz)); o.rotation_euler = (rx, rx * .6, x * 40)

# ---------- flame, light, dust
fh, nf = 40, 40; hs = np.linspace(0, 1, fh); FR = .0062 * (hs + .004) ** .55 * (1 - hs) ** .8 * 1.75
fuv = [(0, s) for _ in range(nf) for s in hs]; flame = mesh('flame', [(0, 0, 0)] * (nf * fh), grid(nf, fh, True), flm.m, uv=fuv); flame.location = (CX + .0022, CY, WZ + .0065)
for a in ('visible_diffuse', 'visible_shadow', 'visible_volume_scatter'): setattr(flame, a, False)
ld = bpy.data.lights.new('l', 'POINT'); ld.color = (1, .50, .19); ld.shadow_soft_size = .0065; lo = bpy.data.objects.new('l', ld); S.collection.objects.link(lo); lo.visible_camera = False
def fn(t, s): return sum(a * math.sin(t * f + p + s) for a, f, p in ((.5, 3.1, 0), (.28, 7.3, 1.3), (.16, 12.1, 2.2), (.1, 19.7, .4)))
def flameshape(t):
    L = .040 * (1 + .09 * fn(t, 5)); bx, by = .0058 * fn(t * .8, 1), .004 * fn(t * .7, 9); v = []
    for a in np.linspace(0, 2 * math.pi, nf, False):
        for s, r in zip(hs, FR):
            k = s ** 1.8; w = .0007 * math.sin(s * 9 - t * 15) * s
            v.append((r * math.cos(a) + bx * k + w, r * math.sin(a) + by * k, s * L))
    flame.data.vertices.foreach_set('co', np.array(v, np.float32).ravel()); flame.data.update()
    lo.location = (flame.location.x + bx * .35, CY + by * .35, flame.location.z + L * .5); lo2.data.energy = .9 * (1 + .1 * fn(t * .9, 3)); wax.b.inputs['Emission Strength'].default_value = .85 * (1 + .12 * fn(t, 5)); ld.energy = 2.0 * (1 + .10 * fn(t, 5))
dm = Mat('dust', Base_Color=(.8, .7, .55, 1), Roughness=1.); dust = []
for i in range(46):
    bpy.ops.mesh.primitive_ico_sphere_add(subdivisions=1, radius=R.uniform(.00018, .00045)); o = bpy.context.object; o.data.materials.append(dm.m); o.visible_shadow = False
    dust.append((o, np.array([R.uniform(-.3, .3), R.uniform(-.25, .35), R.uniform(.04, .32)]), R.uniform(0, 6, 3)))
al = bpy.data.lights.new('moon', 'AREA'); al.color = (.36, .55, 1.); al.energy = 5.5; al.size = .5; ao = bpy.data.objects.new('moon', al); S.collection.objects.link(ao); ao.location = (1.25, .35, .95); ao.rotation_euler = (Vector((0, .25, .05)) - ao.location).to_track_quat('-Z', 'Y').to_euler()
# second candle by the wall, and a soft warm fill as if from a fire behind the camera
BG = Vector((.30, .72, 0)) - Vector((CX, CY, 0))
for o in [bpy.data.objects[k] for k in ('holder', 'cup', 'candle', 'wick', 'flame')]:
    q = o.copy(); S.collection.objects.link(q); q.location = o.location + BG
l2 = bpy.data.lights.new('l2', 'POINT'); l2.color = ld.color; l2.shadow_soft_size = .0065; lo2 = bpy.data.objects.new('l2', l2); S.collection.objects.link(lo2); lo2.location = (.3022, .72, WZ + .027); lo2.visible_camera = False
fl = bpy.data.lights.new('fill', 'AREA'); fl.color = (1, .47, .2); fl.energy = 1.5; fl.size = .6; fo = bpy.data.objects.new('fill', fl); S.collection.objects.link(fo); fo.location = (-.75, -.95, .75); fo.rotation_euler = (Vector((0, .05, .03)) - fo.location).to_track_quat('-Z', 'Y').to_euler()
wd = bpy.data.worlds.new('w'); S.world = wd; wd.use_nodes = True; wd.node_tree.nodes['Background'].inputs[0].default_value = (.02, .03, .06, 1); wd.node_tree.nodes['Background'].inputs[1].default_value = .12

# ---------- camera and render settings
cd = bpy.data.cameras.new('c'); cam = bpy.data.objects.new('c', cd); S.collection.objects.link(cam); S.camera = cam; cd.lens = 50; cd.dof.use_dof = True; cd.dof.aperture_fstop = 4.5; cd.dof.aperture_blades = 9; cd.clip_start = .01
S.render.engine = 'CYCLES'; C = S.cycles; C.device = 'CPU'; C.samples = spp; C.use_adaptive_sampling = True; C.adaptive_threshold = .06; C.adaptive_min_samples = 12; C.use_denoising = True; C.denoiser = 'OPENIMAGEDENOISE'
C.max_bounces = 6; C.diffuse_bounces = 2; C.glossy_bounces = 2; C.transmission_bounces = 6; C.transparent_max_bounces = 8; C.use_light_tree = False; C.caustics_reflective = C.caustics_refractive = False; C.sample_clamp_indirect = 4; C.seed = 3
S.render.use_persistent_data = True; S.render.resolution_x = width; S.render.resolution_y = width * 9 // 16; S.render.image_settings.file_format = 'PNG'; S.render.image_settings.color_depth = '16'
S.view_settings.view_transform = 'AgX'; S.view_settings.look = 'AgX - Medium High Contrast'; S.view_settings.exposure = float(os.environ.get('EXPO', '0'))
for f in frames:
    fp = os.path.join(out, f'{f:04d}.png')
    if os.path.exists(fp): continue
    t = f / FPS; u = f / (N - 1); e = u * u * (3 - 2 * u) * .6 + u * .4; t0 = time.time()
    flameshape(t); leafshape(t)
    for o, p, ph in dust: o.location = p + np.array([.012 * math.sin(t * .5 + ph[0]), .010 * math.sin(t * .4 + ph[1]), .006 * t + .008 * math.sin(t * .6 + ph[2])])
    cam.location = Vector((.10, -.68, .275)).lerp(Vector((.01, -.50, .20)), e); tgt = Vector((.04, .04, .078)).lerp(Vector((-.025, .05, .088)), e)
    cam.rotation_euler = (tgt - cam.location).to_track_quat('-Z', 'Y').to_euler(); fwd = (tgt - cam.location).normalized()
    foc = Vector((CX + .05, CY - .06, .07)); cd.dof.focus_distance = (foc - cam.location).dot(fwd)
    S.render.filepath = fp; bpy.ops.render.render(write_still=True); print('FRAME', f, round(time.time() - t0, 1), 's', flush=True)
