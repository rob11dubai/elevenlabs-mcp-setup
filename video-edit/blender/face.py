"""An invented woman's portrait, rendered with Blender Cycles from the CC0 MakeHuman base mesh.
Usage: python face.py MAKEHUMAN_DIR OUT.png WIDTH SAMPLES [cam]"""
import bpy, sys, math, numpy as np
from mathutils import Vector
from mathutils.bvhtree import BVHTree
MH, out, width, spp = sys.argv[1] + '/makehuman/data/', sys.argv[2], int(sys.argv[3]), int(sys.argv[4]); view = sys.argv[5] if len(sys.argv) > 5 else 'q'
R = np.random.default_rng(11); bpy.ops.wm.read_factory_settings(use_empty=True); S = bpy.context.scene
# ---------- base mesh and shape
V, G, g = [], {}, ''
for l in open(MH + '3dobjs/base.obj'):
    p = l.split()
    if not p: continue
    if p[0] == 'v': V.append([float(x) for x in p[1:4]])
    elif p[0] == 'g': g = p[1]
    elif p[0] == 'f': G.setdefault(g, []).append([int(x.split('/')[0]) - 1 for x in p[1:]])
V = np.array(V)
def tgt(f):
    d = np.zeros_like(V)
    for l in open(MH + 'targets/' + f + '.target'):
        p = l.split()
        if len(p) == 4 and p[0].isdigit(): d[int(p[0])] = [float(x) for x in p[1:]]
    return d
mac = tgt('macrodetails/caucasian-female-young') + tgt('macrodetails/universal-female-young-averagemuscle-averageweight')
D = mac.copy()
for f, w in (('mouth/mouth-upperlip-volume-incr', .35), ('mouth/mouth-lowerlip-volume-incr', .4), ('mouth/mouth-scale-horiz-incr', .15), ('nose/nose-scale-horiz-decr', .35), ('nose/nose-point-up', .2), ('head/head-oval', .45),
             ('eyes/l-eye-scale-incr', .3), ('eyes/r-eye-scale-incr', .3), ('cheek/l-cheek-bones-incr', .35), ('cheek/r-cheek-bones-incr', .3), ('eyebrows/eyebrows-angle-down', .25), ('mouth/mouth-trans-out', .06), ('nose/nose-trans-in', .05)): D += w * tgt(f)
def w_(*fs):
    m = sum(np.linalg.norm(tgt(f), axis=1) for f in fs); return m / m.max()
lip = w_('mouth/mouth-upperlip-volume-incr', 'mouth/mouth-lowerlip-volume-incr'); chk = w_('cheek/l-cheek-volume-incr', 'cheek/r-cheek-volume-incr'); nos = w_('nose/nose-point-up'); lid = w_('eyes/l-eye-eyefold-up', 'eyes/r-eye-eyefold-up'); bag = w_('eyes/l-eye-bag-incr', 'eyes/r-eye-bag-incr')
V = V + D; V = np.stack([V[:, 0], -V[:, 2], V[:, 1]], 1) * .1
eye = {s: V[np.unique(np.concatenate(G[f'helper-{s}-eye']))] for s in 'lr'}; EC = {s: (e.max(0) + e.min(0)) / 2 for s, e in eye.items()}; ER = {s: (e.max(0) - e.min(0))[2] / 2 for s, e in eye.items()}
ez = (EC['l'][2] + EC['r'][2]) / 2; ey = (EC['l'][1] + EC['r'][1]) / 2; print('eyes', EC, ER)
F = [f for f in G['body'] if V[f][:, 2].min() > ez - .30 and abs(V[f][:, 0]).max() < .2 and not (V[f][:, 2].min() < ez - .165 and abs(V[f][:, 0]).max() > .075)]; idx = np.unique(np.concatenate(F)); mp = {a: i for i, a in enumerate(idx)}
hv = V[idx]; top = hv[:, 2].max(); print('head', hv.min(0), hv.max(0), 'top above eyes', top - ez)
def obj(n, v, f, m, sm=True):
    q = bpy.data.meshes.new(n); q.from_pydata([tuple(map(float, p)) for p in v], [], [tuple(map(int, a)) for a in f]); q.update(); q.polygons.foreach_set('use_smooth', [sm] * len(q.polygons)); q.materials.append(m); o = bpy.data.objects.new(n, q); S.collection.objects.link(o); return o
class Mat:
    def __init__(s, name, kind='BsdfPrincipled'):
        s.m = bpy.data.materials.new(name); s.m.use_nodes = True; s.t = s.m.node_tree; s.t.nodes.clear(); s.o = s.n('OutputMaterial'); s.b = s.n(kind); s.l(s.b.outputs[0], s.o.inputs[0])
    def n(s, k, **kw):
        x = s.t.nodes.new('ShaderNode' + k)
        for a, b in kw.items(): setattr(x, a, b)
        return x
    def l(s, a, b): s.t.links.new(a, b)
    def set(s, **kw):
        for k, v in kw.items(): s.b.inputs[k.replace('_', ' ')].default_value = v
        return s
    def co(s, sc): 
        c = s.n('TexCoord'); q = s.n('Mapping'); q.inputs['Scale'].default_value = (sc, sc, sc) if not isinstance(sc, tuple) else sc; s.l(c.outputs['Object'], q.inputs[0]); return q.outputs[0]
    def noise(s, sc, det=5, ro=.6):
        x = s.n('TexNoise'); s.l(s.co(sc), x.inputs['Vector']); x.inputs['Scale'].default_value = 1; x.inputs['Detail'].default_value = det; x.inputs['Roughness'].default_value = ro; return x.outputs[0]
    def rng(s, a, lo, hi, x0=0., x1=1.):
        q = s.n('MapRange'); s.l(a, q.inputs[0])
        for i, v in enumerate((lo, hi, x0, x1)): q.inputs[i + 1].default_value = v
        return q.outputs[0]
    def mul(s, a, b, op='MULTIPLY'):
        q = s.n('Math', operation=op)
        for i, v in enumerate((a, b)):
            if isinstance(v, (int, float)): q.inputs[i].default_value = v
            else: s.l(v, q.inputs[i])
        return q.outputs[0]
    def mix(s, fac, a, b):
        q = s.n('MixRGB'); s.l(fac, q.inputs[0])
        for i, v in ((1, a), (2, b)):
            if isinstance(v, tuple): q.inputs[i].default_value = (*v, 1)
            else: s.l(v, q.inputs[i])
        return q.outputs[0]
    def attr(s, n): return s.n('Attribute', attribute_name=n).outputs['Fac']
# ---------- skin
k = Mat('skin').set(Subsurface_Weight=.8, Subsurface_Scale=.0055, Specular_IOR_Level=.52); k.b.inputs['Subsurface Radius'].default_value = (1, .36, .2)
c = k.mix(k.rng(k.noise(38), .35, .7), (.74, .475, .355), (.63, .355, .255))
c = k.mix(k.mul(k.attr('blush'), .42), c, (.66, .235, .17))
c = k.mix(k.mul(k.attr('lid'), .30), c, (.50, .25, .20))
vo = k.n('TexVoronoi'); k.l(k.co(390), vo.inputs['Vector']); vo.inputs['Scale'].default_value = 1.; vo.inputs['Randomness'].default_value = 1.
fk = k.mul(k.rng(vo.outputs['Distance'], .16, .30, 1., 0.), k.rng(k.noise(120, 2), .47, .60)); vb = k.n('TexVoronoi'); k.l(k.co(700), vb.inputs['Vector']); fk2 = k.mul(k.rng(vb.outputs['Distance'], .14, .26, 1., 0.), k.rng(k.noise(170, 2), .50, .62))
c = k.mix(k.mul(k.mul(k.mul(fk, 1., 'MULTIPLY'), fk2, 'MAXIMUM'), k.mul(k.attr('freck'), .62)), c, (.33, .135, .062))
lc = k.mix(k.rng(k.noise((900, 900, 90)), .3, .7), (.47, .125, .105), (.56, .19, .155)); c = k.mix(k.attr('lip'), c, lc); k.l(c, k.b.inputs['Base Color'])
k.l(k.mix(k.attr('lip'), k.mix(k.rng(k.noise(300), .3, .7), (.40, .40, .40), (.56, .56, .56)), (.30, .30, .30)), k.b.inputs['Roughness'])
pv = k.n('TexVoronoi'); k.l(k.co(1500), pv.inputs['Vector']); hgt = k.mul(k.mul(k.rng(pv.outputs['Distance'], 0., .45), .55), k.mul(k.noise(800, 4), .9), 'ADD'); hgt = k.mul(hgt, k.mul(k.mul(k.noise((1500, 1500, 60), 2), 1.2), k.attr('lip')), 'ADD')
bp = k.n('Bump'); bp.inputs['Strength'].default_value = .5; bp.inputs['Distance'].default_value = .0010; k.l(hgt, bp.inputs['Height']); k.l(bp.outputs[0], k.b.inputs['Normal'])
head = obj('head', hv, [[mp[a] for a in f] for f in F], k.m); sm = lambda x, a, b: np.clip((x - a) / (b - a), 0, 1) ** 2 * (3 - 2 * np.clip((x - a) / (b - a), 0, 1))
fr = np.exp(-((hv[:, 2] - (ez - .028)) / .034) ** 2) * sm(-hv[:, 1], -(ey + .045), -(ey - .005))
for n, a in (('lip', sm(lip[idx], .28, .52)), ('blush', np.clip(chk[idx] * .8 + sm(nos[idx], .2, 1) * .22, 0, 1)), ('lid', np.clip(sm(lid[idx], .2, .9) + .5 * sm(bag[idx], .3, 1), 0, 1)), ('freck', np.clip(fr + .18, 0, 1) * (1 - sm(lip[idx], .1, .3)))):
    head.data.attributes.new(n, 'FLOAT', 'POINT').data.foreach_set('value', a.astype(np.float32))
m = head.modifiers.new('s', 'SUBSURF'); m.levels = m.render_levels = 2; bpy.context.view_layer.update(); ev = head.evaluated_get(bpy.context.evaluated_depsgraph_get()).to_mesh(); BV = BVHTree.FromPolygons([v.co.copy() for v in ev.vertices], [tuple(p.vertices) for p in ev.polygons])
# ---------- eyes
n = 1024; yy, xx = np.mgrid[0:n, 0:n]; X, Z = (xx / n - .5) * 2, (yy / n - .5) * 2; rr = np.hypot(X, Z); th = np.arctan2(Z, X)
def fib(f, s):
    q = np.random.default_rng(s); t = q.random(f); return np.interp((th / (2 * np.pi) + .5) * f + .9 * np.sin(rr * 60 + th * 3), np.arange(f + 1), np.append(t, t[0]))
IR, PU = .475, .185; q = (rr - PU) / (IR - PU); fb = .55 * fib(170, 1) + .45 * fib(64, 2)
iris = np.array([.12, .165, .13])[None, None] * (.45 + 1.15 * fb)[..., None]; am = np.exp(-((q - .12) / .22) ** 2)[..., None]; iris = iris * (1 - .75 * am) + np.array([.30, .165, .05]) * (.6 + .8 * fb)[..., None] * .75 * am; iris *= (1 - .85 * sm(q, .72, 1.05))[..., None]
scl = np.array([.72, .66, .61]) * (1 - .30 * sm(rr, .5, 1.))[..., None] * np.array([1, 1, 1.]); vn = np.clip(fib(46, 5) - .8, 0, 1) * 5 * sm(rr, .62, .95); scl = scl * (1 - vn[..., None] * np.array([.12, .5, .5]))
im = scl + (iris - scl) * (1 - sm(rr, IR - .022, IR + .03))[..., None]; im *= sm(rr, PU - .012, PU + .014)[..., None] * .985 + .004
I = bpy.data.images.new('eye', n, n, float_buffer=True); I.colorspace_settings.name = 'Linear Rec.709'; I.pixels.foreach_set(np.dstack([im, np.ones((n, n))]).astype(np.float32).ravel())
e = Mat('eye').set(Roughness=.35, Coat_Weight=1., Coat_Roughness=.015, Coat_IOR=1.45, Subsurface_Weight=.12, Subsurface_Scale=.002); it = e.n('TexImage'); it.image = I; uv = e.n('TexCoord'); e.l(uv.outputs['UV'], it.inputs[0]); e.l(it.outputs[0], e.b.inputs['Base Color'])
CAM = {'q': Vector((.40, -1.12, ez + .015)), 'f': Vector((0, -1.2, ez))}[view]; LOOK = Vector((.32, -1.5, ez + .02))
for s in 'lr':
    r = ER[s]; nt, nr = 96, 80; v, f, u = [], [], []
    for i in range(nr):
        a = math.pi * .75 * i / (nr - 1) + 1e-4; b = r * (1 + .055 * math.exp(-(a / .36) ** 4)) * .995
        for j in range(nt): t = 2 * math.pi * j / nt; v.append((b * math.sin(a) * math.cos(t), -b * math.cos(a), b * math.sin(a) * math.sin(t))); sx = math.sin(min(a, 1.5)); u.append((.5 + .5 * sx * math.cos(t), .5 + .5 * sx * math.sin(t)))
    f = [(i * nt + j, i * nt + (j + 1) % nt, (i + 1) * nt + (j + 1) % nt, (i + 1) * nt + j) for i in range(nr - 1) for j in range(nt)]
    o = obj('eye' + s, v, f, e.m); ul = o.data.uv_layers.new(); li = np.empty(len(o.data.loops), int); o.data.loops.foreach_get('vertex_index', li); ul.data.foreach_set('uv', np.array(u, np.float32)[li].ravel())
    o.location = EC[s]; d = (LOOK - o.location).normalized(); o.rotation_euler = (math.asin(d.z), 0, math.atan2(d.x, -d.y))
# ---------- hair helpers
def hairmat(nm, mel, red, ro=.28, rnd=.25):
    h = Mat(nm, 'BsdfHairPrincipled'); h.b.model = 'CHIANG'; h.b.parametrization = 'MELANIN'
    for a, b in (('Melanin', mel), ('Melanin Redness', red), ('Roughness', ro), ('Radial Roughness', .35), ('Random Color', rnd), ('Random Roughness', .2)): h.b.inputs[a].default_value = b
    return h.m
def curves(nm, P, rad, mat):
    """P: strands x points x 3; rad: strands x points"""
    c = bpy.data.hair_curves.new(nm); c.add_curves([P.shape[1]] * P.shape[0]); c.attributes['position'].data.foreach_set('vector', P.astype(np.float32).ravel())
    a = c.attributes.get('radius') or c.attributes.new('radius', 'FLOAT', 'POINT'); a.data.foreach_set('value', rad.astype(np.float32).ravel()); c.materials.append(mat); o = bpy.data.objects.new(nm, c); S.collection.objects.link(o); return o
def nrm(a): return a / np.maximum(np.linalg.norm(a, axis=-1, keepdims=True), 1e-9)
HC = np.array([0, ey + .078, ez + .022]); HA = np.array([.0745, .098, top - ez - .022 + .002])
# scalp roots
bm = [(hv[[mp[a] for a in f]]) for f in F]; C4 = np.array([b.mean(0) for b in bm]); area = np.array([np.linalg.norm(np.cross(b[2] - b[0], b[-1] - b[1])) for b in bm])
def scalp(p):
    fy = p[:, 1] - ey; hl = np.where(fy < .055, .066 - 4.5 * p[:, 0] ** 2 - .25 * np.clip(fy - .02, 0, 1), np.where(fy < .09, .018, -.055)); return p[:, 2] - ez > hl
ok = scalp(C4); pr = area * ok; pr /= pr.sum()
def roots(n):
    k_ = R.choice(len(F), n, p=pr); u = R.random((n, 2)); b = np.array([[bm[i][0], bm[i][1], bm[i][2], bm[i][-1]] for i in k_]); p = (b[:, 0] * (1 - u[:, :1]) + b[:, 1] * u[:, :1]) * (1 - u[:, 1:]) + (b[:, 3] * (1 - u[:, :1]) + b[:, 2] * u[:, :1]) * u[:, 1:]; return p
NC, NS, NP = 620, 46, 64; root = roots(NC); L = R.uniform(.24, .36, NC); st = L / (NP - 1); part = .018
nn = nrm((root - HC) / HA ** 2); sd = np.where(root[:, 0] > part, 1., -1.)[:, None]; d = nrm(nn * .9 + sd * np.array([.75, .10, .0]) + np.array([0, .12, .25]) + R.normal(size=(NC, 3)) * .15)
path = np.empty((NC, NP, 3)); p = root.copy(); infl = R.uniform(.003, .021, NC)[:, None]
for i in range(NP):
    path[:, i] = p; t = i / NP; frontal = np.clip((ey + .05 - p[:, 1]) / .06, 0, 1)[:, None] * np.clip((.082 - abs(p[:, 0])) / .05, 0, 1)[:, None]
    d = nrm(d + np.array([0, 0, -1.]) * .13 + sd * np.array([.30, .20, 0]) * frontal + R.normal(size=(NC, 3)) * .035); p = p + d * st[:, None]
    for _ in range(2):
        A = HA + infl * min(1, i / 9) + .001; q = (p - HC) / A; r = np.linalg.norm(q, axis=1, keepdims=True); low = p[:, 2:] < ez - .03; q2 = q.copy(); q2[:, 2] = 0; r2 = np.linalg.norm(q2, axis=1, keepdims=True)
        p = np.where((r < 1) & ~low, HC + q / r * A, p); xy = p.copy(); xy[:, :2] = HC[:2] + (q2 / np.maximum(r2, 1e-6) * A)[:, :2] * .93; p = np.where(low & (r2 < .93), xy, p)
T = nrm(np.gradient(path, axis=1)); up = np.zeros_like(T); up[..., 1] = 1; N1 = nrm(np.cross(T, up)); N2 = np.cross(T, N1); s = np.linspace(0, 1, NP)[None, :] * L[:, None]
cr = R.uniform(.006, .0125, NC)[:, None] * sm(s, .015, .10); pit = R.uniform(.030, .050, NC)[:, None]; ph = R.uniform(0, 6.28, NC)[:, None]; hd = np.sign(R.normal(size=NC))[:, None]
P = np.empty((NC, NS, NP, 3))
for j in range(NS):
    dph = R.normal(size=(NC, 1)) * .38; a = hd * 2 * math.pi * s / pit + ph + dph; rad = cr * (1 + R.normal(size=(NC, 1)) * .22); q = path + (np.cos(a) * rad)[..., None] * N1 + (np.sin(a) * rad)[..., None] * N2
    o1, o2 = R.normal(size=(2, NC, 1)); sp = .0038 * (1 - .45 * s / L[:, None]); fz = np.cumsum(R.normal(size=(NC, NP, 3)), 1) * .00016 * (1 + 5 * (R.random((NC, 1, 1)) < .07)); P[:, j] = q + ((o1 * sp)[..., None] * N1 + (o2 * sp)[..., None] * N2) + fz
P = P.reshape(-1, NP, 3); rad = np.broadcast_to(.000042 * (1 - .6 * np.linspace(0, 1, NP) ** 3), P.shape[:2]); curves('hair', P, rad, hairmat('red', .56, 1.0))
ub = roots(9000); un = nrm((ub - HC) / HA ** 2); us = np.where(ub[:, :1] > part, 1., -1.); U = np.stack([ub + un * .010 * math.sin(t * 2.4) + (us * np.array([.9, .35, -.3]) * .045 + R.normal(size=ub.shape) * .004) * t for t in np.linspace(0, 1, 10)], 1); curves('under', U, np.full(U.shape[:2], .00005), hairmat('red2', .66, 1.0))
# ---------- brows and lashes
bw = hairmat('brow', .82, .85, .4)
def hit(x, z): h = BV.ray_cast(Vector((x, ey - .2, z)), Vector((0, 1, 0))); return (np.array(h[0]), np.array(h[1])) if h[0] else (None, None)
B = []
for sg, s in ((1, 'l'), (-1, 'r')):
    ex = abs(EC[s][0])
    for _ in range(900):
        u = R.random() ** .92; x = ex - .0185 + .047 * u; mid = ez + .0195 + .0062 * math.sin(min(1, u / .68) * 1.57) - .0085 * max(0, u - .66) / .34; th_ = .0046 * (1 - .74 * u ** 1.6) * (.75 + .25 * min(1, u / .08)); z = mid + R.normal() * th_ * .62; p, nm = hit(sg * x, z)
        if p is None: continue
        ang = math.radians(62 * (1 - min(1, u / .22)) + 14 - 34 * max(0, u - .5) + R.normal() * 11 - (z - mid) / .0036 * 16); dr = np.array([sg * math.cos(ang), 0, math.sin(ang)]); dr = nrm(dr - nm * dr.dot(nm)); le = R.uniform(.005, .0088) * (1 - .35 * u)
        B.append([p + dr * le * t + nm * (.0009 * math.sin(t * 2.6) + .00005) for t in np.linspace(0, 1, 6)])
B = np.array(B); curves('brows', B, np.broadcast_to(.000048 * np.linspace(1, .25, 6), B.shape[:2]), bw)
E = []
for s in 'lr':
    sg = 1 if s == 'l' else -1
    for nm_, up_, le_, cnt in (('1', 1, .0092, 240), ('2', -1, .0052, 110)):
        vs = V[np.unique(np.concatenate(G[f'helper-{s}-eyelashes-{nm_}']))]; print(s, nm_, 'lash strip', (vs - EC[s]).min(0).round(4), (vs - EC[s]).max(0).round(4))
        up_ = 1 if vs[:, 2].mean() > EC[s][2] else -1; le_, cnt = (.0092, 240) if up_ > 0 else (.0050, 110)
        dd = np.linalg.norm(vs - EC[s], axis=1); inn = vs[dd < np.median(dd)]; o_ = np.argsort(inn[:, 0]); inn = inn[o_]; xs = inn[:, 0]
        for _ in range(cnt):
            x = R.uniform(xs[0] + .001, xs[-1]); r0 = np.array([x, np.interp(x, xs, inn[:, 1]), np.interp(x, xs, inn[:, 2])]); u = (x - EC[s][0]) / .014
            dr = nrm(np.array([u * .75 + R.normal() * .10, -1., up_ * .12 + R.normal() * .06])); l_ = le_ * R.uniform(.6, 1.) * (.75 + .3 * max(0, sg * u))
            E.append([r0 + dr * l_ * t + np.array([0, 0, up_]) * l_ * .62 * t * t for t in np.linspace(0, 1, 7)])
E = np.array(E); print('lashes', E.shape, 'mean len', np.linalg.norm(E[:, -1] - E[:, 0], axis=1).mean()); curves('lashes', E, np.broadcast_to(  .00006 * np.linspace(1, .15, 7), E.shape[:2]), hairmat('lash', 2.2, .4, .5))
# ---------- fur collar
def furball(c, a, n, le, flat=1.):
    q = nrm(R.normal(size=(n, 3))); p = c + q * a; nn = nrm(q / a); dr = nrm(nn + np.array([0, 0, -.55]) + R.normal(size=p.shape) * .28); l_ = R.uniform(.6, 1, (n, 1)) * le; return np.stack([p + dr * l_ * t + np.array([0, 0, -1]) * l_ * .45 * t * t for t in np.linspace(0, 1, 6)], 1)
nz = ez - .185; t_ = R.uniform(0, 6.283, 52000); f_ = R.uniform(0, 6.283, 52000); cc = np.stack([.088 * np.cos(t_), ey + .085 + .088 * np.sin(t_), nz + .030 * np.sin(t_)], 1); nn = np.stack([np.cos(t_) * np.cos(f_), np.sin(t_) * np.cos(f_), np.sin(f_)], 1); pt = cc + nn * np.array([.030, .030, .034]); dr = nrm(nn + np.array([0, 0, -.25]) + R.normal(size=nn.shape) * .3)
l_ = R.uniform(.5, 1, (52000, 1)) * .034; fur = np.concatenate([np.stack([pt + dr * l_ * t + np.array([0, 0, -1]) * l_ * .4 * t * t for t in np.linspace(0, 1, 6)], 1), furball(np.array([0, ey + .10, ez - .375]), np.array([.225, .135, .165]), 110000, .04)])
curves('fur', fur, np.broadcast_to(.00017 * np.linspace(1, .15, 6), fur.shape[:2]), hairmat('fur', 1.0, .3, .22, .4))
dk = Mat('dk').set(Base_Color=(.008, .008, .012, 1), Roughness=.9)
bpy.ops.mesh.primitive_uv_sphere_add(segments=64, ring_count=32, location=(0, ey + .10, ez - .375)); o = bpy.context.object; o.scale = (.222, .132, .162); o.data.materials.append(dk.m)
bpy.ops.mesh.primitive_torus_add(major_radius=.088, minor_radius=.026, location=(0, ey + .085, nz)); bpy.context.object.data.materials.append(dk.m)
# ---------- background, light, camera
bg = Mat('bg', 'Emission'); cz = bg.n('TexCoord'); n1 = bg.noise((1.6, 1, 2.4), 4); ra = bg.n('ValToRGB'); el = ra.color_ramp.elements; el[0].position = .38; el[0].color = (.006, .004, .003, 1); el[1].position = .75; el[1].color = (.10, .045, .015, 1); bg.l(n1, ra.inputs[0]); bg.l(ra.outputs[0], bg.b.inputs[0]); bg.m.cycles.emission_sampling = 'NONE'
obj('bg', [(-4, 2.6, -1), (4, 2.6, -1), (4, 2.6, 4), (-4, 2.6, 4)], [(0, 1, 2, 3)], bg.m)
for i in range(16):
    x, z = (R.normal(-.95, .16), ez - .12 + R.normal() * .09) if i < 11 else (R.uniform(-1.5, -1.2), ez + R.uniform(.1, .4)); fm = Mat('f%d' % i, 'Emission'); fm.m.cycles.emission_sampling = 'NONE'; fm.b.inputs[0].default_value = (1, R.uniform(.28, .5), .07, 1); fm.b.inputs[1].default_value = R.uniform(.8, 2.2); bpy.ops.mesh.primitive_uv_sphere_add(radius=R.uniform(.012, .035) if i < 11 else .009, location=(x, 2.2, z)); bpy.context.object.data.materials.append(fm.m)
def area(loc, col, en, size, at=(0, ey, ez - .02)):
    l = bpy.data.lights.new('a', 'AREA'); l.color = col; l.energy = en; l.size = size; o = bpy.data.objects.new('a', l); S.collection.objects.link(o); o.location = loc; o.rotation_euler = (Vector(at) - o.location).to_track_quat('-Z', 'Y').to_euler()
area((-.42, -.98, ez + .22), (1, .66, .40), 10.5, .30); area((.95, -.75, ez + .05), (.80, .80, 1.), 3.6, .8); area((.62, .75, ez + .35), (1, .55, .25), 9., .3); area((-.7, .7, ez + .3), (1, .5, .2), 7., .3)
wd = bpy.data.worlds.new('w'); S.world = wd; wd.use_nodes = True; wd.node_tree.nodes['Background'].inputs[0].default_value = (.05, .04, .035, 1); wd.node_tree.nodes['Background'].inputs[1].default_value = .25
cd = bpy.data.cameras.new('c'); cam = bpy.data.objects.new('c', cd); S.collection.objects.link(cam); S.camera = cam; cam.location = CAM; tg = Vector((.004, ey + .03, ez - .052)); cam.rotation_euler = (tg - CAM).to_track_quat('-Z', 'Y').to_euler(); cd.lens = 74; cd.dof.use_dof = True; cd.dof.aperture_fstop = 9.; cd.dof.focus_distance = (Vector(EC['l']) - CAM).dot((tg - CAM).normalized()) - .011
S.render.engine = 'CYCLES'; C = S.cycles; S.cycles_curves.shape = 'RIBBONS'; S.cycles_curves.subdivisions = 2; S.render.threads_mode = 'FIXED'; S.render.threads = 4; C.device = 'CPU'; C.samples = spp; C.use_adaptive_sampling = True; C.adaptive_threshold = .03; C.use_denoising = True; C.denoiser = 'OPENIMAGEDENOISE'; C.max_bounces = 5; C.transmission_bounces = 4; C.diffuse_bounces = 2; C.glossy_bounces = 3; C.transparent_max_bounces = 6; C.use_light_tree = False; C.caustics_reflective = C.caustics_refractive = False; C.sample_clamp_indirect = 4
S.render.resolution_x = width; S.render.resolution_y = width * 9 // 16; S.view_settings.view_transform = 'AgX'; S.view_settings.look = 'AgX - Medium High Contrast'; S.render.image_settings.file_format = 'PNG'; S.render.filepath = out; bpy.ops.render.render(write_still=True); print('DONE')
