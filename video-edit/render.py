"""Re-edit video B in the motion-graphics style of video A.

Style A traits reproduced:
  - lens-style edge blur + vignette on every shot (sharp centre, soft washed edges)
  - "screens" (photos, articles, news lists) shown with a slow 3D push-in / tilt
  - footage shown as a floating rounded card with neon red->magenta glow,
    over a slowly rotating red sunburst, flying in with overshoot + motion blur
  - condensed bold title card with word-by-word pop and red highlight box
  - zoom-blur whip transitions on every cut, light film grain
"""
import json, math, os, subprocess, sys
import numpy as np, cv2
from PIL import Image, ImageDraw, ImageFont

SRC, OUT_VIDEO = sys.argv[1], sys.argv[2]
FONT_DIR = sys.argv[3]
CAPS = sys.argv[4] if len(sys.argv) > 4 else None
LIMIT = float(os.environ.get("LIMIT", "999"))
START = float(os.environ.get("START", "0"))

W, H, FPS = 1920, 1080, 30
rng = np.random.default_rng(7)

# (start, end, kind)
SEGS = [
    (0.00, 1.90, "screen"),
    (1.90, 8.85, "face"),
    (8.85, 12.53, "card"),
    (12.53, 14.30, "card"),
    (14.30, 16.87, "title"),
    (16.87, 21.70, "screen"),
    (21.70, 35.13, "card"),
    (35.13, 37.83, "card"),
    (37.83, 41.67, "card"),
    (41.67, 45.00, "screen"),
    (45.00, 49.80, "card"),
    (49.80, 54.93, "screen"),
    (54.93, 60.10, "face"),
]
CUTS = [s for s, _, _ in SEGS[1:]]

# ---------- precomputed maps ----------
yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
cx, cy = W / 2, H / 2
dx, dy = (xx - cx) / (W / 2), (yy - cy) / (H / 2)
rr = np.sqrt(dx * dx * 0.9 + dy * dy * 0.75)
theta = np.arctan2(yy - cy, xx - cx)
edge_m = np.clip((rr - 0.50) / 0.55, 0, 1) ** 1.6          # where blur kicks in
edge_m3 = edge_m[..., None]
vig = np.clip(1 - 0.55 * np.clip(rr - 0.35, 0, 1) ** 1.4, 0, 1)[..., None]

def soft_blur(img, k=31, down=6):
    s = cv2.resize(img, (W // down, H // down), interpolation=cv2.INTER_AREA)
    s = cv2.GaussianBlur(s, (0, 0), k / down)
    return cv2.resize(s, (W, H), interpolation=cv2.INTER_LINEAR)

def lens(img, wash=None):
    """Sharp centre, blurred edges; wash = colour the edges fade towards."""
    f = img.astype(np.float32)
    b = soft_blur(img).astype(np.float32)
    out = f * (1 - edge_m3) + b * edge_m3
    if wash is not None:
        w = np.array(wash, np.float32)
        out = out * (1 - edge_m3 * 0.35) + w * edge_m3 * 0.35
        out = out * (0.86 + 0.14 * vig)
    else:
        out = out * vig
    return out

# sunburst palette (BGR)
SB_DARK = np.array([22, 8, 70], np.float32)
SB_MID = np.array([30, 14, 120], np.float32)
SB_HOT = np.array([60, 40, 200], np.float32)
glow_center = np.clip(1 - rr / 1.1, 0, 1)[..., None] ** 1.5

def sunburst(t):
    rays = ((theta + t * 0.12) * 14 / (2 * math.pi)) % 1.0
    ray = (np.abs(rays - 0.5) < 0.25).astype(np.float32)
    ray = cv2.GaussianBlur(ray, (0, 0), 2)[..., None]
    base = SB_DARK * (1 - ray) + SB_MID * ray
    return base * (1 - glow_center) + SB_HOT * glow_center

def ease_out_back(x, s=1.70158):
    x -= 1
    return x * x * ((s + 1) * x + s) + 1

def ease_io(x):
    return 0.5 - 0.5 * math.cos(math.pi * min(max(x, 0), 1))

def rounded_mask(w, h, r):
    m = np.zeros((h, w), np.uint8)
    cv2.rectangle(m, (r, 0), (w - r, h), 255, -1)
    cv2.rectangle(m, (0, r), (w, h - r), 255, -1)
    for px, py in [(r, r), (w - r, r), (r, h - r), (w - r, h - r)]:
        cv2.circle(m, (px, py), r, 255, -1, cv2.LINE_AA)
    return m

# neon gradient red -> magenta across x (BGR)
gx = (xx / W)[..., None]
NEON = np.array([60, 40, 255], np.float32) * (1 - gx) + np.array([255, 40, 220], np.float32) * gx

def quad(cx_, cy_, w, h, ry, rx, rot=0.0):
    """Fake 3D card: corners of a w*h rect rotated by ry (yaw) / rx (pitch) in radians."""
    f = 2200.0
    pts = []
    for sx, sy in [(-1, -1), (1, -1), (1, 1), (-1, 1)]:
        x, y, z = sx * w / 2, sy * h / 2, 0.0
        x, z = x * math.cos(ry) + z * math.sin(ry), -x * math.sin(ry) + z * math.cos(ry)
        y, z = y * math.cos(rx) - z * math.sin(rx), y * math.sin(rx) + z * math.cos(rx)
        x, y = x * math.cos(rot) - y * math.sin(rot), x * math.sin(rot) + y * math.cos(rot)
        k = f / (f + z)
        pts.append([cx_ + x * k, cy_ + y * k])
    return np.float32(pts)

def place(canvas, src, mask, dst_quad, glow=True, shadow=True):
    h, w = src.shape[:2]
    M = cv2.getPerspectiveTransform(np.float32([[0, 0], [w, 0], [w, h], [0, h]]), dst_quad)
    warped = cv2.warpPerspective(src, M, (W, H), flags=cv2.INTER_LINEAR)
    m = cv2.warpPerspective(mask, M, (W, H), flags=cv2.INTER_LINEAR).astype(np.float32) / 255
    if shadow:
        sm = cv2.resize(m, (W // 4, H // 4))
        sm = cv2.GaussianBlur(sm, (0, 0), 10)
        sm = cv2.resize(sm, (W, H))
        sm = np.roll(sm, 30, axis=0)[..., None]
        canvas *= (1 - 0.6 * sm)
    if glow:
        gm = cv2.resize(m, (W // 4, H // 4))
        g1 = cv2.GaussianBlur(gm, (0, 0), 4)
        g2 = cv2.GaussianBlur(gm, (0, 0), 12)
        g = cv2.resize(np.clip(g1 * 1.2 + g2 * 0.9 - gm, 0, 1), (W, H))[..., None]
        canvas += NEON * g * 1.1
        rim = np.clip(cv2.resize(g1, (W, H)) - m, 0, 1)[..., None]
        canvas += 255 * rim * 0.6
    m3 = m[..., None]
    canvas[:] = canvas * (1 - m3) + warped.astype(np.float32) * m3
    return canvas

# ---------- fonts / text ----------
ANTON = os.path.join(FONT_DIR, "anton.ttf")
INTER_B = "/usr/share/fonts/opentype/inter/Inter-Bold.otf"
INTER_SB = "/usr/share/fonts/opentype/inter/Inter-SemiBold.otf"

def text_layer(draw_fn):
    im = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    draw_fn(ImageDraw.Draw(im), im)
    a = np.asarray(im).astype(np.float32)
    rgb = a[..., [2, 1, 0]]
    al = a[..., 3:4] / 255
    return rgb, al

def over(canvas, rgb, al):
    canvas[:] = canvas * (1 - al) + rgb * al

# ---------- captions (optional, from word timestamps) ----------
captions = []
if CAPS and os.path.exists(CAPS):
    captions = json.load(open(CAPS))  # [{"start","end","words":[{"w","s","e"}]}]

CAP_FONT = ImageFont.truetype(INTER_SB, 46)
HL = (200, 20, 31)

def draw_caption(canvas, t):
    for c in captions:
        if c["start"] <= t < c["end"]:
            break
    else:
        return
    words = c["words"]
    appear = min(1, (t - c["start"]) / 0.18)
    def fn(d, im):
        sp = d.textlength(" ", font=CAP_FONT)
        widths = [d.textlength(w["w"], font=CAP_FONT) for w in words]
        # wrap to 2 lines max at 1300px
        lines, cur, cw = [], [], 0
        for i, wd in enumerate(widths):
            if cur and cw + sp + wd > 1300:
                lines.append(cur); cur, cw = [], 0
            cw += (sp if cur else 0) + wd
            cur.append(i)
        lines.append(cur)
        lh = 64
        boxw = max(sum(widths[i] for i in ln) + sp * (len(ln) - 1) for ln in lines) + 80
        boxh = lh * len(lines) + 56
        x0 = (W - boxw) / 2
        y0 = H - 90 - boxh + (1 - ease_out_back(appear)) * 60
        sh = Image.new("RGBA", (W, H), (0, 0, 0, 0))
        ImageDraw.Draw(sh).rounded_rectangle([x0, y0 + 14, x0 + boxw, y0 + boxh + 14], 26, fill=(0, 0, 0, 90))
        im.alpha_composite(sh)
        d.rounded_rectangle([x0, y0, x0 + boxw, y0 + boxh], 26, fill=(255, 255, 255, 250), outline=(225, 225, 230, 255), width=2)
        # pass 1: dark text + red sweep boxes; pass 2: white text clipped to the boxes
        white = Image.new("RGBA", (W, H), (0, 0, 0, 0))
        wd_ = ImageDraw.Draw(white)
        clip = Image.new("L", (W, H), 0)
        cd = ImageDraw.Draw(clip)
        for li, ln in enumerate(lines):
            lw = sum(widths[i] for i in ln) + sp * (len(ln) - 1)
            x = (W - lw) / 2
            y = y0 + 28 + li * lh
            for j, i in enumerate(ln):
                w = words[i]
                spoken = t >= w["s"]
                d.text((x, y), w["w"], font=CAP_FONT, fill=(40, 40, 46, 255) if spoken else (120, 120, 128, 255))
                if spoken:
                    frac = min(1, (t - w["s"]) / max(0.06, w["e"] - w["s"]))
                    nxt = j < len(ln) - 1 and t >= words[i + 1]["s"]
                    box = [x - 6, y - 2, x + widths[i] * frac + (sp + 6 if nxt else 6), y + lh - 8]
                    d.rectangle(box, fill=HL)
                    cd.rectangle(box, fill=255)
                    wd_.text((x, y), w["w"], font=CAP_FONT, fill=(255, 255, 255, 255))
                x += widths[i] + sp
        im.paste(white, (0, 0), Image.composite(white, Image.new("RGBA", (W, H)), clip).getchannel("A"))
    rgb, al = text_layer(fn)
    over(canvas, rgb, al * appear)

# ---------- title card ----------
TITLE_FONT = ImageFont.truetype(ANTON, 190)
# (word, appear time, line); line 2 is the small kicker line
TITLE_WORDS = [("\u201cI", 14.80, 0), ("WILL", 14.95, 0), ("SURVIVE\u201d", 15.12, 1),
               ("AT", 15.54, 2), ("THE", 15.88, 2), ("TOP", 16.00, 2), ("OF", 16.18, 2), ("HER", 16.32, 2), ("LUNGS", 16.46, 2)]
LINE_Y = {0: 200, 1: 430, 2: 690}
LINE_SIZE = {0: 190, 1: 190, 2: 84}

def draw_title(canvas, t, t0, icon):
    canvas[:] = sunburst(t)
    # icon card on the right, bobbing
    k = min(1, (t - t0) / 0.4)
    yoff = (1 - ease_out_back(k)) * 700 + math.sin(t * 2.2) * 10
    q = quad(1500, 560 + yoff, 560, 560, math.sin(t * 0.9) * 0.18 - 0.12, 0.06, math.sin(t * 1.3) * 0.03)
    place(canvas, icon, ICON_MASK, q)
    def fn(d, im):
        x0 = 150
        line_x, cur_line = x0, 0
        for word, ts, line in TITLE_WORDS:
            if t < ts:
                continue
            if line != cur_line:
                cur_line, line_x = line, x0
            y = LINE_Y[line]
            size = LINE_SIZE[line]
            p = min(1, (t - ts) / 0.22)
            sc = 1 + 0.35 * (1 - ease_out_back(p))
            f = ImageFont.truetype(ANTON, int(size * sc))
            wlen = d.textlength(word, font=f)
            yy_ = y - (sc - 1) * size / 2
            if line == 1:  # red highlight box like style A
                hp = min(1, (t - ts - 0.15) / 0.35)
                if hp > 0:
                    d.rectangle([line_x - 18, yy_ + 18, line_x - 18 + (wlen + 36) * ease_io(hp), yy_ + 240 * sc], fill=(200, 20, 31, 255))
            d.text((line_x + 8, yy_ + 10), word, font=f, fill=(0, 0, 0, 120))
            d.text((line_x, yy_), word, font=f, fill=(255, 255, 255, 255))
            line_x += wlen + (40 if line < 2 else 24)
    rgb, al = text_layer(fn)
    over(canvas, rgb, al)

# ---------- per-segment renderers ----------
CARD_W, CARD_H = 1440, 810
CARD_MASK = rounded_mask(CARD_W, CARD_H, 40)
ICON_MASK = rounded_mask(600, 600, 90)

def seg_of(t):
    for i, (s, e, k) in enumerate(SEGS):
        if s <= t < e:
            return i
    return len(SEGS) - 1

def render_card(frame, t, s, e, sub=0.0):
    canvas = sunburst(t)
    lt = t - s + sub
    k = min(1, lt / 0.38)
    enter = (1 - ease_out_back(k)) * 900
    drift = math.sin((t - s) * 0.7)
    zoom = 1 + 0.05 * ease_io((t - s) / max(1, e - s))
    w, h = CARD_W * zoom, CARD_H * zoom
    q = quad(W / 2 + drift * 25, H / 2 + 10 + enter, w, h, drift * 0.10, 0.05 + 0.03 * math.cos(t * 0.6), drift * 0.012)
    src = cv2.resize(frame, (CARD_W, CARD_H), interpolation=cv2.INTER_AREA)
    place(canvas, src, CARD_MASK, q)
    return lens(np.clip(canvas, 0, 255).astype(np.uint8))

def render_screen(frame, t, s, e, tilt_dir):
    p = ease_io((t - s) / max(0.5, e - s))
    zoom = 1.04 + 0.10 * p
    ry = tilt_dir * (0.12 - 0.08 * p)
    q = quad(W / 2 + tilt_dir * 20 * (1 - p), H / 2, W * zoom, H * zoom, ry, 0.05, tilt_dir * 0.01)
    canvas = np.full((H, W, 3), 235, np.float32)
    place(canvas, frame, np.full((H, W), 255, np.uint8), q, glow=False, shadow=False)
    return lens(np.clip(canvas, 0, 255).astype(np.uint8), wash=(238, 238, 238))

def render_face(frame, t, s, e):
    p = ease_io((t - s) / max(0.5, e - s))
    zoom = 1.02 + 0.05 * p
    q = quad(W / 2, H / 2, W * zoom, H * zoom, math.sin(t * 0.5) * 0.04, 0.02, 0)
    canvas = np.zeros((H, W, 3), np.float32)
    place(canvas, frame, np.full((H, W), 255, np.uint8), q, glow=False, shadow=False)
    return lens(np.clip(canvas, 0, 255).astype(np.uint8))

def zoom_blur(img, amt):
    if amt <= 0.01:
        return img
    acc = np.zeros_like(img, np.float32)
    n = 6
    for i in range(n):
        sc = 1 + amt * 0.25 * i / (n - 1)
        M = cv2.getRotationMatrix2D((W / 2, H / 2), 0, sc)
        acc += cv2.warpAffine(img, M, (W, H), borderMode=cv2.BORDER_REFLECT)
    return acc / n

GRAIN = [rng.normal(0, 5, (H, W, 1)).astype(np.float32) for _ in range(6)]

# ---------- main loop ----------
cap = cv2.VideoCapture(SRC)
# grab icon frame for the title card
cap.set(cv2.CAP_PROP_POS_MSEC, 13600)
ok, icf = cap.read()
icon = icf[:, 420:420 + 1080]
icon = cv2.resize(icon, (600, 600), interpolation=cv2.INTER_AREA)
cap.set(cv2.CAP_PROP_POS_MSEC, START * 1000)

ff = subprocess.Popen(["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{W}x{H}", "-r", str(FPS),
                       "-i", "-", "-c:v", "libx264", "-preset", "medium", "-crf", "17", "-pix_fmt", "yuv420p", OUT_VIDEO],
                      stdin=subprocess.PIPE)
n = int(round(START * FPS))
while True:
    ok, frame = cap.read()
    if not ok:
        break
    t = n / FPS
    if t >= LIMIT:
        break
    i = seg_of(t)
    s, e, kind = SEGS[i]
    if kind == "card":
        if t - s < 0.38:   # motion-blurred fly-in
            out = sum(render_card(frame, t, s, e, sub=-d) for d in (0.0, 0.012, 0.024)) / 3
        else:
            out = render_card(frame, t, s, e)
    elif kind == "screen":
        out = render_screen(frame, t, s, e, 1 if i % 4 == 0 else -1)
    elif kind == "face":
        out = render_face(frame, t, s, e)
    else:
        c = np.zeros((H, W, 3), np.float32)
        draw_title(c, t, s, icon)
        out = lens(np.clip(c, 0, 255).astype(np.uint8))
    out = np.clip(out, 0, 255).astype(np.float32)
    draw_caption(out, t)
    # whip transition around every cut
    d = min(abs(t - c_) for c_ in CUTS)
    if d < 0.14:
        out = zoom_blur(np.clip(out, 0, 255).astype(np.uint8), 1 - d / 0.14)
    out = out + GRAIN[n % len(GRAIN)]
    ff.stdin.write(np.clip(out, 0, 255).astype(np.uint8).tobytes())
    n += 1
    if n % 150 == 0:
        print(f"{t:.1f}s", flush=True)
ff.stdin.close()
ff.wait()
