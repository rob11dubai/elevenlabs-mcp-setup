"""Re-edit video B in the motion-graphics style of video A.

Style A traits reproduced:
  - lens-style edge blur + vignette on every shot (sharp centre, soft washed edges)
  - "screens" (photos, articles, news lists) shown with a slow 3D push-in / tilt
  - footage shown as a floating rounded card with neon red->magenta glow,
    over a slowly rotating red sunburst, flying in with overshoot + motion blur
  - condensed bold title card with word-by-word pop
  - red highlight sweep ONLY on key phrases in on-screen source text (article,
    news list), with the surrounding text blurred; narration is never captioned
  - zoom-blur whip transitions on every cut, light film grain
"""
import math, os, subprocess, sys
import numpy as np, cv2
from PIL import Image, ImageDraw, ImageFont

SRC, OUT_VIDEO, FONT_DIR = sys.argv[1:4]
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
    (16.87, 22.00, "screen"),
    (22.00, 35.13, "card"),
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

def text_layer(draw_fn):
    im = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    draw_fn(ImageDraw.Draw(im), im)
    a = np.asarray(im).astype(np.float32)
    rgb = a[..., [2, 1, 0]]
    al = a[..., 3:4] / 255
    return rgb, al

def over(canvas, rgb, al):
    canvas[:] = canvas * (1 - al) + rgb * al

# ---------- highlight sweep on on-screen source text ----------
RED = np.array([22, 10, 178], np.float32)  # BGR

def focus(frame, rect, amt):
    """Blur everything outside rect (feathered), like style A's quote focus."""
    if amt <= 0:
        return frame
    x0, y0, x1, y1 = rect
    m = np.zeros((H // 4, W // 4), np.float32)
    m[max(0, y0 // 4):max(0, y1 // 4), x0 // 4:x1 // 4] = 1
    m = cv2.resize(cv2.GaussianBlur(m, (0, 0), 2.5), (W, H))[..., None]
    b = cv2.GaussianBlur(frame, (0, 0), 5.5).astype(np.float32)
    keep = 1 - amt * (1 - m)
    return np.clip(frame * keep + b * (1 - keep), 0, 255).astype(np.uint8)

def red_box(frame, x0, y0, x1, y1, lo, hi, ch):
    """Repaint a box as white text on red; ch[lo..hi] maps text..background."""
    if x1 - x0 < 2 or y1 <= 0:
        return
    y0 = max(0, y0)
    p = frame[y0:y1, x0:x1].astype(np.float32)
    v = p.mean(2) if ch is None else p[..., ch]
    a = np.clip((v - lo) / (hi - lo), 0, 1)[..., None]
    frame[y0:y1, x0:x1] = RED * a + 255 * (1 - a)

def tmz_highlight(frame, t):
    """Turn the article's own pink marker into the red sweep."""
    frame = frame.copy()
    frame[:52, :300] = frame[52:104, :300]      # label is redrawn on top later
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    m = cv2.inRange(hsv, (140, 60, 150), (165, 200, 255))
    m[:290] = 0; m[600:] = 0
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    rows = np.where((m > 0).sum(1) > 6)[0]
    if len(rows) < 10:
        return frame
    for grp in np.split(rows, np.where(np.diff(rows) > 8)[0] + 1):
        if len(grp) < 60:
            continue
        cols = np.where((m[grp[0]:grp[-1] + 1] > 0).sum(0) > 3)[0]
        red_box(frame, cols[0], grp[0], cols[-1] + 1, grp[-1] + 1, 15, 95, 1)
    return focus(frame, (195, 300, 1400, 590), ease_io((t - 18.4) / 0.5))

NEWS_T0 = 52.75
NEWS_LINES = [(8, 70, 1098, 122), (8, 126, 170, 176)]   # inside the tracked template
news = {"tpl": None, "pos": None}

def news_highlight(frame, t):
    if t < NEWS_T0:
        return frame
    r = cv2.matchTemplate(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), news["tpl"], cv2.TM_CCOEFF_NORMED)
    _, v, _, p = cv2.minMaxLoc(r)
    if v > 0.93 or news["pos"] is None:
        news["pos"] = p
    px, py = news["pos"]
    frame = frame.copy()
    total = sum(l[2] - l[0] for l in NEWS_LINES)
    left = ease_io((t - NEWS_T0) / 1.25) * total
    for x0, y0, x1, y1 in NEWS_LINES:
        w = min(left, x1 - x0)
        red_box(frame, px + x0, py + y0, int(px + x0 + w), py + y1, 95, 195, None)
        left -= w
        if left <= 0:
            break
    return focus(frame, (px - 10, py + 60, px + 1120, py + 185), ease_io((t - NEWS_T0) / 0.4))

LABEL_FONT = ImageFont.truetype(INTER_B, 30)
def draw_label(canvas, text):
    rgb, al = text_layer(lambda d, im: d.text((36, 30), text, font=LABEL_FONT, fill=(255, 255, 255, 255), stroke_width=3, stroke_fill=(0, 0, 0, 255)))
    over(canvas, rgb, al)

# ---------- title card ----------
TITLE_FONT = ImageFont.truetype(ANTON, 190)
TITLE_WORDS = [("\u201cI", 14.80, 0), ("WILL", 14.95, 0), ("SURVIVE\u201d", 15.12, 1)]
LINE_Y = {0: 270, 1: 510}
LINE_SIZE = {0: 210, 1: 210}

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
            d.text((line_x + 8, yy_ + 10), word, font=f, fill=(0, 0, 0, 120))
            d.text((line_x, yy_), word, font=f, fill=(255, 255, 255, 255))
            line_x += wlen + 40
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

def render_screen(frame, t, s, e, tilt_dir, pan=None):
    p = ease_io((t - s) / max(0.5, e - s))
    zoom = 1.04 + 0.10 * p
    ry = tilt_dir * (0.12 - 0.08 * p)
    q = quad(W / 2 + tilt_dir * 20 * (1 - p), H / 2, W * zoom, H * zoom, ry, 0.05, tilt_dir * 0.01)
    if pan:   # text shots: camera leans in on the headline
        q = quad(W / 2 + pan[0], H / 2 + pan[1], W * (1.24 + 0.08 * p), H * (1.24 + 0.08 * p), tilt_dir * (0.06 - 0.04 * p), 0.03, 0)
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
icon = icf[:, 150:150 + 1080]
icon = cv2.resize(icon, (600, 600), interpolation=cv2.INTER_AREA)
def grab(n):
    cap.set(cv2.CAP_PROP_POS_FRAMES, n)
    return cap.read()[1]
# the source has an orange flash at 21.7-22.2 s: hold clean frames over it
HOLD = {**{k: grab(650) for k in range(651, 660)}, **{k: grab(668) for k in range(660, 668)}}
news["tpl"] = cv2.cvtColor(grab(1590), cv2.COLOR_BGR2GRAY)[360:540, 230:1340]
cap.set(cv2.CAP_PROP_POS_FRAMES, round(START * FPS))

ff = subprocess.Popen(["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{W}x{H}", "-r", str(FPS),
                       "-i", "-", "-c:v", "libx264", "-preset", "medium", "-crf", "17", "-pix_fmt", "yuv420p", OUT_VIDEO],
                      stdin=subprocess.PIPE)
n = int(round(START * FPS))
while True:
    ok, frame = cap.read()
    if not ok:
        break
    t = n / FPS
    frame = HOLD.get(n, frame)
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
        pan = None
        if s == 16.87:
            frame, pan = tmz_highlight(frame, t), (165, 60)
        elif s == 49.80:
            frame, pan = news_highlight(frame, t), (165, 90)
        out = render_screen(frame, t, s, e, 1 if i % 4 == 0 else -1, pan)
        if s == 16.87:
            draw_label(out, "SOURCE/TMZ")
    elif kind == "face":
        out = render_face(frame, t, s, e)
    else:
        c = np.zeros((H, W, 3), np.float32)
        draw_title(c, t, s, icon)
        out = lens(np.clip(c, 0, 255).astype(np.uint8))
    out = np.clip(out, 0, 255).astype(np.float32)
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
