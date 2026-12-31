# -*- coding: utf-8 -*-
"""书页动起来：只挪原画自己的像素，不生成新画面。一页（一个镜头）一份 JSON 配置，字段说明见 references/config.md"""
import cv2, numpy as np, math, json, subprocess, shutil, sys
from pathlib import Path
from functools import lru_cache
cv2.setNumThreads(2)
sin, cos, PI2 = math.sin, math.cos, 2 * math.pi


class Bad(Exception):
    """配置写错了：把话说清楚，让人知道改哪"""


# ---------- 小工具 ----------
def clamp(u, a=0., b=1.): return min(b, max(a, u))
def ease(u): u = clamp(u); return u * u * (3 - 2 * u)
def P2(p): return np.array(p, float).reshape(-1, 2)
def T3(x, y): return np.array([[1, 0, x], [0, 1, y], [0, 0, 1.]])


def aff(piv, v):
    """绕支点的变换矩阵。v=(dx,dy,角度,横向放大,纵向放大)；角度正数＝顺时针"""
    dx, dy, r, sx, sy = v; c, q = cos(math.radians(r)), sin(math.radians(r))
    return T3(piv[0] + dx, piv[1] + dy) @ np.array([[c * sx, -q * sy, 0], [q * sx, c * sy, 0], [0, 0, 1.]]) @ T3(-piv[0], -piv[1])


def at(M, p): v = M @ np.array([p[0], p[1], 1.]); return v[:2] / v[2]


def polymask(shape, poly, feather=0.):
    m = np.zeros(shape[:2], np.uint8); cv2.fillPoly(m, [np.rint(P2(poly) * 16).astype(np.int32)], 255, cv2.LINE_AA, 4)
    return cv2.GaussianBlur(m, (0, 0), feather) if feather else m


def imread(p, flag=cv2.IMREAD_COLOR):
    p = Path(p)
    if not p.is_file(): raise Bad(f'找不到图片：{p}')
    im = cv2.imdecode(np.fromfile(str(p), np.uint8), flag)
    if im is None: raise Bad(f'这张图打不开：{p}')
    return im


def imwrite(p, im, q=92):
    p = Path(p); p.parent.mkdir(parents=True, exist_ok=True); ext = p.suffix or '.jpg'
    cv2.imencode(ext, im, [cv2.IMWRITE_JPEG_QUALITY, q] if ext.lower() in ('.jpg', '.jpeg') else [])[1].tofile(str(p)); return p


def fill(im, m):
    """把挖掉的地方补成周围的底色：先从大到小把颜色渗进来，靠边一圈再用纹理修补，免得拉花"""
    if not (m > 0).any(): return im.copy()
    k = (m == 0).astype(np.float32); P = [(im.astype(np.float32) * k[..., None], k)]
    while min(P[-1][1].shape) > 8: q, w = P[-1]; P.append((cv2.pyrDown(q), cv2.pyrDown(w)))
    o = P[-1][0] / np.maximum(P[-1][1], 1e-4)[..., None]
    for q, w in P[-2::-1]:
        u = cv2.resize(o, (w.shape[1], w.shape[0]), interpolation=cv2.INTER_LINEAR); c = np.clip(w, 0, 1)[..., None]; o = q / np.maximum(w, 1e-4)[..., None] * c + u * (1 - c)
    out = np.clip(np.where(m[..., None] > 0, o, im), 0, 255).astype(np.uint8); ys, xs = np.where(m > 0)
    y0, y1, x0, x1 = max(0, ys.min() - 30), ys.max() + 30, max(0, xs.min() - 30), xs.max() + 30; mm = m[y0:y1, x0:x1]
    r = cv2.inpaint(im[y0:y1, x0:x1], mm, 5, cv2.INPAINT_TELEA); d = cv2.distanceTransform((mm > 0).astype(np.uint8), cv2.DIST_L2, 5); w = np.clip(1 - (d - 22) / 22, 0, 1)[..., None]
    q = out[y0:y1, x0:x1]; q[:] = np.where(mm[..., None] > 0, r * w + q * (1 - w), q).astype(np.uint8); return out


def crumbs(im, hole):
    """抠完人，边上常漏几个小墨点，补底时会被抹成灰渍。小墨点一起补掉；连着背景的长线留着，但不拿它的黑色去补"""
    if not (hole > 0).any(): return hole, hole
    el = lambda v: cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * int(v) + 1,) * 2)
    r = int(max(9, im.shape[1] / 140)); ys, xs = np.where(hole > 0); g = 6 * r; y0, y1, x0, x1 = max(0, ys.min() - g), ys.max() + g, max(0, xs.min() - g), xs.max() + g; h = (hole[y0:y1, x0:x1] > 0).astype(np.uint8)
    gy = cv2.GaussianBlur(cv2.cvtColor(im[y0:y1, x0:x1], cv2.COLOR_BGR2GRAY), (0, 0), .8).astype(np.float32); gy[h > 0] = 0; pap = cv2.GaussianBlur(cv2.dilate(gy, el(2 * r)), (0, 0), r / 2); dk = ((gy < pap * .84) & (h == 0)).astype(np.uint8)
    n, lab, st, _ = cv2.connectedComponentsWithStats(dk, connectivity=8); hit = np.unique(lab[(cv2.dilate(h, el(3)) > 0) & (h == 0)]); small = [i for i in hit if i and st[i, 4] < .6 * r * r and max(st[i, 2], st[i, 3]) < 2.2 * r]
    a = hole.copy(); b = a[y0:y1, x0:x1]; b[cv2.dilate(np.isin(lab, small).astype(np.uint8), el(2)) > 0] = 255; e = a.copy(); sf = ((gy < cv2.dilate(gy, el(r * .45)) * .93) & (h == 0)).astype(np.uint8); e[y0:y1, x0:x1][(cv2.dilate(sf, el(1)) > 0) & (cv2.dilate(b, el(r)) > 0)] = 255; return a, e


def refine(im, poly, plus=(), minus=(), slack=None, way='线稿', tol=26):
    """粗多边形 → 贴着轮廓的遮罩。
    线稿：从多边形外面往里“灌水”，颜色像底纸又不是墨线的地方都算背景，遇到墨线停下。白衣服画在白纸上也行，前提是有轮廓线
    颜色：GrabCut，给没有轮廓线、但和背景颜色不一样的画用"""
    H, W = im.shape[:2]; k = polymask(im.shape, poly); k = np.where(k < 128, 0, 255).astype(np.uint8)
    if not k.any(): raise Bad('抠图的多边形在画面外面')
    b = int(slack or max(8, math.sqrt((k > 0).sum()) * .03)); el = lambda n: cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * int(n) + 1, 2 * int(n) + 1)); g = b * 3 + 40; ys, xs = np.where(k > 0)
    y0, y1, x0, x1 = max(0, ys.min() - g), min(H, ys.max() + g), max(0, xs.min() - g), min(W, xs.max() + g); I, K = im[y0:y1, x0:x1], k[y0:y1, x0:x1]; O, N = cv2.dilate(K, el(b)), cv2.erode(K, el(b * 2.2)); r = max(3, round(b * .3))
    if way == '颜色':
        s = min(1., 900 / max(K.shape)); sz = (max(8, round(K.shape[1] * s)), max(8, round(K.shape[0] * s))); q = [cv2.resize(v, sz, interpolation=cv2.INTER_NEAREST) for v in (K, N, O)]; gc = np.where(q[2] == 0, cv2.GC_BGD, np.where(q[1] > 0, cv2.GC_FGD, np.where(q[0] > 0, cv2.GC_PR_FGD, cv2.GC_PR_BGD))).astype(np.uint8)
        cv2.grabCut(cv2.resize(I, sz, interpolation=cv2.INTER_AREA), gc, None, np.zeros((1, 65)), np.zeros((1, 65)), 4, cv2.GC_INIT_WITH_MASK); m = (cv2.resize(((gc == cv2.GC_FGD) | (gc == cv2.GC_PR_FGD)).astype(np.uint8) * 255, (K.shape[1], K.shape[0]), interpolation=cv2.INTER_CUBIC) > 127).astype(np.uint8)
    elif way == '线稿':
        B = fill(I, O).astype(np.float32); J = cv2.GaussianBlur(I, (0, 0), 1.).astype(np.float32); gy = J.mean(2); lo = np.minimum(cv2.GaussianBlur(gy, (0, 0), b), B.mean(2)); ring = J[(cv2.dilate(O, el(b * 2)) > 0) & (O == 0)]; near = np.abs(J - B).max(2)
        if len(ring) > 50:
            ring = ring[np.random.default_rng(0).integers(0, len(ring), 4000)]; _, lb, pal = cv2.kmeans(ring.astype(np.float32), 5, None, (3, 20, 1.), 2, cv2.KMEANS_PP_CENTERS)
            for i, p in enumerate(pal):
                if (lb == i).mean() > .06: near = np.minimum(near, np.abs(J - p).max(2))
        wet = ((near < tol) & (gy > lo * .80) & (N == 0)) | (O == 0); wet = cv2.erode(wet.astype(np.uint8), np.ones((3, 3), np.uint8)); n, l = cv2.connectedComponents(np.pad(wet, 1, constant_values=1)); f = (l == l[0, 0])[1:-1, 1:-1].astype(np.uint8); m = ((O > 0) & (cv2.dilate(f, np.ones((3, 3), np.uint8)) == 0)).astype(np.uint8)
    else: raise Bad(f'抠的做法只有“线稿”和“颜色”，没有“{way}”')
    op = cv2.morphologyEx(m, cv2.MORPH_OPEN, el(r)); m = m & cv2.dilate(op, el(max(2, r * .7)))      # 背景里碰到人的横线、草叶这类细枝剪掉
    n, l, st, _ = cv2.connectedComponentsWithStats(m)
    if n > 2: big = st[1:, 4].max(); m = np.isin(l, [j for j in range(1, n) if st[j, 4] > big * .02]).astype(np.uint8)
    if way == '颜色': h = np.zeros_like(m); c, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE); cv2.drawContours(h, c, -1, 1, -1); m = h
    o = np.zeros((H, W), np.uint8); o[y0:y1, x0:x1] = m * 255
    for p in plus: o = np.maximum(o, polymask(im.shape, p))
    o = cv2.GaussianBlur(o, (0, 0), .9)
    for p in minus: o = np.minimum(o, 255 - polymask(im.shape, p, .8))
    return o


# ---------- 声音 ----------
@lru_cache(None)
def pcm(path, sr=48000):
    if not Path(path).is_file(): raise Bad(f'找不到声音：{path}')
    r = subprocess.run(['ffmpeg', '-v', 'error', '-i', str(path), '-ac', '1', '-ar', str(sr), '-f', 'f32le', '-'], capture_output=True)
    if r.returncode: raise Bad(f'这段声音读不了：{path}\n{r.stderr.decode()[:300]}')
    return np.frombuffer(r.stdout, np.float32)


@lru_cache(None)
def loud(path, fps):
    """每一帧的音量 0–1：嘴按它张"""
    x = pcm(path); k = 48000 // fps; n = max(1, len(x) // k); e = np.sqrt(np.mean(np.resize(x[:n * k], (n, k)) ** 2, axis=1)) if len(x) >= k else np.zeros(1)
    e = e / max(1e-6, np.percentile(e, 96)); return np.clip(np.convolve(np.r_[0, e, 0], [.25, .5, .25], 'same')[1:-1], 0, 1.1)


# ---------- 一个角色 ----------
class Fig:
    """mask=None：原地动（不抠，只轻轻推像素，幅度要小）；有 mask：抠成单独一层，底下已补好，可以大动、可以跳出纸面"""

    def __init__(s, name, page, mask, c, root):
        s.name, s.cut, s.c = name, mask is not None, c; H, W = page.shape[:2]; pts = []; s.soft, s.rig = {}, {}
        parts = dict(c.get('部位', {})); mo = c.get('嘴')
        if mo and mo.get('做法', '下巴') == '下巴': parts['下巴'] = {'多边形': mo['范围'], '支点': mo['支点'], '羽化': mo.get('羽化')}
        eyes = [(P2([e['心']])[0], e['半径']) for e in c.get('眼睛', [])]; pts += [p for v, r in eyes for p in ((v - r).tolist(), (v + r).tolist())]
        if s.cut: ys, xs = np.where(mask > 8); pts += [[xs.min(), ys.min()], [xs.max(), ys.max()]]
        for n, p in parts.items():
            q = P2(p['多边形']); pts += q.tolist()
            if p.get('单层'): v = P2([p['支点']])[0]; R = np.linalg.norm(q - v, axis=1).max(); pts += [(v - R).tolist(), (v + R).tolist()]
        a = P2(pts); pad = int(c.get('留边', max(40, .06 * max(np.ptp(a[:, 0]), np.ptp(a[:, 1]))))); s.x0, s.y0 = np.floor(a.min(0)).astype(int) - pad; x1, y1 = np.ceil(a.max(0)).astype(int) + pad
        if not s.cut: s.x0, s.y0, x1, y1 = max(0, s.x0), max(0, s.y0), min(W, x1), min(H, y1)
        s.w, s.h = int(x1 - s.x0), int(y1 - s.y0); s.off = np.array([s.x0, s.y0], float); s.feet = P2([c['脚下']])[0] if '脚下' in c else np.array([a[:, 0].mean(), a[:, 1].max()])
        im = s.crop(page)
        if s.cut: al = s.crop(mask)
        else:
            al = np.zeros((s.h, s.w), np.uint8); g = max(6, int(.02 * max(s.w, s.h)))
            for n, p in parts.items(): al = np.maximum(al, polymask((s.h, s.w), P2(p['多边形']) - s.off))
            for v, r in eyes: cv2.ellipse(al, tuple(int(k) for k in v - s.off), (int(r[0] * 1.5), int(r[1] * 1.5)), 0, 0, 360, 255, -1)
            al = cv2.dilate(al, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (4 * g + 1, 4 * g + 1))); al = cv2.GaussianBlur(al, (0, 0), g * .6)
        s.alpha0 = al
        s.im0, s.al0, s.ph, s.variants = im, al, page.shape[1] / 250, {}
        s.bend = {}
        for n, p in parts.items():      # 单层部位：从身子上剪下来，单独转
            if not p.get('单层'): continue
            pl = P2(p['多边形']) - s.off; m = refine(im, pl, slack=p.get('松紧', max(8, page.shape[1] // 150))) if p.get('精抠', True) else cv2.GaussianBlur(polymask((s.h, s.w), pl), (0, 0), 1.); m = np.minimum(m, al); ff = m.astype(np.float32)[..., None] / 255
            s.rig[n] = dict(L=np.dstack([im.astype(np.float32) * ff, ff * 255]).astype(np.float32), piv=P2([p['支点']])[0] - s.off, z=int(p.get('层', 1)), up=p.get('挂在'), m=m, p=p)
        for n, p in parts.items():
            if p.get('单层'): continue
            pl = P2(p['多边形']) - s.off; area = max(1., cv2.contourArea(pl.astype(np.float32))); fe = float(p.get('羽化') or max(3., .055 * math.sqrt(area))); m = polymask((s.h, s.w), pl, fe).astype(np.float32) / 255
            ys, xs = np.where(m > .004)
            if not len(ys): raise Bad(f'“{name}”的部位“{n}”画在画面外面了')
            b = (ys.min(), ys.max() + 1, xs.min(), xs.max() + 1); s.soft[n] = (m[b[0]:b[1], b[2]:b[3]], b, P2([p['支点']])[0] - s.off, m, p.get('挂在'))
            if p.get('弯'):      # 顺着关节弯：胳膊那一片扇形整个转，两边的扇形让出来，墨线一直连着
                v = P2([p['支点']])[0] - s.off; q = np.vstack([a + (c - a) * np.linspace(0, 1, 24)[:, None] for a, c in zip(pl, np.roll(pl, -1, 0))]) - v; rr = np.linalg.norm(q, axis=1); q = q[rr > .4 * rr.max()]; ct = math.atan2(q[:, 1].sum(), q[:, 0].sum())
                th = np.degrees((np.arctan2(q[:, 1], q[:, 0]) - ct + math.pi) % PI2 - math.pi); lo, hi = float(th.min()), float(th.max()); ma, mb = (p['弯'] if isinstance(p['弯'], list) else [60 if p['弯'] is True else p['弯']] * 2); k = min(1., max(20., 350 - hi + lo) / (ma + mb)); s.bend[n] = (v, ct, lo, hi, ma * k, mb * k, float(rr.max()))
        if mo and mo.get('做法') == '撑开':      # 画里嘴张着：上唇不动，口腔往下撑大，胡子下巴往下让
            m = polymask((s.h, s.w), P2(mo['范围']) - s.off) > 127; xs = np.where(m.any(0))[0]
            if len(xs) < 6: raise Bad(f'“{name}”的嘴：范围太小，沿着张开的口腔边缘描一圈（只描口腔，不描胡子）')
            up = m.argmax(0).astype(np.float32); lw = (m.shape[0] - m[::-1].argmax(0)).astype(np.float32); g = max(1., len(xs) / 24); u = cv2.GaussianBlur(up[xs][None], (0, 0), g)[0]; l = cv2.GaussianBlur(lw[xs][None], (0, 0), g)[0]
            s.jaw = (int(xs[0]), int(xs[-1]) + 1, u, l, float(mo['下巴底']) - s.y0 if '下巴底' in mo else float(l.max() + 1.8 * (l - u).max()))
        s.mouth = mo; s.gy, s.gx = np.mgrid[0:s.h, 0:s.w].astype(np.float32)
        if mo and mo.get('做法') == '贴图': t = imread(root / mo['图片'], cv2.IMREAD_UNCHANGED); s.mimg = t if t.shape[2] == 4 else np.dstack([t, np.full(t.shape[:2], 255, np.uint8)])

    def crop(s, im):
        H, W = im.shape[:2]; l, t, r, b = max(0, -s.x0), max(0, -s.y0), max(0, s.x0 + s.w - W), max(0, s.y0 + s.h - H); q = im[max(0, s.y0):s.y0 + s.h, max(0, s.x0):s.x0 + s.w]
        return cv2.copyMakeBorder(q, t, b, l, r, cv2.BORDER_REPLICATE if im.ndim == 3 else cv2.BORDER_CONSTANT, value=0).copy()

    def basefor(s, moving, shut):
        """moving：这一帧真的在动的单层部位。把它们从身子上剪掉，底下补好；没动的留在原处"""
        k = (moving, shut)
        if k in s.variants: return s.variants[k]
        im, al = s.im0, s.al0; ph = s.ph
        for n in moving:
            p, m = s.rig[n]['p'], s.rig[n]['m']; hole = cv2.dilate((m > 8).astype(np.uint8) * 255, np.ones((int(ph) | 1, int(ph) | 1), np.uint8)); body = p.get('补身体'); jr = p.get('关节', 0)
            if not s.cut: im = fill(im, hole); continue
            keep = np.zeros_like(hole)
            if body:
                bm = polymask((s.h, s.w), P2(body) - s.off); dark = cv2.dilate((im.mean(2) < 95).astype(np.uint8), np.ones((5, 5), np.uint8)); src = np.where((al > 200) & (hole == 0) & (bm > 0) & (dark == 0), 0, 255).astype(np.uint8)
                f2 = fill(im, src) if (src == 0).any() else im; z = cv2.GaussianBlur(np.minimum(hole, bm), (0, 0), .8).astype(np.float32)[..., None] / 255; im = np.clip(im * (1 - z) + f2 * z, 0, 255).astype(np.uint8); keep = bm
            if jr: cv2.circle(keep, tuple(int(v) for v in s.rig[n]['piv']), int(jr), 255, -1, cv2.LINE_AA)
            al = np.where(hole > 0, np.minimum(al, keep), al).astype(np.uint8); lw = float(p.get('线粗', ph))
            if body and lw: rim = np.minimum(al, 255 - cv2.erode(al, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (int(lw) * 2 + 1,) * 2))); q = cv2.GaussianBlur(np.where(hole > 0, rim, 0).astype(np.float32), (0, 0), .7)[..., None] / 255; ink = im[im.mean(2) < 70]; im = np.clip(im * (1 - q) + (np.median(ink, 0) if len(ink) else np.array([40, 32, 34])) * q, 0, 255).astype(np.uint8)
        f = al.astype(np.float32)[..., None] / 255; s.base = np.dstack([im.astype(np.float32) * f, f * 255]).astype(np.float32); s.shut = None; s.lids() if shut else None; s.variants[k] = s.shut if shut and s.shut is not None else s.base; return s.variants[k]

    def lids(s):
        """盖一层眼皮再画一道弯线。眼皮颜色默认取眼睛外面那一圈，也可以自己写“取色”点"""
        E = s.c.get('眼睛', [])
        if not E: return
        q = s.base.copy()
        for e in E:
            x, y = P2([e['心']])[0] - s.off; rx, ry = e['半径']; m = np.zeros((s.h, s.w), np.uint8); cv2.ellipse(m, (int(x), int(y)), (int(rx * 1.12) + 2, int(ry * 1.12) + 2), 0, 0, 360, 255, -1, cv2.LINE_AA)
            a = cv2.GaussianBlur(m, (0, 0), .8).astype(np.float32)[..., None] / 255 * (s.base[..., 3:] / 255); col = s.lidcolor(e, x, y, rx, ry); q[..., :3] = q[..., :3] * (1 - a) + col * a
            ln = np.zeros((s.h, s.w), np.uint8); cv2.ellipse(ln, (int(x), int(y - ry * .2)), (max(2, int(rx * .85)), max(2, int(ry * .55))), 0, 18, 162, 255, max(2, int(round(rx * .2))), cv2.LINE_AA); b = cv2.GaussianBlur(ln, (0, 0), .6).astype(np.float32)[..., None] / 255 * .93; q[..., :3] = q[..., :3] * (1 - b) + np.array(e.get('线色', (40, 32, 34)), np.float32) * b
        s.shut = q

    def lidcolor(s, e, x, y, rx, ry):
        if e.get('取色'): cx, cy = np.rint(P2([e['取色']])[0] - s.off).astype(int); q = s.base[max(0, cy - 4):cy + 5, max(0, cx - 4):cx + 5]
        else: a, b = np.zeros((s.h, s.w), np.uint8), np.zeros((s.h, s.w), np.uint8); cv2.ellipse(a, (int(x), int(y)), (int(rx * 1.9) + 4, int(ry * 1.9) + 4), 0, 0, 360, 1, -1); cv2.ellipse(b, (int(x), int(y)), (int(rx * 1.3) + 2, int(ry * 1.3) + 2), 0, 0, 360, 1, -1); q = s.base[(a > 0) & (b == 0) & (s.base[..., 3] > 200)]
        q = q.reshape(-1, 4); return np.median(q[:, :3], 0) if len(q) else np.array([200, 215, 235.])

    def openmouth(s, L, v):
        """闭着嘴的角色说话：按音量画（或贴）一张张开的嘴"""
        mo = s.mouth; k = clamp(v, 0, 1.15)
        if k < .10: return L
        x, y = P2([mo['心']])[0] - s.off; L = L.copy()
        if mo['做法'] == '贴图':
            t = s.mimg; h, w = t.shape[:2]; hh = max(3, int(h * k)); t = cv2.resize(t, (w, hh), interpolation=cv2.INTER_AREA).astype(np.float32); X, Y = int(x - w / 2), int(y - hh * .35); r = L[Y:Y + hh, X:X + w]; t = t[:r.shape[0], :r.shape[1]]; a = t[..., 3:] / 255 * min(1., k * 3) * r[..., 3:] / 255; r[..., :3] = r[..., :3] * (1 - a) + t[..., :3] * a; return L
        w, h = mo['宽'] / 2 * (1 - .12 * k), mo['高'] / 2 * k; r = float(mo.get('转', 0)); lw = float(mo.get('线粗', max(2., mo['宽'] * .07))); c = (x, y + h * .75); el = lambda d: cv2.ellipse2Poly((int(c[0] * 16), int(c[1] * 16)), (max(1, int((w + d) * 16)), max(1, int((h + d) * 16))), int(r), 0, 360, 6)
        def pf(poly, col, a=1.): m = np.zeros((s.h, s.w), np.uint8); cv2.fillPoly(m, [poly], 255, cv2.LINE_AA, 4); q = m.astype(np.float32)[..., None] / 255 * a * (L[..., 3:] / 255); L[..., :3] = L[..., :3] * (1 - q) + np.array(col, np.float32) * q
        pf(el(lw * .5), mo.get('线色', (40, 32, 34))); pf(el(-lw * .5), mo.get('口色', (52, 44, 118)))
        if k > .45: t = cv2.ellipse2Poly((int(c[0] * 16), int((c[1] + h * .55) * 16)), (max(1, int(w * .55 * 16)), max(1, int(h * .32 * 16))), int(r), 0, 360, 8); pf(t, mo.get('舌色', (112, 104, 214)), .9)
        return L

    def render(s, pose, mouth=0., shut=False):
        """pose={部位:(dx,dy,角度,sx,sy)} → 本地画布上的预乘 RGBA"""
        pose = {n: v for n, v in pose.items() if n and (abs(v[0]) + abs(v[1]) + abs(v[2]) > 1e-3 or abs(v[3] - 1) + abs(v[4] - 1) > 1e-4)}
        pose = {n: v for n, v in pose.items() if n not in s.rig or abs(v[0]) + abs(v[1]) > 1 or abs(v[2]) > .3 or abs(v[3] - 1) + abs(v[4] - 1) > .01}; go = tuple(n for n in s.rig if n in pose or s.rig[n]['up'] in pose); L = s.basefor(go, bool(shut))
        if s.mouth and s.mouth.get('做法') in ('画嘴', '贴图'): L = s.openmouth(L, mouth)
        so = {n: v for n, v in pose.items() if n in s.soft}
        if so or '撑开' in pose:
            dx = np.zeros((s.h, s.w), np.float32); dy = dx.copy()
            for n, (a, b, r, sx, sy) in so.items():
                if n in s.bend: continue
                m, (y0, y1, x0, x1), (px, py), _, _ = s.soft[n]; c, q = cos(math.radians(r)), sin(math.radians(r)); U, V = s.gx[y0:y1, x0:x1] - px - a, s.gy[y0:y1, x0:x1] - py - b
                dx[y0:y1, x0:x1] += m * ((c * U + q * V) / sx + px - s.gx[y0:y1, x0:x1]); dy[y0:y1, x0:x1] += m * ((-q * U + c * V) / sy + py - s.gy[y0:y1, x0:x1])
            X, Y = s.gx + dx, s.gy + dy
            for n in so:
                if n not in s.bend: continue
                (px, py), ct, lo, hi, ma, mb, R = s.bend[n]; r = clamp(so[n][2], -.8 * ma, .8 * mb); U, V = X - px, Y - py; rad = np.hypot(U, V); w = np.clip((1.4 * R - rad) / (.3 * R), 0, 1); an = r * w * w * (3 - 2 * w); th = np.degrees((np.arctan2(V, U) - ct + math.pi) % PI2 - math.pi)
                l, h = lo + an, hi + an; q = np.where(th < l, np.where(th > lo - ma, lo - ma + (th - lo + ma) * ma / (l - lo + ma), th), np.where(th > h, np.where(th < hi + mb, hi + mb - (hi + mb - th) * mb / (hi + mb - h), th), th - an)); q = np.radians(q) + ct
                X, Y = (px + rad * np.cos(q)).astype(np.float32), (py + rad * np.sin(q)).astype(np.float32)
            if '撑开' in pose:
                x0, x1, u, l, bt = s.jaw; q = np.arange(x0, x1); up, lw = (np.interp(X, q, v).astype(np.float32) for v in (u, l)); hh = np.maximum(lw - up, 1.); nl = np.minimum(up + hh * (1 + pose['撑开'][0]), bt - .22 * max(1., bt - float(l.max()))); nl = np.maximum(nl, up + 1); d = max(2., .1 * (x1 - x0))
                yy = np.where(Y <= nl, up + (Y - up) * hh / (nl - up), lw + (Y - nl) * (bt - lw) / np.maximum(1., bt - nl)); w = np.clip((X - x0) / d, 0, 1) * np.clip((x1 - X) / d, 0, 1) * ((Y >= up) & (Y < bt)); Y = (Y + (yy - Y) * w).astype(np.float32); X = np.asarray(X, np.float32)
            L = cv2.remap(L, X, Y, cv2.INTER_CUBIC, borderMode=cv2.BORDER_CONSTANT)
        done = {}
        def mat(n):
            """单层部位的位置：先跟着它所在的软部位走，再绕自己的关节转"""
            if n in done: return done[n]
            R = s.rig[n]; p = R['piv']; M = mat(R['up']) if R['up'] in s.rig else np.eye(3)
            if R['up'] not in s.rig:
                d = np.zeros(2); an = 0.; ix, iy = int(clamp(p[0], 0, s.w - 1)), int(clamp(p[1], 0, s.h - 1))
                for k, v in so.items(): w = float(s.soft[k][3][iy, ix]); d += w * (at(aff(s.soft[k][2], v), p) - p); an += w * v[2]
                M = aff(p, (d[0], d[1], an, 1, 1))
            done[n] = M @ aff(p, pose.get(n, (0, 0, 0, 1, 1))); return done[n]
        if go:
            O = L
            for n in go:
                l = cv2.warpAffine(s.rig[n]['L'], mat(n)[:2], (s.w, s.h), flags=cv2.INTER_CUBIC)
                if s.rig[n]['z'] < 0: O = O + l * (1 - np.clip(O[..., 3:], 0, 255) / 255)
                else: O = l + O * (1 - np.clip(l[..., 3:], 0, 255) / 255)
            L = O
        return np.clip(L, 0, 255)


# ---------- 把一层贴到成片画面上 ----------
def bbox(A, h, w, W, H, pad):
    p = cv2.perspectiveTransform(np.float64([[[0, 0], [w, 0], [w, h], [0, h]]]), A)[0]; x0, y0 = np.floor(p.min(0) - pad).astype(int); x1, y1 = np.ceil(p.max(0) + pad).astype(int); return max(0, x0), max(0, y0), min(W, x1), min(H, y1)


def scale_of(A): return math.sqrt(abs(np.linalg.det(A[:2, :2])) / max(1e-9, abs(A[2, 2]) ** 2))


def put(o, L, A, al=1.):
    H, W = o.shape[:2]; h, w = L.shape[:2]; x0, y0, x1, y1 = bbox(A, h, w, W, H, 3)
    if x1 - x0 < 2 or y1 - y0 < 2: return
    T = T3(-x0, -y0) @ A; q = L; k = scale_of(A)
    while k < .6 and min(q.shape[:2]) > 16: q = cv2.resize(q, (q.shape[1] // 2, q.shape[0] // 2), interpolation=cv2.INTER_AREA); T = T @ np.array([[2, 0, .5], [0, 2, .5], [0, 0, 1.]]); k *= 2
    R = np.clip(cv2.warpPerspective(q, T, (x1 - x0, y1 - y0), flags=cv2.INTER_LINEAR if k < 1.05 else cv2.INTER_CUBIC), 0, 255) * al; r = o[y0:y1, x0:x1]; r[:] = R[..., :3] + r * (1 - R[..., 3:] / 255)


def shadow(o, a, A, k, blur):
    H, W = o.shape[:2]; h, w = a.shape; x0, y0, x1, y1 = bbox(A, h, w, W, H, int(blur * 3) + 12)
    if x1 - x0 < 8 or y1 - y0 < 8: return
    s = .25; n = (max(2, int((x1 - x0) * s)), max(2, int((y1 - y0) * s))); T = np.diag([s, s, 1.]) @ T3(-x0, -y0) @ A; m = cv2.warpPerspective(cv2.resize(a, None, fx=.25, fy=.25, interpolation=cv2.INTER_AREA), T @ np.diag([4., 4., 1.]), n, flags=cv2.INTER_LINEAR)
    m = cv2.resize(cv2.GaussianBlur(m, (0, 0), max(.6, blur * s)), (x1 - x0, y1 - y0), interpolation=cv2.INTER_LINEAR)[..., None] * (k / 255.); r = o[y0:y1, x0:x1]; r *= 1 - m


def paperedge(L, bw, col=(238, 243, 246)):
    """离开纸面以后才加的白纸边"""
    if bw < .5: return L
    n = int(round(bw)); a = L[..., 3]; w = cv2.GaussianBlur(cv2.dilate(a, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * n + 1, 2 * n + 1))), (0, 0), 1.1); k = np.clip(w - a, 0, 255)[..., None] / 255; o = L.copy(); o[..., :3] += np.array(col, np.float32) * k; o[..., 3] = np.maximum(a, w); return np.clip(o, 0, 255)


# ---------- 对白框：白底黑边尖角 ----------
FONTS = [('/System/Library/Fonts/Hiragino Sans GB.ttc', 2), ('/System/Library/Fonts/PingFang.ttc', 0), ('C:/Windows/Fonts/msyhbd.ttc', 0), ('/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc', 0)]


@lru_cache(64)
def font(sz, path=None):
    from PIL import ImageFont
    for p, i in ([(path, 0)] if path else []) + FONTS:
        if Path(p).is_file(): return ImageFont.truetype(p, sz, index=i)
    raise Bad('没找到中文字体，在“对白”里写上“字体”的路径')


def burst(rx, ry, tip, soft):
    ang = np.radians(np.array([-99, -71, -39, -9, 20, 51, 83, 114, 145, 177, 210, 240], float) + 2); ln = np.array([1., .89, 1.02, .93, .97, 1.03, .90, 1.0, .92, 1.03, .95, .89]); tips = np.c_[rx * ln * np.cos(ang), ry * ln * np.sin(ang)]; ta = math.atan2(tip[1] / ry, tip[0] / rx); j = int(np.argmin(abs(np.angle(np.exp(1j * (ang - ta)))))); n = len(tips); out = []; mids = []
    for i in range(n): h = (ang[i] + ang[(i + 1) % n] + (PI2 if i == n - 1 else 0)) / 2; mids.append(np.array([rx * cos(h), ry * sin(h)]) * ((.86 if i % 3 == 0 else .89) if soft else (.72 if i % 3 == 0 else .77)))
    for i in range(n):
        A, C, m = tips[i], tips[(i + 1) % n], mids[i]
        if j in (i, (i + 1) % n):      # 尖角两边走直一点，免得曲线打圈
            t_ = np.asarray(tip, float); (a_, b_) = (t_, C) if i == j else (A, t_); q = m; out += [a_.tolist(), q.tolist()] if i == j else [a_.tolist(), q.tolist()]; continue
        c = 2 * m - (A + C) / 2
        for t in np.linspace(0, 1, 10, endpoint=False): out.append(((1 - t) ** 2 * A + 2 * (1 - t) * t * c + t * t * C).tolist())
    return out


@lru_cache(200)
def balloon(lines, pt, tx, ty, soft, path, lw):
    from PIL import Image, ImageDraw
    S = 2; f = font(pt * S, path); bb = [f.getbbox(v) for v in lines]; tw = max(b[2] - b[0] for b in bb) / S; hh = [(b[3] - b[1]) / S for b in bb]; gap = pt * .28; th = sum(hh) + gap * (len(hh) - 1); bw, bh = tw * 1.32 + pt * 1.5, th * 1.55 + pt * 1.5
    hull = burst(bw / 2, bh / 2, (tx, ty), soft); xx, yy = zip(*hull); l, t, r, b = math.floor(min(xx)) - 8, math.floor(min(yy)) - 8, math.ceil(max(xx)) + 9, math.ceil(max(yy)) + 9
    im = Image.new('RGBA', ((r - l) * S, (b - t) * S)); d = ImageDraw.Draw(im); q = [(round((x - l) * S), round((y - t) * S)) for x, y in hull]; d.polygon(q, fill=(255, 254, 250, 255)); d.line(q + [q[0], q[1]], fill=(39, 32, 30, 255), width=round(lw * S), joint='curve'); y = -t - th / 2
    for s_, k, h in zip(lines, bb, hh): d.text((round((-l - (k[0] + k[2]) / 2 / S) * S), round((y - k[1] / S) * S)), s_, font=f, fill=(32, 27, 26, 255)); y += h + gap
    a = np.array(im.resize((r - l, b - t), Image.Resampling.LANCZOS)).astype(np.float32); a = a[..., [2, 1, 0, 3]]; a[..., :3] *= a[..., 3:] / 255; return a, l, t, bw, bh


def strokes(o, x, y, face, k, seed, s, col):
    """砸到的一瞬间补几笔墨点，三帧就收"""
    g = np.random.default_rng(seed); L = o.copy()
    for i in range(9): an = math.radians(face) + (g.random() - .5) * 2.4; r0 = (26 + 16 * k + g.random() * 26) * s; ln = (14 + g.random() * 26) * (1 - .22 * k) * s; c, q = cos(an), sin(an); cv2.line(L, (int((x + c * r0) * 8), int((y + q * r0) * 8)), (int((x + c * (r0 + ln)) * 8), int((y + q * (r0 + ln)) * 8)), col, max(2, int(round((4 + g.integers(0, 4)) * s))), cv2.LINE_AA, 3)
    a = .86 - .2 * k; return L * a + o * (1 - a)


# ---------- 一个镜头 ----------
TOP = {'说明', '原画', '画幅', '帧率', '时长', '静止', '锐化', '镜头', '角色', '动作', '眨眼', '说话', '跳出', '对白', '墨点', '声音', '补底', '实拍'}
KEYS = {'角色': {'抠', '遮罩图', '脚下', '部位', '嘴', '眼睛', '留边'}, '抠': {'多边形', '加上', '挖掉', '松紧', '做法', '容差'}, '部位': {'多边形', '支点', '羽化', '单层', '层', '挂在', '精抠', '松紧', '补身体', '关节', '线粗', '弯'}, '嘴': {'做法', '下巴底', '张到', '范围', '支点', '羽化', '张开', '放大', '闭到', '心', '宽', '高', '转', '线粗', '线色', '口色', '舌色', '图片'}, '眼睛': {'心', '半径', '取色', '线色'},
        '动作': {'角色', '部位', '样子', '位移', '角度', '放大', '收', '砸', '每秒', '相位', '从', '到', '时刻', '高', '用', '渐入', '表', '过头'}, '说话': {'角色', '声音', '从', '音量', '点头', '静音'}, '跳出': {'角色', '从', '用', '到', '放大', '转', '高', '留下'}, '对白': {'字', '从', '到', '尖', '跟', '框', '字号', '小声', '字体'}, '墨点': {'时刻', '在', '朝', '大小', '色'}, '声音': {'文件', '从', '音量'}, '补底': {'底图', '色块', '线'}, '实拍': {'图片', '四角'}}
KINDS = ('摇', '呼吸', '抖', '点', '砸', '震', '保持', '表', '跳')


def chk(d, kind, where):
    if not isinstance(d, dict): raise Bad(f'{where} 应该是一组花括号')
    x = set(d) - (TOP if kind == '顶层' else KEYS[kind])
    if x: raise Bad(f'{where} 里有不认识的字段：{"、".join(sorted(x))}。能用的是：{"、".join(sorted(TOP if kind == "顶层" else KEYS[kind]))}')


def need(d, keys, where):
    x = [k for k in keys if k not in d]
    if x: raise Bad(f'{where} 少了字段：{"、".join(x)}')


def lst(v): return list(v) if isinstance(v, (list, tuple)) else [v]


class Shot:
    def __init__(s, path):
        path = Path(path).resolve()
        if not path.is_file(): raise Bad(f'找不到配置：{path}')
        try: c = json.loads(path.read_text(encoding='utf-8'))
        except json.JSONDecodeError as e: raise Bad(f'配置不是合法的 JSON：第 {e.lineno} 行第 {e.colno} 个字附近（{e.msg}）')
        s.c, s.root, s.cfg = c, path.parent, path; chk(c, '顶层', '配置'); need(c, ('原画', '时长', '镜头', '角色'), '配置'); s.W, s.H = c.get('画幅', [1080, 1920]); s.fps = int(c.get('帧率', 30)); s.u = min(s.W, s.H) / 1080; s.dur = float(c['时长']); s.N = round(s.dur * s.fps); s.t0 = float(c.get('静止', .4)); s.warn = []
        s.page = imread(s.root / c['原画']); PH, PW = s.page.shape[:2]; s.PW, s.PH = PW, PH; e = max(4, PW // 200); rim = np.concatenate([s.page[:e].reshape(-1, 3), s.page[-e:].reshape(-1, 3), s.page[:, :e].reshape(-1, 3), s.page[:, -e:].reshape(-1, 3)]); s.paper = np.median(rim, 0)
        s.masks = {}
        for n, f in c['角色'].items():
            chk(f, '角色', f'角色“{n}”')
            if '抠' in f: chk(f['抠'], '抠', f'角色“{n}”的“抠”'); s.masks[n] = s.cutmask(n, f)
            elif '遮罩图' in f:
                m = imread(s.root / f['遮罩图'], cv2.IMREAD_UNCHANGED); m = m[..., -1] if m.ndim == 3 else m
                if m.shape != (PH, PW): raise Bad(f'角色“{n}”的遮罩图要和原画一样大（{PW}×{PH}），现在是 {m.shape[1]}×{m.shape[0]}')
                s.masks[n] = m
            else: s.masks[n] = None
            for k, p in f.get('部位', {}).items():
                chk(p, '部位', f'“{n}”的部位“{k}”'); need(p, ('多边形', '支点'), f'“{n}”的部位“{k}”')
                if p.get('挂在') and (p['挂在'] not in f['部位'] or not f['部位'][p['挂在']].get('单层')): raise Bad(f'“{n}”的部位“{k}”挂在“{p["挂在"]}”上，但那个部位没有写成“单层”')
            for q in f.get('眼睛', []): chk(q, '眼睛', f'“{n}”的眼睛'); need(q, ('心', '半径'), f'“{n}”的眼睛')
            if '嘴' in f:
                mo = f['嘴']; chk(mo, '嘴', f'“{n}”的嘴'); k = mo.setdefault('做法', '下巴')
                if k not in ('撑开', '下巴', '画嘴', '贴图'): raise Bad(f'“{n}”的嘴：做法只能是 撑开、下巴、画嘴、贴图')
                need(mo, {'撑开': ('范围',), '下巴': ('范围', '支点'), '画嘴': ('心', '宽', '高'), '贴图': ('心', '图片')}[k], f'“{n}”的嘴（{k}）')
            if s.masks[n] is None and not (f.get('部位') or f.get('嘴') or f.get('眼睛')): raise Bad(f'角色“{n}”既没有“抠”也没有“部位”，没东西可动')
        s.bg = s.background(); s.figs = {n: Fig(n, s.bg if s.masks[n] is None else s.page, s.masks[n], f, s.root) for n, f in c['角色'].items()}
        for a in c.get('动作', []): s.chkact(a)
        s.talk = c.get('说话', []); s.jump = {}
        for d in s.talk:
            chk(d, '说话', '说话'); need(d, ('角色', '声音', '从'), '说话'); s.who(d['角色'], '说话'); loud(str(s.root / d['声音']), s.fps)
            if '嘴' not in c['角色'][d['角色']]: s.warn.append(f'“{d["角色"]}”会说话，但没写“嘴”，嘴不会动')
        for d in c.get('跳出', []):
            chk(d, '跳出', '跳出'); need(d, ('角色', '从', '到'), '跳出'); s.who(d['角色'], '跳出')
            if s.masks[d['角色']] is None: raise Bad(f'“{d["角色"]}”要跳出纸面，得先写“抠”，把整个人抠下来')
            s.jump.setdefault(d['角色'], []).append(d)
        for v in s.jump.values(): v.sort(key=lambda d: d['从'])
        for n in c.get('眨眼', {}): s.who(n, '眨眼')
        for d in c.get('对白', []): chk(d, '对白', '对白'); need(d, ('字', '从', '到', '尖', '框'), '对白')
        for d in c.get('墨点', []): chk(d, '墨点', '墨点'); need(d, ('时刻', '在'), '墨点')
        for d in c.get('声音', []): chk(d, '声音', '声音'); need(d, ('文件', '从'), '声音'); pcm(str(s.root / d['文件']))
        s.cams = [list(map(float, k)) for k in c['镜头']]
        if any(len(k) not in (4, 5) for k in s.cams): raise Bad('镜头的每一项是 [秒, 中心x, 中心y, 画面宽]，可以再加一个歪几度')
        s.P = np.eye(3); s.photo = None
        if '实拍' in c:
            d = c['实拍']; chk(d, '实拍', '实拍'); s.photo = imread(s.root / d['图片']); s.P = cv2.getPerspectiveTransform(np.float32([[0, 0], [PW, 0], [PW, PH], [0, PH]]), np.float32(d['四角']))
            al = np.zeros((PH, PW), np.uint8); e = max(3, PW // 400); al[e:-e, e:-e] = 255; s.edge = cv2.GaussianBlur(al, (0, 0), e * .6)
        s.holes = {n: s.silhouette(s.masks[n]) for n, v in s.jump.items() if any(d.get('留下', '剪影') == '剪影' for d in v)}

    def who(s, n, w):
        if n not in s.c['角色']: raise Bad(f'{w} 里写的角色“{n}”不存在。现有：{"、".join(s.c["角色"])}')

    def chkact(s, a):
        chk(a, '动作', '动作'); need(a, ('角色', '样子'), '动作'); k = a['样子']
        if k not in KINDS: raise Bad(f'动作的样子“{k}”不认识。能用：{"、".join(KINDS)}')
        if a['角色'] == '镜头': return
        s.who(a['角色'], '动作'); p = a.get('部位')
        if p and p not in s.figs[a['角色']].soft and p not in s.figs[a['角色']].rig: raise Bad(f'“{a["角色"]}”没有部位“{p}”。现有：{"、".join(s.c["角色"][a["角色"]].get("部位", {}))}')
        if not p and s.masks[a['角色']] is None: raise Bad(f'“{a["角色"]}”没有抠下来，不能整个动。要么写“抠”，要么把动作写到某个部位上')
        if k in ('点', '砸', '震', '跳') and '时刻' not in a: raise Bad(f'动作“{k}”要写“时刻”（第几秒，可以写好几个）')
        if k == '砸' and not ('收' in a and '砸' in a): raise Bad('动作“砸”要写“收”（往回收）和“砸”（砸出去）两组幅度')
        if k == '表' and '表' not in a: raise Bad('动作“表”要写“表”：[[秒,dx,dy,角度,横向放大,纵向放大],…]')

    def cutmask(s, n, f):
        """抠图慢一点，按多边形存起来，改别的配置不用重抠"""
        import hashlib
        d = f['抠']; need(d, ('多边形',), f'角色“{n}”的“抠”'); key = hashlib.md5((json.dumps(d, ensure_ascii=False, sort_keys=True) + str(s.page.shape) + str(int(s.page[::97, ::97].sum())) + 'v3').encode()).hexdigest()[:10]; p = s.root / '中间' / f'抠_{n}_{key}.png'
        if p.is_file(): return imread(p, cv2.IMREAD_GRAYSCALE)
        m = refine(s.page, d['多边形'], d.get('加上', ()), d.get('挖掉', ()), d.get('松紧'), d.get('做法', '线稿'), d.get('容差', 26)); imwrite(p, m); return m

    def background(s):
        """把抠下来的角色挖掉、补好底"""
        c = s.c.get('补底', {}); chk(c, '补底', '补底'); ms = [m for m in s.masks.values() if m is not None]
        if not ms: return s.page
        al = np.max(ms, axis=0); g = max(5, s.PW // 260) | 1; hole = cv2.dilate((al > 8).astype(np.uint8) * 255, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (g, g)))
        if '底图' in c:
            b = imread(s.root / c['底图'])
            if b.shape != s.page.shape: raise Bad('补底的底图要和原画一样大')
            w = cv2.GaussianBlur(hole, (0, 0), 1.).astype(np.float32)[..., None] / 255; return np.clip(s.page * (1 - w) + b * w, 0, 255).astype(np.uint8)
        h0 = hole; hole, src = crumbs(s.page, hole); s.crumb = ((hole > 0) & (h0 == 0)).astype(np.uint8); o = fill(s.page, src); o = np.where(hole[..., None] > 0, o, s.page).astype(np.float32); h = hole.astype(np.float32)[..., None] / 255
        for d in c.get('色块', []): x, y = d['取色']; m = polymask(s.page.shape, d['多边形'], 1.2).astype(np.float32)[..., None] / 255 * h; o = o * (1 - m) + np.median(s.page[y - 6:y + 7, x - 6:x + 7].reshape(-1, 3), 0) * m
        r = np.random.default_rng(8)
        for d in c.get('线', []):      # 本来被角色挡住的墨线，接上
            m = np.zeros(s.page.shape[:2], np.uint8); q = P2(d['点']); q = q + r.normal(0, .6, q.shape); cv2.polylines(m, [np.rint(q * 16).astype(np.int32)], False, 255, int(d.get('粗', 4)), cv2.LINE_AA, 4); m = cv2.GaussianBlur(m, (0, 0), .7).astype(np.float32)[..., None] / 255 * h * .92; o = o * (1 - m) + np.array(d.get('色', (42, 34, 34)), np.float32) * m
        return np.clip(o, 0, 255).astype(np.uint8)

    def silhouette(s, m):
        """人跳走以后，纸上留个剪下来的洞"""
        e = max(3, s.PW // 380); a = m.astype(np.float32) / 255; inn = cv2.GaussianBlur(cv2.warpAffine(1 - a, np.float32([[1, 0, e * 1.6], [0, 1, e * 2.2]]), (s.PW, s.PH), borderValue=1.), (0, 0), e * 1.5); col = s.paper[None, None] * (.86 - .34 * np.clip(inn, 0, 1))[..., None]; ys, xs = np.where(m > 4); b = (ys.min(), ys.max() + 1, xs.min(), xs.max() + 1)
        L = np.dstack([col * a[..., None], a * 255]).astype(np.float32); return L[b[0]:b[1], b[2]:b[3]], (b[2], b[0])

    # ---- 动作 ----
    def amp(s, d, k=1.):
        d = d or {}; x = d.get('位移', [0, 0]); z = d.get('放大', 0); z = [z, z] if not isinstance(z, (list, tuple)) else z; return np.array([x[0] * k, x[1] * k, d.get('角度', 0) * k, z[0] * k, z[1] * k], float)

    def act(s, a, t):
        """一条动作在 t 秒贡献多少：(dx,dy,角度,横向放大增量,纵向放大增量)"""
        k = a['样子']; f, e = float(a.get('从', s.t0)), float(a.get('到', s.dur + 9)); f = max(f, s.t0) if k not in ('保持', '表') else f; en = ease((t - f) / .15) * ease((e - t) / .18); hz = float(a.get('每秒', {'摇': 1.2, '呼吸': .4, '抖': 12}.get(k, 1.))); ph = float(a.get('相位', 0)) * PI2; T = lst(a.get('时刻', []))
        if k == '摇': return s.amp(a, en * sin(PI2 * hz * (t - f) + ph))
        if k == '呼吸': return s.amp(a, en * (.5 - .5 * cos(PI2 * hz * (t - f) + ph)))
        if k == '抖': v = sum(math.exp(-(t - h) / .16) for h in T if t >= h) if T else en; return s.amp(a, v * sin(PI2 * hz * t + ph))
        if k == '点': return s.amp(a, max([0.] + [(t - h) / .08 if t - h < .08 else math.exp(-(t - h - .08) / .16) for h in T if t >= h]))
        if k == '震': return s.amp(a, sum(math.exp(-(t - h) / .13) * cos(PI2 * (t - h) / .09) for h in T if 0 <= t - h < 1.2))
        if k == '保持': r = float(a.get('渐入', .25)); return s.amp(a, ease((t - f) / r) * ease((e - t) / r))
        if k == '砸':
            v = 0.
            for h in T:
                u = t - h
                if -.34 <= u < -.06: v = -ease((u + .34) / .28)
                elif -.06 <= u < 0: v = -1 + 2.2 * (u + .06) / .06
                elif 0 <= u < .5: v = 1.2 * math.exp(-u / .06) - .2 * math.exp(-u / .3)
            return s.amp(a['收'], max(0, -v)) + s.amp(a['砸'], max(0, v))
        if k == '表':
            K = [list(q) + [0, 0, 0, 1, 1][len(q) - 1:] for q in a['表']]
            if t <= K[0][0]: q = K[0][1:]
            else:
                q = K[-1][1:]
                for A, B in zip(K, K[1:]):
                    if A[0] <= t < B[0]: u = (t - A[0]) / (B[0] - A[0]); u = 1 + 2.7 * (u - 1) ** 3 + 1.7 * (u - 1) ** 2 if a.get('过头') else ease(u); q = [x + (y - x) * u for x, y in zip(A[1:], B[1:])]; break
            return np.array([q[0], q[1], q[2], q[3] - 1, q[4] - 1], float)
        if k == '跳':
            v = np.zeros(5); d = float(a.get('用', .42)); hi = float(a.get('高', 60))
            for h in T:
                u = (t - h) / d
                if -.16 / d <= u < 0: v[4] -= .09 * sin(math.pi / 2 * (1 + u * d / .16)); v[3] += .05 * (1 + u * d / .16)
                elif 0 <= u < 1: v[1] -= hi * 4 * u * (1 - u); v[4] += .05 * sin(math.pi * u); v += s.amp(a, sin(math.pi * u)) * [1, 1, 1, 0, 0]
                elif 1 <= u < 2.5: q = math.exp(-(u - 1) * d / .08) * cos((u - 1) * d * 30); v[4] -= .09 * q; v[3] += .05 * q
            return v

    def pose(s, n, t):
        P = {}; f = s.figs[n]
        for a in s.c.get('动作', []):
            if a['角色'] == n: P[a.get('部位')] = P.get(a.get('部位'), np.zeros(5)) + s.act(a, t)
        m = 0.; c = s.c['角色'][n]; mo = c.get('嘴')
        for d in s.talk:
            if d['角色'] != n: continue
            e = loud(str(s.root / d['声音']), s.fps); i = int(round((t - d['从']) * s.fps)); v = float(e[i]) if 0 <= i < len(e) else 0.; m = max(m, v); nod = float(d.get('点头', 1))
            if '头' in c.get('部位', {}) and v and nod: h = np.ptp(P2(c['部位']['头']['多边形'])[:, 1]); P['头'] = P.get('头', np.zeros(5)) + np.array([0, -.012 * h * v, 2.2 * v, 0, 0]) * nod
        if mo and mo['做法'] == '下巴': h = np.ptp(P2(mo['范围'])[:, 1]); lo = float(mo.get('闭到', 1.)) if t >= s.t0 else 1.; P['下巴'] = P.get('下巴', np.zeros(5)) + np.array([0, float(mo.get('张开', .10 * h)) * m, 0, 0, (lo - 1) * (1 - min(1, m * 1.6)) + float(mo.get('放大', .35)) * m])
        if mo and mo['做法'] == '撑开' and t >= s.t0: k = 1 + (float(mo.get('闭到', .35)) - 1) * ease((t - s.t0) / .2); P['撑开'] = np.array([k + (float(mo.get('张到', 2.6)) - k) * min(1., m) - 1, 0, 0, 0, 0])
        shut = any(0 <= t - b < 3.2 / s.fps for b in s.c.get('眨眼', {}).get(n, [])); return {k: (v[0], v[1], v[2], 1 + v[3], 1 + v[4]) for k, v in P.items()}, m, shut

    def place(s, n, t, whole):
        """整个角色现在在哪：矩阵（页面坐标→页面坐标）、离纸多高、白边多粗"""
        f = s.figs[n]; pos, k, r, z = f.feet.copy(), 1., 0., 0.; sq = 0.; out = 0.
        for d in s.jump.get(n, []):
            a, dur = float(d['从']), float(d.get('用', .5)); home = d['到'] == '原位'; q = f.feet if home else P2([d['到']])[0]; k1, r1, z1 = (1., 0., 0.) if home else (float(d.get('放大', 1.3)), float(d.get('转', 0)), .35); hi = float(d.get('高', .12 * s.PH))
            if t < a: sq -= .10 * sin(math.pi / 2 * clamp((t - a + .2) / .2)) if t > a - .2 else 0.; break
            u = clamp((t - a) / dur); w = ease(u); arc = 4 * u * (1 - u); o0 = out; pos = pos + (q - pos) * w; pos[1] -= hi * arc; kk = k; k = k + (k1 - k) * w; r = r + (r1 - r) * w; z = z + (z1 - z) * w + 1.1 * arc; out = min(1., o0 + u * 5) if not home else (o0 * clamp((1 - u) * 5))
            if u < 1: sq += .06 * sin(math.pi * u); break
            v = t - a - dur; sq -= .10 * math.exp(-v / .09) * cos(v * 28)
        sx, sy = whole[3] * (1 - .55 * sq), whole[4] * (1 + sq); G = T3(pos[0] - f.feet[0], pos[1] - f.feet[1]) @ aff(f.feet, (whole[0] * k, whole[1] * k, whole[2] + r, sx * k, sy * k)); return G, z, out

    def cam(s, t):
        K = s.cams; a = K[0]
        if t <= K[0][0]: q = K[0][1:]
        else:
            q = K[-1][1:]
            for A, B in zip(K, K[1:]):
                if A[0] <= t < B[0]:
                    u = ease((t - A[0]) / (B[0] - A[0])); g = B[3] / A[3]; v = u if abs(g - 1) < .02 else (g ** u - 1) / (g - 1); q = [A[i] + (B[i] - A[i]) * v for i in (1, 2, 3)] + [(A[4] if len(A) > 4 else 0) + ((B[4] if len(B) > 4 else 0) - (A[4] if len(A) > 4 else 0)) * u]; break
        cx, cy, w = q[:3]; tl = q[3] if len(q) > 3 else 0.
        for d in s.c.get('动作', []):
            if d['角色'] == '镜头': v = s.act(d, t); cx += v[0]; cy += v[1]; tl += v[2]
        c = at(s.P, (cx, cy)); k = (np.linalg.norm(at(s.P, (cx + 40, cy)) - at(s.P, (cx - 40, cy))) / 80) * w / s.W; an = math.radians(tl); C = T3(s.W / 2, s.H / 2) @ np.array([[cos(an) / k, -sin(an) / k, 0], [sin(an) / k, cos(an) / k, 0], [0, 0, 1.]]) @ T3(-c[0], -c[1]); return C

    # ---- 画一帧 ----
    def marks_of(s, t):
        """几个代表点在画面上的位置，用来算动得多快"""
        M = s.cam(t) @ s.P; w = s.cams[0][3]; o = [at(M, p) for p in ((s.PW * .3, s.PH * .3), (s.PW * .7, s.PH * .7))]
        for n, f in s.figs.items():
            p, _, _ = s.pose(n, t); G = M @ (s.place(n, t, p.get(None, (0, 0, 0, 1, 1)))[0] if f.cut else np.eye(3)); o += [at(G, f.feet), at(G, (f.x0 + f.w / 2, f.y0 + f.h * .2))]
            for k, r in f.rig.items(): a, b = np.argwhere(r['L'][::8, ::8, 3] > 40).min(0) * 8, np.argwhere(r['L'][::8, ::8, 3] > 40).max(0) * 8; A = aff(r['piv'], p.get(k, (0, 0, 0, 1, 1))); o += [at(G, at(A, q) + f.off) for q in ((a[1], a[0]), (b[1], b[0]))]
        return np.array(o)

    def raw(s, t):
        C = s.cam(t); M = C @ s.P; o = np.empty((s.H, s.W, 3), np.float32); o[:] = s.paper
        if s.photo is not None: s.blit(o, s.photo, C)
        still = t < s.t0 - 1e-6; pg = s.page if still else s.bg; s.blit(o, pg, M, s.edge if s.photo is not None else None)
        if still: return o
        late = []
        for n, f in s.figs.items():
            p, m, shut = s.pose(n, t); L = f.render(p, m, shut); G, z, out = s.place(n, t, p.get(None, (0, 0, 0, 1, 1))) if f.cut else (np.eye(3), 0., 0.); A = M @ G @ T3(f.x0, f.y0)
            if n in s.holes and any(t >= d['从'] for d in s.jump[n]) and out > 0: put(o, s.holes[n][0], M @ T3(*s.holes[n][1]))
            if out > 0: late.append((L, A, z, out))
            else: put(o, L, A)
        for L, A, z, out in late:
            k = scale_of(A); L = paperedge(L, max(2.5, 7 * s.u / max(k, .05)) * out); D = T3((8 + 20 * z) * s.u, (10 + 26 * z) * s.u) @ A; shadow(o, L[..., 3], D, .36 * out, (5 + 9 * min(z, 2.2)) * s.u); put(o, L, A)
        return o

    def blit(s, o, im, M, edge=None):
        """整张纸（不透明）贴上去；只取看得见的那一块"""
        ih, iw = im.shape[:2]; q = cv2.perspectiveTransform(np.float64([[[0, 0], [s.W, 0], [s.W, s.H], [0, s.H]]]), np.linalg.inv(M))[0]; x0, y0 = np.maximum(np.floor(q.min(0)).astype(int) - 6, 0); x1, y1 = np.minimum(np.ceil(q.max(0)).astype(int) + 6, [iw, ih])
        if x1 - x0 < 2 or y1 - y0 < 2: return
        I = im[y0:y1, x0:x1]; E = None if edge is None else edge[y0:y1, x0:x1]; T = M @ T3(x0, y0); k = scale_of(T)
        while k < .6: hw, hh = I.shape[1] // 2, I.shape[0] // 2; I = cv2.resize(I[:hh * 2, :hw * 2], (hw, hh), interpolation=cv2.INTER_AREA); E = None if E is None else cv2.resize(E[:hh * 2, :hw * 2], (hw, hh), interpolation=cv2.INTER_AREA); T = T @ np.array([[2, 0, .5], [0, 2, .5], [0, 0, 1.]]); k *= 2
        fl = cv2.INTER_LINEAR if k < 1.05 else cv2.INTER_CUBIC; R = cv2.warpPerspective(I, T, (s.W, s.H), flags=fl, borderMode=cv2.BORDER_REPLICATE); full = x0 == 0 or y0 == 0 or x1 == iw or y1 == ih or E is not None
        if not full: o[:] = R; return
        a = cv2.warpPerspective(np.full(I.shape[:2], 255, np.uint8) if E is None else E, T, (s.W, s.H), flags=cv2.INTER_LINEAR).astype(np.float32)[..., None] / 255; o[:] = R * a + o * (1 - a)

    def frame(s, i, blur=True):
        t = i / s.fps; n = 1
        if blur and t >= s.t0:
            a, b = s.marks_of(t), s.marks_of(t + .5 / s.fps); D = float(np.linalg.norm(b - a, axis=1).max()) / s.u
            cut = any(A[0] == B[0] and t < A[0] <= t + .5 / s.fps for A, B in zip(s.cams, s.cams[1:])); n = 1 if D < 9 or cut else int(clamp(math.ceil(D / 4), 5, 11))      # 动得快才叠子帧；少于 5 张会看出重影
        o = s.raw(t) if n == 1 else sum(s.raw(t + .5 / s.fps * j / n) for j in range(n)) / n
        M = s.cam(t) @ s.P; kz = s.u
        for j, d in enumerate(s.c.get('墨点', [])):
            for h in lst(d['时刻']):
                k = int(round((t - h) * s.fps))
                if 0 <= k < 3: x, y = at(M, d['在']); o = strokes(o, x, y, d.get('朝', 180), k, 11 + j * 7 + int(h * 10), float(d.get('大小', 1.)) * kz * 1.6, d.get('色', (34, 32, 38)))
        z = float(s.c.get('锐化', .22))
        if z: o = o + (o - cv2.GaussianBlur(o, (0, 0), 1.1)) * z
        for d in s.c.get('对白', []): s.say(o, d, t, M, kz)
        return np.clip(o, 0, 255).astype(np.uint8)

    def tipof(s, d, t, M):
        p = P2([d['尖']])[0]; n = d.get('跟')
        if n: s.who(n, '对白'); f = s.figs[n]; q, _, _ = s.pose(n, t); p = at(s.place(n, t, q.get(None, (0, 0, 0, 1, 1)))[0], p) if f.cut else p
        return at(M, p)

    def say(s, o, d, t, M, kz):
        if not d['从'] <= t < d['到']: return
        tip = s.tipof(d, t, M); pt = int(round(float(d.get('字号', 58)) * kz)); lines = tuple(str(v).rstrip('，。,.') for v in lst(d['字'])); body = tip + P2([d['框']])[0] * kz; pr = balloon(lines, pt, 60, 200, bool(d.get('小声')), d.get('字体'), 6 * kz); bw, bh = pr[3], pr[4]; m = 36 * kz; body = np.array([clamp(body[0], m + bw / 2, s.W - m - bw / 2), clamp(body[1], m + bh / 2, s.H - m - bh / 2)]); r = tip - body
        a, l, u, _, _ = balloon(lines, pt, int(round(r[0] / 4)) * 4, int(round(r[1] / 4)) * 4, bool(d.get('小声')), d.get('字体'), 6 * kz); age = int(round((t - d['从']) * s.fps)); sc = (.80, 1.06, 1.02)[age] if age < 3 else 1.; x, y = tip + (body + [l, u] - tip) * sc; put(o, a, T3(x, y) @ np.diag([sc, sc, 1.]))

    def mix(s, out):
        """人声和音效混成一条"""
        sr = 48000; x = np.zeros(int(s.dur * sr) + 1, np.float32); L = [(str(s.root / d['声音']), d['从'], d.get('音量', 1.)) for d in s.talk if not d.get('静音')] + [(str(s.root / d['文件']), h, d.get('音量', .7)) for d in s.c.get('声音', []) for h in lst(d['从'])]
        if not L: return None
        for f, t, g in L: q = pcm(f); q = q / max(1e-6, np.abs(q).max()) * .85 * g; i = int(t * sr); q = q[max(0, -i):]; i = max(0, i); n = min(len(q), len(x) - i); x[i:i + n] += q[:max(0, n)]
        x /= max(1., np.abs(x).max() / .95); n = int(.12 * sr); x[-n:] *= np.linspace(1, 0, n); import wave
        with wave.open(str(out), 'wb') as w: w.setnchannels(1); w.setsampwidth(2); w.setframerate(sr); w.writeframes((x * 32767).astype('<i2').tobytes())
        return out
