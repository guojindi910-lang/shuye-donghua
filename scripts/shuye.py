# -*- coding: utf-8 -*-
"""书页动起来的命令行。先跑：sh run.sh 帮助"""
import sys, math, subprocess as sp, shutil, time
from pathlib import Path
import cv2, numpy as np
from engine import *

HELP = '''命令（都用 sh run.sh 开头）：
  示例 目录                         生成一页自己画的示例和配置，能直接试跑
  原画 书.pdf                       列出每页内嵌的图，出一张总览 书_总览.jpg
  原画 书.pdf 页码 输出.png [左|右]  取出内嵌原图（最清楚，通常不带字）；左/右＝跨页只要半边
  展平 照片.jpg 输出.png x1 y1 x2 y2 x3 y3 x4 y4   实拍书页拉正（四角顺序：左上 右上 右下 左下）
  格子 图.png 输出.jpg [--框 x0 y0 x1 y1] [--格 100]  画上坐标格子，照着量
  查配置 配置.json [输出.jpg]       查错，并把抠图、部位、支点、镜头框画在原画上
  试图 配置.json 输出.jpg 秒 秒 …   几个时间点拼一张；写 --每 0.2 就按间隔取
  大图 配置.json 输出.jpg 秒 [--框 x0 y0 x1 y1]     单帧原尺寸，放大看手、嘴、边
  出片 配置.json 输出.mp4 [--快]    出成片；--快＝半尺寸、不叠子帧，先看节奏
  查片 成片.mp4 输出前缀            帧数、黑帧、卡住、突然一跳，加总览图'''


def opt(a, k, n=1, d=None):
    if k not in a: return d
    i = a.index(k); v = a[i + 1:i + 1 + n]; del a[i:i + 1 + n]
    if len(v) < n: raise Bad(f'{k} 后面要跟 {n} 个数')
    return v


def text(im, items):
    """中文标注。items=[(x,y,字,颜色BGR,字号)]"""
    from PIL import Image, ImageDraw
    q = Image.fromarray(im[..., ::-1]); d = ImageDraw.Draw(q)
    for x, y, s, c, z in items: d.text((x, y), s, font=font(z), fill=tuple(int(v) for v in c[::-1]), stroke_width=max(2, z // 9), stroke_fill=(255, 255, 255))
    return np.array(q)[..., ::-1].copy()


def sheet(L, n):
    h, w = L[0].shape[:2]; L = L + [np.full_like(L[0], 255)] * (-len(L) % n); return np.vstack([np.hstack(L[k:k + n]) for k in range(0, len(L), n)])


def pics(pg):
    """这一页内嵌的图，只看尺寸不解码，从大到小"""
    out, seen = [], set()
    def walk(res, d=0):
        xo = res.get('/XObject') if res else None
        for v in (xo.get_object().values() if xo else ()):
            o = v.get_object()
            if id(o) in seen: continue
            seen.add(id(o)); k = o.get('/Subtype')
            if k == '/Image': out.append((int(o['/Width']) * int(o['/Height']), int(o['/Width']), int(o['/Height']), o))
            elif k == '/Form' and d < 4 and '/Resources' in o: walk(o['/Resources'].get_object(), d + 1)
    r = pg.get('/Resources'); walk(r.get_object() if r else None); return sorted(out, key=lambda q: -q[0])


def decode(o, small=None):
    from PIL import Image
    import io
    f = o.get('/Filter'); f = f[-1] if isinstance(f, list) else f
    if f == '/DCTDecode':
        im = Image.open(io.BytesIO(o._data)); im.draft('RGB', (small, small)) if small else None
        D = o.get('/Decode'); flip = D is not None and float(D[0]) == 1
        if im.mode == 'CMYK' and ('adobe' in im.info) != flip: from PIL import ImageChops; im = ImageChops.invert(im)      # Pillow 见到 Adobe 标记就反色，PDF 里只认 /Decode
        return im.convert('RGB')
    from pypdf.generic._image_xobject import _xobj_to_image
    return Image.open(io.BytesIO(_xobj_to_image(o)[1])).convert('RGB')


def c_pdf(a):
    try: from pypdf import PdfReader
    except ImportError: raise Bad('读 PDF 要 pypdf：装到同一个 Python 里（pip install pypdf）；或者直接给我一张清楚的页面图')
    p = Path(a[0]); R = PdfReader(str(p))
    if len(a) < 3:
        L = []
        for i, pg in enumerate(R.pages, 1):
            P = pics(pg)
            if not P: print(f'第 {i} 页：没有内嵌图'); continue
            print(f'第 {i} 页：最大的一张 {P[0][1]}×{P[0][2]}，共 {len(P)} 张图', flush=True); c = np.full((330, 480, 3), 255, np.uint8)
            try: g = decode(P[0][3], 480); g.thumbnail((480, 290)); q = np.array(g)[..., ::-1]; c[:q.shape[0], :q.shape[1]] = q
            except Exception as e: print('  （缩略图读不出来）', e)
            L.append(text(c, [(8, 298, f'第 {i} 页', (0, 0, 200), 24)]))
        if L: o = p.with_name(p.stem + '_总览.jpg') if len(a) < 2 else Path(a[1]); imwrite(o, sheet(L, 4)); print('总览图', o)
        return
    n = int(a[1]); P = pics(R.pages[n - 1])
    if not P: raise Bad(f'第 {n} 页没有内嵌图，可能是矢量画的，换成高清截图或导出图')
    q = np.array(decode(P[0][3]))[..., ::-1]; h, w = q.shape[:2]; side = a[3] if len(a) > 3 else ''
    if side: q = q[:, :w // 2] if side == '左' else q[:, w // 2:]
    imwrite(a[2], q); print(f'{a[2]}  {q.shape[1]}×{q.shape[0]}' + (f'（整张 {w}×{h} 的{side}半边）' if side else '') + ('。注意：宽不到 1500，放大会糊' if q.shape[1] < 1500 else ''))


def c_flat(a):
    im = imread(a[0]); q = P2([float(v) for v in a[2:10]]); L = lambda i, j: np.linalg.norm(q[i] - q[j]); w, h = round(max(L(0, 1), L(3, 2))), round(max(L(0, 3), L(1, 2))); M = cv2.getPerspectiveTransform(np.float32(q), np.float32([[0, 0], [w, 0], [w, h], [0, h]])); imwrite(a[1], cv2.warpPerspective(im, M, (w, h), flags=cv2.INTER_CUBIC)); print(a[1], f'{w}×{h}。配置里写上："实拍": {{"图片": "{Path(a[0]).name}", "四角": {[[round(float(x), 1) for x in p] for p in q]}}}')


def c_grid(a):
    b = opt(a, '--框', 4); g = opt(a, '--格'); im = imread(a[0]); H, W = im.shape[:2]; x0, y0, x1, y1 = [int(float(v)) for v in b] if b else (0, 0, W, H); x0, y0, x1, y1 = max(0, x0), max(0, y0), min(W, x1), min(H, y1)
    if x1 - x0 < 10 or y1 - y0 < 10: raise Bad(f'框写反了或在画面外（原图 {W}×{H}）')
    k = 1500 / max(x1 - x0, y1 - y0); q = cv2.resize(im[y0:y1, x0:x1], None, fx=k, fy=k, interpolation=cv2.INTER_AREA if k < 1 else cv2.INTER_CUBIC); step = int(g[0]) if g else next(s for s in (5, 10, 20, 25, 50, 100, 200, 250, 500, 1000) if s * k >= 70); T = []; F = q.copy()
    for x in range(-(-x0 // step) * step, x1, step): X = int((x - x0) * k); cv2.line(F, (X, 0), (X, q.shape[0]), (255, 90, 0), 1, cv2.LINE_AA); T += [(X + 3, 2, str(x), (200, 40, 0), 20), (X + 3, q.shape[0] - 26, str(x), (200, 40, 0), 20)]
    for y in range(-(-y0 // step) * step, y1, step): Y = int((y - y0) * k); cv2.line(F, (0, Y), (q.shape[1], Y), (0, 60, 255), 1, cv2.LINE_AA); T += [(2, Y + 1, str(y), (0, 0, 200), 20), (q.shape[1] - 62, Y + 1, str(y), (0, 0, 200), 20)]
    imwrite(a[1], text(cv2.addWeighted(F, .62, q, .38, 0), T)); print(a[1], f'原图 {W}×{H}，这张是 x {x0}–{x1}、y {y0}–{y1}，每格 {step}。蓝竖线读 x，红横线读 y')


COL = [(60, 60, 230), (230, 120, 20), (30, 150, 30), (200, 40, 200), (20, 160, 220), (170, 100, 20), (90, 40, 160), (0, 120, 120)]


def c_check(a):
    S = Shot(a[0]); W = S.warn; c = S.c; k = min(1., 1600 / max(S.PW, S.PH)); o = cv2.resize(S.page, None, fx=k, fy=k, interpolation=cv2.INTER_AREA); T = []; j = 0; hx = max(1, S.PW)
    for n, m in S.masks.items():
        if m is None: continue
        q = cv2.resize(m, (o.shape[1], o.shape[0]), interpolation=cv2.INTER_AREA); o[q > 127] = (o[q > 127] * .55 + np.array([90, 210, 90]) * .45).astype(np.uint8); cs, _ = cv2.findContours((q > 127).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE); cv2.drawContours(o, cs, -1, (0, 130, 0), 2); ys, xs = np.where(m > 60)
        if not len(ys): raise Bad(f'“{n}”什么都没抠到，多边形要圈住整个人')
        e = max(3, S.PW // 500); edge = [w for w, v in (('左', xs.min() < e), ('右', xs.max() > S.PW - e), ('上', ys.min() < e), ('下', ys.max() > S.PH - e)) if v]
        if n in S.jump and edge: W.append(f'“{n}”贴着书页的{"、".join(edge)}边，被切掉了一块，跳出来会看到缺口')
    for n, f in c['角色'].items():
        F = S.figs[n]; z = {**f.get('部位', {})}
        if f.get('嘴', {}).get('做法') == '下巴': z['下巴'] = {'多边形': f['嘴']['范围'], '支点': f['嘴']['支点']}
        for p, d in z.items():
            q = P2(d['多边形']); l = COL[j % 8]; j += 1; cv2.polylines(o, [np.rint(q * k).astype(np.int32)], True, l, 2 if not d.get('单层') else 4, cv2.LINE_AA); v = P2([d['支点']])[0] * k; cv2.drawMarker(o, tuple(int(x) for x in v), l, cv2.MARKER_CROSS, 22, 3); T.append((*(q.mean(0) * k - [20, 12]).tolist(), f'{p}' + ('（单层）' if d.get('单层') else ''), l, 22))
            if S.masks[n] is not None: r = polymask(S.page.shape, q); s_ = float(np.minimum(r, S.masks[n]).sum()) / max(1., float(r.sum())); (W.append(f'“{n}”的“{p}”有 {100 - s_ * 100:.0f}% 画在人外面，坐标可能量错了') if s_ < .35 else None)
            if (q.min() < -5) or q[:, 0].max() > S.PW + 5 or q[:, 1].max() > S.PH + 5: W.append(f'“{n}”的“{p}”超出原画范围（{S.PW}×{S.PH}）')
        for e in f.get('眼睛', []): cv2.ellipse(o, tuple(int(v * k) for v in e['心']), tuple(max(2, int(v * k)) for v in e['半径']), 0, 0, 360, (0, 0, 255), 2, cv2.LINE_AA)
        if '心' in f.get('嘴', {}): x, y = f['嘴']['心']; cv2.drawMarker(o, (int(x * k), int(y * k)), (0, 0, 255), cv2.MARKER_TILTED_CROSS, 18, 3)
        if S.masks[n] is not None: x, y = F.feet * k; cv2.drawMarker(o, (int(x), int(y)), (0, 100, 0), cv2.MARKER_TRIANGLE_UP, 24, 3); T.append((x + 12, y - 12, f'{n} 脚下', (0, 100, 0), 20))
    for i, q in enumerate(S.cams):
        x, y, w = q[1:4]; h = w * S.H / S.W; cv2.rectangle(o, (int((x - w / 2) * k), int((y - h / 2) * k)), (int((x + w / 2) * k), int((y + h / 2) * k)), (0, 0, 0), 2); T.append(((x - w / 2) * k + 8, max(2, (y - h / 2) * k + 6) + 26 * i, f'镜头 {q[0]}秒', (0, 0, 0), 22))
        over = max(0, w / 2 - x, x + w / 2 - S.PW, h / 2 - y, y + h / 2 - S.PH)
        if S.photo is None and over > .02 * w:
            w2 = min(w, S.PW, S.PH * S.W / S.H); h2 = w2 * S.H / S.W; x2 = min(max(q[1], w2 / 2), S.PW - w2 / 2); y2 = min(max(q[2], h2 / 2), S.PH - h2 / 2)
            W.append(f'镜头 {q[0]} 秒那一项露出纸外 {over:.0f} 像素。改成 [{q[0]}, {x2:.0f}, {y2:.0f}, {w2:.0f}] 就全在纸里了，人偏下、上面留着原画的背景正好。别自己拼一张新底图去补')
        if S.W / (w if S.photo is None else w * np.linalg.norm(at(S.P, (x + 40, y)) - at(S.P, (x - 40, y))) / 80) > 1.55: W.append(f'镜头 {q[0]} 秒推得太近：{w:.0f} 像素要撑满 {S.W}，会糊。镜头拉开一点，别去改小画幅')
    # 原地动的部位，边上要是有别的线条，会被一起推弯
    gy = cv2.cvtColor(S.page, cv2.COLOR_BGR2GRAY).astype(np.float32); ds = 2; gs = cv2.resize(gy, None, fx=1 / ds, fy=1 / ds, interpolation=cv2.INTER_AREA); lo = cv2.GaussianBlur(gs, (0, 0), max(6, S.PW / 90)); inkm = (gs < lo * .80).astype(np.uint8)
    for n, f in c['角色'].items():
        if S.masks[n] is not None: continue
        Z = {p: cv2.resize(polymask(S.page.shape, d['多边形']), (gs.shape[1], gs.shape[0]), interpolation=cv2.INTER_AREA) for p, d in f.get('部位', {}).items()}; al = np.max(list(Z.values()), axis=0) if Z else None
        for p, m in Z.items():
            v = [abs(x) for a_ in c.get('动作', []) if a_['角色'] == n and a_.get('部位') == p for t in np.arange(S.t0, S.dur, .05) for x in (lambda w: (w[0], w[1], w[2] / 57.3 * np.linalg.norm(np.ptp(P2(f['部位'][p]['多边形']), axis=0)) * .7))(S.act(a_, t))]
            if f['部位'][p].get('单层') or not v or max(v) < 9: continue
            fe = max(4, int(.09 * math.sqrt(max(1, (m > 127).sum())))); ring = (cv2.dilate(m, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * fe + 1,) * 2)) > 127) & (al < 128); q = P2(f['部位'][p]['多边形']); vx, vy = P2([f['部位'][p]['支点']])[0] / ds; YY, XX = np.ogrid[:gs.shape[0], :gs.shape[1]]; ring &= (XX - vx) ** 2 + (YY - vy) ** 2 > (.6 * np.ptp(q, axis=0).max() / ds) ** 2; r = float(inkm[ring].mean()) if ring.any() else 0
            if r > .06: W.append(f'“{n}”的“{p}”边上有别的线条（占 {r * 100:.0f}%），它一动（最多 {max(v):.0f} 像素）那些线会跟着弯。背景的线就改成“抠”；是自己身上的线就把多边形画大一圈')
    # 动得够不够大：换算成成片里的像素
    zoom = lambda t: S.W / max(1., np.interp(t, [q[0] for q in S.cams], [q[3] for q in S.cams])) if S.photo is None else S.W / S.PW
    amp = []
    for n, f in c['角色'].items():
        for p in [None] + list(f.get('部位', {})):
            A_ = [a for a in c.get('动作', []) if a['角色'] == n and a.get('部位') == p]
            if not A_: continue
            q = P2(f['部位'][p]['多边形']) if p else np.vstack([P2(d['多边形']) for d in f.get('部位', {}).values()] or [P2([[0, 0], [S.PW * .3, 0]])]); R = np.linalg.norm(q - (P2([f['部位'][p]['支点']])[0] if p else q.mean(0)), axis=1).max() * .6; best = (0, 0)
            for t in np.arange(S.t0, S.dur, .04): v = sum(S.act(a, t) for a in A_); best = max(best, ((math.hypot(v[0], v[1]) + math.radians(abs(v[2])) * R + max(abs(v[3]), abs(v[4])) * R) * zoom(t), t))
            amp.append((best[0] / S.u, best[1], f'{n}·{p or "整个人"}'))
    if amp:
        amp.sort(reverse=True); print('动的幅度（成片像素，最大那一刻）：' + '，'.join(f'{m} {d:.0f}（{t:.1f}秒）' for d, t, m in amp[:8]))
        if amp[0][0] < 70: W.append(f'整段动得太小：最大的动作“{amp[0][2]}”在成片里只挪 {amp[0][0]:.0f} 像素，手机上看着像没动。把主动作的角度、位移加大到 70 像素以上，或者在那一刻把镜头推近')
    for n, f in c['角色'].items():
        mo = f.get('嘴') or {}; sp = [a for a in c.get('说话', []) if a['角色'] == n]
        if sp and mo.get('做法') == '撑开':
            h = float(np.ptp(P2(mo['范围'])[:, 1])); z = max(zoom(float(a.get('从', 0)) + .1) for a in sp) / S.u; o_ = h * (float(mo.get('张到', 2.6)) - float(mo.get('闭到', .35)))
            if o_ * z < 36: W.append(f'“{n}”说话时嘴一开一合只差 {o_ * z:.0f} 像素，看不出在喊。把“张到”调大，或者说话那一刻镜头推近')
        if sp and mo.get('做法') == '下巴':
            h = float(np.ptp(P2(mo['范围'])[:, 1])); o_ = float(mo.get('张开', .1 * h)) + float(mo.get('放大', .35)) * h + (1 - float(mo.get('闭到', 1.))) * h; z = max(zoom(float(a.get('从', 0)) + .1) for a in sp) / S.u
            if o_ * z < 36: W.append(f'“{n}”说话时嘴一开一合只差 {o_ * z:.0f} 像素，看不出在喊。把“闭到”调小（比如 0.35，不出声时先合上）、“张开”调大，或者说话那一刻镜头推近')
    # 静止那一刻和原画差多少
    R = S.bg.astype(np.float32).copy()
    for n, f in S.figs.items():
        if f.cut: put(R, f.render({}), T3(f.x0, f.y0))
    d = np.abs(R - S.page).max(2); d = d * (1 - cv2.dilate(S.crumb, np.ones((7, 7), np.uint8))) if hasattr(S, 'crumb') else d; d = cv2.GaussianBlur(d, (0, 0), 2.5); bad = (d > 26).astype(np.uint8); n_, l, st, ce = cv2.connectedComponentsWithStats(bad); worst = sorted([(int(st[i, 4]), [int(v) for v in ce[i]]) for i in range(1, n_)], reverse=True)[:4]; lim = (S.PW * .006) ** 2
    worst = [w for w in worst if w[0] > lim]
    if worst: W.append('角色还没动的时候，这几处和原画对不上（多半是抠漏了一笔墨线，或“单层”部位底下没补身体）：' + '；'.join(f'({p[0]},{p[1]}) 约 {math.sqrt(s):.0f} 像素大' for s, p in worst))
    # 什么时候开始动
    first = None
    for i in range(int(S.t0 * S.fps), S.N):
        if any(np.linalg.norm(S.marks_of(i / S.fps) - S.marks_of(S.t0 - .01 if S.t0 > .01 else 0.), axis=1) > 6) or any(abs(v[2]) > 1.5 or abs(v[0]) + abs(v[1]) > 5 for n in S.figs for v in S.pose(n, i / S.fps)[0].values()): first = i / S.fps; break
    if first is None: W.append('从头到尾没有看得出来的动作')
    elif first > 1.2: W.append(f'第一下看得出来的动作在 {first:.1f} 秒，太晚，观众已经划走了；挪到 1 秒以内')
    for x in c.get('动作', []):
        if x['样子'] == '表': r = max(abs(q[3]) if len(q) > 3 else 0 for q in x['表'])
        else: r = max(abs(d_.get('角度', 0)) for d_ in ([x['收'], x['砸']] if x['样子'] == '砸' else [x]))
        if x['角色'] != '镜头' and x.get('部位') in S.figs[x['角色']].bend:
            b_ = S.figs[x['角色']].bend[x['部位']]; v_ = [S.act(x, t)[2] for t in np.arange(S.t0, S.dur, .04)]
            if -min(v_) > .75 * b_[4] or max(v_) > .75 * b_[5]: W.append(f'“{x["角色"]}”的“{x["部位"]}”从 {min(v_):.0f}° 转到 {max(v_):.0f}°，“弯”在两边只留了 [{b_[4]:.0f}, {b_[5]:.0f}] 度，最多转到 -{.75 * b_[4]:.0f}°、{.75 * b_[5]:.0f}°，再大会挤扁')
            continue
        if x['角色'] != '镜头' and x.get('部位') in S.figs[x['角色']].soft and r > 10: W.append(f'“{x["角色"]}”的“{x["部位"]}”要转 {r:.0f}°，软部位超过 10° 会拉花。胳膊连着肩膀、肘部的加 "弯": true（墨线不断），尾巴、棍子这种能单独剪下来的加 "单层": true')
    for d_ in c.get('对白', []):
        for t in (d_['从'], d_['到'] - .04):
            p = S.tipof(d_, t, S.cam(t) @ S.P)
            if not (0 < p[0] < S.W and 0 < p[1] < S.H): W.append(f'对白“{"".join(lst(d_["字"]))}”的尖角在 {t:.1f} 秒指到画面外了'); break
    out = a[1] if len(a) > 1 else str(S.cfg.with_name(S.cfg.stem + '_检查.jpg')); imwrite(out, text(o, T)); print('检查图', out); print(f'原画 {S.PW}×{S.PH}，{S.dur} 秒 {S.N} 帧，角色：' + '、'.join(f'{n}（{"抠下来" if m is not None else "原地动"}）' for n, m in S.masks.items()))
    print('没查出问题，但还是要看检查图：框有没有套准' if not W else '要改的：\n' + '\n'.join(f'{i}. {w}' for i, w in enumerate(dict.fromkeys(W), 1)))


def c_try(a):
    ev = opt(a, '--每'); S = Shot(a[0]); ts = [float(v) for v in a[2:]] or list(np.arange(0, S.dur - 1e-6, float(ev[0]) if ev else .25)); w = 360 if S.W < S.H else 560; L = []
    for t in ts: q = cv2.resize(S.frame(min(S.N - 1, round(t * S.fps))), (w, round(w * S.H / S.W)), interpolation=cv2.INTER_AREA); cv2.putText(q, f'{t:.2f}', (8, 30), 0, .9, (255, 255, 255), 5, 16); cv2.putText(q, f'{t:.2f}', (8, 30), 0, .9, (0, 0, 220), 2, 16); L.append(q)
    imwrite(a[1], sheet(L, min(len(L), 6 if S.W < S.H else 4)), 88); print(a[1], len(L), '格')


def c_big(a):
    b = opt(a, '--框', 4); S = Shot(a[0]); q = S.frame(min(S.N - 1, round(float(a[2]) * S.fps)))
    if b: x0, y0, x1, y1 = (int(float(v)) for v in b); q = q[max(0, y0):y1, max(0, x0):x1]; q.size or sys.exit(f'--框 用的是成片画面的坐标（{S.W}×{S.H}），你给的 {b} 整个在画面外。先出一张不带框的看位置'); k = min(3., 1400 / max(q.shape[:2])); q = cv2.resize(q, None, fx=k, fy=k, interpolation=cv2.INTER_CUBIC) if k > 1 else q
    imwrite(a[1], q, 94); print(a[1])


_S = None


def _init(p, W, H, blur):
    global _S
    _S = (Shot(p), blur); _S[0].W, _S[0].H, _S[0].u = W, H, min(W, H) / 1080


def _one(i): return _S[0].frame(i, _S[1]).tobytes()


def c_out(a):
    fast = '--快' in a; a = [v for v in a if v != '--快']; S = Shot(a[0]); out = Path(a[1]); out.parent.mkdir(parents=True, exist_ok=True); W, H = S.W, S.H; tmp = out.with_name('.' + out.stem + '_音轨.wav'); wav = S.mix(tmp)
    if not shutil.which('ffmpeg'): raise Bad('没有 ffmpeg，出不了片')
    if fast: S.W, S.H = W // 2, H // 2
    vf = 'scale=out_color_matrix=bt709:flags=accurate_rnd'
    cmd = ['ffmpeg', '-nostdin', '-v', 'error', '-y', '-f', 'rawvideo', '-pix_fmt', 'bgr24', '-s', f'{S.W}x{S.H}', '-r', str(S.fps), '-i', '-'] + (['-i', str(wav)] if wav else []) + ['-vf', vf, '-c:v', 'libx264', '-preset', 'veryfast' if fast else 'medium', '-crf', '20' if fast else '16', '-pix_fmt', 'yuv420p', '-color_range', 'tv', '-colorspace', 'bt709', '-color_primaries', 'bt709', '-color_trc', 'bt709', '-threads', '3'] + (['-c:a', 'aac', '-b:a', '192k', '-shortest'] if wav else []) + ['-movflags', '+faststart', str(out)]
    w = sp.Popen(cmd, stdin=sp.PIPE); t0 = time.time()
    import multiprocessing as mp
    pool = mp.get_context('spawn').Pool(2, _init, (a[0], S.W, S.H, not fast))      # 两个进程，再多会拖慢电脑
    for i, b in enumerate(pool.imap(_one, range(S.N))):
        w.stdin.write(b)
        if i % 30 == 29: print(f'{i + 1}/{S.N} 帧，用了 {time.time() - t0:.0f} 秒', flush=True)
    pool.close(); w.stdin.close(); r = w.wait(); tmp.unlink(missing_ok=True)
    if r: raise Bad('ffmpeg 出错了，看上面的提示')
    print('成片', out, f'{S.W}×{S.H} {S.N / S.fps:.2f} 秒' + ('' if wav else '（没有声音）'))


def c_film(a):
    c = cv2.VideoCapture(a[0]); fps = c.get(cv2.CAP_PROP_FPS) or 30; S, L, n = [], [], 0; step = max(1, round(fps / 5))
    while True:
        ok, im = c.read()
        if not ok: break
        q = cv2.resize(im, (108, round(108 * im.shape[0] / im.shape[1])), interpolation=cv2.INTER_AREA); S.append(q.astype(np.float32))
        if n % step == 0: g = cv2.resize(im, (200, round(200 * im.shape[0] / im.shape[1])), interpolation=cv2.INTER_AREA); cv2.putText(g, f'{n / fps:.1f}', (4, 20), 0, .6, (255, 255, 255), 4, 16); cv2.putText(g, f'{n / fps:.1f}', (4, 20), 0, .6, (0, 0, 230), 1, 16); L.append(g)
        n += 1
    if n < 2: raise Bad('这个视频读不出画面')
    S = np.stack(S); d = np.abs(np.diff(S, axis=0)).mean((1, 2, 3)); m = S.mean((1, 2, 3)); fz = []; run = 0
    for i, v in enumerate(d):
        run = run + 1 if v < .03 else 0
        if run == round(fps * .5): fz.append(round((i + 1 - run) / fps, 2))
    med = np.array([np.median(d[max(0, i - 6):i + 7]) for i in range(len(d))]); jp = [(round((i + 1) / fps, 2), round(float(v), 1)) for i, v in enumerate(d) if v > 12 and v > 3.2 * med[i]]
    print(f'{n} 帧，{n / fps:.2f} 秒；黑帧 {int((m < 12).sum())}；半秒以上不动的地方：{fz or "没有"}；突然一跳（硬切也会算）：{jp or "没有"}')
    for j in range(0, len(L), 40): imwrite(f'{a[1]}{j // 40 + 1}.jpg', sheet(L[j:j + 40], 10), 86)
    print('总览图', (len(L) + 39) // 40, '张：', f'{a[1]}1.jpg')


def main():
    a = sys.argv[1:]
    if not a or a[0] in ('帮助', '-h', '--help'): print(HELP); return
    if a[0] == '示例':
        import shili; shili.make(Path(a[1] if len(a) > 1 else '书页动_示例')); return
    F = {'原画': (c_pdf, 1), '展平': (c_flat, 10), '格子': (c_grid, 2), '查配置': (c_check, 1), '试图': (c_try, 2), '大图': (c_big, 3), '出片': (c_out, 2), '查片': (c_film, 2)}
    if a[0] not in F: raise Bad(f'没有“{a[0]}”这个命令\n{HELP}')
    f, n = F[a[0]]
    if len(a) - 1 < n: raise Bad(f'“{a[0]}”少写了参数\n{HELP}')
    f(a[1:])


if __name__ == '__main__':
    try: main()
    except Bad as e: print('出错：' + str(e), file=sys.stderr); sys.exit(2)
