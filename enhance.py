"""NOVA 3D AI - doku iyileştirme. GPU gerektirmez.

1. restore_photo: üretim servisleri yüz gibi küçük yerleri bulanık boyar. Fotoğrafın çekildiği açı modelden
   bulunur ve fotoğraftaki net görüntü, modelin o açıdan görünen yüzeyine yansıtılır.
2. drop_shadow_slab: fotoğraftaki yer gölgesi bazen ayakların altında ince bir levha olur; onu siler.

Hizalama güvenilir değilse doku olduğu gibi bırakılır.
"""
import numpy as np
from PIL import Image, ImageFilter

from model_tools import _compact, _extent, _normals, _weld, load, shrink_textures, write_glb


# ------------------------------------------------------- fotoğraf maskesi

def photo_mask(img):
    """Nesnenin maskesi (bool). Saydam PNG'de alfa, değilse düz arka plan ayrımı; ayrılamazsa None."""
    from scipy import ndimage
    if 'A' in img.getbands():
        a = np.asarray(img.getchannel('A'))
        if (a < 128).mean() > 0.05:
            return a > 128
    rgb = np.asarray(img.convert('RGB').filter(ImageFilter.GaussianBlur(1)), np.float32)
    h, w = rgb.shape[:2]
    b = max(2, min(h, w) // 80)
    edge = np.concatenate([rgb[:b].reshape(-1, 3), rgb[:, :b].reshape(-1, 3), rgb[:, -b:].reshape(-1, 3)])
    base = np.median(edge, 0)
    if np.percentile(np.abs(edge - base).max(1), 80) > 40:
        return None                                     # arka plan düz değil
    # Arka plan yavaş değişebilir (geçişli stüdyo zemini): kenardan başlayarak yumuşak değişen bölge.
    tone = np.stack([np.median(np.concatenate([rgb[:, :b], rgb[:, -b:]], 1), 1)] * w, 1)
    flat = np.abs(rgb - tone).max(2) < 26
    lab, _ = ndimage.label(flat)
    border = np.unique(np.concatenate([lab[0], lab[:, 0], lab[:, -1], lab[-1]]))
    back = np.isin(lab, border[border > 0])
    mask = ndimage.binary_opening(~back, iterations=max(1, b // 4))
    lab, n = ndimage.label(mask)
    if not n:
        return None
    size = ndimage.sum(mask, lab, range(1, n + 1))
    mask = np.isin(lab, 1 + np.flatnonzero(size > 0.02 * size.max()))
    mask = ndimage.binary_fill_holes(mask) & ~(back & ndimage.binary_erosion(back, iterations=2))
    return mask if 0.02 < mask.mean() < 0.85 else None


# ------------------------------------------------------------ kamera arama

def _rotation(yaw, pitch, roll):
    cy, sy, cp, sp, cr, sr = np.cos(yaw), np.sin(yaw), np.cos(pitch), np.sin(pitch), np.cos(roll), np.sin(roll)
    Ry = np.array([[cy, 0, -sy], [0, 1, 0], [sy, 0, cy]])
    Rx = np.array([[1, 0, 0], [0, cp, -sp], [0, sp, cp]])
    Rz = np.array([[cr, -sr, 0], [sr, cr, 0], [0, 0, 1]])
    return (Rz @ Rx @ Ry).astype(np.float32)


class Camera:
    """u = s x / (1 - p z) + tx,  v = -s y / (1 - p z) + ty; model merkezi ve boyuyla ölçeklenmiş koordinatlarda."""

    def __init__(self, centre, size):
        self.c, self.size = centre.astype(np.float32), float(size)

    def project(self, v, q):
        yaw, pitch, roll, p, s, tx, ty = q
        x = ((v - self.c) / self.size) @ _rotation(yaw, pitch, roll).T
        w = 1 / np.maximum(1 - p * x[:, 2], 0.2)
        return s * x[:, 0] * w + tx, -s * x[:, 1] * w + ty, x[:, 2]


def _points(parts, count, rng):
    """Yüzeyden eşit dağılımlı noktalar: konum, normal, renk."""
    P, N, C = [], [], []
    area = [np.linalg.norm(np.cross(p.v[p.f[:, 1]] - p.v[p.f[:, 0]], p.v[p.f[:, 2]] - p.v[p.f[:, 0]]), axis=1) for p in parts]
    total = sum(a.sum() for a in area)
    lo, hi = _extent(parts)
    for p, a in zip(parts, area):
        n = max(50, int(count * a.sum() / total))
        f = rng.choice(len(a), n, p=a / a.sum())
        u, w = rng.random(n), rng.random(n)
        k = u + w > 1
        u[k], w[k] = 1 - u[k], 1 - w[k]
        b = np.stack([1 - u - w, u, w], 1)
        t = p.f[f]
        P.append(np.einsum('nk,nkc->nc', b, p.v[t]))
        nn = _normals(p.v, p.f, _weld(p.v, np.linalg.norm(hi - lo) * 1e-6))
        N.append(np.einsum('nk,nkc->nc', b, nn[t]))
        tex = np.asarray(p.material['baseColorTexture'].convert('RGB').resize((512, 512), Image.BOX))
        uv = np.einsum('nk,nkc->nc', b, p.uv[t]) % 1.0
        C.append(tex[np.minimum(((1 - uv[:, 1]) % 1 * 512).astype(int), 511), np.minimum((uv[:, 0] * 512).astype(int), 511)])
    return np.concatenate(P).astype(np.float32), np.concatenate(N).astype(np.float32), np.concatenate(C).astype(np.float32)


def _draw(x, y, z, color, W, H):
    """Noktaları derinlik sırasıyla çizer: (maske, renk)."""
    xi, yi = x.astype(np.int32), y.astype(np.int32)
    ok = (xi >= 0) & (xi < W - 1) & (yi >= 0) & (yi < H - 1)
    idx = (yi[ok] * W + xi[ok])
    order = np.argsort(z[ok], kind='stable')
    idx, col = idx[order], color[ok][order]
    out = np.full((W * H, 3), -1, np.float32)
    for off in (W + 1, W, 1, 0):
        out[idx + off] = col
    return (out[:, 0] >= 0).reshape(H, W), out.reshape(H, W, 3)


def find_cameras(parts, img, mask, yaws=np.arange(0, 360, 15)):
    """Fotoğrafın çekilmiş olabileceği açılar, iyiden kötüye: (kamera, [(parametreler, örtüşme 0..1), ...])."""
    rng = np.random.default_rng(5)
    lo, hi = _extent(parts)
    cam = Camera((lo + hi) / 2, np.linalg.norm(hi - lo))
    h, w = mask.shape

    def level(n, count):
        k = n / max(h, w)
        W, H = max(8, round(w * k)), max(8, round(h * k))
        m = np.asarray(Image.fromarray(mask).convert('L').resize((W, H), Image.BOX)) > 127
        photo = np.asarray(img.convert('RGB').resize((W, H), Image.BOX), np.float32)
        P, N, C = _points(parts, count, rng)
        ys, xs = np.nonzero(m)
        box = np.array([xs.min(), xs.max() + 1, ys.min(), ys.max() + 1], float)
        return k, W, H, m, photo, P, N, C, box

    def score(q, L):
        k, W, H, m, photo, P, N, C, _ = L
        x, y, z = cam.project(P, np.r_[q[:4], np.asarray(q[4:]) * k])
        sil, col = _draw(x, y, z, C, W, H)
        union = (sil | m).sum()
        both = sil & m
        iou = both.sum() / max(union, 1)
        if both.sum() < 20:
            return 0.0, 0.0
        a, b = photo[both], col[both]
        # Işık farkından etkilenmesin: kanal başına ortalama ve yayılma eşitlenir.
        a = (a - a.mean(0)) / (a.std() + 8)
        b = (b - b.mean(0)) / (b.std() + 8)
        return iou + 0.35 * float((a * b).mean()), iou

    def fitted(q, L):
        """Verilen açıda ölçek ve kaymayı maskenin kutusuna göre kurar."""
        k, _, _, _, _, P, _, _, box = L
        x, y, _ = cam.project(P, np.r_[q[:4], 1.0, 0.0, 0.0])
        x0, x1, y0, y1 = x.min(), x.max(), y.min(), y.max()
        s = np.sqrt((box[1] - box[0]) * (box[3] - box[2]) / max((x1 - x0) * (y1 - y0), 1e-9))
        return np.r_[q[:4], np.array([s, (box[0] + box[1]) / 2 - s * (x0 + x1) / 2, (box[2] + box[3]) / 2 - s * (y0 + y1) / 2]) / k]

    L = level(96, 9000)
    tries = []
    for pitch in np.radians([-12, 4, 20, 36]):
        for yaw in np.radians(yaws):
            q = fitted(np.array([yaw, pitch, 0, 0.5]), L)
            tries.append((score(q, L)[0], q))
    tries.sort(key=lambda t: -t[0])
    # Birbirinden farklı yönlerde adaylar: önden ve arkadan siluet aynıdır, kararı renk verir.
    picks = []
    for _, q in tries:
        if all(_apart(q, o) > 0.6 for o in picks):
            picks.append(q)
        if len(picks) == 5:
            break

    def steps(q, k):
        return k * np.r_[np.radians([8, 8, 3]), 0.2, 0.05 * q[4], 0.03 * max(w, h), 0.03 * max(w, h)]

    found = [_climb(q, lambda a: score(a, L)[0], steps(q, 1), 5)[0] for q in picks]
    L = level(192, 30_000)
    found = sorted((_climb(q, lambda a: score(a, L)[0], steps(q, 0.35), 3) for q in found), key=lambda t: -t[1])
    L = level(320, 70_000)
    out = []
    for q, val in found:
        if val > found[0][1] - 0.3 and all(_apart(q, o) > 0.6 for o, _ in out):
            q, _ = _climb(q, lambda a: score(a, L)[0], steps(q, 0.12), 4)
            out.append((q, score(q, L)[1]))
        if len(out) == 3:
            break
    return cam, out


def _apart(a, b):
    """İki bakış açısı arasındaki dönüş farkı (radyan)."""
    return abs((a[0] - b[0] + np.pi) % (2 * np.pi) - np.pi)


def _climb(q, f, step, rounds):
    """Eksen eksen arama; iyileşme durunca adımı küçültür."""
    q, best, step = q.copy(), f(q), step.copy()
    for _ in range(rounds):
        moved = False
        for i in range(len(q)):
            for sign in (1, -1):
                while True:
                    t = q.copy()
                    t[i] += sign * step[i]
                    if i == 3:
                        t[3] = np.clip(t[3], 0.0, 1.1)
                    v = f(t)
                    if v <= best + 1e-4:
                        break
                    q, best, moved = t, v, True
        if not moved:
            step *= 0.5
    return q, best


# --------------------------------------------------------------- yansıtma

def _sample(img, x, y):
    """Çift doğrusal örnekleme."""
    h, w = img.shape[:2]
    x, y = np.clip(x - 0.5, 0, w - 1.001), np.clip(y - 0.5, 0, h - 1.001)
    i, j = x.astype(np.int32), y.astype(np.int32)
    fx, fy = (x - i)[:, None].astype(np.float32), (y - j)[:, None].astype(np.float32)
    a = img[j, i] * (1 - fx) + img[j, i + 1] * fx
    b = img[j + 1, i] * (1 - fx) + img[j + 1, i + 1] * fx
    return a * (1 - fy) + b * fy


def _texels(t, W, H, chunk=220_000, limit=None):
    """Üçgenlerin (n, 3, 2) kapladığı pikselleri üretir: satır, sütun, üçgen, ağırlıklar."""
    lo = np.floor(t.min(1) - 0.5).astype(int)
    hi = np.ceil(t.max(1) + 0.5).astype(int)
    lo, hi = np.maximum(lo, 0), np.minimum(hi, [W, H])
    span = np.maximum(hi - lo, 0)
    count = span[:, 0] * span[:, 1]
    ok = np.flatnonzero((count > 0) & (count <= (limit or W * H)))
    start, total = 0, np.cumsum(count[ok])
    while start < len(ok):
        end = max(start + 1, int(np.searchsorted(total, (total[start - 1] if start else 0) + chunk)))
        f = ok[start:end]
        rep = np.repeat(np.arange(len(f)), count[f])
        k = np.arange(len(rep)) - np.repeat(np.cumsum(count[f]) - count[f], count[f])
        sx = span[f, 0][rep]
        col, row = lo[f, 0][rep] + k % sx, lo[f, 1][rep] + k // sx
        tri = t[f][rep]
        a, e1, e2 = tri[:, 0], tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]
        px, py = col + 0.5 - a[:, 0], row + 0.5 - a[:, 1]
        d = e1[:, 0] * e2[:, 1] - e2[:, 0] * e1[:, 1]
        d = np.where(np.abs(d) < 1e-6, 1e-6, d)
        b1, b2 = (px * e2[:, 1] - e2[:, 0] * py) / d, (e1[:, 0] * py - px * e1[:, 1]) / d
        pad = np.minimum(0.75 / np.sqrt(np.abs(d)), 0.5)       # dikişlerde açıklık kalmasın
        inside = (b1 > -pad) & (b2 > -pad) & (b1 + b2 < 1 + pad)
        b = np.clip(np.stack([1 - b1 - b2, b1, b2], 1)[inside], 0, 1).astype(np.float32)
        yield row[inside], col[inside], f[rep[inside]], b / b.sum(1, keepdims=True)
        start = end


def _view(parts, cam, q, W, H):
    """Modelin fotoğraf açısından derinliği ve (ışıksız) doku rengi."""
    near = np.full(W * H, -np.inf, np.float32)
    color = np.zeros((W * H, 3), np.float32)
    for p in parts:
        x, y, z = cam.project(p.v.astype(np.float32), q)
        tex = np.asarray(p.material['baseColorTexture'].convert('RGB').resize((1024, 1024), Image.BOX))
        for row, col, f, b in _texels(np.stack([x, y], 1)[p.f], W, H):
            t = p.f[f]
            d = np.einsum('nk,nk->n', b, z[t]).astype(np.float32)
            at = row * W + col
            order = np.argsort(d, kind='stable')
            at, d, b, t = at[order], d[order], b[order], t[order]
            win = d > near[at]
            at, d, b, t = at[win], d[win], b[win], t[win]
            uv = np.einsum('nk,nkc->nc', b, p.uv[t])
            near[at] = d
            color[at] = tex[np.clip((1 - uv[:, 1]) * 1024, 0, 1023).astype(int), np.clip(uv[:, 0] * 1024, 0, 1023).astype(int)]
    return near.reshape(H, W), color.reshape(H, W, 3)


def _blur(img, mask, sigma):
    """Yalnızca maske içini karıştıran bulanıklaştırma."""
    from scipy import ndimage
    m = ndimage.gaussian_filter(mask.astype(np.float32), sigma)
    out = np.stack([ndimage.gaussian_filter(img[..., i] * mask, sigma) for i in range(3)], -1)
    return out / np.maximum(m, 1e-3)[..., None]


def _drift(old, body, small, fg, tall, cells, reach, spread):
    """Yerel kayma alanı (piksel). Ölçüler kişinin boyuna oranladır: arama menzili ve pencere genişliği."""
    from scipy import ndimage
    k = max(1, round(tall / cells))
    H, W = old.shape[0] // k, old.shape[1] // k
    cut = lambda a: a[:H * k, :W * k].reshape(H, k, W, k, -1).mean((1, 3))      # noqa: E731
    a, b = cut(old * body[..., None]), cut(small * fg[..., None])
    ma, mb = cut(body.astype(np.float32)), cut(fg.astype(np.float32))
    inner = (ma[..., 0] > 0.9) & (mb[..., 0] > 0.9)
    if inner.sum() < 50:
        return np.zeros(old.shape[:2] + (2,), np.float32)
    a = np.concatenate([(a - a[inner].mean(0)) / (a[inner].std() + 8) * ma, 2.0 * ma], 2)
    b = np.concatenate([(b - b[inner].mean(0)) / (b[inner].std() + 8) * mb, 2.0 * mb], 2)
    reach = max(2, round(reach * tall / k))
    best, field = np.full((H, W), np.inf, np.float32), np.zeros((H, W, 2), np.float32)
    a, b = a.astype(np.float32), np.pad(b.astype(np.float32), ((reach, reach), (reach, reach), (0, 0)))
    for dy in range(-reach, reach + 1):
        for dx in range(-reach, reach + 1):
            d = a - b[reach + dy:reach + dy + H, reach + dx:reach + dx + W]
            cost = ndimage.gaussian_filter(np.einsum('ijk,ijk->ij', d, d), spread * tall / k, truncate=2.5)
            cost += 0.06 * (dx * dx + dy * dy) / reach ** 2
            win = cost < best
            best[win], field[win] = cost[win], (dx, dy)
    soft = 0.9 * spread * tall / k
    m = ndimage.gaussian_filter(ma[..., 0], soft) + 1e-3
    field = np.stack([ndimage.gaussian_filter(field[..., i] * ma[..., 0], soft) / m for i in (0, 1)], -1) * k
    grid = np.mgrid[:old.shape[0], :old.shape[1]] / k
    return np.stack([ndimage.map_coordinates(field[..., i], grid, order=1, mode='nearest') for i in (0, 1)], -1).astype(np.float32)


def _align(old, body, small, fg):
    """Önce kaba, sonra ince yerel hizalama: (kayma, hizalanmış fotoğraf, hizalanmış maske, benzerlik -1..1)."""
    H, W = body.shape
    ys = np.nonzero(fg.any(1))[0]
    tall = ys[-1] - ys[0] + 1
    gy, gx = np.mgrid[:H, :W] + 0.5
    move = np.zeros((H, W, 2), np.float32)
    photo, mask = small, fg
    for cells, reach, spread in ((150, 0.03, 0.055), (260, 0.012, 0.028)):
        step = _drift(old, body, photo, mask, tall, cells, reach, spread)
        move = _sample(move, (gx + step[..., 0]).ravel(), (gy + step[..., 1]).ravel()).reshape(H, W, 2) + step
        at = (gx + move[..., 0]).ravel(), (gy + move[..., 1]).ravel()
        photo = _sample(small, *at).reshape(H, W, 3)
        mask = _sample(fg[..., None].astype(np.float32), *at).reshape(H, W) > 0.7
    both = body & mask
    if both.sum() < 200:
        return move, photo, mask, tall, -1.0
    a, b = (_blur(i, both, 0.012 * tall)[both] for i in (old, photo))
    a, b = a - a.mean(0), b - b.mean(0)
    alike = float((a * b).sum() / np.sqrt((a * a).sum() * (b * b).sum() + 1e-6))
    return move, photo, mask, tall, alike


class Look:
    """Bir açı adayının fotoğrafla karşılaştırması (düşük çözünürlükte)."""

    def __init__(self, parts, img, mask, cam, q):
        h, w = mask.shape
        self.q, self.n = q, min(1.0, 720 / max(h, w))
        W, H = round(w * self.n), round(h * self.n)
        small = np.asarray(img.convert('RGB').resize((W, H), Image.BOX), np.float32)
        fg = np.asarray(Image.fromarray(mask).convert('L').resize((W, H), Image.BOX)) > 160
        self.near, self.old = _view(parts, cam, np.r_[q[:4], q[4:] * self.n], W, H)
        self.body = np.isfinite(self.near)
        self.move, self.small, self.fg, self.tall, self.alike = _align(self.old, self.body, small, fg)
        both = float((self.body & self.fg).sum())
        self.overlap = both / max((self.body | self.fg).sum(), 1)
        self.cover = both / max(self.body.sum(), 1)     # yer gölgesi maskeyi büyütür ama bunu düşürmez
        # İnsanlar çoğunlukla önden fotoğraflanır ve modeller +Z'ye bakar: eşitlikte ön taraf kazanır.
        self.score = self.alike + self.overlap + (0.04 if np.cos(q[0]) > -0.2 else 0)


def project_photo(parts, img, mask, cam, look, size=2048):
    """Fotoğraftaki ayrıntıyı modelin o açıdan görünen yüzeyine işler."""
    from scipy import ndimage
    h, w = mask.shape
    lo, hi = _extent(parts)
    diag = float(np.linalg.norm(hi - lo))
    q, n, near, old, body = look.q, look.n, look.near, look.old, look.body
    move, small, fg, tall = look.move, look.small, look.fg, look.tall
    H, W = body.shape
    both = body & fg
    # Fotoğrafın gölgesi modele işlenmesin: geniş alan tonu eski dokudan, ayrıntı fotoğraftan gelir.
    gain = np.clip((_blur(old, both, 0.03 * tall) + 12) / (_blur(small, both, 0.03 * tall) + 12), 0.55, 1.8)
    # İki görüntü yerel olarak bambaşkaysa (önden geçen ip, uymayan kol) oraya dokunma.
    gap = np.abs(_blur(small * gain, both, 0.008 * tall) - _blur(old, both, 0.008 * tall)).mean(2)
    trust = np.clip(1.8 - gap / 45, 0, 1)
    # Siluetin ve derinlik sıçramalarının kenarında öndeki renk arkaya bulaşmasın.
    edge = np.clip((ndimage.distance_transform_edt(both) - 1.0) / (0.006 * tall), 0, 1)
    z = np.where(body, near, -9)
    jump = ndimage.maximum_filter(z, 5) - ndimage.minimum_filter(z, 5)
    trust = ndimage.gaussian_filter(trust * edge * np.clip(2 - jump / 0.04, 0, 1), 1.0)
    maps = np.concatenate([gain, trust[..., None], move / n], 2).astype(np.float32)
    depth = ndimage.maximum_filter(z, 3)
    photo = np.asarray(img.convert('RGB'))

    R = _rotation(*q[:3])
    eye = cam.c + (R.T @ np.array([0, 0, 1 / max(q[3], 0.05)])) * cam.size
    for p in parts:
        tex = p.material['baseColorTexture'].convert('RGB')
        if tex.size != (size, size):
            tex = tex.resize((size, size), Image.BICUBIC)
        out = np.array(tex)
        acc, weight = out.copy(), np.zeros((size, size), np.float32)
        nrm = _normals(p.v, p.f, _weld(p.v, diag * 1e-6))
        xyz = np.stack(cam.project(p.v.astype(np.float32), q), 1).astype(np.float32)
        # Arkaya bakan ve fotoğrafta olmayan üçgenler hiç açılmaz.
        t = xyz[p.f]
        toward = (t[:, 1, 0] - t[:, 0, 0]) * (t[:, 2, 1] - t[:, 0, 1]) - (t[:, 2, 0] - t[:, 0, 0]) * (t[:, 1, 1] - t[:, 0, 1])
        faces = p.f[toward < 0]
        flat = np.c_[p.uv[:, 0] * size, (1 - p.uv[:, 1]) * size].astype(np.float32)
        for row, col, f, b in _texels(flat[faces], size, size, limit=size * size // 4):
            tri = faces[f]
            nn = np.einsum('nk,nkc->nc', b, nrm[tri])
            view = eye - np.einsum('nk,nkc->nc', b, p.v[tri])
            face = np.einsum('nc,nc->n', nn, view) / np.maximum(np.linalg.norm(nn, axis=1) * np.linalg.norm(view, axis=1), 1e-9)
            x, y, z = np.einsum('nk,nkc->nc', b, xyz[tri]).T
            ok = np.flatnonzero((face > 0.2) & (x > 1) & (y > 1) & (x < w - 1) & (y < h - 1))
            row, col, face, x, y, z = row[ok], col[ok], face[ok], x[ok], y[ok], z[ok]
            m = _sample(maps, x * n, y * n)
            seen = z > depth[np.minimum((y * n).astype(int), H - 1), np.minimum((x * n).astype(int), W - 1)] - 0.02
            a = np.clip((face - 0.2) / 0.35, 0, 1)
            g = seen * m[:, 3] * a * a * (3 - 2 * a)
            k = np.flatnonzero(g > np.maximum(weight[row, col], 0.004))
            acc[row[k], col[k]] = np.clip(_sample(photo, x[k] + m[k, 4], y[k] + m[k, 5]) * m[k, :3], 0, 255)
            weight[row[k], col[k]] = g[k]
        for top in range(0, size, 256):                  # bellek için şerit şerit
            g = weight[top:top + 256, :, None]
            out[top:top + 256] = np.round(out[top:top + 256] * (1 - g) + acc[top:top + 256] * g)
        p.material['baseColorTexture'] = Image.fromarray(out)


def restore_photo(parts, photo_path):
    """(uygulandı mı, açıklama). Doku yoksa, arka plan ayrılamazsa ya da açı bulunamazsa dokunmaz."""
    if not parts or any(p.uv is None or 'baseColorTexture' not in p.material for p in parts):
        return False, 'doku yok'
    img = Image.open(photo_path)
    mask = photo_mask(img)
    if mask is None:
        return False, 'arka plan düz değil'
    cam, found = find_cameras(parts, img, mask)
    looks = sorted((Look(parts, img, mask, cam, q) for q, fit in found if fit > 0.65), key=lambda k: -k.score)
    if not looks:
        return False, 'açı bulunamadı'
    best = looks[0]
    note = f'benzerlik {best.alike:.2f}, örtüşme {best.overlap:.2f}'
    if best.alike < 0.65 or best.overlap < 0.76 or best.cover < 0.9:
        return False, 'emin değil: ' + note
    project_photo(parts, img, mask, cam, best)
    return True, note


# ------------------------------------------------------------ gölge levhası

def drop_shadow_slab(parts):
    """Ayakların altındaki ince, koyu ve renksiz gölge levhasını siler. Silinen üçgen sayısını döndürür."""
    from scipy import ndimage
    lo, hi = _extent(parts)
    H = float(hi[1] - lo[1])
    foot = float(np.hypot(hi[0] - lo[0], hi[2] - lo[2]))
    if H < 0.5 * foot:
        return 0                                        # yatay nesnelerde (araba, tabak) taban gerçektir
    removed = 0
    for p in parts:
        if p.uv is None or 'baseColorTexture' not in p.material:
            continue                                    # rengi bilinmeyen levha gerçek bir kaide olabilir
        t = p.v[p.f]
        c = t.mean(1)
        n = np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0])
        a = np.linalg.norm(n, axis=1)
        up = np.abs(n[:, 1]) / np.maximum(a, 1e-12)
        low = c[:, 1] < lo[1] + 0.035 * H
        flat = low & (up > 0.8)
        if a[flat].sum() < 0.04 * a.sum():
            continue                                    # yalnızca ayak tabanları
        # Üstünde gövde (bacak) bulunan yerler ayaktır; levhanın geri kalanının üstü boştur.
        cell = 0.012 * H
        key = lambda v: np.floor((v[:, [0, 2]] - lo[[0, 2]]) / cell).astype(int)      # noqa: E731
        shape = tuple(np.ceil((hi[[0, 2]] - lo[[0, 2]]) / cell).astype(int) + 3)
        above = np.zeros(shape, bool)
        mid = p.v[(p.v[:, 1] > lo[1] + 0.035 * H) & (p.v[:, 1] < lo[1] + 0.10 * H)]
        k = key(mid)
        above[k[:, 0], k[:, 1]] = True
        above = ndimage.binary_fill_holes(ndimage.binary_dilation(above, iterations=2))
        k = key(c)
        inside = above[np.clip(k[:, 0], 0, shape[0] - 1), np.clip(k[:, 1], 0, shape[1] - 1)]
        slab = (t[:, :, 1].max(1) < lo[1] + 0.045 * H) & ~inside
        if a[slab].sum() < 0.03 * a.sum():
            continue
        tex = np.asarray(p.material['baseColorTexture'].convert('RGB').resize((512, 512), Image.BOX), np.float32)
        uv = p.uv[p.f[slab]].mean(1)
        rgb = tex[np.clip((1 - uv[:, 1]) * 512, 0, 511).astype(int), np.clip(uv[:, 0] * 512, 0, 511).astype(int)]
        dark = (rgb.max(1) < 110) & (np.ptp(rgb, axis=1) < 45)
        if a[slab][dark].sum() < 0.8 * a[slab].sum():
            continue                                    # renkli ya da açık renkli taban: kaide, kaykay, halı
        p.f = p.f[~slab]
        _compact(p)
        removed += int(slab.sum())
    return removed


# ------------------------------------------------------------------ giriş

def improve(source, photo_path, target):
    """Üretilen modeli kaynak fotoğrafıyla iyileştirip target'a yazar.

    sharp: fotoğraf dokuya işlendi mi; slab: silinen gölge üçgeni sayısı; note: sonuç ya da nedeni.
    İkisi de olmadıysa dosya yazılmaz.
    """
    parts = load(source)
    shrink_textures(parts, 2048)
    sharp, note = restore_photo(parts, photo_path)
    slab = drop_shadow_slab(parts)
    if sharp or slab:
        write_glb(parts, target, quality=95)
    return {'sharp': sharp, 'slab': slab, 'note': note}
