"""NOVA 3D AI - model işleme: optimizasyon, otomatik kemik, animasyon, dışa aktarma.

GPU gerektirmez. Tek giriş noktası convert() işlevidir.
Eksenler glTF ile aynıdır: +Y yukarı, +Z ön, karakterin solu +X.
"""
import io
import json
import os
import struct
import zipfile
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

# Boyut seçeneği -> (hedef üçgen sayısı, en büyük doku kenarı)
SIZES = {'Mobil': (10_000, 1024), 'Oyun': (30_000, 2048), 'Orijinal': (None, None)}
# 'Orijinal' seçiliyken bile aşılmayan sınır: 512 MB bellekli sunucu bundan büyük modeli işleyemez.
MAX_FACES = int(os.getenv('MAX_FACES', '200000'))
HUMAN_CLIPS = ('Bekleme', 'Yürüme', 'Koşma', 'El sallama', 'Parmaklar', 'Zıplama', 'Dans',
               'Kılıç', 'Savunma', 'Darbe', 'Düşme')
OBJECT_CLIPS = ('Dönme', 'Süzülme', 'Zıplama')
FPS = 24


class ModelError(ValueError):
    """Kullanıcıya olduğu gibi gösterilebilecek hata."""


@dataclass
class Part:
    v: np.ndarray                      # (N,3) konum
    f: np.ndarray                      # (M,3) üçgen
    uv: np.ndarray | None = None       # trimesh düzeni: V yukarı
    color: np.ndarray | None = None    # (N,4) uint8
    material: dict = field(default_factory=dict)


# --------------------------------------------------------------- yükleme

def _material(visual):
    from trimesh.visual.material import PBRMaterial
    mat = getattr(visual, 'material', None)
    if mat is None:
        return {}
    if not isinstance(mat, PBRMaterial):
        try:
            mat = mat.to_pbr()
        except Exception:
            return {}
    out = {}
    for key in ('baseColorTexture', 'metallicRoughnessTexture', 'normalTexture',
                'occlusionTexture', 'emissiveTexture'):
        if getattr(mat, key, None) is not None:
            out[key] = getattr(mat, key)
    if mat.baseColorFactor is not None:
        c = np.asarray(mat.baseColorFactor, float)
        out['baseColorFactor'] = (c / 255 if c.max() > 1 else c).tolist()
    if mat.emissiveFactor is not None:
        out['emissiveFactor'] = np.clip(np.asarray(mat.emissiveFactor, float), 0, 1).tolist()
    for key in ('metallicFactor', 'roughnessFactor', 'alphaCutoff'):
        if getattr(mat, key, None) is not None:
            out[key] = float(getattr(mat, key))
    if mat.alphaMode in ('MASK', 'BLEND'):
        out['alphaMode'] = mat.alphaMode
    if mat.doubleSided:
        out['doubleSided'] = True
    return out


def load(path):
    import trimesh
    try:
        scene = trimesh.load(str(path), force='scene', process=False)
    except Exception as e:
        raise ModelError('Model dosyası okunamadı, bozuk veya desteklenmeyen biçimde olabilir.') from e
    parts = []
    for node in scene.graph.nodes_geometry:
        matrix, name = scene.graph[node]
        g = scene.geometry[name]
        if not isinstance(g, trimesh.Trimesh) or not len(g.faces):
            continue
        v = np.asarray(g.vertices, np.float64) @ matrix[:3, :3].T + matrix[:3, 3]
        f = np.asarray(g.faces).astype(np.int32)
        if np.linalg.det(matrix[:3, :3]) < 0:
            f = f[:, ::-1]
        uv = color = None
        if g.visual.kind == 'texture' and g.visual.uv is not None and len(g.visual.uv) == len(v):
            uv = np.asarray(g.visual.uv, np.float64)
        elif g.visual.kind == 'vertex':
            color = np.asarray(g.visual.vertex_colors, np.uint8)
        elif g.visual.kind == 'face':          # yüz rengi: köşeleri ayırıp köşe rengine çevir
            color = np.repeat(np.asarray(g.visual.face_colors, np.uint8), 3, axis=0)
            v, f = v[f.ravel()], np.arange(len(f) * 3).reshape(-1, 3)
        parts.append(Part(v, f, uv, color, _material(g.visual)))
        g._cache.clear()
    if not parts:
        raise ModelError('Dosyada üçgen yüzey bulunamadı.')
    return parts


def faces_total(parts):
    return sum(len(p.f) for p in parts)


# ----------------------------------------------------------- yardımcılar

def _weld(v, tol):
    """Aynı konumdaki köşelere ortak numara verir."""
    lo = v.min(0)
    tol = max(tol, float((v.max(0) - lo).max()) / 2_000_000)      # üç eksen tek int64'e sığsın
    key = np.zeros(len(v), np.int64)
    for a in range(3):
        key = (key << 21) | np.rint((v[:, a] - lo[a]) / tol).astype(np.int64)
    return np.unique(key, return_inverse=True)[1].ravel()


def _extent(parts):
    lo = np.min([p.v.min(0) for p in parts], axis=0)
    hi = np.max([p.v.max(0) for p in parts], axis=0)
    return lo, hi


def _compact(p):
    used = np.zeros(len(p.v), bool)
    used[p.f.ravel()] = True
    remap = np.cumsum(used) - 1
    p.v, p.f = p.v[used], remap[p.f]
    p.uv = None if p.uv is None else p.uv[used]
    p.color = None if p.color is None else p.color[used]
    return p


def _normals(v, f, weld):
    """UV dikişlerinde kırılma göstermeyen yumuşak normaller."""
    fn = np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]])
    n = weld.max() + 1
    w = weld[f]
    acc = np.stack([sum(np.bincount(w[:, c], fn[:, a], n) for c in range(3)) for a in range(3)], 1)
    ln = np.linalg.norm(acc, axis=1, keepdims=True)
    acc = np.where(ln > 1e-20, acc / np.maximum(ln, 1e-20), [0.0, 1.0, 0.0])
    return acc[weld]


# ---------------------------------------------------------- optimizasyon

def _drop_floaters(p, diag):
    """Ana gövdeden kopuk, çok küçük parçaları siler."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    w = _weld(p.v, diag * 1e-6)
    a, b = w[p.f[:, [0, 1]]].ravel('F'), w[p.f[:, [1, 2]]].ravel('F')
    half = len(p.f)
    i, j = np.r_[a[:half], a[half:]], np.r_[b[:half], b[half:]]
    n = w.max() + 1
    count, label = connected_components(coo_matrix((np.ones(len(i), bool), (i, j)), (n, n)), directed=False)
    if count == 1:
        return p
    vl = label[w]
    lo, hi = np.full((count, 3), np.inf), np.full((count, 3), -np.inf)
    np.minimum.at(lo, vl, p.v)
    np.maximum.at(hi, vl, p.v)
    keep = np.linalg.norm(hi - lo, axis=1) > 0.03 * diag
    if keep.all() or not keep.any():
        return p
    p.f = p.f[keep[vl[p.f[:, 0]]]]
    return _compact(p)


def _decimate_plain(p, target, diag):
    """Dokusuz yüzey: hızlı kuadrik sadeleştirme."""
    import fast_simplification
    w = _weld(p.v, diag * 1e-6)
    _, first = np.unique(w, return_index=True)
    v, f = p.v[first].astype(np.float32), w.astype(np.int32)[p.f]
    material, p.v, p.f = p.material, None, None         # büyük ham modeli bellekte tutma
    del w, first
    f = f[(f[:, 0] != f[:, 1]) & (f[:, 1] != f[:, 2]) & (f[:, 0] != f[:, 2])]
    if len(f) > 400_000:                                # çok sık modelde önce ızgara birleştirme (az bellek)
        area = 0.5 * sum(np.linalg.norm(np.cross(v[t[:, 1]] - v[t[:, 0]], v[t[:, 2]] - v[t[:, 0]]), axis=1).sum()
                         for t in np.array_split(f, 20))
        lo, cell = v.min(0), float(np.sqrt(area / 170_000))
        key = np.zeros(len(v), np.int64)
        for a in range(3):
            key = (key << 21) | ((v[:, a] - lo[a]) / cell).astype(np.int64)
        c = np.unique(key, return_inverse=True)[1].ravel()
        n = np.bincount(c)
        v = np.stack([np.bincount(c, v[:, a]) / n for a in range(3)], 1).astype(np.float32)
        f = c.astype(np.int32)[f]
        f = f[(f[:, 0] != f[:, 1]) & (f[:, 1] != f[:, 2]) & (f[:, 0] != f[:, 2])]
        del key, c, n
    if len(f) > target:
        v, f = fast_simplification.simplify(v, f, target_count=int(target))
    return _compact(Part(v.astype(np.float64), f.astype(np.int64), material=material))


def _decimate_attr(p, target, diag):
    """Dokulu yüzey: köşe birleştirme. Dikiş köşeleri kilitlidir, bu yüzden doku kaymaz.

    Her turda birbirine komşu olmayan en ucuz köşeler, bir komşusunun üstüne çekilir.
    """
    from scipy.sparse import csr_matrix
    v, f = p.v, p.f.astype(np.int64)
    n = len(v)
    w = _weld(v, diag * 1e-6)
    f = f[(w[f[:, 0]] != w[f[:, 1]]) & (w[f[:, 1]] != w[f[:, 2]]) & (w[f[:, 0]] != w[f[:, 2]])]
    locked = np.bincount(w)[w] > 1
    e = np.sort(np.concatenate([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]]), axis=1)
    _, inv, cnt = np.unique(e[:, 0] * n + e[:, 1], return_inverse=True, return_counts=True)
    locked[e[cnt[inv.ravel()] != 2].ravel()] = True

    def plane_quadrics(f):
        c = np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]])
        a = np.linalg.norm(c, axis=1)
        c = c / np.maximum(a, 1e-30)[:, None]
        pl = np.c_[c, -np.einsum('ij,ij->i', c, v[f[:, 0]])]
        return np.einsum('i,ij,ik->ijk', a, pl, pl).reshape(-1, 16)

    q = plane_quadrics(f)
    Q = np.zeros((n, 16))
    for c in range(3):
        for k in range(16):
            Q[:, k] += np.bincount(f[:, c], q[:, k], n)
    del q
    banned = np.empty(0, np.int64)
    attr = p.uv
    col = None if p.color is None else p.color.astype(float) / 255
    for _ in range(200):
        need = (len(f) - target + 1) // 2
        if need <= 0:
            break
        src = np.concatenate([f[:, 0], f[:, 1], f[:, 2], f[:, 1], f[:, 2], f[:, 0]])
        dst = np.concatenate([f[:, 1], f[:, 2], f[:, 0], f[:, 0], f[:, 1], f[:, 2]])
        ok = ~locked[src]
        key = np.unique(src[ok] * n + dst[ok])
        key = key[~np.isin(key, banned)]
        if not len(key):
            break
        src, dst = key // n, key % n
        h = np.c_[v[dst], np.ones(len(dst))]
        cost = np.einsum('ij,ijk,ik->i', h, Q[src].reshape(-1, 4, 4), h)
        cost = np.maximum(cost, 0) + 1e-6 * np.sum((v[src] - v[dst]) ** 2, 1) ** 2
        if col is not None:
            cost += 0.02 * np.sum((col[src] - col[dst]) ** 2, 1) * np.sum((v[src] - v[dst]) ** 2, 1) ** 2
        order = np.lexsort((cost, src))
        src, dst, cost = src[order], dst[order], cost[order]
        first = np.r_[True, src[1:] != src[:-1]]
        src, dst, cost = src[first], dst[first], cost[first]

        # Her yüzde en çok bir köşe hareket edebilir.
        rank = np.full(n, n + 1, np.int64)
        rank[src[np.argsort(cost, kind='stable')]] = np.arange(len(src))
        rank[rank > max(len(src) * 0.35, min(need, 64))] = n + 1
        fmin = rank[f].min(1)
        win = rank <= n
        for c in range(3):
            lose = rank[f[:, c]] != fmin
            win[f[lose, c]] = False
        sel = win[src]
        src, dst = src[sel], dst[sel]
        if not len(src):
            break
        to = np.arange(n)
        to[src] = dst

        # Ters dönen yüz ve bozulan topoloji denetimi.
        moved = win[f].any(1)
        fo = f[moved]
        fn = to[fo]
        live = (fn[:, 0] != fn[:, 1]) & (fn[:, 1] != fn[:, 2]) & (fn[:, 0] != fn[:, 2])
        who = np.where(win[fo[:, 0]], fo[:, 0], np.where(win[fo[:, 1]], fo[:, 1], fo[:, 2]))
        a = np.cross(v[fo[:, 1]] - v[fo[:, 0]], v[fo[:, 2]] - v[fo[:, 0]])
        b = np.cross(v[fn[:, 1]] - v[fn[:, 0]], v[fn[:, 2]] - v[fn[:, 0]])
        la, lb = np.linalg.norm(a, axis=1), np.linalg.norm(b, axis=1)
        flip = np.einsum('ij,ij->i', a, b) < 0.5 * la * lb
        if attr is not None:
            def area2(t):
                x, y = attr[t[:, 1]] - attr[t[:, 0]], attr[t[:, 2]] - attr[t[:, 0]]
                return x[:, 0] * y[:, 1] - x[:, 1] * y[:, 0]
            flip |= area2(fo) * area2(fn) < 0
        bad = np.zeros(n, bool)
        bad[who[flip & live]] = True
        A = csr_matrix((np.ones(6 * len(f), np.int32),
                        (np.concatenate([f[:, 0], f[:, 1], f[:, 2], f[:, 1], f[:, 2], f[:, 0]]),
                         np.concatenate([f[:, 1], f[:, 2], f[:, 0], f[:, 0], f[:, 1], f[:, 2]]))), (n, n))
        A.data[:] = 1
        common = np.asarray(A[src].multiply(A[dst]).sum(1)).ravel()
        bad[src[common != 2]] = True
        banned = np.r_[banned, src[bad[src]] * n + dst[bad[src]]]
        good = ~bad[src]
        src, dst = src[good], dst[good]
        if len(src) > need:
            best = np.argsort(rank[src])[:need]
            src, dst = src[best], dst[best]
        if not len(src):
            continue
        to = np.arange(n)
        to[src] = dst
        np.add.at(Q, dst, Q[src])
        f = to[f]
        f = f[(f[:, 0] != f[:, 1]) & (f[:, 1] != f[:, 2]) & (f[:, 0] != f[:, 2])]
    p.f = f
    return _compact(p)


def shrink_textures(parts, limit, resample=1):
    """Dokuları en çok limit piksele indirir. JPEG'ler belleği şişirmemek için doğrudan küçük açılır."""
    while True:
        img = next((v for p in parts for v in p.material.values() if hasattr(v, 'resize') and max(v.size) > limit), None)
        if img is None:
            return
        size = tuple(max(1, round(n * limit / max(img.size))) for n in img.size)
        if hasattr(img, 'draft'):
            img.draft(None, (limit, limit))
        new = img if img.size == size else img.resize(size, resample)
        for p in parts:
            for key in [k for k, v in p.material.items() if v is img]:
                p.material[key] = new


def optimize(parts, size):
    target, tex = SIZES[size]
    lo, hi = _extent(parts)
    diag = float(np.linalg.norm(hi - lo)) or 1.0
    total = faces_total(parts)
    goal_total = target or MAX_FACES
    if total > goal_total:
        for n, p in enumerate(parts):
            goal = max(int(goal_total * len(p.f) / total), 12)
            plain = p.uv is None and p.color is None
            parts[n] = (_decimate_plain if plain else _decimate_attr)(p, goal, diag)
    if target is None:
        return parts
    if len(parts) == 1:
        parts[0] = _drop_floaters(parts[0], diag)
    shrink_textures(parts, tex)
    return parts


# --------------------------------------------------------- otomatik kemik

@dataclass
class Rig:
    names: list
    parent: list
    joints: np.ndarray      # (B,3) dinlenme konumu
    tails: np.ndarray       # (B,3) kemik ucu
    kind: str               # 'İnsan' | 'Nesne'
    weights: list = None    # parça başına (N,4) kemik no, (N,4) ağırlık
    info: dict = field(default_factory=dict)


HUMAN_BONES = [('Hips', None), ('Spine', 'Hips'), ('Spine1', 'Spine'), ('Neck', 'Spine1'), ('Head', 'Neck')]
for _s in ('Left', 'Right'):
    HUMAN_BONES += [(_s + 'Shoulder', 'Spine1'), (_s + 'Arm', _s + 'Shoulder'), (_s + 'ForeArm', _s + 'Arm'),
                    (_s + 'Hand', _s + 'ForeArm'), (_s + 'UpLeg', 'Hips'), (_s + 'Leg', _s + 'UpLeg'),
                    (_s + 'Foot', _s + 'Leg'), (_s + 'ToeBase', _s + 'Foot')]


def _surface_samples(v, f, step):
    """Her üçgeni en fazla `step` aralıklı noktalarla örnekler."""
    t = v[f]
    edge = np.sqrt(np.max([np.sum((t[:, i] - t[:, (i + 1) % 3]) ** 2, 1) for i in range(3)], axis=0))
    n = np.clip(np.ceil(edge / step), 1, 400).astype(int)
    for k in np.unique(n):
        a, b = np.meshgrid(np.arange(k + 1), np.arange(k + 1), indexing='ij')
        m = a + b <= k
        bary = np.c_[a[m], b[m], k - a[m] - b[m]] / k
        tri = t[n == k]
        block = max(1, 400_000 // len(bary))
        for s in range(0, len(tri), block):
            yield np.einsum('kc,tcd->tkd', bary, tri[s:s + block]).reshape(-1, 3)


class Solid:
    """Modelin dolu voksel hâli ve içinden geçen en kısa yol çizgesi."""

    def __init__(self, v, f, res=128, limit=90_000, open_end=False):
        from scipy import ndimage
        lo, hi = v.min(0), v.max(0)
        while True:
            self.h = float((hi - lo).max()) / res
            self.lo = lo - 1.5 * self.h
            shape = np.ceil((hi - self.lo) / self.h).astype(int) + 2
            g = np.zeros(shape, bool)
            for pts in _surface_samples(v, f, self.h * 0.7):
                i = ((pts - self.lo) / self.h).astype(int)
                g[i[:, 0], i[:, 1], i[:, 2]] = True
            g = ndimage.binary_fill_holes(g)
            # Küçük deliklere karşı: dilim dilim de doldur (iki eksende dolu çıkan voksel içeridedir).
            ya = np.stack([ndimage.binary_fill_holes(g[:, k]) for k in range(shape[1])], 1)
            za = np.stack([ndimage.binary_fill_holes(g[:, :, k]) for k in range(shape[2])], 2)
            xa = np.stack([ndimage.binary_fill_holes(g[k]) for k in range(shape[0])], 0)
            g |= ya if open_end else (ya.astype(np.int8) + za + xa) >= 2
            if g.sum() <= limit or res <= 24:
                break
            res = max(24, int(res * min(0.9, (limit / g.sum()) ** (1 / 3))))
        self.grid = g
        self.ijk = np.argwhere(g)
        self.pos = self.lo + (self.ijk + 0.5) * self.h
        self.index = np.full(shape, -1, np.int64)
        self.index[g] = np.arange(len(self.ijk))
        self._graph = None

    @property
    def graph(self):
        if self._graph is None:
            self._graph = self.subgraph(np.ones(len(self.ijk), bool))
        return self._graph

    def subgraph(self, mask):
        from scipy.sparse import csr_matrix
        rows, cols, vals = [], [], []
        offs = [(a, b, c) for a in (-1, 0, 1) for b in (-1, 0, 1) for c in (-1, 0, 1) if (a, b, c) > (0, 0, 0)]
        for o in offs:
            j = self.index[tuple((self.ijk + o).T)]
            ok = (j >= 0) & mask
            ok[ok] &= mask[j[ok]]
            rows.append(np.flatnonzero(ok))
            cols.append(j[ok])
            vals.append(np.full(ok.sum(), np.linalg.norm(o) * self.h))
        n = len(self.ijk)
        return csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), (n, n))

    def distance(self, sources, graph=None):
        from scipy.sparse.csgraph import dijkstra
        return dijkstra(self.graph if graph is None else graph, directed=False,
                        indices=np.unique(sources), min_only=True)

    def nearest(self, pts, mask=None):
        from scipy.spatial import cKDTree
        ids = np.arange(len(self.pos)) if mask is None else np.flatnonzero(mask)
        return ids[cKDTree(self.pos[ids]).query(np.atleast_2d(pts))[1]]


def _trace_arm(s, side, root, cx, H, length):
    """Gövdeye yapışık kolu yatay kesitlerle omuzdan aşağı izler.

    Her kesitte o yandaki en dıştaki kalın parça koldur: kesitin x boyunca kalınlık profilinde dışarıdan gelen
    ilk tepe kolun ortasıdır. Oluk yoksa (kalın ceket) dış yüzeyden bir kol yarıçapı içeri alınır.
    (noktalar, güven 0..1) döndürür; noktalar omuzdan uca doğrudur.
    """
    from scipy import ndimage
    xs = s.lo[0] + (np.arange(s.grid.shape[0]) + 0.5) * s.h
    zs = s.lo[2] + (np.arange(s.grid.shape[2]) + 0.5) * s.h
    lateral = (xs - cx) * side
    r_arm = max(1.5, 0.032 * H / s.h)                   # tipik kol yarıçapı (voksel)
    top = int((root[1] - 0.08 * H - s.lo[1]) / s.h)     # omuz başında kol gövdeden ayrılmaz
    bottom = max(0, int((root[1] - 0.62 * H - s.lo[1]) / s.h))
    pts, groove, prev, radius = [], 0, None, []
    for j in range(min(top, s.grid.shape[1] - 1), bottom, -1):
        sl = s.grid[:, j, :]
        if not sl.any():
            break
        e = ndimage.distance_transform_edt(np.pad(sl, 1))[1:-1, 1:-1]
        full = e.max(1)
        prof = full * (lateral > 0.035 * H)
        cols = np.flatnonzero(prof > 0.5)
        if not len(cols):
            break
        order = cols[np.argsort(-lateral[cols])]         # dıştan içe
        outer = order[0]
        found = None
        walk = [c for c in range(outer, outer - side * 999, -side) if 0 <= c < len(prof) and lateral[c] > 0][:int(2.4 * r_arm) + 2]
        for a, b in zip(walk[1:-1], walk[2:]):          # dıştan içe ilk belirgin tepe
            if full[a] >= 1.0 and full[a] >= full[walk[walk.index(a) - 1]] and full[b] < full[a] - 0.6:
                found = a
                break
        if found is not None:
            groove += 1
            c = found
        else:
            c = walk[min(len(walk) - 1, int(round(r_arm)))]
        x = xs[c]
        z = zs[int(np.argmax(e[c]))]
        radius.append(e[c].max() * s.h)
        y = s.lo[1] + (j + 0.5) * s.h
        q = np.array([x, y, z])
        if prev is not None and np.hypot(*(q - prev)[[0, 2]]) > max(3 * s.h, 0.045 * H):
            radius.pop()
            break                                       # el bitti, uyluğa ya da eteğe atladı
        pts.append(q)
        prev = q
        arc = np.linalg.norm(np.diff(np.r_[[root], pts], axis=0), axis=1).sum()
        if arc > 1.05 * length:
            break
    if len(pts) < 4:
        return None, 0.0, 0.0
    pts = np.array(pts)
    if len(pts) >= 5:                                   # voksel basamaklarını yumuşat: yol boyu şişmesin
        from scipy.ndimage import uniform_filter1d
        for i in (0, 2):
            pts[:, i] = uniform_filter1d(pts[:, i], min(7, len(pts) | 1 if len(pts) % 2 else len(pts) - 1), mode='nearest')
    return pts, min(1.0, groove / len(pts)), float(np.median(radius[:max(3, len(radius) // 3)]))


def _along(root, pts, length, marks):
    """Omuzdan başlayan çizgi üzerinde verilen yay uzunluklarındaki noktalar (sonunda düz uzatır)."""
    line = np.r_[[root], pts]
    seg = np.linalg.norm(np.diff(line, axis=0), axis=1)
    cum = np.r_[0, np.cumsum(seg)]
    out = []
    for k in marks:
        d = k * length
        if d <= cum[-1]:
            i = min(int(np.searchsorted(cum, d, 'right')) - 1, len(seg) - 1)
            u = (d - cum[i]) / max(seg[i], 1e-9)
            out.append(line[i] + u * (line[i + 1] - line[i]))
        else:
            tail = line[-1] - line[max(0, len(line) - 6)]
            tail = tail / max(np.linalg.norm(tail), 1e-9)
            out.append(line[-1] + tail * (d - cum[-1]))
    return out


def _find_human(s):
    """İnsan biçimli gövdede eklem yerlerini bulur; uymuyorsa ModelError verir."""
    from scipy import ndimage
    P, H = s.pos, float(np.ptp(s.pos[:, 1]) + s.h)
    y0 = P[:, 1].min() - s.h / 2
    y = (P[:, 1] - y0) / H                              # 0 = taban, 1 = tepe
    width, depth = np.ptp(P[:, 0]) / H, np.ptp(P[:, 2]) / H
    if depth > 0.95 or width > 1.5 or width < 0.12:
        raise ModelError('oranlar insan vücuduna benzemiyor')
    level = s.ijk[:, 1] - s.ijk[:, 1].min()
    L = level.max() + 1
    cx = float(np.median(P[(y > 0.5), 0]))

    # Bacaklar: tabandan yukarı, orta çizginin iki yanında ayrı duran kesitler.
    split = np.zeros(L, bool)
    for k in range(L):
        sl = s.grid[:, k + s.ijk[:, 1].min(), :]
        lab, c = ndimage.label(sl, np.ones((3, 3)))
        if c < 2:
            continue
        area = ndimage.sum(sl, lab, range(1, c + 1))
        mid = np.array(ndimage.center_of_mass(sl, lab, range(1, c + 1)))
        mx = s.lo[0] + (mid[:, 0] + 0.5) * s.h - cx
        big = area >= 0.12 * area.sum()
        split[k] = (big & (mx < -0.01 * H)).any() and (big & (mx > 0.01 * H)).any() \
            and not (big & (np.abs(mx) <= 0.01 * H)).any()
        if not split[k] and big.sum() == 2 and (np.abs(mx[big]) < 0.1 * H).all():
            # Adım atan (önde-arkada) bacaklar: iki kesit ortada ama önden arkaya ayrık.
            split[k] = np.ptp(mid[big, 1]) * s.h > 0.06 * H
    low = split[int(0.08 * L):int(0.62 * L)]
    crotch, legs_apart = 0.47, False
    if low.mean() > 0.25:
        runs, start = [], None
        for i, on in enumerate(np.r_[low, False]):
            if on and start is None:
                start = i
            elif not on and start is not None:
                runs.append((start, i))
                start = None
        merged = [list(runs[0])]
        for a, b in runs[1:]:                           # küçük temasları (diz vb.) yok say
            if a - merged[-1][1] <= 0.05 * L:
                merged[-1][1] = b
            else:
                merged.append([a, b])
        a, b = max(merged, key=lambda r: r[1] - r[0])
        top = (b + int(0.08 * L)) / L
        if b - a > 0.10 * L and 0.15 <= top <= 0.60:
            crotch, legs_apart = top, True

    def blob(mask):                                     # maskedeki bağlı parçalar
        from scipy.sparse.csgraph import connected_components
        ids = np.flatnonzero(mask)
        lab = np.full(len(P), -1)
        lab[ids] = connected_components(s.graph[ids][:, ids], directed=False)[1]
        return lab

    lab = blob(y < crotch)
    feet = np.unique(lab[(y < 0.06) & (np.abs(P[:, 0] - cx) < 0.3 * H)])
    feet = feet[feet >= 0]
    leg = np.isin(lab, feet)
    two_legs = {}
    if legs_apart and len(feet) == 2:                   # her bacak ayrı parça: yanı ortalamasına göre
        a, b = (lab == feet[0]), (lab == feet[1])
        if min(a.sum(), b.sum()) > 0.25 * max(a.sum(), b.sum()):
            hi_x = a if P[a, 0].mean() > P[b, 0].mean() else b
            two_legs = {1: hi_x, -1: b if hi_x is a else a}

    # Boyun: orta sütunda, altında ve üstünde daha kalın kesit bulunan en ince yer.
    core = np.abs(P[:, 0] - cx) < 0.13 * H
    area = np.bincount(level[core], minlength=L).astype(float)
    area = ndimage.uniform_filter1d(area, max(1, round(L * 0.02)))
    lo_k, hi_k = int(max(crotch + 0.12, 0.45) * L), int(0.93 * L)
    above = np.maximum.accumulate(area[::-1])[::-1]
    below = np.array([area[int(crotch * L):k + 1].max() for k in range(lo_k, hi_k)])
    score = np.minimum(above[lo_k:hi_k], below) / np.maximum(area[lo_k:hi_k], 1)
    # Bel de incelebilir; boyun mutlak olarak daha ince ve daha yukarıdadır.
    prior = np.interp(np.arange(lo_k, hi_k) / L, [0.45, 0.72], [0.55, 1.0])
    cost = np.where(score > 1.25, area[lo_k:hi_k] / prior, np.inf)
    best = int(np.argmin(cost))
    neck_found = bool(np.isfinite(cost[best]))
    neck = (lo_k + best + 0.5) / L if neck_found else 0.85

    def slice_center(level_y, mask, band=0.02):
        m = mask & (np.abs(y - level_y) < band)
        for grow in (2, 4, 8):
            if m.any():
                break
            m = mask & (np.abs(y - level_y) < band * grow)
        return P[m].mean(0) if m.any() else np.array([cx, y0 + level_y * H, np.median(P[:, 2])])

    trunk = core & ~leg

    seen = {'head': np.zeros(len(P), bool)}

    def find_arms(neck):
        """Baş ve bacaklar çıkarılınca gövdeden en uzak uçlar ellerdir."""
        chest_y = crotch + 0.62 * (neck - crotch)
        up = blob(y > neck + 0.02)
        crown = up[core & (y > 0.5 * (1 + neck))]
        crown = crown[crown >= 0]
        head = up == np.bincount(crown).argmax() if len(crown) else np.zeros(len(P), bool)
        if (np.abs(P[head, 0] - cx) > 0.33 * H).any():  # yukarı kalkmış kol başa değiyor
            head &= np.abs(P[:, 0] - cx) < 0.16 * H
        seen['head'] = head
        body = ~leg & ~head
        if not body.any():
            return {}
        sub = s.subgraph(body)
        D = s.distance(s.nearest(slice_center(chest_y, trunk), body), sub)
        D[~np.isfinite(D)] = -1
        arms = {}
        for side in (1, -1):
            half = body & ((P[:, 0] - cx) * side > 0.10 * H) & (D > 0)
            if not half.any():
                continue
            tip = np.flatnonzero(half)[np.argmax(D[half])]
            T = s.distance([tip], sub)
            T[~np.isfinite(T)] = np.inf
            ring = np.bincount((T[np.isfinite(T)] / s.h).astype(int)).astype(float)
            ring = ndimage.uniform_filter1d(ring, 3)
            base = None
            for k in range(int(0.12 * H / s.h), min(int(0.55 * H / s.h), len(ring) - 1)):
                if ring[k] > 2.0 * np.median(ring[int(0.05 * H / s.h):k + 1]):
                    base = k * s.h
                    break
            if base is None or base < 0.14 * H:
                continue                                # kol gövdeye yapışık

            def ring_center(d, T=T, outer=(P[:, 0] - cx) * side > 0.02 * H):
                m = (np.abs(T - d) < 1.5 * s.h) & outer
                return P[m if m.any() else [np.argmin(np.abs(T - d))]].mean(0)
            arms[side] = dict(tip=P[tip], base=base, pit=ring_center(base - 1.5 * s.h), ring=ring_center, region=T <= base)
        return arms

    # Kalın yakalı/kasklı modelde boyun diye bel seçilebilir. Bu durumda baştan aşağı inerken
    # genişliğin birden arttığı yer omuzdur.
    base_j = s.ijk[:, 1].min()
    ci = int((cx - s.lo[0]) / s.h)
    side_comps = {1: [], -1: []}                        # gövdeden ayrı duran yan kesitler (kollar)
    wide = np.zeros(L)
    for k in range(int(0.3 * L), L):
        sl = s.grid[:, k + base_j, :]
        lab2, c = ndimage.label(sl, np.ones((3, 3)))
        if not c:
            continue
        mid = [np.array(ndimage.center_of_mass(lab2 == q)) for q in range(1, c + 1)]
        main = int(np.argmin([np.abs(np.flatnonzero((lab2 == q).any(1)) - ci).min() - 0.001 * (lab2 == q).sum()
                              for q in range(1, c + 1)]))
        xs = np.flatnonzero((lab2 == main + 1).any(1))
        wide[k] = np.ptp(xs) + 1
        for q in range(c):
            off = s.lo[0] + (mid[q][0] + 0.5) * s.h - cx
            if q != main and abs(off) > 0.5 * wide[k] * s.h and (lab2 == q + 1).sum() >= 3:
                side_comps[1 if off > 0 else -1].append(
                    (k, s.lo[0] + (mid[q][0] + 0.5) * s.h, s.lo[2] + (mid[q][1] + 0.5) * s.h))
    if neck < 0.75:
        for k in range(int(0.93 * L), int((neck + 0.05) * L), -1):
            if wide[k] >= 1.6 * np.median(wide[k + int(0.03 * L):k + int(0.10 * L) + 1]) and wide[k] >= 0.18 * L:
                neck, neck_found = min((k + 0.5) / L + 0.02, 0.9), False
                break
    arms = find_arms(neck)

    J = {}
    trunk_len = neck - crotch
    head = seen['head']
    narrow = trunk & (np.abs(P[:, 0] - cx) < 0.09 * H)  # kollar girmesin
    for name, t in (('Hips', 0.10), ('Spine', 0.36), ('Spine1', 0.62), ('Neck', 0.98)):
        yy = crotch + t * trunk_len
        c = slice_center(yy, narrow | (head if name == 'Neck' else False))
        J[name] = np.array([cx if name == 'Hips' else c[0], y0 + yy * H, c[2]])
    head_y = neck + 0.18 * (1 - neck)
    J['Head'] = np.array([cx, y0 + head_y * H, slice_center(head_y, core)[2]])
    top = np.array([cx, y0 + H, J['Head'][2]])
    if head.sum() > 20:                                 # eğik baş: boyundan başın ortasına doğru
        mid = P[head].mean(0)
        u = mid - J['Neck']
        if u[1] > 0.02 * H:
            u /= np.linalg.norm(u)
            if u[1] > 0.6:                              # en çok ~53° eğim
                J['Head'] = J['Neck'] + u * (J['Head'][1] - J['Neck'][1]) / u[1]
                top = J['Head'] + u * (y0 + H - J['Head'][1]) / u[1]

    # Yön: ayak ucu bileğin önüne taşar.
    foot = leg & (y < 0.035)
    shin = leg & (np.abs(y - 0.12) < 0.03)
    facing = 1.0
    if foot.any() and shin.any():
        mid = P[shin, 2].mean()
        front, back = np.percentile(P[foot, 2], 98) - mid, mid - np.percentile(P[foot, 2], 2)
        if back > front + 0.03 * H:
            facing = -1.0

    half_w = []
    for yy in np.linspace(crotch + 0.5 * trunk_len, crotch + 0.75 * trunk_len, 5):
        m = trunk & (np.abs(y - yy) < 0.015)
        if m.any():
            half_w.append(np.ptp(P[m, 0]) / 2)
    half_w = float(np.median(half_w)) if half_w else 0.1 * H
    sh_y = y0 + (neck - 0.16 * trunk_len) * H
    # Kol boyu (omuzdan parmak ucuna): gövdenin ~1,1 katı; baş büyüdükçe (çizgi karakter) kısalır.
    guess = [0.44 - 1.1 * max(0.0, (1 - neck) - 0.13)] if neck > 0.75 else []
    if legs_apart and 0.38 < crotch < 0.58:
        guess.append(1.1 * trunk_len)
    arm_len = float(np.clip(np.mean(guess), 0.3, 0.48)) * H if guess else 0.55 * trunk_len * H

    def fit_arm(side):
        q = np.array([c for c in side_comps[side] if crotch + 0.03 < c[0] / L < neck - 0.08])
        if len(q) < 0.04 * L:
            return None
        yy = y0 + (q[:, 0] + 0.5) / L * H
        med = np.median(q[:, 1])
        ok = np.abs(q[:, 1] - med) < 0.08 * H
        q, yy = q[ok], yy[ok]
        mid = np.array([q[:, 1].mean(), yy.mean(), q[:, 2].mean()])
        if np.ptp(yy) > 0.12 * H:
            ax, az = np.polyfit(yy, q[:, 1], 1)[0], np.polyfit(yy, q[:, 2], 1)[0]
        else:                                           # kısa aralıkta eğim güvenilmez: omza doğru çiz
            rise = max(sh_y - mid[1], 0.05 * H)
            ax, az = -0.12 * (mid[0] - cx) / rise, (J['Spine1'][2] - mid[2]) / rise
        d = -np.array([np.clip(ax, -0.6, 0.6), 1.0, np.clip(az, -0.6, 0.6)])
        return mid, d / np.linalg.norm(d)
    fits = {side: None if side in arms else fit_arm(side) for side in (1, -1)}
    template, fitted, info_trace, debug_lines = [], [], {}, {}

    def shoulder_y(x, side):
        near = (np.abs(P[:, 0] - x) < 0.02 * H) & (P[:, 1] > sh_y - 0.06 * H) & (P[:, 1] < y0 + (neck + 0.06) * H) & ~head
        if not near.any():
            return sh_y
        out = ((P[:, 0] - cx) * side > half_w) & (np.abs(P[:, 1] - (sh_y - 0.08 * H)) < 1.5 * s.h)     # üst kol kesiti
        thick = np.ptp(P[out, 2]) / 2 if out.sum() > 8 else 0.045 * H
        return float(np.clip(P[near, 1].max() - np.clip(thick, 0.03 * H, 0.075 * H), sh_y - 0.04 * H, sh_y + 0.07 * H))
    traced = {}
    for side in (1, -1):
        tip = arms[side]['tip'] if side in arms else None
        if tip is not None and tip[1] > sh_y - 0.2 * H:
            continue                                    # kalkık ya da yana açık kol: uç bulma yeterli
        root = np.array([cx + side * 0.75 * half_w, sh_y, J['Spine1'][2]])
        line, sure, rad = _trace_arm(s, side, root, cx, H, arm_len)
        if line is None:
            continue
        if tip is not None:                             # sarkan kol: iz elin ucuna varmalı
            if np.linalg.norm(line[-1] - tip) > 0.12 * H or len(line) * s.h < 0.15 * H:
                continue
            region = arms[side]['region']                # iz, uçtan bulunan kolun içinden geçmeli
            ys = P[region, 1]
            mine = line[(line[:, 1] > ys.min()) & (line[:, 1] < ys.max())]
            if len(mine) >= 3 and region[s.nearest(mine)].mean() < 0.6:
                continue
            if tip[1] < line[-1][1]:
                line = np.r_[line, [tip]]
        up_arm = line[:max(4, len(line) // 4)]
        d = up_arm[0] - up_arm[-1]
        d = d / d[1] if d[1] > 1e-9 else np.array([0, 1.0, 0])
        d[0] = np.clip(d[0], -0.5, 0.5)
        d[2] = np.clip(d[2], -0.5, 0.5)
        root = line[0] + d * (sh_y - line[0][1])        # omuz hizası tahmini bu modellerde en isabetlisi
        if abs(root[0] - cx) < 0.5 * half_w:
            root[0] = cx + side * 0.5 * half_w
        traced[side] = (root, line, arm_len)              # izin bittiği yer (bilek mi parmak ucu mu) güvenilmez
        info_trace[side] = round(sure, 2)
        debug_lines[side] = line
    chains = {}
    for side, name in ((int(facing), 'Left'), (-int(facing), 'Right')):
        src = arms.get(side)
        mirror = False
        if src is None and -side in arms and fits[side] is None and traced.get(side) is None:
            src, mirror = arms[-side], True
        if traced.get(side) is not None:                # sarkan ya da gövdeye yapışık kol: kesitlerle izlendi
            root, line, length = traced[side]
            fitted.append(name)
            pts = [root] + _along(root, line, length, (0.42, 0.755, 1.0))
        elif src:
            pit, tip_p = src['pit'].copy(), src['tip'].copy()
            # Omuz eklemi: kol kökünden biraz içeride, omuz yüksekliğinde.
            inner = np.array([cx + np.sign(pit[0] - cx) * 0.75 * half_w, sh_y, J['Spine1'][2]])
            shoulder = 0.5 * pit + 0.5 * inner
            real = side if not mirror else -side
            shoulder[1] = shoulder_y(shoulder[0], real)
            reach = src['base'] + np.linalg.norm(shoulder - pit)
            el_d, wr_d = 0.577 * reach, 0.245 * reach
            elbow = src['ring'](min(el_d, src['base'] - 2 * s.h))
            wrist = src['ring'](wr_d)
            pts = [shoulder, elbow, wrist, tip_p]
            if mirror:
                pts = [np.array([2 * cx - q[0], q[1], q[2]]) for q in pts]
        elif fits[side] is not None or fits[-side] is not None:
            # El kalçaya değiyor ama kol gövdeden ayrı: kol ekseni yan kesitlerden gelir.
            other = fits[side] is None
            mid, d = fits[-side if other else side]
            on = -side if other else side               # other: karşı kolun yansıması
            fitted.append(name)
            root = mid + d * ((sh_y - mid[1]) / d[1])
            root[0] = cx + on * np.clip(abs(root[0] - cx), 0.5 * half_w, 0.2 * H)
            root[1] = shoulder_y(root[0], on)
            arm = arms[-side]['base'] + 0.08 * H if -side in arms else arm_len
            pts = [root + d * arm * k for k in (0, 0.42, 0.755, 1.0)]
            if other:
                pts = [np.array([2 * cx - q[0], q[1], q[2]]) for q in pts]
        else:                                           # kol bulunamadı: gövde yanına şablon kol
            template.append(name)
            x = cx + side * min(half_w * 0.95, 0.13 * H)
            pts = [np.array([x, sh_y - k * arm_len, J['Spine1'][2]]) for k in (0, 0.42, 0.755, 1.0)]
        chains[side] = pts
    # Kollar eşit uzunluktadır: biri ucundan bulunduysa izlenen öbür kolun eklemleri ona göre dizilir.
    for side in (1, -1):
        other = chains.get(-side)
        if traced.get(side) is not None and -side in arms and traced.get(-side) is None and other is not None:
            root, line, _ = traced[side]
            length = float(sum(np.linalg.norm(b - a) for a, b in zip(other[:-1], other[1:])))
            chains[side] = [root] + _along(root, line, length, (0.42, 0.755, 1.0))
    for side, name in ((int(facing), 'Left'), (-int(facing), 'Right')):
        pts = chains[side]
        J[name + 'Shoulder'] = np.array([cx + side * 0.25 * abs(pts[0][0] - cx), pts[0][1], J['Spine1'][2]])
        J[name + 'Arm'], J[name + 'ForeArm'], J[name + 'Hand'], J[name + 'Tip'] = pts

        m = (leg if leg.any() else trunk) & ((P[:, 0] - cx) * side > 0)
        if two_legs:
            m = two_legs[side]
        hip = slice_center(crotch - 0.03, m)
        ankle = slice_center(0.055, m)
        knee = slice_center(0.5 * (crotch + 0.055), m)
        hip_y = y0 + (crotch + 0.06 * trunk_len) * H
        J[name + 'UpLeg'] = np.array([hip[0], hip_y, hip[2]])
        J[name + 'Leg'] = knee
        fm = m & (y < 0.05)
        zs = P[fm, 2] * facing if fm.any() else np.array([ankle[2] * facing + 0.08 * H])
        toe_z = np.percentile(zs, 99) * facing
        heel_z = np.percentile(zs, 1) * facing
        # Bilek topuğa yakındır; uzun ayakkabıda kesit ortası öne kayar.
        if abs(toe_z - heel_z) > 0.1 * H:
            ankle[2] = heel_z + 0.3 * (toe_z - heel_z)
        J[name + 'Foot'] = np.array([ankle[0], y0 + 0.055 * H, ankle[2]])
        fx = P[fm, 0].mean() if fm.any() else ankle[0]
        J[name + 'ToeBase'] = np.array([fx, y0 + 0.02 * H, ankle[2] + 0.6 * (toe_z - ankle[2])])
        J[name + 'ToeTip'] = np.array([fx, y0 + 0.02 * H, toe_z])

    if not legs_apart and not (len(arms) == 2 and neck_found):
        raise ModelError('kol ve bacaklar ayırt edilemedi')
    chest = trunk & (y > crotch + 0.45 * trunk_len) & (y < crotch + 0.7 * trunk_len)
    if chest.sum() > 20 and np.ptp(P[chest, 2]) > 1.7 * np.ptp(P[chest, 0]):
        raise ModelError('model yana dönük duruyor')
    names = [b for b, _ in HUMAN_BONES]
    tails = {'Hips': J['Spine'], 'Spine': J['Spine1'], 'Spine1': J['Neck'], 'Neck': J['Head'], 'Head': top}
    for n in ('Left', 'Right'):
        tails.update({n + 'Shoulder': J[n + 'Arm'], n + 'Arm': J[n + 'ForeArm'], n + 'ForeArm': J[n + 'Hand'],
                      n + 'Hand': J[n + 'Tip'], n + 'UpLeg': J[n + 'Leg'], n + 'Leg': J[n + 'Foot'],
                      n + 'Foot': J[n + 'ToeBase'], n + 'ToeBase': J[n + 'ToeTip']})
    back = {}                                           # yere düşünce değecek sırt ve baş kalınlığı
    for name in ('Hips', 'Spine1', 'Head'):
        m = (np.abs(P[:, 1] - J[name][1]) < 0.025 * H) & (np.abs(P[:, 0] - cx) < 0.06 * H)
        back[name] = float(np.percentile((J[name][2] - P[m, 2]) * facing, 98)) if m.any() else 0.06 * H
    info = dict(H=H, y0=y0, back=back, facing=facing, half_w=half_w, crotch=crotch, neck=neck, legs_apart=legs_apart,
                arms=len(arms), template=template, neck_found=neck_found, fitted=fitted, traced=info_trace, lines=debug_lines, sh_y=sh_y)
    return Rig(names, [None if q is None else names.index(q) for _, q in HUMAN_BONES],
               np.array([J[b] for b in names]), np.array([tails[b] for b in names]), 'İnsan', info=info)


CORE, GATE, SMOOTH = 0.5, 1.8, 8        # gövde çekirdeği, omuz geçidi, ağırlık yumuşatma


def _bind(parts, s, rig):
    """Geodezik voksel bağlama: ağırlık, modelin içinden ölçülen uzaklığa göre dağılır."""
    from scipy.sparse import csr_matrix, diags
    from scipy.spatial import cKDTree
    B = len(rig.names)
    dist = np.empty((len(s.pos), B), np.float32)
    tree = cKDTree(s.pos)
    segs = []
    for b in range(B):
        a, c = rig.joints[b], rig.tails[b]
        k = max(2, int(np.ceil(np.linalg.norm(c - a) / (s.h * 0.5))))
        segs.append(a + (c - a) * np.linspace(0.04, 0.96, k)[:, None])
    # Bölgeler: 1-2 kollar, 3-4 bacaklar, 0 gövde. Birbirine değen ama ayrı uzuvlar (el-kalça,
    # iki bacak) arasındaki yollar kesilir; ağırlık birinden ötekine yalnızca omuzdan geçer.
    info = rig.info
    z, gate = _zones(s, rig, segs)
    for side in info['fitted']:                         # kesitlerden uydurulan kolun gerçek boyunu ölç
        mine = z == (1 if side == 'Left' else 2)
        if side in info['template'] or not mine.any():
            continue
        arm, fore, hand = (rig.names.index(side + q) for q in ('Arm', 'ForeArm', 'Hand'))
        a, old = rig.joints[arm], rig.tails[hand] - rig.joints[arm]
        u = old / np.linalg.norm(old)
        t = (s.pos - a) @ u
        size = float(t[mine].max())
        if not 0.6 < size / np.linalg.norm(old) < 1.3:
            continue

        def at(k):
            m = mine & (np.abs(t - k * size) < 2 * s.h)
            return s.pos[m].mean(0) if m.any() else a + u * k * size
        elbow, wrist, tip = at(0.42), at(0.755), at(0.985)
        rig.joints[fore], rig.joints[hand], rig.tails[hand] = elbow, wrist, tip
        rig.tails[arm], rig.tails[fore] = elbow, wrist
        for b in (arm, fore, hand):
            k = max(2, int(np.ceil(np.linalg.norm(rig.tails[b] - rig.joints[b]) / (s.h * 0.5))))
            segs[b] = rig.joints[b] + (rig.tails[b] - rig.joints[b]) * np.linspace(0.04, 0.96, k)[:, None]
    crotch_y = info['y0'] + info['crotch'] * info['H']

    def apart(a, b, ga, gb, y):
        arm = (a == 1) | (a == 2) | (b == 1) | (b == 2)
        return (arm & (a != b) & ~(ga & gb)) | \
            ((a != b) & (a >= 3) & (b >= 3) & (y < crotch_y) & info['legs_apart'])
    g = s.graph.tocoo()
    cut = apart(z[g.row], z[g.col], gate[g.row], gate[g.col], np.minimum(s.pos[g.row, 1], s.pos[g.col, 1]))
    g = csr_matrix((g.data[~cut], (g.row[~cut], g.col[~cut])), g.shape)
    for b in range(B):
        seg = segs[b]
        start = tree.query(seg)[1]
        name = rig.names[b]                             # kol kemiği yalnızca kol vokselinden başlasın
        if name.endswith(('Arm', 'Hand')):
            own = z[start] == (1 if name.startswith('Left') else 2)
            if own.any():
                start = start[own]
        d = s.distance(start, g)
        far = ~np.isfinite(d)                           # gövdeye bağlı olmayan ada: düz uzaklık
        if far.any():
            d[far] = cKDTree(seg).query(s.pos[far])[0] + s.h
        dist[:, b] = d
    dist += 0.5 * s.h
    # Gövde ince bir çizgi değil, kalın bir çekirdektir: göğsün yanı kola değil gövdeye bağlı kalsın.
    trunk = [rig.names.index(n) for n in ('Hips', 'Spine', 'Spine1')]
    inner = dist[:, trunk]
    inner = (inner.min(1, keepdims=True) / inner) ** 5
    inner /= inner.sum(1, keepdims=True)
    hips, neck = rig.joints[trunk[0]], rig.joints[rig.names.index('Neck')]
    root = np.mean([abs(rig.joints[rig.names.index(n + 'Arm')][0] - hips[0]) for n in ('Left', 'Right')])
    core = (z == 0) & (np.abs(s.pos[:, 0] - hips[0]) < CORE * root) \
        & (s.pos[:, 1] > hips[1]) & (s.pos[:, 1] < neck[1] - 0.02 * info['H'])
    if core.any():
        thick = s.distance(np.flatnonzero(core), g) + 0.5 * s.h
        thick = np.where(np.isfinite(thick), thick, dist[:, trunk].min(1))
        thick = np.minimum(thick, dist[:, trunk].min(1))
    else:
        thick = dist[:, trunk].min(1)
    dist[:, trunk] = thick[:, None]
    w = (dist.min(1, keepdims=True) / dist) ** 5
    body = w[:, trunk[0]].copy()                        # üçü aynı uzaklıkta: tek grup sayılır
    w[:, trunk] = body[:, None] * inner
    w /= w.sum(1, keepdims=True)
    adj = g + g.T
    adj.data[:] = 1
    smooth = diags(1 / (np.asarray(adj.sum(1)).ravel() + 1)) @ (adj + diags(np.ones(adj.shape[0])))
    for _ in range(SMOOTH):
        w = smooth @ w

    rig.weights = []
    for p in parts:
        # Yüzeyin biraz içinden oku: değen iki uzvun ağırlıkları karışmasın.
        inner = p.v - 0.8 * s.h * _normals(p.v, p.f, _weld(p.v, s.h * 1e-4))
        d, i = tree.query(inner, k=min(8, len(s.pos)), distance_upper_bound=2.0 * s.h)
        near = tree.query(inner)[1]
        miss = ~np.isfinite(d)
        i = np.where(miss, near[:, None], i)
        k = np.where(miss, 0, np.maximum(1 - d / (2.0 * s.h), 1e-4))
        k[apart(z[i], z[near][:, None], gate[i], gate[near][:, None], p.v[:, 1:2])] = 0   # öteki uzvu karıştırma
        k[np.arange(len(k)), 0] += 1e-4
        k /= k.sum(1, keepdims=True)
        vw = np.zeros((len(p.v), B), np.float32)
        for c in range(i.shape[1]):
            vw += w[i[:, c]] * k[:, c:c + 1].astype(np.float32)
        weld = _weld(p.v, s.h * 1e-4)
        fw = weld[p.f]
        ek = np.sort(np.c_[fw[:, [0, 1]], fw[:, [1, 2]], fw[:, [2, 0]]].reshape(-1, 2), 1)
        ek, cnt = np.unique(ek[:, 0] * (weld.max() + 1) + ek[:, 1], return_counts=True)
        holes = ek[cnt == 1]                            # modelde zaten var olan açık kenarlar
        n0 = len(p.v)
        weld, vw = _tear(p, weld, vw, z[near], gate[near], apart)
        if len(p.v) > n0:
            weld, vw = _patch(p, weld, vw, holes)
        n = weld.max() + 1
        f = weld[p.f]
        M = csr_matrix((np.ones(6 * len(f), np.float32), (f[:, [0, 1, 2, 1, 2, 0]].ravel(), f[:, [1, 2, 0, 0, 1, 2]].ravel())), (n, n))
        M.data[:] = 1
        M = diags((1 / (np.asarray(M.sum(1)).ravel() + 1)).astype(np.float32)) @ (M + diags(np.ones(n, np.float32)))
        u = np.zeros((n, B), np.float32)
        u[weld] = vw
        for _ in range(3):
            u = M @ u
        vw = u[weld]
        top = np.argsort(-vw, axis=1)[:, :4]
        tw = np.take_along_axis(vw, top, 1)
        tw[tw < 0.01] = 0
        tw /= tw.sum(1, keepdims=True)
        top[tw == 0] = 0
        rig.weights.append((top.astype(np.uint8), tw.astype(np.float32)))
    return rig


def _zones(s, rig, segs):
    """Her vokselin uzvu ve omuz geçidi. Kol, gövdeden en dar temas yüzeyinden ayrılır (min-cut)."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import breadth_first_order, maximum_flow
    from scipy.spatial import cKDTree
    info, H, n = rig.info, rig.info['H'], len(s.pos)
    ix = rig.names.index
    rest = [b for b, q in enumerate(rig.names) if not q.endswith(('Shoulder', 'Arm', 'Hand'))]
    label = np.concatenate([np.full(len(segs[b]), 0 if not rig.names[b].endswith(('Leg', 'Foot', 'ToeBase'))
                                    else 3 if rig.names[b].startswith('Left') else 4) for b in rest])
    d_rest, hit = cKDTree(np.concatenate([segs[b] for b in rest])).query(s.pos)
    z, gate = label[hit], np.zeros(n, bool)
    sides = [q for q in ('Left', 'Right') if q not in info['template']]
    if not sides:
        return z, gate
    thick = max(1.2 * s.h, 0.012 * H)
    arm_seg, src, d_side = {}, np.zeros(n, bool), {}
    for q in sides:
        up = segs[ix(q + 'Arm')]
        arm_seg[q] = np.concatenate([up[int(0.4 * len(up)):], segs[ix(q + 'ForeArm')], segs[ix(q + 'Hand')]])
        d_side[q] = cKDTree(arm_seg[q]).query(s.pos)[0]
        leg = cKDTree(np.concatenate([segs[ix(q + 'UpLeg')], segs[ix(q + 'Leg')]])).query(s.pos)[0]
        r_leg = abs(rig.joints[ix(q + 'UpLeg')][0] - rig.joints[0][0])
        # Uyluğa değen el de koldandır: kol kemiğine bacaktan belirgin yakın olan her şey kol tohumudur.
        src |= (d_side[q] < thick) & (d_side[q] < d_rest) & ((leg > 1.1 * r_leg) | (d_side[q] < 0.5 * leg))
    dst = (d_rest < 2 * thick) & ~src & (d_rest < np.min([d_side[q] for q in sides], axis=0))
    if not src.any() or not dst.any():
        info['template'].extend(sides)
        return z, gate
    rows, cols = [], []
    for o in ((1, 0, 0), (0, 1, 0), (0, 0, 1)):
        j = s.index[tuple((s.ijk + o).T)]
        ok = j >= 0
        rows += [np.flatnonzero(ok), j[ok]]
        cols += [j[ok], np.flatnonzero(ok)]
    i, j = np.concatenate(rows), np.concatenate(cols)
    si, di = np.flatnonzero(src), np.flatnonzero(dst)
    val = np.concatenate([np.ones(len(i), np.int32), np.full(len(si) + len(di), 10_000, np.int32)])
    cap = coo_matrix((val, (np.concatenate([i, np.full(len(si), n), di]),
                            np.concatenate([j, si, np.full(len(di), n + 1)]))), (n + 2, n + 2)).tocsr()
    left = cap - maximum_flow(cap, n, n + 1).flow
    left.data[left.data <= 0] = 0
    left.eliminate_zeros()
    on = np.zeros(n + 2, bool)
    on[breadth_first_order(left, n, return_predecessors=False)] = True
    on = on[:n]
    near = np.argmin([d_side[q] for q in sides], axis=0)
    tree = cKDTree(s.pos)
    for k, q in enumerate(sides):
        mine = on & (near == k)
        hand = segs[ix(q + 'Hand')]
        dh, vh = tree.query(hand[:int(0.6 * len(hand)) + 1])
        if mine.sum() > 1:                              # yalnızca kolun kendisine bağlı parça: kırıntılar gövdede kalsın
            from scipy.sparse.csgraph import connected_components
            ids = np.flatnonzero(mine)
            lab = connected_components(s.graph[ids][:, ids], directed=False)[1]
            seed = np.isin(ids, np.flatnonzero(src & (d_side[q] < thick)))
            keep = np.unique(lab[seed]) if seed.any() else [np.bincount(lab).argmax()]
            sizes = np.bincount(lab)
            keep = [c for c in keep if sizes[c] >= 0.1 * sizes.max()]
            mine[ids[~np.isin(lab, keep)]] = False
        if (dh < 1.5 * s.h).sum() < 3:                  # el kemiği gövdenin dışından geçiyor: ön kolun ucuna bak
            fore = segs[ix(q + 'ForeArm')]
            dh, vh = tree.query(np.r_[fore[int(0.6 * len(fore)):], hand[:int(0.6 * len(hand)) + 1]])
        if not mine.any() or (dh < 1.5 * s.h).sum() == 0 or mine[vh[dh < 1.5 * s.h]].mean() < 0.5:
            info['template'].append(q)                  # el bacağa gömülü: kolu ayırma, gövdeyle oynat
            continue
        length = sum(np.linalg.norm(rig.tails[ix(q + e)] - rig.joints[ix(q + e)]) for e in ('Arm', 'ForeArm', 'Hand'))
        radius = np.sqrt(mine.sum() * s.h ** 3 / (np.pi * length))
        info.setdefault('arm_radius', {})[q] = round(float(radius / H), 4)
        if radius < 0.0145 * H:                         # kol gövdeye gömülü, dışarıda yalnız el var: ayırırsak el kopar
            info['template'].append(q)
            continue
        z[mine] = 1 if q == 'Left' else 2
        up = segs[ix(q + 'Arm')]
        # Geçit omzun çevresiyle sınırlı: gövdeye yakın sarkan kalın kolda dirseğe inerse kol kalkınca gövdenin
        # yanı da peşinden gelir ve kalçaya kadar perde gibi gerilir.
        shoulder = rig.joints[ix(q + 'Arm')]
        upper = np.linalg.norm(rig.tails[ix(q + 'Arm')] - shoulder)
        gate |= (cKDTree(up[:max(1, int(0.55 * len(up)))]).query(s.pos)[0] < GATE * radius + 2 * s.h) \
            & (np.linalg.norm(s.pos - shoulder, axis=1) < 0.5 * upper + 1.0 * radius)
    return z, gate


def _tear(p, weld, vw, zone, gate, apart):
    """Kaynamış temas yerlerinde (el-kalça gibi) yüzeyi ayırır; kol kalkınca perde gibi gerilmez.

    Sınırdaki üçgen çoğunluğun tarafında kalır, karşı köşesi kopyalanır; dinlenme duruşu değişmez.
    """
    fz, fg, y = zone[p.f], gate[p.f], p.v[p.f][:, :, 1].min(1)
    ab, bc, ca = (apart(fz[:, i], fz[:, j], fg[:, i], fg[:, j], y) for i, j in ((0, 1), (1, 2), (2, 0)))
    bad = np.flatnonzero(ab | bc | ca)
    if not len(bad):
        return weld, vw
    # Öteki ikisinden ayrı duran köşe azınlıktır; üçü de ayrıysa ilk ikisi kopyalanır.
    odd = np.stack([ab[bad] & ca[bad], ab[bad] & bc[bad], bc[bad] & ca[bad]], 1)
    none = ~odd.any(1)
    odd[none] = np.stack([ab[bad], bc[bad], ca[bad]], 1)[none]
    odd[odd.all(1)] = [True, True, False]
    rows, cols = np.nonzero(odd)
    keep = np.argmin(odd, axis=1)[rows]                 # çoğunluktan bir köşe
    old, ref = p.f[bad[rows], cols], p.f[bad[rows], keep]
    key = weld[old] * 8 + zone[ref]
    vkey = old * 8 + zone[ref]
    _, first, inv = np.unique(vkey, return_index=True, return_inverse=True)
    _, winv = np.unique(key, return_inverse=True)
    p.f = p.f.copy()
    p.f[bad[rows], cols] = len(p.v) + inv.ravel()
    weld = np.r_[weld, weld.max() + 1 + winv.ravel()[first]]
    vw = np.concatenate([vw, vw[ref[first]]])
    p.v = np.concatenate([p.v, p.v[old[first]]])
    p.uv = None if p.uv is None else np.concatenate([p.uv, p.uv[old[first]]])
    p.color = None if p.color is None else np.concatenate([p.color, p.color[old[first]]])
    p.material['doubleSided'] = True
    return weld, vw


def _patch(p, weld, vw, before):
    """Ayırma sonrası açılan delikleri (el uyluktan kalkınca kalan iz) düz yamayla kapatır.

    before: ayırmadan önceki kaynaklı açık kenarlar (zaten var olan delikler dokunulmaz).
    Yama dinlenme duruşunda öbür uzvun içinde kalır, görünmez; uzuv ayrılınca deliği örter.
    """
    f = weld[p.f]
    e = np.c_[f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]].reshape(-1, 2)
    key = np.sort(e, 1)
    _, inv, cnt = np.unique(key[:, 0] * (weld.max() + 1) + key[:, 1], return_inverse=True, return_counts=True)
    open_ = cnt[inv] == 1
    k = key[:, 0] * (weld.max() + 1) + key[:, 1]
    open_ &= ~np.isin(k, before)
    if not open_.any():
        return weld, vw
    face = np.repeat(np.arange(len(p.f)), 3)[open_]
    corner = np.tile([0, 1, 2], len(p.f))[open_]
    a, b = p.f[face, corner], p.f[face, (corner + 1) % 3]  # yüzün kendi yönünde kenar
    nxt = {}
    for x, y in zip(weld[a], range(len(a))):
        nxt.setdefault(x, []).append(y)
    used = np.zeros(len(a), bool)
    new_v, new_f, new_w = [], [], []
    for start in range(len(a)):
        if used[start]:
            continue
        loop, cur = [], start
        while cur is not None and not used[cur]:
            used[cur] = True
            loop.append(cur)
            cands = [c for c in nxt.get(weld[b[cur]], []) if not used[c]]
            cur = cands[0] if cands else None
        if len(loop) < 3 or weld[b[loop[-1]]] != weld[a[loop[0]]] or len(loop) > 400:
            continue                                    # kapanmayan ya da çok büyük halka: dokunma
        ids = a[loop]
        c = len(p.v) + len(new_v)
        new_v.append(p.v[ids].mean(0))
        new_w.append(vw[ids].mean(0))
        nearest = ids[np.argmin(np.linalg.norm(p.v[ids] - new_v[-1], axis=1))]
        new_f += [[b[i], a[i], c] for i in loop]        # kenar ters yönde: yüzey yönü korunur
        new_v[-1] = (new_v[-1], nearest)
    if not new_f:
        return weld, vw
    pos = np.array([q for q, _ in new_v])
    src = np.array([n for _, n in new_v])
    p.v = np.concatenate([p.v, pos])
    p.f = np.concatenate([p.f, np.array(new_f, p.f.dtype)])
    p.uv = None if p.uv is None else np.concatenate([p.uv, p.uv[src]])
    p.color = None if p.color is None else np.concatenate([p.color, p.color[src]])
    weld = np.r_[weld, weld.max() + 1 + np.arange(len(pos))]
    vw = np.concatenate([vw, np.array(new_w, vw.dtype)])
    return weld, vw


# ------------------------------------------------------------ el kemikleri

FINGERS = ('Thumb', 'Index', 'Middle', 'Ring', 'Pinky')


def _hand_tips(s, D):
    """Bilekten uzaklık alanının kalıcı tepeleri: ayrı duran parmak uçları.

    Eşik uçtan bileğe inerken yeni çıkan parça yeni uçtur; iki parça birleşince kısa olan sona erer.
    Her uç: peak (uç uzaklığı), merge (birleşme uzaklığı), vox (vokselleri), joins (ona katılan uçlar).
    """
    from scipy import ndimage
    top, grid = D.max(), np.zeros(s.grid.shape)
    live, done = {}, []

    def finish(q, t):
        birth, vox, joins = live.pop(q)
        if birth - t < 0.11 * top or vox.sum() < 12:
            return None
        for other in joins:
            vox = vox & ~other['vox']
        done.append(dict(peak=birth, merge=t, vox=vox, joins=joins))
        return done[-1]
    for t in np.arange(top, 0.02 * top, -max(s.h * 0.8, top / 60)):
        on = D >= t
        grid[:] = 0
        grid[tuple(s.ijk[on].T)] = 1
        lab = ndimage.label(grid, np.ones((3, 3, 3)))[0][tuple(s.ijk.T)]
        groups = {}
        for tip in live:
            groups.setdefault(lab[tip], []).append(tip)
        for tips in groups.values():
            tips.sort(key=lambda q: -live[q][0])
            for q in tips[1:]:
                gone = finish(q, t)
                if gone:
                    live[tips[0]][2].append(gone)
        for q in live:
            live[q][1] = lab == lab[q]
        for c in range(1, lab.max() + 1):
            if c not in groups:
                m = np.flatnonzero(lab == c)
                live[m[np.argmax(D[m])]] = [D[m].max(), lab == c, []]
    for q in sorted(live, key=lambda q: -live[q][0]):
        finish(q, 0.0)
    return sorted(done, key=lambda q: -q['peak'])


def _finger_plan(parts, rig, side):
    """Bir elin parmak zincirlerini ve köşe paylarını hesaplar; el ayırt edilemezse None."""
    from scipy.spatial import cKDTree
    ix = rig.names.index
    H, hand = rig.info['H'], ix(side + 'Hand')
    wrist, tip = rig.joints[hand], rig.tails[hand]
    L = float(np.linalg.norm(tip - wrist))
    if L < 0.045 * H:
        return None
    d = (tip - wrist) / L
    facing = np.array([0, 0, rig.info['facing']])
    a = np.cross(d, facing)
    a /= np.linalg.norm(a) or 1
    B = np.stack([a, d, np.cross(a, d)])                # yerel eksenler: Y = bilekten parmak ucuna
    vs, fs, off = [], [], 0
    for p, (j, w) in zip(parts, rig.weights):
        own = (w * np.isin(j, (hand, ix(side + 'ForeArm')))).sum(1) > 0.5
        q = (p.v - wrist) @ B.T
        own &= (q[:, 1] > -0.35 * L) & (np.abs(q[:, 0]) < 1.2 * L) & (np.abs(q[:, 2]) < 1.2 * L)
        vs.append(q)
        fs.append(p.f[own[p.f].all(1)] + off)
        off += len(q)
    q, f = np.concatenate(vs), np.concatenate(fs)
    if len(f) < 60:
        return None
    used = np.unique(f)
    s = Solid(q[used], np.searchsorted(used, f), res=56, limit=40_000, open_end=True)
    P = s.pos
    start = np.flatnonzero(np.abs(P[:, 1]) < 1.5 * s.h)
    if len(start) < 4:
        return None
    body = s.subgraph(P[:, 1] > -1.5 * s.h)
    D = s.distance(start, body)
    D[~np.isfinite(D) | (P[:, 1] < -1.5 * s.h)] = 0
    top = D.max()
    if top < 0.5 * L:
        return None
    blobs = _hand_tips(s, D)
    if not blobs:
        return None
    thumb, trunk = None, max(blobs, key=lambda b: (b['merge'] <= 0, b['peak']))    # trunk: avuca kadar inen parça
    if len(blobs) > 1:                                  # başparmak: bileğe en yakın yerde ayrılan kısa uç
        k = min((n for n in range(len(blobs)) if blobs[n] is not trunk), key=lambda n: blobs[n]['merge'])
        if blobs[k]['merge'] < 0.55 * top and blobs[k]['peak'] < 0.92 * top:
            thumb = blobs.pop(k)
    blobs = blobs[:4]
    for b in blobs:                                     # komşu parmaktan ayrıldığı uzaklık
        own = [o['merge'] for o in b['joins'] if o is not thumb and any(o is x for x in blobs)]
        b['split'] = max([0.0 if b is trunk else b['merge']] + own)
    tv = thumb['vox'] if thumb is not None else np.zeros(len(P), bool)
    rest = np.any([b['vox'] for b in blobs], axis=0) & ~tv

    def slab(mask, level):
        for w in (0.05, 0.1, 0.2):
            m = mask & (np.abs(D - level) < w * top)
            if m.sum() >= 3:
                return m
        return mask
    # Avucun yan ekseni: parmakların yan yana dizildiği yön.
    base_d = 0.5 * top
    m = slab((D > 0.4 * top) & ~tv, 0.62 * top)
    c = P[m] - P[m].mean(0)
    c[:, 1] = 0
    lat = np.linalg.svd(c, full_matrices=False)[2][0]
    centre = P[m].mean(0)
    toward = (P[tv].mean(0) - centre) if thumb is not None else np.array([0, 0, 0.0])
    pref = toward @ lat if thumb is not None and abs(toward @ lat) > 0.04 * L else (B @ facing) @ lat
    if pref < 0:
        lat = -lat                                      # +lat başparmak (işaret parmağı) tarafı

    # Avuç içi yönü: parmak uçlarının kıvrıldığı taraf, yoksa başparmak, yoksa anatomik duruş.
    def across(x):
        x = np.array([x[0], 0.0, x[2]])
        return x - lat * (x @ lat)
    end = P[slab(rest, 0.95 * top)].mean(0)
    palm0 = P[slab((D > 0) & ~tv, 0.15 * top)].mean(0)
    knuckle = P[m].mean(0)
    bend = across(end - knuckle - (knuckle - palm0) * ((end - knuckle)[1] / max((knuckle - palm0)[1], 0.1 * L)))
    anatomic = across(B @ (np.cross(facing, d) * (-1 if side == 'Left' else 1)))
    palm = bend if np.linalg.norm(bend) > 0.06 * L else across(toward) if np.linalg.norm(across(toward)) > 0.06 * L else anatomic
    if np.linalg.norm(palm) < 1e-6:
        return None
    palm /= np.linalg.norm(palm)

    # Uçları parmaklara dağıt: 3-4 ayrı uç varsa her biri bir parmak, bitişikse genişliğe göre böl.
    def outer(b):
        m = b['vox'] & (D > max(b['split'] + 0.03 * top, 0.5 * top))
        return m if m.sum() >= 3 else b['vox']
    blobs.sort(key=lambda b: -(P[outer(b)].mean(0) @ lat))
    wide = np.array([np.ptp(np.percentile(P[outer(b)] @ lat, (3, 97))) + s.h for b in blobs])
    if len(blobs) >= 3:
        counts = np.maximum(1, np.round(wide / np.median(wide) - 0.1)).astype(int)
        while counts.sum() > 4:
            counts[np.argmax(counts)] -= 1
    else:
        counts = np.maximum(1, np.round(4 * wide / wide.sum())).astype(int)
        counts[np.argmax(counts)] += 4 - counts.sum()
    names = iter(FINGERS[1:])
    chains = []                                         # her parmak: ad, parça, eklem uzaklıkları ve yerleri
    for blob, n in zip(blobs, counts):
        peak, merge = blob['peak'], blob['split']
        single = len(blobs) == 1
        vox = blob['vox'] & ~tv if single else blob['vox'] & (D >= merge)
        near_blob = vox & (D > 0.3 * top) if single else vox
        web = thumb['merge'] + 0.05 * top if thumb is not None else 0.0     # başparmak kökünün üstünde kal
        root = float(np.clip(web, base_d, 0.62 * top)) if single \
            else float(np.clip(merge - 0.08 * top, 0.42 * top, 0.62 * top))
        levels = root + (peak - root) * np.array([0.0, 0.45, 0.74, 0.985])
        pts = np.zeros((n, 4, 3))
        for k, lv in enumerate(levels):
            sl = slab(near_blob, max(lv, merge + 0.02 * top) if not single else lv)
            x = P[sl] @ lat
            edge = np.quantile(x, np.linspace(0, 1, n + 1))[::-1]
            for i in range(n):
                g = sl.copy()
                g[sl] = (x <= edge[i] + 1e-9) & (x >= edge[i + 1] - 1e-9)
                pts[i, k] = P[g if g.any() else sl].mean(0)
        if not single and levels[0] < merge + 0.04 * top:   # kök avuç içinde: parmağın kendi doğrultusunu uzat
            near_root, mid_lv = merge + 0.04 * top, 0.5 * (merge + peak)
            p0, p1 = P[slab(vox, near_root)].mean(0), P[slab(vox, mid_lv)].mean(0)
            back = (p0 - p1) / max(mid_lv - near_root, 1e-9)
            back = 0.5 * back + 0.5 * (palm0 - knuckle) / max(np.linalg.norm(palm0 - knuckle), 1e-9)
            for k in range(3):
                if levels[k] < near_root:
                    pts[:, k] += p0 + back * (near_root - levels[k]) - pts[:, k].mean(0)
        group = [next(names) for _ in range(n)]
        mid = (pts[:, 1] @ lat)
        for i, nm in enumerate(group):
            chains.append(dict(name=nm, vox=vox, near=near_blob, levels=levels, pts=pts[i], mids=mid, i=i))
    if thumb is not None:
        peak, merge, vox = thumb['peak'], thumb['merge'], thumb['vox']
        root = max(merge - 0.10 * top, 0.12 * top)
        levels = root + (peak - root) * np.array([0.0, 0.4, 0.72, 0.985])
        pts = np.array([P[slab(vox, max(lv, merge))].mean(0) for lv in levels])
        pts[0] += (palm0 - pts[0]) * 0.25
        chains.insert(0, dict(name='Thumb', vox=vox, near=vox, levels=levels, pts=pts, mids=np.array([0.0]), i=0))

    # Köşe payları: boy ekseninde eklemler arası, bitişik parmaklarda yan eksende komşular arası yumuşak geçiş.
    soft = 0.07 * top
    share = np.zeros((len(P), 1 + 3 * len(chains)), np.float32)     # 0. sütun: el
    for c_i, c in enumerate(chains):
        x, mids, i = P @ lat, c['mids'], c['i']
        part = np.ones(len(P))
        if len(mids) > 1:
            part = np.clip(1 - np.abs(x - mids[i]) / abs(mids[0] - mids[1] if i == 0 else mids[i - 1] - mids[i]), 0, 1)
            part[(x > mids[0]) if i == 0 else np.zeros(len(P), bool)] = 1
            part[(x < mids[-1]) if i == len(mids) - 1 else np.zeros(len(P), bool)] = 1
        part = part * (c['near'] | (D > c['levels'][0] - soft) & ~np.any(
            [o['vox'] for o in chains if o['vox'] is not c['vox']] or [np.zeros(len(P), bool)], axis=0)
            * (np.linalg.norm(P - c['pts'][0], axis=1) < 0.16 * L))
        step = [np.clip((D - (lv - soft)) / (2 * soft), 0, 1) for lv in c['levels'][:3]]
        step = [u * u * (3 - 2 * u) for u in step]
        for k in range(3):
            share[:, 1 + 3 * c_i + k] = part * (step[k] - (step[k + 1] if k < 2 else 0))
    total = share.sum(1, keepdims=True)
    share /= np.maximum(total, 1)
    share[:, 0] = np.clip(1 - share.sum(1), 0, 1)
    to_world = lambda x: x @ B + wrist                  # noqa: E731
    for c in chains:
        c['world'] = to_world(c['pts'])
    return dict(chains=chains, share=share, tree=cKDTree(P), s=s, B=B, wrist=wrist, palm=palm @ B, lat=lat @ B,
                along=(knuckle - palm0) @ B, thumb=thumb is not None)


def add_fingers(parts, rig):
    """El kemiğinin ağırlığını parmak kemiklerine paylaştırır. Eklenen el sayısını döndürür."""
    from scipy.sparse import csr_matrix, diags
    plans = {}
    for side in ('Left', 'Right'):
        if side not in rig.info['template']:
            plan = _finger_plan(parts, rig, side)
            if plan:
                plans[side] = plan
    rig.info['fingers'] = {}
    for side, plan in plans.items():
        hand, first = rig.names.index(side + 'Hand'), len(rig.names)
        joints, tails = [], []
        for c in plan['chains']:
            seg = np.diff(c['world'], axis=0)
            seg /= np.maximum(np.linalg.norm(seg, axis=1, keepdims=True), 1e-9)
            before = plan['along'] / np.linalg.norm(plan['along'])
            for k in range(3):
                b = len(rig.names)
                name = f"{side}Hand{c['name']}{k + 1}"
                rig.names.append(name)
                rig.parent.append(hand if k == 0 else b - 1)
                joints.append(c['world'][k])
                tails.append(c['world'][k + 1])
                if c['name'] == 'Thumb':                # başparmak avuca ve işaret parmağına doğru kapanır
                    axis = np.cross(seg[k], plan['palm'] - 0.8 * plan['lat'])
                    flex = 0.0
                else:
                    axis = np.cross(before, plan['palm'])
                    prev = before if k == 0 else seg[k - 1]
                    flex = float(np.arctan2(seg[k] @ plan['palm'], seg[k] @ before) - np.arctan2(prev @ plan['palm'], prev @ before))
                rig.info['fingers'][name] = (axis / max(np.linalg.norm(axis), 1e-9), flex, c['name'], k)
        rig.joints = np.concatenate([rig.joints, joints])
        rig.tails = np.concatenate([rig.tails, tails])
        for n, (p, (j, w)) in enumerate(zip(parts, rig.weights)):
            hw = (w * (j == hand)).sum(1)
            ids = np.flatnonzero(hw > 0.02)
            if not len(ids):
                continue
            nrm = _normals(p.v, p.f, _weld(p.v, plan['s'].h * 1e-3))[ids]
            q = (p.v[ids] - 0.8 * plan['s'].h * nrm - plan['wrist']) @ plan['B'].T
            sh = plan['share'][plan['tree'].query(q)[1]]
            # Yüzey boyunca kısa yumuşatma.
            remap = np.full(len(p.v), -1)
            remap[ids] = np.arange(len(ids))
            f = remap[p.f]
            f = f[(f >= 0).all(1)]
            if len(f):
                M = csr_matrix((np.ones(6 * len(f)), (f[:, [0, 1, 2, 1, 2, 0]].ravel(), f[:, [1, 2, 0, 0, 1, 2]].ravel())), (len(ids),) * 2)
                M.data[:] = 1
                M = diags(1 / (np.asarray(M.sum(1)).ravel() + 1)) @ (M + diags(np.ones(len(ids))))
                sh = M @ sh
            cols = np.r_[hand, np.arange(first, first + sh.shape[1] - 1)]
            rows = np.c_[j[ids], np.tile(cols, (len(ids), 1))]
            vals = np.c_[np.where(j[ids] == hand, 0, w[ids]), sh * hw[ids][:, None]]
            best = np.argsort(-vals, axis=1)[:, :4]
            tw = np.take_along_axis(vals, best, 1)
            tw[tw < 0.01] = 0
            tw /= tw.sum(1, keepdims=True)
            tj = np.take_along_axis(rows, best, 1)
            tj[tw == 0] = 0
            j, w = j.copy(), w.copy()
            j[ids], w[ids] = tj, tw
            rig.weights[n] = (j.astype(np.uint8), w.astype(np.float32))
    return len(plans)


def rig_human(parts):
    v = np.concatenate([p.v for p in parts])
    off = np.cumsum([0] + [len(p.v) for p in parts[:-1]])
    f = np.concatenate([p.f + o for p, o in zip(parts, off)])
    s = Solid(v, f)
    rig = _bind(parts, s, _find_human(s))
    add_fingers(parts, rig)
    return rig


def rig_object(parts):
    lo, hi = _extent(parts)
    base = np.array([(lo[0] + hi[0]) / 2, lo[1], (lo[2] + hi[2]) / 2])
    rig = Rig(['Kok', 'Govde'], [None, 0], np.array([base, base]),
              np.array([base + [0, 1e-3, 0], [base[0], hi[1], base[2]]]), 'Nesne',
              info=dict(H=float(hi[1] - lo[1]) or 1.0))
    rig.weights = []
    for p in parts:
        j, w = np.zeros((len(p.v), 4), np.uint8), np.zeros((len(p.v), 4), np.float32)
        j[:, 0], w[:, 0] = 1, 1
        rig.weights.append((j, w))
    return rig


# -------------------------------------------------------------- animasyon

def _quat(axis, angle):
    a = np.asarray(axis, float)
    return np.r_[a / np.linalg.norm(a) * np.sin(angle / 2), np.cos(angle / 2)]


def _mul(a, b):
    ax, ay, az, aw = a
    bx, by, bz, bw = b
    return np.array([aw * bx + ax * bw + ay * bz - az * by, aw * by - ax * bz + ay * bw + az * bx,
                     aw * bz + ax * by - ay * bx + az * bw, aw * bw - ax * bx - ay * by - az * bz])


def _inv(q):
    return q * [-1, -1, -1, 1]


def _rot(q, v):
    t = 2 * np.cross(q[:3], v)
    return v + q[3] * t + np.cross(q[:3], t)


def _arc(a, b):
    """a yönünü b yönüne taşıyan en kısa dönüş."""
    a, b = a / np.linalg.norm(a), b / np.linalg.norm(b)
    c = float(a @ b)
    if c < -0.9999:
        return _quat(np.cross(a, [0, 0, 1.0]) if abs(a[2]) < 0.9 else [1, 0, 0], np.pi)
    q = np.r_[np.cross(a, b), 1 + c]
    return q / np.linalg.norm(q)


X, Y, Z = np.eye(3)
ID = np.array([0, 0, 0, 1.0])


def _human_pose(rig, clip, t):
    """t: 0..1 döngü. Dünya yönlerini döndürür; böylece T, A ve kollar aşağı duruşlarda aynı çalışır."""
    tau = 2 * np.pi * t
    s, c = np.sin, np.cos
    i = rig.info
    H = i['H']
    ix = rig.names.index
    arm_len = np.linalg.norm(rig.joints[ix('LeftHand')] - rig.joints[ix('LeftArm')])
    gap = i['half_w'] + 0.035 * H - abs(rig.joints[ix('LeftArm')][0] - rig.joints[ix('Hips')][0])
    out = float(np.clip(np.arctan2(gap, 0.6 * arm_len), 0.14, 0.8))   # kol gövdeye girmesin

    # Varsayılan: ayakta, kollar yanda. Açılar (yana, öne) radyan.
    arm = {1: [out, 0.0], -1: [out, 0.0]}
    fore = {1: [out * 0.8, 0.15], -1: [out * 0.8, 0.15]}
    leg = {1: [0.03, 0.0], -1: [0.03, 0.0]}
    knee = {1: 0.0, -1: 0.0}
    foot = {1: 0.0, -1: 0.0}
    hips, spine, chest, head = [0, 0, 0], [0, 0, 0], [0, 0, 0], [0, 0, 0]   # (eğ-öne, dön, yana yat)
    move = np.zeros(3)
    air = 0.0
    grip = {1: 0.35, -1: 0.35}                          # 0 açık el, 1 yumruk; dizi ise parmak parmak

    def key(times, *rows):
        """Anahtar duruşlar arasında yumuşak geçiş; her satır bir sayı ya da açı listesidir."""
        n = min(int(np.searchsorted(times, t, 'right')) - 1, len(times) - 2)
        u = float(np.clip((t - times[n]) / (times[n + 1] - times[n]), 0, 1))
        u = u * u * (3 - 2 * u)
        a, b = np.asarray(rows[n], float), np.asarray(rows[n + 1], float)
        return a + (b - a) * u

    if clip == 'Bekleme':
        chest[0] = 0.025 * s(tau)
        head[0] = -0.02 * s(tau)
        head[1] = 0.08 * s(tau)
        for k in (1, -1):
            arm[k][0] += 0.02 * s(tau)
        move[0] = 0.006 * H * s(tau)
        grip = {1: 0.33 + 0.05 * s(tau), -1: 0.33 + 0.05 * s(tau + 0.6)}
        leg[1][0] += -0.012 * s(tau)
        leg[-1][0] += 0.012 * s(tau)
    elif clip in ('Yürüme', 'Koşma'):
        run = clip == 'Koşma'
        grip = {1: 0.85, -1: 0.85} if run else {1: 0.4 + 0.08 * s(tau), -1: 0.4 - 0.08 * s(tau)}
        swing, lift, push = (0.75, 1.5, 0.35) if run else (0.42, 0.95, 0.10)
        for k in (1, -1):
            ph = tau + (0 if k == 1 else np.pi)
            leg[k] = [0.02, swing * s(ph) + (0.12 if run else 0.03)]
            # Bacak öne gelirken (cos>0) diz bükülür, basarken düzleşir.
            knee[k] = push + lift * max(0.0, c(ph + 0.25)) ** 1.5
            foot[k] = -0.30 * max(0, s(ph + 0.4)) + 0.45 * max(0, -s(ph + 0.2))
            arm[k][1] = -(0.8 if run else 0.45) * s(ph)
            fore[k] = [out * 0.5, arm[k][1] + (1.45 if run else 0.35)]
        hips[1] = 0.10 * s(tau) * (1.4 if run else 1)
        chest[1] = -0.2 * s(tau) * (1.3 if run else 1)
        spine[0] = 0.14 if run else 0.03
        head[1] = 0.08 * s(tau)
        head[0] = -0.08 if run else 0
        hips[2] = 0.03 * c(tau)
        air = 0.05 * H * max(0, c(2 * tau + 0.6)) if run else 0
    elif clip == 'El sallama':
        k = 1 if 'Right' in i['template'] else -1
        on = min(1, 4 * t, 4 * (1 - t))
        on = on * on * (3 - 2 * on)
        arm[k] = [out + on * (1.4 - out), 0.15 * on]
        fore[k] = [out * 0.8 + on * (2.95 - out * 0.8 + 0.38 * s(4 * tau)), 0.15]
        grip[k] = [0.35 - on * (0.33 - 0.10 * s(4 * tau + 0.5 * n)) for n in range(5)]
        head[2] = 0.08 * on
        chest[2] = 0.04 * on
        chest[0] = 0.02 * s(tau)
    elif clip == 'Parmaklar':
        on = min(1, 5 * t, 5 * (1 - t))
        on = on * on * (3 - 2 * on)
        for k in (1, -1):
            arm[k] = [out + 0.15 * on, 0.35 * on]
            fore[k] = [out * 0.8 + 0.10 * on, 0.15 + 2.25 * on]
            # Önce parmaklar sırayla kapanıp açılır, sonra iki kez yumruk.
            wave = [np.clip(np.interp(t, [.18 + .035 * n, .28 + .035 * n, .36 + .035 * n, .46 + .035 * n], [0, 1, 1, 0]), 0, 1)
                    for n in (4, 0, 1, 2, 3)]
            fist = np.interp(t, [.62, .67, .71, .76, .80, .85], [0, 1, 0, 0, 1, 0])
            grip[k] = [(1 - on) * 0.35 + on * max(a, fist) for a in wave]
        head[0] = 0.12 * on
    elif clip == 'Zıplama':
        beat = np.array([0, .18, .32, .5, .68, .80, 1])
        crouch = np.interp(t, beat, [0, 1, 0, .25, 0, .8, 0])
        rise = float(np.clip((t - .32) / .36, 0, 1))
        air = 0.28 * H * 4 * rise * (1 - rise)
        swingup = np.interp(t, beat, [0, -.5, 1.3, 1.6, .9, .15, 0])   # baş üstüne değil: omuz yırtılmasın
        for k in (1, -1):
            leg[k][1] = 0.62 * crouch
            knee[k] = 1.2 * crouch
            foot[k] = 0.5 * np.interp(t, [.28, .36, .6, .68], [0, 1, 1, 0])
            arm[k][1] = swingup
            fore[k] = [out * 0.8, swingup + 0.3]
        spine[0] = 0.3 * crouch
        grip = {k: float(np.interp(t, beat, [.35, .95, .5, .05, .3, .6, .35])) for k in (1, -1)}
        head[0] = -0.2 * crouch
    elif clip == 'Dans':
        b = 2 * tau                                     # iki vuruşluk salınım
        for k in (1, -1):
            up = 0.5 + 0.5 * s(tau) * k
            arm[k] = [0.85 + 0.65 * up, 0.35]
            fore[k] = [1.5 + 1.5 * up, 0.5 + 0.2 * s(b)]
            bend = 0.22 + 0.18 * c(b)
            grip[k] = 0.45 + 0.45 * s(b + (0 if k == 1 else np.pi))
            leg[k] = [0.14, bend]
            knee[k] = 2 * bend
        hips[2] = 0.13 * s(tau)
        hips[1] = 0.25 * s(tau)
        spine[2] = -0.10 * s(tau)
        chest[2] = -0.08 * s(tau)
        chest[1] = -0.3 * s(tau)
        head[2] = 0.10 * s(tau)
        move[0] = 0.045 * H * s(tau)
    elif clip == 'Kılıç':                               # sağ elle: gerilme, çapraz vuruş, toparlanma
        T = (0, .28, .36, .52, .64, 1)
        guard, wind, cut, low = [.35, .45], [1.15, 1.15], [.15, 1.55], [-.35, .75]
        arm[-1] = key(T, guard, wind, wind, cut, low, guard)
        fore[-1] = key(T, [.15, 1.55], [.30, 2.95], [.30, 3.05], [-.15, 1.75], [-.75, .75], [.15, 1.55])
        arm[1] = key(T, [.35, .35], [.45, .75], [.45, .75], [.55, -.1], [.6, -.35], [.35, .35])
        fore[1] = key(T, [.05, 1.45], [-.1, 1.75], [-.1, 1.75], [.35, 1.1], [.45, .85], [.05, 1.45])
        turn = key(T, -.12, -.55, -.6, .35, .55, -.12)
        hips[1], spine[1], chest[1] = .35 * turn, .3 * turn, .55 * turn
        spine[0] = key(T, .06, -.06, -.08, .2, .26, .06)
        head[1] = -.75 * turn
        leg[1] = [.10, key(T, .34, .22, .22, .62, .66, .34)]
        leg[-1] = [.12, key(T, -.22, -.34, -.34, -.42, -.46, -.22)]
        knee = {1: key(T, .42, .3, .3, .75, .8, .42), -1: key(T, .3, .5, .5, .25, .25, .3)}
        foot = {1: 0.0, -1: key(T, .12, .05, .05, .45, .5, .12)}
        move[2] = key(T, 0, -.03, -.035, .07, .08, 0) * H
        grip = {-1: 1.0, 1: .75}
    elif clip == 'Savunma':                             # iki kol yüzün önünde, ortada darbeyi karşılar
        T = (0, .2, .42, .5, .64, .82, 1)
        low, up, hit = [.3, .35], [.25, 1.05], [.2, .85]
        for k in (1, -1):
            arm[k] = key(T, low, up, up, hit, up, up, low)
            fore[k] = key(T, [.05, 1.5], [-.45, 2.5], [-.45, 2.5], [-.5, 2.75], [-.45, 2.5], [-.45, 2.5], [.05, 1.5])
        arm[-1] = arm[-1] - key(T, [0, 0], [0, .25], [0, .25], [0, .2], [0, .25], [0, .25], [0, 0])
        sink = key(T, .25, .55, .55, .85, .6, .55, .25)
        leg = {1: [.12, .30 + .45 * sink], -1: [.14, -.22 + .05 * sink]}
        knee = {1: .25 + .8 * sink, -1: .2 + .65 * sink}
        foot[-1] = .25 * sink
        spine[0] = key(T, .05, .2, .2, .05, .18, .2, .05)
        chest[1] = key(T, -.1, -.22, -.22, -.3, -.22, -.22, -.1)
        head[0] = key(T, 0, .15, .15, .28, .16, .15, 0)
        move[2] = key(T, 0, 0, 0, -.05, -.015, 0, 0) * H
        grip = {1: .95, -1: .95}
    elif clip == 'Darbe':                               # göğüsten darbe, geri sendeleme
        T = (0, .16, .38, .7, 1)
        chest[0] = key(T, 0, -.34, -.22, .08, 0)
        chest[1] = key(T, 0, .34, .2, -.05, 0)
        spine[0] = key(T, 0, -.16, .1, .1, 0)
        head[0] = key(T, 0, -.42, .12, .1, 0)
        head[1] = key(T, 0, .25, .1, 0, 0)
        for k in (1, -1):
            arm[k] = key(T, [out, 0], [out + .5, .55], [out + .35, .25], [out + .1, .1], [out, 0])
            fore[k] = key(T, [out * .8, .15], [out + .35, 1.35], [out + .1, 1.0], [out, .4], [out * .8, .15])
        leg = {1: [.05, key(T, 0, .22, .3, .12, 0)], -1: [.07, key(T, 0, -.12, -.38, -.1, 0)]}
        knee = {1: key(T, 0, .25, .45, .25, 0), -1: key(T, 0, .35, .25, .2, 0)}
        foot[-1] = key(T, 0, 0, .3, .1, 0)
        move[2] = key(T, 0, -.035, -.07, -.03, 0) * H
        grip = {k: float(key(T, .35, .05, .5, .4, .35)) for k in (1, -1)}
    elif clip == 'Düşme':                               # darbe, dizlerin çözülmesi, sırtüstü yerde kalma
        T = (0, .10, .26, .46, .56, .64, 1)
        hips[0] = key(T, 0, -.10, -.28, -1.25, -1.57, -1.55, -1.55)
        spine[0] = key(T, 0, -.1, .12, .18, 0, .02, 0)
        chest[0] = key(T, 0, -.3, .05, .2, -.04, .03, 0)
        chest[1] = key(T, 0, .22, .1, 0, 0, 0, 0)
        head[0] = key(T, 0, -.35, .25, .4, -.12, .04, 0)
        head[1] = key(T, 0, .1, .1, 0, .2, .35, .38)
        for k in (1, -1):
            arm[k] = key(T, [out, 0], [.7, .5], [.75, .5], [1.1, .6], [1.0 + .1 * k, -.12], [.95 + .1 * k, -.1], [.95 + .1 * k, -.1])
            fore[k] = key(T, [out * .8, .15], [.6, 1.2], [.6, 1.2], [1.2, 1.0], [.95, -.05], [.9 - .35 * k, .05], [.9 - .35 * k, .05])
        # Bacak açıları dünyaya göredir: yatarken öne (pi/2) bakar; sol diz hafif bükük kalır.
        leg = {1: [.08, key(T, 0, .1, .75, 1.55, 2.0, 1.95, 1.95)], -1: [.14, key(T, 0, -.1, .45, 1.2, 1.6, 1.57, 1.57)]}
        knee = {1: key(T, 0, .2, 1.35, 1.2, .9, .8, .8), -1: key(T, 0, .3, 1.25, .75, .05, .02, .02)}
        for k in (1, -1):
            foot[k] = -key(T, 0, 0, 0, .75, 1.3, 1.25, 1.25) + (.35 if k == 1 else 0) * key(T, 0, 0, 0, .5, 1, 1, 1)
        grip = {k: float(key(T, .35, .1, .4, .2, .25, .3, .3)) for k in (1, -1)}

    def euler(e):
        return _mul(_quat(Y, e[1]), _mul(_quat(X, e[0]), _quat(Z, e[2])))

    def limb(side, e):                                  # aşağı bakan yönü yana ve öne çevir
        d = np.array([side * s(e[0]), -c(e[0]), 0.0])
        return _rot(_quat(X, -e[1]), d)

    fingers = i.get('fingers', {})
    G, L = {}, {}
    for b, name in enumerate(rig.names):
        par = rig.parent[b]
        pg = ID if par is None else G[par]
        rest = rig.tails[b] - rig.joints[b]
        side = 1 if name.startswith('Left') else -1
        # facing=-1 ise model -Z'ye bakar: sahneyi Y çevresinde 180 derece dönmüş say.
        flip = _quat(Y, np.pi) if i['facing'] < 0 else ID
        ss = side

        def aim(d, frame):
            return _arc(rest, _rot(frame, _rot(flip, d)))

        def local(e):
            return _mul(_mul(flip, euler(e)), _inv(flip))
        if name in fingers:
            axis, flex, finger, k = fingers[name]
            v = grip[side]
            v = float(v[FINGERS.index(finger)] if isinstance(v, (list, tuple)) else v)
            if finger == 'Thumb':
                turn = v * (0.35, 0.45, 0.5)[k]
            else:
                turn = float(np.clip((0.06, 0.06, 0.05)[k] + v * (1.05, 1.35, 0.8)[k] - flex, -0.9, 1.3))
            g = _mul(pg, _quat(axis, turn))
        elif name == 'Hips':
            g = local(hips)
        elif name in ('Spine', 'Spine1', 'Neck', 'Head'):
            e = {'Spine': spine, 'Spine1': chest, 'Neck': np.array(head) / 2, 'Head': np.array(head) / 2}[name]
            g = _mul(pg, local(e))
        elif name.endswith('Shoulder'):
            raised = np.arccos(np.clip(np.cos(arm[ss][0]) * np.cos(arm[ss][1]), -1, 1))
            lift = 0.28 * max(0.0, raised - 0.45)       # kol kalktıkça köprücük de kalkar
            g = _mul(pg, _mul(_mul(flip, _quat(Z, ss * lift)), _inv(flip)))
        elif name.endswith(('Arm', 'Hand')) and name[:4 if side > 0 else 5] in i['template']:
            g = pg                                      # kol gövdeye kaynamış: gövdeyle birlikte hareket et
        elif name.endswith('ForeArm'):
            g = aim(limb(ss, fore[ss]), G[rig.names.index('Spine1')])
        elif name.endswith('Arm'):
            g = aim(limb(ss, arm[ss]), G[rig.names.index('Spine1')])
        elif name.endswith('UpLeg'):
            g = aim(limb(ss, leg[ss]), ID)
        elif name.endswith('Leg'):
            g = aim(limb(ss, [leg[ss][0], leg[ss][1] - knee[ss]]), ID)
        elif name.endswith('Foot'):
            g = local([foot[ss], 0, 0])
        elif name.endswith('ToeBase'):
            g = _mul(pg, local([-0.6 * max(0, foot[ss]), 0, 0]))
        else:
            g = pg
        G[b] = g
        q = _mul(_inv(pg), g)
        L[b] = q / np.linalg.norm(q)

    # Ayağı yere bas: en alçak ayak dinlenme yüksekliğinde kalsın.
    pos = {}
    for b in range(len(rig.names)):
        par = rig.parent[b]
        pos[b] = rig.joints[b] if par is None else pos[par] + _rot(G[par], rig.joints[b] - rig.joints[par])
    lowest = np.inf
    for n in ('Left', 'Right'):
        fb, tb = ix(n + 'Foot'), ix(n + 'ToeBase')
        heel = pos[fb] + _rot(G[fb], np.array([0, i['y0'] - rig.joints[fb][1], -0.03 * H * i['facing']]))
        tip = rig.tails[tb].copy()
        tip[1] = i['y0']
        toe = pos[tb] + _rot(G[tb], tip - rig.joints[tb])
        ball = rig.joints[tb].copy()
        ball[1] = i['y0']
        lowest = min(lowest, heel[1], toe[1], (pos[tb] + _rot(G[tb], ball - rig.joints[tb]))[1])
    if clip == 'Düşme':                                 # yerde sırt, baş, dirsek ve eller de zemine değer
        for n, thick in i['back'].items():
            lowest = min(lowest, (pos[ix(n)] + _rot(G[ix(n)], np.array([0, 0, -thick * i['facing']])))[1])
        for n in ('LeftForeArm', 'RightForeArm', 'LeftHand', 'RightHand'):
            lowest = min(lowest, pos[ix(n)][1] - 0.025 * H)
    move[2] *= i['facing']
    move[1] = i['y0'] - lowest + air
    return L, rig.joints[0] + move


DURATION = {'Parmaklar': 5.0, 'Bekleme': 3.0, 'Yürüme': 1.1, 'Koşma': 0.7, 'El sallama': 3.2, 'Zıplama': 1.5, 'Dans': 2.0,
            'Kılıç': 1.5, 'Savunma': 1.8, 'Darbe': 0.9, 'Düşme': 3.2}


def animate(rig, first):
    """Uygun bütün klipleri üretir; `first` listenin başına konur."""
    clips = []
    names = HUMAN_CLIPS if rig.kind == 'İnsan' else OBJECT_CLIPS
    if len(rig.info.get('template', ())) == 2:
        names = [n for n in names if n not in ('El sallama', 'Kılıç', 'Savunma')]
    if not rig.info.get('fingers'):
        names = [n for n in names if n != 'Parmaklar']
    for clip in sorted(names, key=lambda n: n != first):
        if rig.kind == 'İnsan':
            n = round(DURATION[clip] * FPS)
            times = np.arange(n + 1) / FPS
            frames = [_human_pose(rig, clip, k / n) for k in range(n + 1)]
            tracks = []
            for b in range(len(rig.names)):
                q = np.array([fr[0][b] for fr in frames])
                for k in range(1, len(q)):              # ara değerde uzun yoldan dönmesin
                    if q[k] @ q[k - 1] < 0:
                        q[k] = -q[k]
                tracks.append((b, 'rotation', q))
            tracks.append((0, 'translation', np.array([fr[1] for fr in frames])))
        else:
            H = rig.info['H']
            dur = {'Dönme': 4.0, 'Süzülme': 3.0, 'Zıplama': 1.2}[clip]
            n = round(dur * FPS)
            times = np.arange(n + 1) / FPS
            t = np.arange(n + 1) / n
            zero = np.zeros_like(t)
            if clip == 'Dönme':
                tracks = [(1, 'rotation', np.c_[zero, np.sin(np.pi * t), zero, np.cos(np.pi * t)])]
            elif clip == 'Süzülme':
                a = 0.06 * np.sin(2 * np.pi * t) / 2
                tracks = [(1, 'translation', np.c_[zero, 0.06 * H * (1 - np.cos(2 * np.pi * t)), zero]),
                          (1, 'rotation', np.c_[zero, zero, np.sin(a), np.cos(a)])]
            else:
                u = np.clip((t - 0.2) / 0.6, 0, 1)
                sq = np.interp(t, [0, .12, .24, .5, .76, .88, 1], [1, .82, 1.08, 1, 1.08, .85, 1])
                tracks = [(1, 'translation', np.c_[zero, 0.35 * H * 4 * u * (1 - u), zero]),
                          (1, 'scale', np.c_[1 / np.sqrt(sq), sq, 1 / np.sqrt(sq)])]
        clips.append((clip, times, tracks))
    return clips


# -------------------------------------------------------- dışa aktarma

def write_glb(parts, path, rig=None, clips=(), quality=88):
    doc = {'asset': {'version': '2.0', 'generator': 'NOVA 3D AI V3'}, 'scene': 0, 'scenes': [{'nodes': []}],
           'nodes': [], 'meshes': [{'name': 'NOVA', 'primitives': []}], 'accessors': [], 'bufferViews': [],
           'buffers': [{}], 'materials': []}
    blob = bytearray()

    def view(data, target=None):
        blob.extend(b'\0' * (-len(blob) % 4))
        bv = {'buffer': 0, 'byteOffset': len(blob), 'byteLength': len(data)}
        if target:
            bv['target'] = target
        blob.extend(data)
        doc['bufferViews'].append(bv)
        return len(doc['bufferViews']) - 1

    def accessor(a, kind, target=None, bounds=False, normalized=False):
        a = np.ascontiguousarray(a)
        comp = {'float32': 5126, 'uint32': 5125, 'uint16': 5123, 'uint8': 5121}[a.dtype.name]
        acc = {'bufferView': view(a.tobytes(), target), 'componentType': comp, 'count': len(a), 'type': kind}
        if normalized:
            acc['normalized'] = True
        if bounds:
            flat = a.reshape(len(a), -1)
            acc['min'], acc['max'] = flat.min(0).tolist(), flat.max(0).tolist()
        doc['accessors'].append(acc)
        return len(doc['accessors']) - 1

    images = {}

    def texture(img, alpha):
        key = (id(img), alpha)
        if key not in images:
            buf = io.BytesIO()
            if alpha and 'A' in img.getbands():
                img.save(buf, 'PNG')
                mime = 'image/png'
            else:
                img.convert('RGB').save(buf, 'JPEG', quality=quality)
                mime = 'image/jpeg'
            doc.setdefault('images', []).append({'bufferView': view(buf.getvalue()), 'mimeType': mime})
            doc.setdefault('samplers', [{'magFilter': 9729, 'minFilter': 9987, 'wrapS': 10497, 'wrapT': 10497}])
            doc.setdefault('textures', []).append({'source': len(doc['images']) - 1, 'sampler': 0})
            images[key] = len(doc['textures']) - 1
        return {'index': images[key]}

    lo, hi = _extent(parts)
    diag = float(np.linalg.norm(hi - lo)) or 1.0
    for n, p in enumerate(parts):
        at = {'POSITION': accessor(p.v.astype(np.float32), 'VEC3', 34962, bounds=True),
              'NORMAL': accessor(_normals(p.v, p.f, _weld(p.v, diag * 1e-6)).astype(np.float32), 'VEC3', 34962)}
        m, src = {}, p.material
        pbr = {'baseColorFactor': src.get('baseColorFactor', [1, 1, 1, 1] if p.uv is not None or p.color is not None
                                          else [0.72, 0.72, 0.74, 1]),
               'metallicFactor': src.get('metallicFactor', 1.0 if 'metallicRoughnessTexture' in src else 0.0),
               'roughnessFactor': src.get('roughnessFactor', 1.0 if 'metallicRoughnessTexture' in src else 0.7)}
        if p.uv is not None:
            at['TEXCOORD_0'] = accessor(np.c_[p.uv[:, 0], 1 - p.uv[:, 1]].astype(np.float32), 'VEC2', 34962)
            alpha = 'alphaMode' in src
            for key in ('baseColorTexture', 'metallicRoughnessTexture'):
                if key in src:
                    pbr[key] = texture(src[key], alpha and key == 'baseColorTexture')
            for key in ('normalTexture', 'occlusionTexture', 'emissiveTexture'):
                if key in src:
                    m[key] = texture(src[key], False)
        if p.color is not None:
            at['COLOR_0'] = accessor(p.color.astype(np.uint8), 'VEC4', 34962, normalized=True)
        m['pbrMetallicRoughness'] = pbr
        for key in ('alphaMode', 'doubleSided', 'emissiveFactor'):
            if key in src:
                m[key] = src[key]
        if src.get('alphaMode') == 'MASK' and 'alphaCutoff' in src:
            m['alphaCutoff'] = src['alphaCutoff']
        doc['materials'].append(m)
        if rig:
            at['JOINTS_0'] = accessor(rig.weights[n][0], 'VEC4', 34962)
            at['WEIGHTS_0'] = accessor(rig.weights[n][1], 'VEC4', 34962)
        idx = p.f.ravel().astype(np.uint16 if len(p.v) < 65535 else np.uint32)
        doc['meshes'][0]['primitives'].append(
            {'attributes': at, 'indices': accessor(idx, 'SCALAR', 34963), 'material': n, 'mode': 4})

    node = {'name': 'NOVA_Model', 'mesh': 0}
    if rig:
        for b, name in enumerate(rig.names):
            par = rig.parent[b]
            off = rig.joints[b] - (0 if par is None else rig.joints[par])
            nd = {'name': name, 'translation': [float(x) for x in off]}
            kids = [k for k, q in enumerate(rig.parent) if q == b]
            if kids:
                nd['children'] = kids
            doc['nodes'].append(nd)
        ibm = np.tile(np.eye(4, dtype=np.float32), (len(rig.names), 1, 1))
        ibm[:, :3, 3] = -rig.joints
        doc['skins'] = [{'joints': list(range(len(rig.names))), 'skeleton': 0,
                         'inverseBindMatrices': accessor(ibm.transpose(0, 2, 1).reshape(-1, 16), 'MAT4')}]
        node['skin'] = 0
        doc['scenes'][0]['nodes'].append(0)
    doc['nodes'].append(node)
    doc['scenes'][0]['nodes'].append(len(doc['nodes']) - 1)

    for name, times, tracks in clips:
        ta = accessor(times.astype(np.float32), 'SCALAR', bounds=True)
        ends = accessor(times[[0, -1]].astype(np.float32), 'SCALAR', bounds=True)
        an = {'name': name, 'samplers': [], 'channels': []}
        for b, prop, val in tracks:
            still = np.ptp(val, axis=0).max() < 1e-4        # kıpırdamayan kemiğe iki kare yeter
            val = val[[0, -1]] if still else val
            an['samplers'].append({'input': ends if still else ta, 'interpolation': 'LINEAR',
                                   'output': accessor(val.astype(np.float32), 'VEC4' if prop == 'rotation' else 'VEC3')})
            an['channels'].append({'sampler': len(an['samplers']) - 1, 'target': {'node': b, 'path': prop}})
        doc.setdefault('animations', []).append(an)

    blob.extend(b'\0' * (-len(blob) % 4))
    doc['buffers'][0]['byteLength'] = len(blob)
    js = json.dumps(doc, separators=(',', ':'), ensure_ascii=False).encode()
    js += b' ' * (-len(js) % 4)
    with open(path, 'wb') as fh:
        fh.write(struct.pack('<III', 0x46546C67, 2, 28 + len(js) + len(blob)))
        fh.write(struct.pack('<II', len(js), 0x4E4F534A) + js)
        fh.write(struct.pack('<II', len(blob), 0x004E4942))
        fh.write(blob)
    return Path(path)


def write_stl(parts, path):
    tri = np.concatenate([p.v[p.f] for p in parts]).astype(np.float32)
    rec = np.zeros(len(tri), np.dtype([('n', '<f4', 3), ('t', '<f4', (3, 3)), ('a', '<u2')]))
    n = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    rec['n'] = n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-20)
    rec['t'] = tri
    with open(path, 'wb') as fh:
        fh.write(b'NOVA 3D AI V3'.ljust(80, b' ') + struct.pack('<I', len(rec)))
        fh.write(rec.tobytes())
    return Path(path)


def write_obj(parts, folder, stem='nova'):
    """Dokusuzsa tek .obj; dokuluysa obj+mtl+resim içeren .zip."""
    folder = Path(folder)
    lo, hi = _extent(parts)
    diag = float(np.linalg.norm(hi - lo)) or 1.0
    obj, mtl, images, base, tbase = [f'# NOVA 3D AI V3\nmtllib {stem}.mtl\n'], [], {}, 1, 1
    for n, p in enumerate(parts):
        nm = _normals(p.v, p.f, _weld(p.v, diag * 1e-6))
        obj.append(f'o parca{n}\n')
        obj.append(''.join('v %.6f %.6f %.6f\n' % tuple(r) for r in p.v))
        obj.append(''.join('vn %.4f %.4f %.4f\n' % tuple(r) for r in nm))
        c = p.material.get('baseColorFactor', [1, 1, 1, 1] if p.uv is not None else [.72, .72, .74, 1])
        mtl.append(f'newmtl m{n}\nKd {c[0]:.4f} {c[1]:.4f} {c[2]:.4f}\n')
        f = p.f + base
        obj.append(f'usemtl m{n}\n')
        if p.uv is not None:
            obj.append(''.join('vt %.6f %.6f\n' % tuple(r) for r in p.uv))
            t = p.f + tbase
            tbase += len(p.uv)
            rows = np.stack([f, t, f], 2).reshape(-1, 9)
            obj.append(''.join('f %d/%d/%d %d/%d/%d %d/%d/%d\n' % tuple(r) for r in rows))
            img = p.material.get('baseColorTexture')
            if img is not None:
                buf = io.BytesIO()
                img.convert('RGB').save(buf, 'JPEG', quality=92)
                images[f'{stem}_doku{n}.jpg'] = buf.getvalue()
                mtl.append(f'map_Kd {stem}_doku{n}.jpg\n')
        else:
            rows = np.repeat(f, 2, axis=1)
            obj.append(''.join('f %d//%d %d//%d %d//%d\n' % tuple(r) for r in rows))
        base += len(p.v)
    if not images:
        obj[0] = '# NOVA 3D AI V3\n'
        text = ''.join(o for o in obj if not o.startswith('usemtl'))
        out = folder / f'{stem}.obj'
        out.write_text(text, encoding='utf-8')
        return out
    out = folder / f'{stem}-obj.zip'
    with zipfile.ZipFile(out, 'w', zipfile.ZIP_DEFLATED) as z:
        z.writestr(f'{stem}.obj', ''.join(obj))
        z.writestr(f'{stem}.mtl', ''.join(mtl))
        for k, data in images.items():
            z.writestr(k, data)
    return out


# ------------------------------------------------------------ giriş noktası

def convert(source, folder, fmt='GLB', size='Oyun', rig='Kemiksiz', clip='Durağan', scene=None):
    """Modeli işler. (çıktı yolu, özet satırları) döndürür; scene verilirse önizleme için sahneyi de doldurur."""
    parts = load(source)
    before = faces_total(parts)
    parts = optimize(parts, size)
    after = faces_total(parts)
    lo, hi = _extent(parts)                             # tabanı sıfıra oturt, yatayda ortala
    shift = np.array([(lo[0] + hi[0]) / 2, lo[1], (lo[2] + hi[2]) / 2])
    for p in parts:
        p.v = p.v - shift

    def num(n):
        return f'{n:,}'.replace(',', '.')
    notes = [f'Üçgen: {num(after)}' + (f' (önce {num(before)})' if after < before else '')]
    if size == 'Orijinal' and after < before:
        notes.append(f'Not: sunucu belleği yetsin diye {num(MAX_FACES)} üçgen sınırına indirildi.')
    if any('baseColorTexture' in p.material for p in parts):
        w = max(max(p.material['baseColorTexture'].size) for p in parts if 'baseColorTexture' in p.material)
        notes.append(f'Doku: var, {w} px' if fmt != 'STL' else 'Doku: STL biçimi doku taşımaz')
    else:
        notes.append('Doku: yok')

    folder = Path(folder)
    if scene is not None:
        scene.update(parts=parts, rig=None, clip=None)
    if fmt == 'STL':
        return write_stl(parts, folder / 'nova.stl'), notes
    if fmt == 'OBJ':
        return write_obj(parts, folder), notes

    built, clips = None, ()
    if rig == 'İnsan':
        try:
            built = rig_human(parts)
            notes.append(f'İskelet: insan, {len(built.names)} kemik' + (', parmaklar dahil' if built.info['fingers'] else ''))
            if not built.info['fingers'] and len(built.info['template']) < 2:
                notes.append('Not: parmaklar seçilemedi, her el tek kemik.')
            if built.info['template']:
                notes.append('Not: kollar gövdeye bitişik çıktı, bu yüzden animasyonda gövdeyle birlikte hareket '
                             'eder. Kolları gövdeden ayrı bir fotoğraf daha iyi sonuç verir.')
            if not built.info['legs_apart']:
                notes.append('Not: bacaklar bitişik, bacak kemikleri tahmini yerleştirildi.')
        except ModelError as e:
            notes.append(f'İnsan iskeleti kurulamadı ({e}); nesne iskeleti kullanıldı.')
            built = rig_object(parts)
    elif rig == 'Nesne':
        built = rig_object(parts)
        notes.append('İskelet: nesne, 2 kemik')
    if built and clip != 'Durağan':
        clips = animate(built, clip)
        notes.append('Animasyonlar: ' + ', '.join(c[0] for c in clips))
    if scene is not None:
        scene.update(rig=built, clip=clips[0] if clips else None)
    return write_glb(parts, folder / 'nova.glb', built, clips), notes
