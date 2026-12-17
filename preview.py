"""NOVA 3D AI - Telegram'da gösterilen hareketli önizleme. Ekran kartı ve ek program gerektirmez.

Yüzeye yayılmış renkli noktalar her karede döndürülüp derinliğe göre çizilir; seçili animasyon da oynar.
"""
import numpy as np
from PIL import Image, ImageFilter

from model_tools import _extent, _normals, _weld

SIZE = (360, 450)
OVER = 1.4                          # kenarlar yumuşasın diye büyük çizilip küçültülür
FRAMES, FPS = 36, 10
POINTS = (150_000, 420_000)         # modelin ekranda kapladığı alana göre
BACK, DISC = (44, 46, 52), (66, 69, 77)


def _quat_matrix(q):
    x, y, z, w = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def _bones(rig, clip, t):
    """Klibin t (0..1) anında her kemiğin dinlenmeye göre dönüşümü: (B,3,4)."""
    _, times, tracks = clip
    rot, pos, scale = {}, {}, {}
    for b, prop, val in tracks:
        x = t * (len(val) - 1)
        i = min(int(x), len(val) - 2)
        v = val[i] * (1 - (x - i)) + val[i + 1] * (x - i)
        if prop == 'rotation':
            rot[b] = v / np.linalg.norm(v)
        else:
            (pos if prop == 'translation' else scale)[b] = v
    out, world = np.zeros((len(rig.names), 3, 4), np.float32), []
    for b, par in enumerate(rig.parent):
        rest = rig.joints[b] - (0 if par is None else rig.joints[par])
        R = _quat_matrix(rot[b]) if b in rot else np.eye(3)
        if b in scale:
            R = R * scale[b]
        p = pos.get(b, rest)
        if par is not None:
            R, p = world[par][0] @ R, world[par][0] @ p + world[par][1]
        world.append((R, p))
        out[b, :, :3], out[b, :, 3] = R, p - R @ rig.joints[b]
    return out


def _surface(parts, scale):
    """Yüzeye alanla orantılı nokta saçar: (üçgen köşeleri, ağırlıklar, renk), parça başına."""
    rng = np.random.default_rng(3)
    areas = [0.5 * np.linalg.norm(np.cross(p.v[p.f[:, 1]] - p.v[p.f[:, 0]], p.v[p.f[:, 2]] - p.v[p.f[:, 0]]), axis=1)
             for p in parts]
    total = sum(a.sum() for a in areas) or 1.0
    count = np.clip(1.1 * total * scale ** 2, *POINTS)
    out = []
    for p, a in zip(parts, areas):
        want = a / total * count
        n = np.floor(want).astype(int) + (rng.random(len(a)) < want % 1)
        f = np.repeat(np.arange(len(a)), n)
        u, w = rng.random(len(f)), rng.random(len(f))
        flip = u + w > 1
        u[flip], w[flip] = 1 - u[flip], 1 - w[flip]
        bary = np.stack([1 - u - w, u, w], 1).astype(np.float32)
        tri = p.f[f]
        base = np.array(p.material.get('baseColorFactor', [1, 1, 1] if p.uv is not None or p.color is not None
                                       else [0.74, 0.75, 0.78])[:3], np.float32)
        color = np.repeat(base[None] * 255, len(f), 0)
        if p.uv is not None and 'baseColorTexture' in p.material:
            img = p.material['baseColorTexture'].convert('RGB')
            img.thumbnail((1024, 1024))
            tex = np.asarray(img)
            uv = np.einsum('nk,nkc->nc', bary, p.uv[tri]) % 1.0
            x = np.minimum((uv[:, 0] * tex.shape[1]).astype(int), tex.shape[1] - 1)
            y = np.minimum(((1 - uv[:, 1]) % 1.0 * tex.shape[0]).astype(int), tex.shape[0] - 1)
            color = tex[y, x] * base
        elif p.color is not None:
            color = np.einsum('nk,nkc->nc', bary, p.color[tri][:, :, :3].astype(np.float32)) * base
        out.append((tri, bary, color.astype(np.float32)))
    return out


def render(parts, path, rig=None, clip=None):
    """Dönen önizlemeyi GIF olarak yazar."""
    lo, hi = _extent(parts)
    diag = float(np.linalg.norm(hi - lo)) or 1.0
    normals = [_normals(p.v, p.f, _weld(p.v, diag * 1e-6)).astype(np.float32) for p in parts]
    verts = [p.v.astype(np.float32) for p in parts]
    loops, frames = 1, FRAMES
    if rig is not None and clip is not None:
        loops = max(1, round(3.4 / float(clip[1][-1])))
        frames = int(np.clip(round(float(clip[1][-1]) * loops * FPS), 28, 48))
    moves = [_bones(rig, clip, (k * loops / frames) % 1.0) for k in range(frames)] if clip is not None else None

    def skin(n, M, ids=slice(None)):
        j, w = rig.weights[n]
        A = np.einsum('nk,nkab->nab', w[ids], M[j[ids]])
        v = np.einsum('nab,nb->na', A[:, :, :3], verts[n][ids]) + A[:, :, 3]
        return v, np.einsum('nab,nb->na', A[:, :, :3], normals[n][ids])

    # Kadraj: bütün karelerde model içeride kalsın.
    top, wide = float(hi[1]), float(np.max([np.hypot(v[:, 0], v[:, 2]).max() for v in verts]))
    if moves:
        for M in moves[::2]:
            for n, v in enumerate(verts):
                q = skin(n, M, slice(None, None, max(1, len(v) // 3000)))[0]
                top, wide = max(top, float(q[:, 1].max())), max(wide, float(np.hypot(q[:, 0], q[:, 2]).max()))
    W, H = int(SIZE[0] * OVER), int(SIZE[1] * OVER)
    tilt = np.radians(9)
    k = min(W * 0.94 / (2 * wide), H * 0.86 / (top * np.cos(tilt) + 2 * 0.45 * wide * np.sin(tilt) + 1e-9))
    points = _surface(parts, k)
    floor = H * 0.93 - 0.45 * wide * np.sin(tilt) * k
    front = np.pi if rig is not None and rig.info.get('facing', 1) < 0 else 0.0
    light = np.array([0.45, 0.65, 0.62]) / np.linalg.norm([0.45, 0.65, 0.62])
    rim = np.array([-0.7, 0.35, -0.62])

    ground = Image.new('RGB', (W, H), BACK)
    yy, xx = np.mgrid[0:H, 0:W]
    r = min(wide * 1.02 * k, W * 0.48)
    disc = np.clip((1 - np.hypot((xx - W / 2) / r, (yy - floor) / (r * np.sin(tilt) * 1.6))) * 22, 0, 1)[..., None]
    ground = np.asarray(ground) * (1 - disc) + np.array(DISC) * disc
    images = []
    for i in range(frames):
        a = front + 0.35 - 2 * np.pi * i / frames
        c, s = np.cos(a), np.sin(a)
        view = np.array([[c, 0, -s], [-s * np.sin(tilt), np.cos(tilt), -c * np.sin(tilt)],
                         [s * np.cos(tilt), np.sin(tilt), c * np.cos(tilt)]], np.float32)
        idx, dep, col, shade = [], [], [], np.zeros((H // 4 + 2, W // 4 + 2), np.float32)
        for n, (tri, bary, color) in enumerate(points):
            v, nn = skin(n, moves[i]) if moves else (verts[n], normals[n])
            nv = nn @ view.T
            pv = v @ view.T
            nz = np.einsum('nk,nk->n', bary, nv[:, 2][tri])
            keep = nz > -0.05
            t, b = tri[keep], bary[keep]
            p = np.einsum('nk,nkc->nc', b, pv[t])
            m = np.einsum('nk,nkc->nc', b, nv[t])
            m /= np.maximum(np.linalg.norm(m, axis=1, keepdims=True), 1e-6)
            lit = 0.42 + 0.68 * np.maximum(m @ light, 0) + 0.22 * np.maximum(m @ rim, 0)
            x = (W / 2 + p[:, 0] * k).astype(np.int32)
            y = (floor - p[:, 1] * k).astype(np.int32)
            ok = (x > 0) & (x < W - 1) & (y > 0) & (y < H - 1)
            idx.append(y[ok] * W + x[ok])
            dep.append(p[ok, 2])
            col.append(np.minimum(color[keep][ok] * lit[ok, None], 255).astype(np.uint8))
            # Yere düşen gölge: köşeler ışık yönünde zemine indirilir.
            g = v[::max(1, len(v) // 9000)]
            gx, gz = g[:, 0] - g[:, 1] * 0.18, g[:, 2] - g[:, 1] * 0.12
            sx = W / 2 + (gx * view[0, 0] + gz * view[0, 2]) * k
            sy = floor - (gx * view[1, 0] + gz * view[1, 2]) * k
            sx, sy = np.clip(sx / 4, 0, W // 4).astype(int), np.clip(sy / 4, 0, H // 4).astype(int)
            shade[sy, sx] = 1
        soft = Image.fromarray((shade * 255).astype(np.uint8)).filter(ImageFilter.MaxFilter(3)).filter(ImageFilter.GaussianBlur(2))
        soft = np.asarray(soft.resize((soft.width * 4, soft.height * 4), Image.BILINEAR), np.float32)[:H, :W, None] / 255
        img = (ground * (1 - 0.5 * np.minimum(soft * 1.3, 1) * np.maximum(disc, 0.0))).astype(np.uint8).reshape(-1, 3)
        idx, dep, col = np.concatenate(idx), np.concatenate(dep), np.concatenate(col)
        order = np.argsort(dep, kind='stable')          # yakın nokta en son yazılır
        idx, col = idx[order], col[order]
        hit = np.full(W * H, -1, np.int32)
        seq = np.arange(len(idx), dtype=np.int32)
        for off in (0, -1, 1, -W, W, -W - 1, -W + 1, W - 1, W + 1):
            near = np.full(W * H, -1, np.int32)
            near[idx + off] = seq
            hit = np.maximum(hit, near)
        on = hit >= 0
        img[on] = col[hit[on]]
        images.append(Image.fromarray(img.reshape(H, W, 3)).resize(SIZE, Image.LANCZOS))
    # Bütün karelere ortak palet: renk titremesi olmaz.
    strip = Image.new('RGB', (SIZE[0] // 2 * 4, SIZE[1] // 2))
    for j in range(4):
        strip.paste(images[j * frames // 4].resize((SIZE[0] // 2, SIZE[1] // 2)), (j * (SIZE[0] // 2), 0))
    palette = strip.quantize(255, method=Image.Quantize.MEDIANCUT)
    gif = [im.quantize(palette=palette, dither=Image.Dither.NONE) for im in images]
    gif[0].save(path, save_all=True, append_images=gif[1:], duration=round(1000 / FPS), loop=0, optimize=False)
    return path
