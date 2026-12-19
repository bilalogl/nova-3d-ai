"""NOVA 3D AI - fotoğraftan model üreten servisler: ücretsiz Hugging Face Space'leri ve ücretli fal.ai.

Uç nokta adları ve parametreler her Space'in kendi app dosyasındaki adlardır.
Yeni servis eklemek için bir run_* işlevi yazıp ENGINES sözlüğüne koymak yeter; menüye kendiliğinden gelir.
"""
import base64
import io
import json
import os
import secrets
import time
from pathlib import Path

import requests
from gradio_client import Client, handle_file

from model_tools import ModelError

MODEL_EXT = ('.glb', '.obj', '.stl', '.ply')
WAIT = int(os.getenv('GENERATION_TIMEOUT', '900'))


def files_in(v):
    """Yanıtın içindeki model dosyalarını sırasıyla bulur."""
    if isinstance(v, (str, Path)):
        return [str(v)] if str(v).lower().endswith(MODEL_EXT) and Path(v).is_file() else []
    if isinstance(v, dict):
        v = list(v.values())
    return [p for x in v for p in files_in(x)] if isinstance(v, (list, tuple)) else []


def pick(result, textured):
    """Hunyuan önce dokusuz, sonra dokulu dosyayı döndürür; doğru olanı seçer."""
    found = files_in(result)
    if not found:
        raise ModelError('Servis model dosyası döndürmedi. Daha sonra tekrar dene veya başka tür seç.')
    if not textured:
        return found[0]
    good = [p for p in found if 'textured' in Path(p).name.lower()] or [p for p in found if p.lower().endswith('.glb')]
    return (good or found)[-1]


def path_of(v):
    """Görsel yanıtı sürüme göre metin ya da sözlük gelebilir."""
    if isinstance(v, (list, tuple)) and v:
        v = v[0]
    if isinstance(v, dict):
        v = v.get('path') or v.get('value')
    if not v:
        raise ModelError('Servis fotoğrafı işleyemedi. Arka planı sade, başka bir fotoğraf dene.')
    return str(v)


class Space:
    def __init__(self, name, folder):
        self.client = Client(name, token=os.getenv('HF_TOKEN') or None, download_files=str(folder), verbose=False)
        self.api = self.client.view_api(print_info=False, return_format='dict')['named_endpoints']

    def call(self, endpoint, optional=False, **values):
        """Uç noktayı çağırır; yalnızca Space'in istediği parametreleri gönderir."""
        if endpoint not in self.api:
            if optional:
                return None
            raise ModelError(f'Bu servis değişmiş, {endpoint} bulunamadı. Başka bir tür seç.')
        args = {}
        for p in self.api[endpoint]['parameters']:
            key = p['parameter_name']
            if key in values:
                args[key] = values[key]
            elif not p.get('parameter_has_default'):
                args[key] = None
        if values.get('image') is not None and not any(a is values['image'] for a in args.values()):
            raise ModelError('Bu servis değişmiş, görsel parametresi bulunamadı. Başka bir tür seç.')
        job = self.client.submit(api_name=endpoint, **args)
        try:
            return job.result(timeout=WAIT)
        except TimeoutError:
            job.cancel()
            raise


def level(quality, low, mid, high):
    return {'Düşük': low, 'Orta': mid, 'Yüksek': high}[quality]


def seed():
    return secrets.randbelow(10_000_000)


# ----------------------------------------------------------------- servisler

def run_trellis(space, image, quality):
    # Sayfa açılışında ve fotoğraf yüklenince çalışan iki adım; arka planı /preprocess_image siler.
    space.call('/start_session', optional=True)
    done = space.call('/preprocess_image', optional=True, image=handle_file(image))
    photo = handle_file(path_of(done) if done else image)
    steps = level(quality, 8, 12, 25)
    return pick(space.call('/generate_and_extract_glb', image=photo, multiimages=[], is_multiimage=False, seed=seed(),
                           ss_guidance_strength=7.5, ss_sampling_steps=steps, slat_guidance_strength=3.0,
                           slat_sampling_steps=steps, multiimage_algo='stochastic', mesh_simplify=0.95,
                           texture_size=level(quality, 1024, 2048, 2048)), True)


def _hunyuan(endpoint, textured, steps=(15, 30, 50), octree=(128, 256, 384)):
    def run(space, image, quality):
        values = dict(image=handle_file(image), mv_image_front=None, mv_image_back=None, mv_image_left=None,
                      mv_image_right=None, steps=level(quality, *steps), guidance_scale=5.0, seed=seed(),
                      octree_resolution=level(quality, *octree), check_box_rembg=True, num_chunks=8000,
                      randomize_seed=True)
        # İsteğe bağlı ince ayar, ör. HF_EXTRA_ARGS={"guidance_scale":7.5}
        values.update(json.loads(os.getenv('HF_EXTRA_ARGS') or '{}'))
        return pick(space.call(endpoint, **values), textured)
    return run


def run_triposg(space, image, quality):
    space.call('/start_session', optional=True)
    cut = path_of(space.call('/run_segmentation', image=handle_file(image)))
    number = seed()
    shape = pick(space.call('/image_to_3d', image=handle_file(cut), seed=number,
                            num_inference_steps=level(quality, 20, 35, 50), guidance_scale=7.0, simplify=True,
                            target_face_num=level(quality, 20_000, 40_000, 100_000)), False)
    return pick(space.call('/run_texture', image=handle_file(image), mesh_path=handle_file(shape), seed=number), True)


# ------------------------------------------------------------------- fal.ai
# Kullandıkça ödenen servis: kota ve sıra yok. Anahtar (FAL_KEY) yalnızca Render ayarlarında durur.
FAL_QUEUE = 'https://queue.fal.run/'
FAL_MODEL = os.getenv('FAL_MODEL') or 'fal-ai/trellis'
PAID = 'fal TRELLIS'
FAL_PRICE = '0,02 $'


def fal_ready():
    return bool(os.getenv('FAL_KEY'))


def _fal_photo(image):
    """Fotoğrafı istek içinde gönderir; TRELLIS zaten 518 piksele küçülttüğü için 1024 yeter."""
    from PIL import Image
    with Image.open(image) as img:
        img.thumbnail((1024, 1024))
        buf = io.BytesIO()
        if 'A' in img.getbands():
            img.save(buf, 'PNG')
            kind = 'png'
        else:
            img.convert('RGB').save(buf, 'JPEG', quality=92)
            kind = 'jpeg'
    return f'data:image/{kind};base64,' + base64.b64encode(buf.getvalue()).decode()


def _fal_check(r, what):
    if r.ok:
        return r
    try:
        detail = r.json().get('detail', '')
    except (ValueError, AttributeError):
        detail = r.text[:300]
    text = detail if isinstance(detail, str) else json.dumps(detail, ensure_ascii=False)
    low = text.lower()
    if r.status_code == 401 or 'invalid key' in low or 'unauthorized' in low:
        raise ModelError('fal.ai anahtarı (FAL_KEY) geçersiz. fal.ai panelinden yeni anahtar oluşturup Render ayarlarına kendin gir.')
    if r.status_code in (402, 403) and any(w in low for w in ('balance', 'locked', 'credit', 'billing', 'top up')):
        raise ModelError('fal.ai bakiyen bitti. fal.ai hesabına kredi yükleyince tekrar dene.')
    raise RuntimeError(f'fal.ai {what} HTTP {r.status_code}: {text[:300]}')


def run_fal(image, quality, folder):
    key = os.getenv('FAL_KEY')
    if not key:
        raise ModelError('fal.ai anahtarı (FAL_KEY) tanımlı değil. Anahtarı Render ayarlarına kendin ekle.')
    head = {'Authorization': f'Key {key}'}
    steps = level(quality, 8, 12, 25)
    body = {'image_url': _fal_photo(image), 'seed': seed(), 'ss_guidance_strength': 7.5, 'ss_sampling_steps': steps,
            'slat_guidance_strength': 3.0, 'slat_sampling_steps': steps, 'mesh_simplify': 0.95,
            'texture_size': level(quality, 1024, 2048, 2048)}
    body.update(json.loads(os.getenv('FAL_EXTRA_ARGS') or '{}'))
    r = requests.post(FAL_QUEUE + FAL_MODEL, json=body, headers=head, timeout=60)
    if r.status_code == 422:                  # servis ayar adlarını değiştirdiyse yalnızca fotoğrafla, varsayılanlarla dene
        r = requests.post(FAL_QUEUE + FAL_MODEL, json={'image_url': body['image_url']}, headers=head, timeout=60)
    job = _fal_check(r, 'gönderme').json()
    status_url = job.get('status_url') or f"{FAL_QUEUE}{FAL_MODEL}/requests/{job['request_id']}/status"
    result_url = job.get('response_url') or f"{FAL_QUEUE}{FAL_MODEL}/requests/{job['request_id']}"
    end, wait = time.time() + WAIT, 2.0
    while True:
        if time.time() > end:
            try:
                requests.put(job.get('cancel_url') or result_url + '/cancel', headers=head, timeout=20)
            except requests.RequestException:
                pass
            raise TimeoutError('fal.ai süresi doldu')
        try:
            state = _fal_check(requests.get(status_url, headers=head, timeout=30), 'durum').json()
        except requests.RequestException:             # ağ bir anlık koptuysa iş fal.ai'de sürüyor: tekrar sor
            state = {}
        if state.get('status') == 'COMPLETED':
            if state.get('error'):
                raise ModelError('fal.ai modeli üretemedi: ' + str(state['error'])[:300]
                                 + ' Arka planı sade, karakterin tamamı görünen başka bir fotoğraf dene.')
            break
        time.sleep(wait)
        wait = min(wait * 1.3, 6.0)
    out = _fal_check(requests.get(result_url, headers=head, timeout=60), 'sonuç').json()
    mesh = out.get('model_mesh') or out.get('model_glb') or {}
    url = mesh.get('url') if isinstance(mesh, dict) else None
    if not url:
        raise ModelError('fal.ai model dosyası döndürmedi. Daha sonra tekrar dene.')
    target = Path(folder) / 'fal_model.glb'
    with requests.get(url, stream=True, timeout=120) as r:
        _fal_check(r, 'indirme')
        with open(target, 'wb') as f:
            for chunk in r.iter_content(1 << 20):
                f.write(chunk)
    if target.stat().st_size < 1000:
        raise ModelError('fal.ai boş model dosyası döndürdü. Daha sonra tekrar dene.')
    return str(target)


HUNYUAN = os.getenv('HF_SPACE') or 'tencent/Hunyuan3D-2.1'
# ad -> (Space, işlev, dokulu mu, seçilince gösterilen açıklama); Space yerine None: Hugging Face dışında çalışır.
ENGINES = {
    'TRELLIS': (os.getenv('HF_FAST_SPACE') or 'trellis-community/TRELLIS', run_trellis, True,
                'Dokulu. Kalite ve kota dengeli, çoğu fotoğraf için ilk tercih.'),
    'Hunyuan 2.0': ('tencent/Hunyuan3D-2', _hunyuan('/generation_all', True), True,
                    'Dokulu. 2.1 sürümünden daha az kota ister.'),
    'Hunyuan 2.1': (HUNYUAN, _hunyuan('/generation_all', True), True,
                    'Dokulu, metal ve deri gibi yüzeylerde en ayrıntılısı. 270 saniye kota ister, ücretsiz hesapla günde bir kez.'),
    'TripoSG': ('VAST-AI/TripoSG', run_triposg, True,
                'Dokulu. Şekil ve doku ayrı adımlarda üretilir, biraz uzun sürer.'),
    'Hunyuan Mini': ('tencent/Hunyuan3D-2mini-Turbo', _hunyuan('/generation_all', True, (5, 5, 10), (196, 256, 384)), True,
                     'Dokulu, en az kota isteyen. Hızlı deneme için; ayrıntısı diğerlerinden azdır.'),
    'Dokusuz': (HUNYUAN, _hunyuan('/shape_generation', False), False,
                'Yalnızca şekil, renk yok. 3B baskı için uygun.'),
    PAID: (None, run_fal, True,
           f'Dokulu, ücretli: model başına yaklaşık {FAL_PRICE}, parası fal.ai hesabından düşer. Kota ve sıra beklemez. '
           'Diğer türlerde ücretsiz kota bitince bot kendiliğinden buna geçer.'),
}
# Önceki sürümün düğme adları da çalışsın.
ALIASES = {'Hızlı Dokulu': 'TRELLIS', 'Dokulu': 'Hunyuan 2.1'}


def generate(image, engine, quality, folder):
    name, run, _, _ = ENGINES[engine]
    if name is None:
        return run(str(image), quality, folder)
    return run(Space(name, folder), str(image), quality)
