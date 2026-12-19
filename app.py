"""NOVA 3D AI V3 - Telegram botu: fotoğraf -> 3B model -> kemik, animasyon, optimizasyon."""
import ctypes
import gc
import gzip
import hashlib
import hmac
import json
import logging
import os
import re
import secrets
import shutil
import tempfile
import threading
import time
from collections import deque
from pathlib import Path
from urllib.parse import parse_qsl

import requests
from flask import Flask, abort, jsonify, request, send_file

from engines import ALIASES, ENGINES, FAL_PRICE, MODEL_EXT, PAID, WAIT, fal_ready, generate
from enhance import improve
from model_tools import HUMAN_CLIPS, OBJECT_CLIPS, ModelError, convert, load, write_glb
from preview import render

try:
    ctypes.CDLL('libc.so.6').mallopt(-8, 2)              # M_ARENA_MAX: iş parçacıkları belleği şişirmesin
except Exception:
    pass
app = Flask(__name__)
app.logger.setLevel(logging.INFO)
lock = threading.Lock()
seen = deque(maxlen=200)                 # Telegram aynı güncellemeyi tekrar gönderebilir
LAST = Path(tempfile.gettempdir()) / 'nova_son_model'
SHOW = Path(tempfile.gettempdir()) / 'nova_goster'      # "3B aç" sayfasının modelleri
site = {'url': (os.getenv('PUBLIC_URL') or os.getenv('RENDER_EXTERNAL_URL') or '').rstrip('/')}
UPLOAD_LIMIT = 50 * 1024 * 1024          # Telegram botlarının gönderme sınırı
DOWNLOAD_LIMIT = 20 * 1024 * 1024        # Telegram botlarının indirme sınırı
app.config['MAX_CONTENT_LENGTH'] = 25 * 1024 * 1024


# ------------------------------------------------------------------ ayarlar
settings = {'mode': 'TRELLIS', 'quality': 'Orta', 'format': 'GLB', 'size': 'Oyun',
            'rig': 'Kemiksiz', 'clip': 'Durağan'}
MODES = tuple(ENGINES)
ROWS = [('mode', MODES[:3]), ('mode', MODES[3:6]), ('mode', MODES[6:]),
        ('quality', ('Düşük', 'Orta', 'Yüksek')),
        ('format', ('GLB', 'OBJ', 'STL')),
        ('size', ('Mobil', 'Oyun', 'Orijinal')),
        ('rig', ('Kemiksiz', 'İnsan', 'Nesne')),
        ('clip', ('Durağan', 'Bekleme', 'Yürüme', 'Koşma')),
        ('clip', ('El sallama', 'Parmaklar', 'Zıplama')),
        ('clip', ('Dans', 'Dönme')),
        ('clip', ('Kılıç', 'Savunma', 'Darbe', 'Düşme'))]
LABEL = {'mode': 'Tür', 'quality': 'Kalite', 'format': 'Biçim', 'size': 'Boyut', 'rig': 'Kemik', 'clip': 'Animasyon'}
AGAIN, REPAIR, STUDIO, STATUS = 'Son modeli işle', 'Dokuyu düzelt', 'Stüdyo', 'Durum'
waiting = {'until': 0.0}                 # "Dokuyu düzelt" sonrası beklenen fotoğraf


def keyboard():
    def mark(key, text):
        return ('✅ ' if settings[key] == text else '') + text
    rows = [[mark(k, t) for t in names] for k, names in ROWS]
    return {'keyboard': rows + [[AGAIN, REPAIR], [STUDIO, STATUS]], 'resize_keyboard': True}


class TelegramError(RuntimeError):
    def __init__(self, method, status, reason=''):
        super().__init__(f'Telegram HTTP {status} ({method}) {reason}'.strip())
        self.status, self.reason = status, reason.lower()


def telegram(method, **kwargs):
    r = requests.post(f"https://api.telegram.org/bot{os.environ['BOT_TOKEN']}/{method}", timeout=180, **kwargs)
    if not r.ok:
        try:
            reason = str(r.json().get('description', ''))[:200]
        except ValueError:
            reason = ''
        raise TelegramError(method, r.status_code, reason)
    return r.json()['result']


def send(chat, text, menu=False):
    data = {'chat_id': chat, 'text': text[:4000]}
    if menu:
        data['reply_markup'] = keyboard()
    telegram('sendMessage', json=data)


def redact(s):
    for key in ('BOT_TOKEN', 'HF_TOKEN', 'WEBHOOK_SECRET', 'FAL_KEY'):
        value = os.getenv(key)
        if value:
            s = s.replace(value, '[gizli]')
    return re.sub(r'https?://\S+', '[URL]', s)[:1200]


def explain(e, mode=''):
    """Hatayı kullanıcının anlayacağı Türkçe cümleye çevirir."""
    if isinstance(e, ModelError):
        return str(e)
    text = redact(str(e))
    low = text.lower()
    if 'quota' in low:
        left = re.search(r'try again in ([\d:]+)', low)
        need = re.search(r'(\d+)s requested vs\. (\d+)s left', low)
        msg = f'GPU kotası yetmedi: bu üretim {need.group(1)} saniye istiyor, {need.group(2)} saniye kalmış. ' if need \
            else 'GPU kotası doldu. '
        msg += f'Yenilenmesine kalan süre: {left.group(1)}.' if left else 'Kota yenilenince tekrar dene.'
        if need and int(need.group(2)) >= 90 and mode not in ('Dokusuz', 'Hunyuan Mini'):
            msg += ' "Hunyuan Mini" ve "Dokusuz" daha az süre ister, onları şimdi deneyebilirsin.'
        if not os.getenv('HF_TOKEN'):
            msg += ' HF_TOKEN tanımlı değil; Hugging Face hesabı anahtarı eklersen günlük kota artar.'
        if not fal_ready():
            msg += f' Beklememek için Render ayarlarına fal.ai anahtarı (FAL_KEY) eklersen bot kota bitince fal.ai ile üretir (model başı yaklaşık {FAL_PRICE}).'
        return msg
    if isinstance(e, TimeoutError):
        return f'Üretim {WAIT // 60} dakikada bitmedi. GPU sırası yoğun olabilir, daha sonra tekrar dene.'
    if 'invalid state' in low or 'paused' in low:
        return 'Üretim servisi şu an kapalı ya da başlatılamıyor. Başka bir tür seç veya daha sonra tekrar dene.'
    if 'aborted' in low or 'time limit' in low:
        return 'GPU süresi yetmedi. Kaliteyi düşürüp tekrar dene.'
    if 'no gpu' in low or 'gpu is currently' in low:
        return 'Boş GPU bulunamadı. Birkaç dakika sonra tekrar dene.'
    if '401' in low or 'unauthorized' in low or 'invalid user token' in low:
        return 'HF_TOKEN geçersiz görünüyor. Render ayarlarından yenile.'
    if 'upstream gradio app' in low:
        return 'Serviste hata oluştu, ayrıntı vermiyor. Menüden başka bir tür seçip tekrar dene.'
    return 'Model üretilemedi: ' + text[:400]


# ------------------------------------------------------------------- üretim

def prepare_image(data, path):
    import io
    from PIL import Image, ImageOps
    try:
        img = ImageOps.exif_transpose(Image.open(io.BytesIO(data)))
        img = img.convert('RGBA' if 'A' in img.getbands() else 'RGB')
    except Exception:
        raise ModelError('Bu görsel açılamadı. JPG veya PNG olarak gönder.')
    img.thumbnail((1536, 1536))
    img.save(path)
    return path


def download(file_id):
    info = telegram('getFile', json={'file_id': file_id})
    r = requests.get(f"https://api.telegram.org/file/bot{os.environ['BOT_TOKEN']}/{info['file_path']}", timeout=60)
    if not r.ok:
        raise RuntimeError(f'Dosya indirme HTTP {r.status_code}')
    return r.content


# ------------------------------------------------------------- kalıcı kayıt
# Ücretsiz sunucu uyuyunca diski ve belleği silinir. Ayarlar ve son ham model, sohbette sabitlenmiş tek bir
# mesajda durur: ayarlar mesaj metninde, model mesajın dosyasında. Sunucu uyanınca oradan geri okunur.
MARK = '📌 NOVA kayıt (silme)'
record = {'loaded': False, 'id': None, 'file': None, 'name': '', 'text': None}
record_lock = threading.RLock()


def record_text():
    return '\n'.join([MARK, 'Ayarların ve son modelin burada durur.', ''] + [f'{LABEL[k]}: {v}' for k, v in settings.items()])


def restore():
    """Sunucu yeni uyandıysa kaydı sabitlenmiş mesajdan okur. Telegram'a ulaşılamazsa sonraki mesajda yeniden dener."""
    with record_lock:
        if record['loaded']:
            return
        pin = telegram('getChat', json={'chat_id': os.environ['OWNER_CHAT_ID']}).get('pinned_message') or {}
        text = pin.get('caption') or pin.get('text') or ''
        record['loaded'] = True
        if not text.startswith(MARK):
            return
        allowed = {}
        for key, names in ROWS:
            allowed.setdefault(key, set()).update(names)
        for key, label in LABEL.items():
            m = re.search(rf'^{label}: (.+)$', text, re.M)
            if m and m.group(1).strip() in allowed[key]:
                settings[key] = m.group(1).strip()
        doc = pin.get('document') or {}
        record.update(id=pin.get('message_id'), file=doc.get('file_id'), name=doc.get('file_name') or '', text=text)


def save_record(model=None):
    """Ayarları, verilirse yeni ham modeli de kayda yazar. Kayıt tutulamazsa bot yine çalışır."""
    chat = os.environ['OWNER_CHAT_ID']
    try:
        with record_lock:
            restore()
            text = record_text()
            if model is not None:
                name, data = 'nova-kayit' + model.suffix.lower(), model.read_bytes()
                if len(data) > DOWNLOAD_LIMIT - 2**19:
                    name, data = name + '.gz', gzip.compress(data, 4)
                if len(data) > DOWNLOAD_LIMIT - 2**19:
                    app.logger.warning('Ham model kayıt için çok büyük: %s MB', len(data) >> 20)
                    model = None
            if model is None:
                if record['id'] is None:
                    new = telegram('sendMessage', json={'chat_id': chat, 'text': text, 'disable_notification': True})
                elif text == record['text']:
                    return
                else:
                    kind = ('editMessageCaption', 'caption') if record['file'] else ('editMessageText', 'text')
                    try:
                        telegram(kind[0], json={'chat_id': chat, 'message_id': record['id'], kind[1]: text})
                        record['text'] = text
                        return
                    except TelegramError as e:
                        if 'not modified' in e.reason:
                            record['text'] = text
                            return
                        if e.status != 400:             # geçici sorun: eldeki kayda dokunma
                            raise
                    # Kayıt mesajı silinmiş: modelin dosya numarası hâlâ geçerli, yeniden yüklemeden taşı.
                    if record['file']:
                        new = telegram('sendDocument', json={'chat_id': chat, 'document': record['file'], 'caption': text,
                                                             'disable_notification': True})
                    else:
                        new = telegram('sendMessage', json={'chat_id': chat, 'text': text, 'disable_notification': True})
            else:
                new = None
                if record['file']:
                    media = {'type': 'document', 'media': 'attach://kayit', 'caption': text}
                    try:
                        new = telegram('editMessageMedia', data={'chat_id': chat, 'message_id': record['id'], 'media': json.dumps(media)},
                                       files={'kayit': (name, data)})
                    except TelegramError as e:
                        if e.status != 400:
                            raise
                if not new:
                    new = telegram('sendDocument', data={'chat_id': chat, 'caption': text, 'disable_notification': 'true'},
                                   files={'document': (name, data)})
                record['file'], record['name'] = (new.get('document') or {}).get('file_id'), name
            old, fresh = record['id'], new.get('message_id')
            record.update(id=fresh, text=text)
            if fresh and fresh != old:
                telegram('pinChatMessage', json={'chat_id': chat, 'message_id': fresh, 'disable_notification': True})
                if old:
                    try:
                        telegram('deleteMessage', json={'chat_id': chat, 'message_id': old})
                    except TelegramError:
                        pass
    except Exception as e:
        app.logger.error('Kayıt yazılamadı %s: %s', type(e).__name__, redact(str(e)))


model_lock = threading.RLock()
job = {'step': '', 'error': '', 'done': ''}              # süren işin adımı ve son sonucu, stüdyo gösterir
raw = {'v': 0}                                           # ham modelin sürümü
made = {'v': 0}                                          # stüdyodaki işlenmiş model: raw, opts, notes
STAGE = Path(tempfile.gettempdir()) / 'nova_studyo'


def remember(path):
    """Ham modeli sakla: biçim/kemik/animasyon değişince GPU harcamadan yeniden işlenir."""
    with model_lock:
        LAST.mkdir(parents=True, exist_ok=True)
        target = LAST / ('ham' + Path(path).suffix.lower())
        tmp = LAST / 'yeni.tmp'
        shutil.copyfile(path, tmp)
        for old in LAST.glob('ham.*'):
            old.unlink()
        tmp.replace(target)
        raw['v'] = time.time_ns()
        return target


def last_model():
    return next(iter(LAST.glob('ham.*')), None) if LAST.is_dir() else None


def recalled_model(folder):
    """Son ham model: sunucuda yoksa sabitlenmiş kayıttan indirilir."""
    with model_lock:
        path = last_model()
        if path is None and record['file']:
            data, name = download(record['file']), record['name']
            if name.endswith('.gz'):
                data, name = gzip.decompress(data), name[:-3]
            path = Path(folder) / ('kayit' + Path(name).suffix)
            path.write_bytes(data)
            path = remember(path)
            raw['v'] = 0                                # kayıttan dönen aynı modeldir, yeni sürüm değil
        return path


def keep_made(path, opts, notes):
    """İşlenmiş GLB'yi stüdyoda göstermek için saklar."""
    STAGE.mkdir(parents=True, exist_ok=True)
    tmp = STAGE / 'yeni.tmp'
    shutil.copyfile(path, tmp)
    tmp.replace(STAGE / 'cikti.glb')
    made.update(v=time.time_ns(), raw=raw['v'], opts={k: opts[k] for k in ('size', 'rig', 'clip')}, notes=list(notes))


def current_made():
    """Stüdyodaki işlenmiş model hâlâ son modele aitse yolu, değilse None."""
    path = STAGE / 'cikti.glb'
    return path if made['v'] and made.get('raw') == raw['v'] and path.is_file() else None


# ---------------------------------------------------------------- önizleme

def sign(key):
    return hmac.new(os.getenv('WEBHOOK_SECRET', '').encode(), key.encode(), hashlib.sha256).hexdigest()[:24]


def shown(key):
    return SHOW / (hashlib.sha256(key.encode()).hexdigest()[:32] + '.glb')


def keep_shown(key, data):
    SHOW.mkdir(parents=True, exist_ok=True)
    tmp = SHOW / (secrets.token_hex(8) + '.tmp')
    tmp.write_bytes(data)
    tmp.replace(shown(key))
    for old in sorted(SHOW.glob('*.glb'), key=lambda p: -p.stat().st_mtime)[6:]:
        old.unlink(missing_ok=True)
    return shown(key)


def send_preview(chat, scene, out, sent, folder):
    """Dönen önizlemeyi ve "3B aç" düğmesini gönderir. Hata çıkarsa dosya zaten gitmiştir, yalnızca kaydedilir."""
    try:
        gif = render(scene['parts'], folder / 'onizleme.gif', scene['rig'], scene['clip'])
        markup = None
        if site['url'].startswith('https://'):
            # GLB'nin kendisi Telegram'da durur: sunucu yeniden başlasa da bağlantı modeli oradan geri alır.
            file_id = (sent.get('document') or {}).get('file_id')
            if out.suffix == '.glb' and file_id and out.stat().st_size <= DOWNLOAD_LIMIT:
                key, glb = 't-' + file_id, out
            else:
                key = 'y-' + secrets.token_urlsafe(16)
                glb = out if out.suffix == '.glb' else write_glb(scene['parts'], folder / 'goster.glb')
            keep_shown(key, glb.read_bytes())
            markup = {'inline_keyboard': [[{'text': '3B aç', 'web_app': {'url': f"{site['url']}/goster/{sign(key)}/{key}"}}]]}

        def animation(**extra):
            with open(gif, 'rb') as f:
                telegram('sendAnimation', data={'chat_id': chat, **extra}, files={'animation': ('onizleme.gif', f, 'image/gif')})
        if markup is None:
            return animation()
        try:
            animation(reply_markup=json.dumps(markup), caption='Parmakla çevirmek için "3B aç" düğmesine bas.')
        except TelegramError:
            animation()
    except Exception as e:
        app.logger.error('Önizleme hatası %s: %s', type(e).__name__, redact(str(e)))


def free_memory():
    """Küçük sunucuda belleği işletim sistemine geri verir."""
    gc.collect()
    try:
        ctypes.CDLL('libc.so.6').malloc_trim(0)
    except Exception:
        pass


WHY = {'doku yok': 'bu modelde doku yok', 'arka plan düz değil': 'fotoğrafın arka planı düz değil'}


def polish(source, image, folder):
    """Dokuyu kaynak fotoğrafla netleştirir: (model yolu, değişti mi, özet satırları). Hata çıkarsa model aynen kalır."""
    try:
        target = folder / 'duzeltilmis.glb'
        done = improve(source, image, target)
    except Exception as e:
        app.logger.error('Doku düzeltme hatası %s: %s', type(e).__name__, redact(str(e)))
        return source, False, ['Not: doku fotoğrafla netleştirilemedi.']
    finally:
        free_memory()
    app.logger.info('Doku düzeltme: %s', done)
    notes = []
    if done['sharp']:
        notes.append('Doku fotoğrafla netleştirildi.')
    elif done['note'] != 'doku yok':
        notes.append(f"Not: doku fotoğrafla netleştirilemedi, {WHY.get(done['note'], 'model fotoğrafla tam örtüşmedi')}.")
    if done['slab']:
        notes.append('Ayak altındaki gölge parçası silindi.')
    changed = bool(done['sharp'] or done['slab'])
    return (target if changed else source), changed, notes


rest = {'until': 0.0}                    # ücretsiz kota doldu: bir süre doğrudan fal.ai'ye git, boşuna bağlanma


def quota_rest(e):
    low = str(e).lower()
    if 'quota' not in low:
        return
    left = re.search(r'try again in ((?:\d+:)*\d+)', low)
    wait = 0
    for part in (left.group(1).split(':') if left else ['3600']):
        wait = wait * 60 + int(part)
    rest['until'] = time.time() + min(wait, 3600)    # kotanın bir kısmı erken dönebilir: en çok bir saat atla


def build(image, opts, tmp, step):
    """Seçilen türle üretir. Ücretsiz servis olmazsa ve fal.ai anahtarı varsa fal.ai ile üretir.
    (model yolu, kullanılan tür, not listesi) döner."""
    mode = opts['mode']
    if mode != PAID and fal_ready() and time.time() < rest['until']:
        why = 'Bedava GPU kotası dolu.'
    else:
        try:
            return generate(image, mode, opts['quality'], tmp), mode, []
        except Exception as e:
            if mode == PAID or not fal_ready():
                raise
            app.logger.warning('Ücretsiz üretim olmadı, fal.ai deneniyor %s: %s', type(e).__name__, redact(str(e)))
            quota_rest(e)
            why = 'Bedava GPU kotası doldu.' if 'quota' in str(e).lower() else f'{mode} şu an çalışmadı.'
    step(f'{PAID} ile üretiliyor', f'{why} fal.ai ile üretiyorum, model başı yaklaşık {FAL_PRICE}.')
    try:
        path = generate(image, PAID, opts['quality'], tmp)
    except Exception as e:
        app.logger.error('fal.ai hatası %s: %s', type(e).__name__, redact(str(e)))
        raise ModelError(f'{why} fal.ai ile de olmadı: {explain(e, PAID)}')
    return path, PAID, [f'Not: {mode} yerine fal.ai ile üretildi (yaklaşık {FAL_PRICE}).']


def process(chat, kind, file_id, suffix, opts, photo=None, studio=False):
    """kind: 'image' (GPU ile üret), 'model' (gönderilen dosyayı işle), 'last' (son modeli yeniden işle),
    'repair' (son modelin dokusunu gönderilen fotoğrafla düzelt), 'send' (stüdyodaki modeli sohbete gönder).
    Stüdyodan gelen işler adımlarını sohbete yazmaz; sohbete yalnızca üretilen ve gönderilmesi istenen model gider."""
    deliver = not studio or kind in ('image', 'send')

    def step(text, tell=None):
        job['step'] = text
        if tell and not studio:
            send(chat, tell)
    try:
        job.update(error='', done='')
        with tempfile.TemporaryDirectory() as tmp:
            tmp, extra = Path(tmp), []
            if kind == 'image':
                step('Model üretiliyor, birkaç dakika sürebilir',
                     f"Fotoğraf alındı. {opts['mode']} ile model hazırlanıyor, birkaç dakika sürebilir.")
                image = prepare_image(photo or download(file_id), tmp / 'foto.png')
                fresh, made_by, paid = build(image, opts, tmp, step)
                source = remember(fresh)
                step('Model kaydediliyor')
                save_record(source)                     # GPU harcandı: işleme yarıda kalsa da model kaybolmasın
                if ENGINES[made_by][2]:
                    step('Doku fotoğrafla netleştiriliyor')
                    better, changed, extra = polish(source, image, tmp)
                    if changed:
                        source = remember(better)
                        save_record(source)
                extra = paid + extra
            elif kind == 'model':
                step('Model işleniyor', 'Model dosyası alındı, işleniyor. GPU kullanılmıyor.')
                source = tmp / ('gelen' + suffix)
                source.write_bytes(download(file_id))
            else:
                step('Son model açılıyor', 'Fotoğraf alındı, son modelin dokusu düzeltiliyor. GPU kullanılmıyor.' if kind == 'repair' else
                     'Son model yeni ayarlarla işleniyor. GPU kullanılmıyor.')
                source = recalled_model(tmp)
                if source is None:
                    raise ModelError('Kayıtlı model yok. Önce fotoğraf veya .glb dosyası gönder.')
                if kind == 'repair':
                    step('Doku fotoğrafla netleştiriliyor')
                    better, changed, extra = polish(source, prepare_image(photo or download(file_id), tmp / 'foto.png'), tmp)
                    if not changed:
                        raise ModelError(' '.join(extra or ['Bu modelde doku yok, düzeltilecek bir şey bulunamadı.']).removeprefix('Not: ').capitalize()
                                         + (' Modeli üretirken kullandığın fotoğrafı düz arka planla seç.' if studio else
                                            ' Modeli üretirken kullandığın fotoğrafı düz arka planla, dosya olarak gönder.'))
                    source = remember(better)
                    save_record(source)
            ready = current_made()
            if kind == 'send' and ready and opts['format'] == 'GLB' and made['opts'] == {k: opts[k] for k in made['opts']}:
                out, notes = tmp / 'nova.glb', made['notes']
                shutil.copyfile(ready, out)
            else:
                step('Kemik ve animasyon ekleniyor' if opts['rig'] != 'Kemiksiz' else 'Model işleniyor')
                out_dir, scene = tmp / 'cikti', {}
                out_dir.mkdir()
                fmt = opts['format'] if deliver else 'GLB'
                if not deliver and opts['clip'] == 'Durağan' and opts['rig'] != 'Kemiksiz':
                    # Stüdyoda hareketler sonradan denenir: hepsi dosyada hazır bulunsun.
                    opts['clip'] = (HUMAN_CLIPS if opts['rig'] == 'İnsan' else OBJECT_CLIPS)[0]
                out, notes = convert(source, out_dir, fmt, opts['size'], opts['rig'], opts['clip'], scene)
                notes += extra
                if kind == 'model':
                    save_record(remember(source))       # ancak açılabildiyse: bozuk dosya son modeli silmesin
                if kind == 'image' and ENGINES[made_by][2] and 'Doku: yok' in notes:
                    notes.append('Not: Servis bu kez doku döndürmedi.')
                if out.suffix == '.glb':
                    keep_made(out, opts, notes)
            if deliver:
                if out.stat().st_size > UPLOAD_LIMIT:
                    raise ModelError("Dosya Telegram'ın 50 MB sınırını aşıyor. Boyut olarak Oyun veya Mobil seçip "
                                     f'"{AGAIN}" düğmesine bas.')
                step('Sohbete gönderiliyor')
                caption = 'NOVA 3D AI\n' + '\n'.join(notes)
                with open(out, 'rb') as f:
                    sent = telegram('sendDocument', data={'chat_id': chat, 'caption': caption[:1000]},
                                    files={'document': (out.name, f)})
                if kind != 'send':
                    step('Önizleme hazırlanıyor')
                    send_preview(chat, scene, out, sent or {}, tmp)
            job['done'] = {'send': 'Model sohbete gönderildi.', 'image': 'Model hazır, sohbete de gönderildi.',
                           'repair': ' '.join(extra)}.get(kind, 'Model hazır.')
    except Exception as e:
        app.logger.error('Model hatası %s: %s', type(e).__name__, redact(str(e)))
        job['error'] = explain(e, opts['mode'])
        if not studio or kind == 'image':               # üretim uzun sürer: stüdyo kapanmışsa da haber ver
            try:
                send(chat, job['error'])
            except Exception as e2:
                app.logger.error('Bildirim gönderilemedi: %s', redact(str(e2)))
    finally:
        job['step'] = ''
        lock.release()
        free_memory()


def start(chat, *args, **kw):
    """İşi arka planda başlatır; başka iş sürüyorsa False döner."""
    if not lock.acquire(False):
        return False
    try:
        job.update(step='Başlıyor', error='', done='')
        threading.Thread(target=process, args=(chat, *args), kwargs=kw, daemon=True).start()
    except Exception:
        lock.release()
        raise
    return True


# -------------------------------------------------------------------- menü

def choose(key, text):
    """Ayarı uygular, uyumsuz seçimleri düzeltir ve ne değiştiğini söyler."""
    settings[key] = text
    extra = []

    def change(k, value):
        if settings[k] != value:
            settings[k] = value
            extra.append(f'{LABEL[k]}: {value}')
    if key == 'format' and text != 'GLB' and settings['rig'] != 'Kemiksiz':
        change('rig', 'Kemiksiz')
        change('clip', 'Durağan')
        extra.append(f'{text} biçimi kemik ve animasyon taşımaz')
    if key == 'clip' and text != 'Durağan':
        fits = [k for k, clips in (('İnsan', HUMAN_CLIPS), ('Nesne', OBJECT_CLIPS)) if text in clips]
        if settings['rig'] not in fits:
            change('rig', fits[0])
    if key == 'rig':
        clips = {'İnsan': HUMAN_CLIPS, 'Nesne': OBJECT_CLIPS}.get(text, ())
        if settings['clip'] != 'Durağan' and settings['clip'] not in clips:
            change('clip', clips[0] if clips else 'Durağan')
    if settings['rig'] != 'Kemiksiz' and settings['format'] != 'GLB':
        change('format', 'GLB')
        extra.append('kemik ve animasyon yalnızca GLB içinde taşınır')
    about = f'\n{ENGINES[text][3]}' if key == 'mode' else ''
    return f'Seçildi: {text}{about}' + (f"\nUyum için değişti: {', '.join(extra)}." if extra else '')


BUSY = 'Önceki model hazırlanıyor, bitince tekrar gönder.'
menu = {'url': None}


def menu_button(chat):
    """Yazı kutusunun yanına "Stüdyo" düğmesini koyar; sunucu her uyandığında bir kez."""
    url = site['url']
    if not url.startswith('https://') or menu['url'] == url:
        return
    menu['url'] = url
    try:
        telegram('setChatMenuButton', json={'chat_id': chat, 'menu_button': {'type': 'web_app', 'text': STUDIO, 'web_app': {'url': url + '/studyo'}}})
    except Exception as e:
        app.logger.error('Stüdyo düğmesi konamadı %s: %s', type(e).__name__, redact(str(e)))


def status():
    lines = ['NOVA 3D AI V3', ''] + [f'{LABEL[k]}: {v}' for k, v in settings.items()]
    lines += ['', 'Üretim devam ediyor.' if lock.locked() else 'Fotoğraf gönder, 3B modele çevireyim.']
    if last_model() or record['file']:
        lines.append(f'"{AGAIN}": kayıtlı modeli GPU harcamadan yeni ayarlarla verir.')
        lines.append(f'"{REPAIR}": kayıtlı modelin bulanık dokusunu fotoğrafıyla netleştirir.')
    if site['url'].startswith('https://'):
        lines.append(f'"{STUDIO}": hepsini tek ekrandan yap.')
    lines.append('.glb, .obj veya .stl dosyası da gönderebilirsin.')
    if not os.getenv('HF_TOKEN'):
        lines.append('Uyarı: HF_TOKEN tanımlı değil, GPU kotası çok düşük olur.')
    if fal_ready():
        lines.append(f'fal.ai bağlı: ücretsiz kota bitince model fal.ai ile üretilir (model başı yaklaşık {FAL_PRICE}).')
    else:
        lines.append('fal.ai bağlı değil: kota bitince beklemek gerekir.')
    return '\n'.join(lines)


def handle(msg, chat):
    if msg.get('pinned_message'):
        return None
    try:
        restore()
    except Exception as e:
        app.logger.error('Kayıt okunamadı %s: %s', type(e).__name__, redact(str(e)))
    menu_button(chat)
    text = msg.get('text', '').replace('✅', '').strip()
    text = ALIASES.get(text, text)
    repair, waiting['until'] = time.time() < waiting['until'], 0.0
    for key, names in ROWS:
        if text in names:
            send(chat, choose(key, text), True)
            return save_record()
    if text == STUDIO:
        if not site['url'].startswith('https://'):
            return send(chat, 'Stüdyo için sunucunun https adresi gerekli. PUBLIC_URL değişkenini ekle.')
        button = {'inline_keyboard': [[{'text': 'Stüdyoyu aç', 'web_app': {'url': site['url'] + '/studyo'}}]]}
        return telegram('sendMessage', json={'chat_id': chat, 'text': 'Modeli tek ekranda üret, düzelt, hareketlendir ve sohbete gönder.',
                                             'reply_markup': button})
    if text == REPAIR:
        if not (last_model() or record['file']):
            return send(chat, 'Kayıtlı model yok. Önce fotoğraf veya .glb dosyası gönder.')
        waiting['until'] = time.time() + 600
        return send(chat, 'Şimdi son modeli üretirken kullandığın fotoğrafı gönder. Dosya olarak gönderirsen daha net olur. '
                          'GPU harcanmaz.\nVazgeçersen başka bir düğmeye bas.')
    doc = msg.get('document') or {}
    suffix = Path(doc.get('file_name') or '').suffix.lower()
    if msg.get('photo'):
        task = ('image', msg['photo'][-1]['file_id'], '')
    elif doc and (suffix in MODEL_EXT or (doc.get('mime_type') or '').startswith('image/')):
        if (doc.get('file_size') or 0) > DOWNLOAD_LIMIT:
            return send(chat, "Telegram botları 20 MB'tan büyük dosyayı indiremez.")
        task = ('model' if suffix in MODEL_EXT else 'image', doc['file_id'], suffix)
    elif doc:
        return send(chat, 'Bu dosya türü desteklenmiyor. Fotoğraf, .glb, .obj veya .stl gönder.')
    elif text == AGAIN:
        task = ('last', None, '')
    else:
        return send(chat, status(), True)
    if repair and task[0] == 'image':
        task = ('repair', *task[1:])
    if not start(chat, *task, settings.copy()):
        return send(chat, BUSY)


@app.get('/')
def health():
    return 'NOVA 3D AI V3 online'


def checked(sig, key):
    if not re.fullmatch(r'[ty]-[A-Za-z0-9_-]{8,250}', key) or not hmac.compare_digest(sig.encode(), sign(key).encode()):
        abort(404)


@app.get('/goster/<sig>/<key>')
def viewer(sig, key):
    checked(sig, key)
    return send_file(Path(__file__).with_name('viewer.html'), mimetype='text/html', max_age=0)


@app.get('/goster/<sig>/<key>/model.glb')
def viewer_model(sig, key):
    checked(sig, key)
    path = shown(key)
    if not path.is_file():
        if not key.startswith('t-'):
            abort(404)
        try:
            data = download(key[2:])
        except Exception as e:
            app.logger.error('Önizleme modeli alınamadı %s: %s', type(e).__name__, redact(str(e)))
            abort(502)
        if data[:4] != b'glTF':
            abort(404)
        path = keep_shown(key, data)
    return send_file(path, mimetype='model/gltf-binary', max_age=86400)


# ------------------------------------------------------------------ stüdyo
# Telegram içinde açılan tek sayfa. Sayfanın kendisi gizli bilgi taşımaz; her isteğini Telegram'ın imzaladığı
# initData ile yapar. İmza doğruysa ve kullanıcı botun sahibiyse istek kabul edilir.

def owner_signed(data, now=None):
    fields = dict(parse_qsl(data, keep_blank_values=True))
    given = fields.pop('hash', '')
    token, owner = os.getenv('BOT_TOKEN', ''), os.getenv('OWNER_CHAT_ID', '')
    if not token or not owner or not given:
        return False
    key = hmac.new(b'WebAppData', token.encode(), hashlib.sha256).digest()
    text = '\n'.join(f'{k}={v}' for k, v in sorted(fields.items()))
    if not hmac.compare_digest(hmac.new(key, text.encode(), hashlib.sha256).hexdigest().encode(), given.encode()):
        return False
    try:
        age = (now or time.time()) - int(fields['auth_date'])
        return -300 < age < 86400 and str(json.loads(fields['user'])['id']) == owner
    except (KeyError, ValueError, TypeError):
        return False


def studio_state(**more):
    ready = current_made()
    has = bool(last_model() or record['file'])
    version = f"c{made['v']}" if ready else f"h{raw['v'] or hashlib.sha256(str(record['file']).encode()).hexdigest()[:12]}" if has else ''
    return jsonify(settings=settings, busy=lock.locked(), step=job['step'], error=job['error'], done=job['done'],
                   model={'v': version, 'made': made['opts'] if ready else None, 'notes': made['notes'] if ready else []}, **more)


@app.before_request
def studio_guard():
    if request.path.startswith('/studyo/api/'):
        if not owner_signed(request.headers.get('X-Telegram-Init-Data', '')):
            return jsonify(error='Oturum doğrulanamadı. Stüdyoyu kapatıp bottan yeniden aç.'), 401
        try:
            restore()
        except Exception as e:
            app.logger.error('Kayıt okunamadı %s: %s', type(e).__name__, redact(str(e)))


@app.get('/studyo')
def studio_page():
    return send_file(Path(__file__).with_name('studio.html'), mimetype='text/html', max_age=0)


@app.get('/studyo/api/durum')
def studio_status():
    if request.args.get('tam') != '1':
        return studio_state()
    groups = {}
    for key, names in ROWS:
        groups.setdefault(key, []).extend(names)
    return studio_state(options=groups, about={k: v[3] for k, v in ENGINES.items()}, textured=[k for k, v in ENGINES.items() if v[2]],
                        clips={'İnsan': list(HUMAN_CLIPS), 'Nesne': list(OBJECT_CLIPS)})


@app.post('/studyo/api/ayar')
def studio_setting():
    body = request.get_json(silent=True) or {}
    key, value = body.get('key'), body.get('value')
    if not any(key == k and value in names for k, names in ROWS):
        return jsonify(error='Bilinmeyen ayar.'), 400
    note = choose(key, value).split('\n')[-1]
    threading.Thread(target=save_record, daemon=True).start()
    return studio_state(note=note if note.startswith('Uyum') else '')


@app.get('/studyo/api/model.glb')
def studio_model():
    path = current_made()
    if path is None:
        try:
            with tempfile.TemporaryDirectory() as tmp:
                path = recalled_model(tmp)
        except Exception as e:
            app.logger.error('Stüdyo modeli alınamadı %s: %s', type(e).__name__, redact(str(e)))
            return jsonify(error='Model Telegram\'dan alınamadı. Biraz sonra yeniden dene.'), 502
        if path is None:
            return jsonify(error='Henüz model yok.'), 404
        if path.suffix != '.glb':
            STAGE.mkdir(parents=True, exist_ok=True)
            path = write_glb(load(path), STAGE / 'ham.glb')
    return send_file(path, mimetype='model/gltf-binary', max_age=0)


STUDIO_JOBS = {'uret': 'image', 'duzelt': 'repair', 'uygula': 'last', 'gonder': 'send'}


@app.post('/studyo/api/is/<name>')
def studio_job(name):
    if name not in STUDIO_JOBS:
        abort(404)
    kind, photo = STUDIO_JOBS[name], None
    if kind in ('image', 'repair'):
        photo = request.files['foto'].read() if 'foto' in request.files else b''
        if not photo:
            return jsonify(error='Önce fotoğraf seç.'), 400
    if not start(os.environ['OWNER_CHAT_ID'], kind, None, '', settings.copy(), photo=photo, studio=True):
        return jsonify(error='Önceki iş sürüyor, bitince tekrar dene.'), 409
    return studio_state()


@app.post('/studyo/api/kare')
def studio_shot():
    """Sahnenin görüntüsünü sohbete gönderir."""
    data = request.get_data(cache=False)
    if data[:8] != b'\x89PNG\r\n\x1a\n':
        return jsonify(error='Görüntü alınamadı.'), 400
    try:
        telegram('sendDocument', data={'chat_id': os.environ['OWNER_CHAT_ID']}, files={'document': ('nova-studyo.png', data, 'image/png')})
    except Exception as e:
        app.logger.error('Görüntü gönderilemedi %s: %s', type(e).__name__, redact(str(e)))
        return jsonify(error='Görüntü sohbete gönderilemedi. Biraz sonra yeniden dene.'), 502
    return jsonify(done='Görüntü sohbete gönderildi.')


@app.post('/webhook')
def webhook():
    secret = os.getenv('WEBHOOK_SECRET', '')
    given = request.headers.get('X-Telegram-Bot-Api-Secret-Token', '')
    if not secret or not secrets.compare_digest(given.encode(), secret.encode()):
        abort(403)
    update = request.get_json(silent=True) or {}
    msg = update.get('message') or {}
    chat = (msg.get('chat') or {}).get('id')
    if not chat or str(chat) != os.getenv('OWNER_CHAT_ID'):
        return 'ok'
    if not site['url'] and request.host.partition(':')[0] not in ('localhost', '127.0.0.1'):
        site['url'] = 'https://' + request.host
    uid = update.get('update_id')
    if uid is not None:
        if uid in seen:
            return 'ok'
        seen.append(uid)
    try:
        handle(msg, chat)
    except Exception as e:                              # 500 dönersek Telegram aynı mesajı tekrar yollar
        app.logger.error('Webhook hatası %s: %s', type(e).__name__, redact(str(e)))
    return 'ok'
