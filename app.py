"""NOVA 3D AI V3 - Telegram botu: fotoğraf -> 3B model -> kemik, animasyon, optimizasyon."""
import ctypes
import gc
import logging
import os
import re
import secrets
import shutil
import tempfile
import threading
from collections import deque
from pathlib import Path

import requests
from flask import Flask, abort, request

from engines import ALIASES, ENGINES, MODEL_EXT, WAIT, generate
from model_tools import HUMAN_CLIPS, OBJECT_CLIPS, ModelError, convert

app = Flask(__name__)
app.logger.setLevel(logging.INFO)
lock = threading.Lock()
seen = deque(maxlen=200)                 # Telegram aynı güncellemeyi tekrar gönderebilir
LAST = Path(tempfile.gettempdir()) / 'nova_son_model'
UPLOAD_LIMIT = 50 * 1024 * 1024          # Telegram botlarının gönderme sınırı
DOWNLOAD_LIMIT = 20 * 1024 * 1024        # Telegram botlarının indirme sınırı

# ------------------------------------------------------------------ ayarlar
settings = {'mode': 'TRELLIS', 'quality': 'Orta', 'format': 'GLB', 'size': 'Oyun',
            'rig': 'Kemiksiz', 'clip': 'Durağan'}
MODES = tuple(ENGINES)
ROWS = [('mode', MODES[:3]), ('mode', MODES[3:]),
        ('quality', ('Düşük', 'Orta', 'Yüksek')),
        ('format', ('GLB', 'OBJ', 'STL')),
        ('size', ('Mobil', 'Oyun', 'Orijinal')),
        ('rig', ('Kemiksiz', 'İnsan', 'Nesne')),
        ('clip', ('Durağan', 'Bekleme', 'Yürüme', 'Koşma')),
        ('clip', ('El sallama', 'Parmaklar', 'Zıplama')),
        ('clip', ('Dans', 'Dönme'))]
LABEL = {'mode': 'Tür', 'quality': 'Kalite', 'format': 'Biçim', 'size': 'Boyut', 'rig': 'Kemik', 'clip': 'Animasyon'}
AGAIN, STATUS = 'Son modeli işle', 'Durum'


def keyboard():
    def mark(key, text):
        return ('✅ ' if settings[key] == text else '') + text
    rows = [[mark(k, t) for t in names] for k, names in ROWS]
    return {'keyboard': rows + [[AGAIN, STATUS]], 'resize_keyboard': True}


def telegram(method, **kwargs):
    r = requests.post(f"https://api.telegram.org/bot{os.environ['BOT_TOKEN']}/{method}", timeout=180, **kwargs)
    if not r.ok:
        raise RuntimeError(f'Telegram HTTP {r.status_code} ({method})')
    return r.json()['result']


def send(chat, text, menu=False):
    data = {'chat_id': chat, 'text': text[:4000]}
    if menu:
        data['reply_markup'] = keyboard()
    telegram('sendMessage', json=data)


def redact(s):
    for key in ('BOT_TOKEN', 'HF_TOKEN', 'WEBHOOK_SECRET'):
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


def remember(path):
    """Ham modeli sakla: biçim/kemik/animasyon değişince GPU harcamadan yeniden işlenir."""
    LAST.mkdir(parents=True, exist_ok=True)
    target = LAST / ('ham' + Path(path).suffix.lower())
    tmp = LAST / 'yeni.tmp'
    shutil.copyfile(path, tmp)
    for old in LAST.glob('ham.*'):
        old.unlink()
    tmp.replace(target)
    return target


def last_model():
    return next(iter(LAST.glob('ham.*')), None) if LAST.is_dir() else None


def process(chat, kind, file_id, suffix, opts):
    """kind: 'image' (GPU ile üret), 'model' (gönderilen dosyayı işle), 'last' (son modeli yeniden işle)."""
    try:
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            if kind == 'image':
                send(chat, f"Fotoğraf alındı. {opts['mode']} ile model hazırlanıyor, birkaç dakika sürebilir.")
                image = prepare_image(download(file_id), tmp / 'foto.png')
                source = remember(generate(image, opts['mode'], opts['quality'], tmp))
            elif kind == 'model':
                send(chat, 'Model dosyası alındı, işleniyor. GPU kullanılmıyor.')
                raw = tmp / ('gelen' + suffix)
                raw.write_bytes(download(file_id))
                source = remember(raw)
            else:
                send(chat, 'Son model yeni ayarlarla işleniyor. GPU kullanılmıyor.')
                source = last_model()
                if source is None:
                    raise ModelError('Kayıtlı model yok. Önce fotoğraf veya .glb dosyası gönder.')
            out_dir = tmp / 'cikti'
            out_dir.mkdir()
            out, notes = convert(source, out_dir, opts['format'], opts['size'], opts['rig'], opts['clip'])
            if kind == 'image' and ENGINES[opts['mode']][2] and 'Doku: yok' in notes:
                notes.append('Not: Servis bu kez doku döndürmedi.')
            if out.stat().st_size > UPLOAD_LIMIT:
                raise ModelError("Dosya Telegram'ın 50 MB sınırını aşıyor. Boyut olarak Oyun veya Mobil seçip "
                                 f'"{AGAIN}" düğmesine bas.')
            caption = 'NOVA 3D AI\n' + '\n'.join(notes)
            with open(out, 'rb') as f:
                telegram('sendDocument', data={'chat_id': chat, 'caption': caption[:1000]},
                         files={'document': (out.name, f)})
    except Exception as e:
        app.logger.error('Model hatası %s: %s', type(e).__name__, redact(str(e)))
        try:
            send(chat, explain(e, opts['mode']))
        except Exception as e2:
            app.logger.error('Bildirim gönderilemedi: %s', redact(str(e2)))
    finally:
        lock.release()
        gc.collect()
        try:
            ctypes.CDLL('libc.so.6').malloc_trim(0)      # küçük sunucuda belleği geri ver
        except Exception:
            pass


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


def status():
    lines = ['NOVA 3D AI V3', ''] + [f'{LABEL[k]}: {v}' for k, v in settings.items()]
    lines += ['', 'Üretim devam ediyor.' if lock.locked() else 'Fotoğraf gönder, 3B modele çevireyim.']
    if last_model():
        lines.append(f'"{AGAIN}": kayıtlı modeli GPU harcamadan yeni ayarlarla verir.')
    lines.append('.glb, .obj veya .stl dosyası da gönderebilirsin.')
    if not os.getenv('HF_TOKEN'):
        lines.append('Uyarı: HF_TOKEN tanımlı değil, GPU kotası çok düşük olur.')
    return '\n'.join(lines)


def handle(msg, chat):
    text = msg.get('text', '').replace('✅', '').strip()
    text = ALIASES.get(text, text)
    for key, names in ROWS:
        if text in names:
            return send(chat, choose(key, text), True)
    doc = msg.get('document') or {}
    suffix = Path(doc.get('file_name') or '').suffix.lower()
    if msg.get('photo'):
        job = ('image', msg['photo'][-1]['file_id'], '')
    elif doc and (suffix in MODEL_EXT or (doc.get('mime_type') or '').startswith('image/')):
        if (doc.get('file_size') or 0) > DOWNLOAD_LIMIT:
            return send(chat, "Telegram botları 20 MB'tan büyük dosyayı indiremez.")
        job = ('model' if suffix in MODEL_EXT else 'image', doc['file_id'], suffix)
    elif doc:
        return send(chat, 'Bu dosya türü desteklenmiyor. Fotoğraf, .glb, .obj veya .stl gönder.')
    elif text == AGAIN:
        job = ('last', None, '')
    else:
        return send(chat, status(), True)
    if not lock.acquire(False):
        return send(chat, 'Önceki model hazırlanıyor, bitince tekrar gönder.')
    try:
        threading.Thread(target=process, args=(chat, *job, settings.copy()), daemon=True).start()
    except Exception:
        lock.release()
        raise


@app.get('/')
def health():
    return 'NOVA 3D AI V3 online'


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
