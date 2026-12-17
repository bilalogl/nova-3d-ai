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

import requests
from flask import Flask, abort, request, send_file

from engines import ALIASES, ENGINES, MODEL_EXT, WAIT, generate
from enhance import improve
from model_tools import HUMAN_CLIPS, OBJECT_CLIPS, ModelError, convert, write_glb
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
        ('clip', ('Dans', 'Dönme')),
        ('clip', ('Kılıç', 'Savunma', 'Darbe', 'Düşme'))]
LABEL = {'mode': 'Tür', 'quality': 'Kalite', 'format': 'Biçim', 'size': 'Boyut', 'rig': 'Kemik', 'clip': 'Animasyon'}
AGAIN, REPAIR, STATUS = 'Son modeli işle', 'Dokuyu düzelt', 'Durum'
waiting = {'until': 0.0}                 # "Dokuyu düzelt" sonrası beklenen fotoğraf


def keyboard():
    def mark(key, text):
        return ('✅ ' if settings[key] == text else '') + text
    rows = [[mark(k, t) for t in names] for k, names in ROWS]
    return {'keyboard': rows + [[AGAIN, REPAIR], [STATUS]], 'resize_keyboard': True}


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


def recalled_model(folder):
    """Son ham model: sunucuda yoksa sabitlenmiş kayıttan indirilir."""
    path = last_model()
    if path is None and record['file']:
        data, name = download(record['file']), record['name']
        if name.endswith('.gz'):
            data, name = gzip.decompress(data), name[:-3]
        path = folder / ('kayit' + Path(name).suffix)
        path.write_bytes(data)
        path = remember(path)
    return path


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


def process(chat, kind, file_id, suffix, opts):
    """kind: 'image' (GPU ile üret), 'model' (gönderilen dosyayı işle), 'last' (son modeli yeniden işle),
    'repair' (son modelin dokusunu gönderilen fotoğrafla düzelt)."""
    try:
        with tempfile.TemporaryDirectory() as tmp:
            tmp, extra = Path(tmp), []
            if kind == 'image':
                send(chat, f"Fotoğraf alındı. {opts['mode']} ile model hazırlanıyor, birkaç dakika sürebilir.")
                image = prepare_image(download(file_id), tmp / 'foto.png')
                source = remember(generate(image, opts['mode'], opts['quality'], tmp))
                save_record(source)                     # GPU harcandı: işleme yarıda kalsa da model kaybolmasın
                if ENGINES[opts['mode']][2]:
                    better, changed, extra = polish(source, image, tmp)
                    if changed:
                        source = remember(better)
                        save_record(source)
            elif kind == 'model':
                send(chat, 'Model dosyası alındı, işleniyor. GPU kullanılmıyor.')
                source = tmp / ('gelen' + suffix)
                source.write_bytes(download(file_id))
            else:
                send(chat, 'Fotoğraf alındı, son modelin dokusu düzeltiliyor. GPU kullanılmıyor.' if kind == 'repair' else
                     'Son model yeni ayarlarla işleniyor. GPU kullanılmıyor.')
                source = recalled_model(tmp)
                if source is None:
                    raise ModelError('Kayıtlı model yok. Önce fotoğraf veya .glb dosyası gönder.')
                if kind == 'repair':
                    better, changed, extra = polish(source, prepare_image(download(file_id), tmp / 'foto.png'), tmp)
                    if not changed:
                        raise ModelError(' '.join(extra or ['Bu modelde doku yok, düzeltilecek bir şey bulunamadı.']).removeprefix('Not: ').capitalize()
                                         + ' Modeli üretirken kullandığın fotoğrafı düz arka planla, dosya olarak gönder.')
                    source = remember(better)
                    save_record(source)
            out_dir = tmp / 'cikti'
            out_dir.mkdir()
            scene = {}
            out, notes = convert(source, out_dir, opts['format'], opts['size'], opts['rig'], opts['clip'], scene)
            notes += extra
            if kind == 'model':
                save_record(remember(source))           # ancak açılabildiyse: bozuk dosya son modeli silmesin
            if kind == 'image' and ENGINES[opts['mode']][2] and 'Doku: yok' in notes:
                notes.append('Not: Servis bu kez doku döndürmedi.')
            if out.stat().st_size > UPLOAD_LIMIT:
                raise ModelError("Dosya Telegram'ın 50 MB sınırını aşıyor. Boyut olarak Oyun veya Mobil seçip "
                                 f'"{AGAIN}" düğmesine bas.')
            caption = 'NOVA 3D AI\n' + '\n'.join(notes)
            with open(out, 'rb') as f:
                sent = telegram('sendDocument', data={'chat_id': chat, 'caption': caption[:1000]},
                                files={'document': (out.name, f)})
            send_preview(chat, scene, out, sent or {}, tmp)
    except Exception as e:
        app.logger.error('Model hatası %s: %s', type(e).__name__, redact(str(e)))
        try:
            send(chat, explain(e, opts['mode']))
        except Exception as e2:
            app.logger.error('Bildirim gönderilemedi: %s', redact(str(e2)))
    finally:
        lock.release()
        free_memory()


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
    if last_model() or record['file']:
        lines.append(f'"{AGAIN}": kayıtlı modeli GPU harcamadan yeni ayarlarla verir.')
        lines.append(f'"{REPAIR}": kayıtlı modelin bulanık dokusunu fotoğrafıyla netleştirir.')
    lines.append('.glb, .obj veya .stl dosyası da gönderebilirsin.')
    if not os.getenv('HF_TOKEN'):
        lines.append('Uyarı: HF_TOKEN tanımlı değil, GPU kotası çok düşük olur.')
    return '\n'.join(lines)


def handle(msg, chat):
    if msg.get('pinned_message'):
        return None
    try:
        restore()
    except Exception as e:
        app.logger.error('Kayıt okunamadı %s: %s', type(e).__name__, redact(str(e)))
    text = msg.get('text', '').replace('✅', '').strip()
    text = ALIASES.get(text, text)
    repair, waiting['until'] = time.time() < waiting['until'], 0.0
    for key, names in ROWS:
        if text in names:
            send(chat, choose(key, text), True)
            return save_record()
    if text == REPAIR:
        if not (last_model() or record['file']):
            return send(chat, 'Kayıtlı model yok. Önce fotoğraf veya .glb dosyası gönder.')
        waiting['until'] = time.time() + 600
        return send(chat, 'Şimdi son modeli üretirken kullandığın fotoğrafı gönder. Dosya olarak gönderirsen daha net olur. '
                          'GPU harcanmaz.\nVazgeçersen başka bir düğmeye bas.')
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
    if repair and job[0] == 'image':
        job = ('repair', *job[1:])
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
