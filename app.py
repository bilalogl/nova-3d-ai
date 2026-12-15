import os, tempfile, threading, secrets
from pathlib import Path
import requests
from flask import Flask, request, abort
from gradio_client import Client, handle_file
app=Flask(__name__)
lock=threading.Lock()
def telegram(method, **kwargs):
    token=os.environ['BOT_TOKEN']
    r=requests.post(f'https://api.telegram.org/bot{token}/{method}',timeout=180,**kwargs)
    r.raise_for_status(); return r.json()['result']
def send(chat,text):
    telegram('sendMessage',json={'chat_id':chat,'text':text})
def process(chat,file_id):
    try:
        send(chat,'Fotoğraf alındı. 3D model hazırlanıyor…')
        with tempfile.TemporaryDirectory() as tmp:
            info=telegram('getFile',json={'file_id':file_id})
            r=requests.get(f"https://api.telegram.org/file/bot{os.environ['BOT_TOKEN']}/{info['file_path']}",timeout=60); r.raise_for_status()
            image=Path(tmp)/'image.jpg'; image.write_bytes(r.content)
            client=Client(os.getenv('HF_SPACE','tencent/Hunyuan3D-2.1'),hf_token=os.getenv('HF_TOKEN') or None,download_files=tmp)
            import json
            args=json.loads(os.environ['HF_ARGS_JSON'])
            def replace(v):
                if v=='$IMAGE': return handle_file(str(image))
                if isinstance(v,list): return [replace(x) for x in v]
                if isinstance(v,dict): return {k:replace(x) for k,x in v.items()}
                return v
            result=client.predict(api_name=os.environ['HF_API_NAME'],**replace(args))
            def find(v):
                if isinstance(v,str) and v.lower().endswith('.glb') and Path(v).is_file(): return v
                if isinstance(v,(list,tuple,dict)):
                    for x in (v.values() if isinstance(v,dict) else v):
                        p=find(x)
                        if p:return p
            model=find(result)
            if not model: raise ValueError('GLB output missing')
            with open(model,'rb') as f: telegram('sendDocument',data={'chat_id':chat},files={'document':('nova.glb',f)})
    except Exception:
        try: send(chat,'Model üretilemedi. GPU kotası veya API ayarları kontrol edilmeli.')
        except Exception: pass
    finally: lock.release()
@app.get('/')
def health(): return 'NOVA 3D AI online'
@app.post('/webhook')
def webhook():
    secret=os.getenv('WEBHOOK_SECRET','')
    if not secret or not secrets.compare_digest(request.headers.get('X-Telegram-Bot-Api-Secret-Token',''),secret): abort(403)
    msg=(request.get_json(silent=True) or {}).get('message',{}); chat=msg.get('chat',{}).get('id')
    if not chat:return 'ok'
    owner=os.getenv('OWNER_CHAT_ID')
    if not owner or str(chat)!=owner:return 'ok'
    if not msg.get('photo'): send(chat,'NOVA 3D AI: Bir fotoğraf gönder.'); return 'ok'
    if not lock.acquire(False): send(chat,'Önceki model hazırlanıyor.'); return 'ok'
    threading.Thread(target=process,args=(chat,msg['photo'][-1]['file_id']),daemon=True).start(); return 'ok'
