# NOVA 3D AI V3

Telegram'a gönderilen fotoğrafı Hunyuan3D-2.1 veya TRELLIS ile 3B modele çevirir; isteğe bağlı olarak kemik, animasyon ve optimizasyon ekler.

## Kurulum (V1 veya V2 üstüne)

1. Bu ZIP'i aç. İçinde 4 dosya var: `app.py`, `model_tools.py`, `requirements.txt`, `README.md`.
2. GitHub'da `bilalogl/nova-3d-ai` deposunu aç, **Add file > Upload files** de, 4 dosyayı birden seç, **Commit changes** de. `model_tools.py` yeni dosyadır; eksik kalırsa bot açılmaz.
3. Render otomatik dağıtım yapmıyorsa **Manual Deploy > Deploy latest commit** seç.
4. Telegram'da `/start` yaz. Başlıkta "NOVA 3D AI V3" görünmeli.

Build: `pip install -r requirements.txt`
Start: `gunicorn --workers 1 --threads 4 --bind 0.0.0.0:$PORT app:app`

Telegram webhook'u aynı kalır, yeniden kaydetmek gerekmez.

## Render değişkenleri

| Değişken | Durum |
|---|---|
| `BOT_TOKEN`, `OWNER_CHAT_ID`, `WEBHOOK_SECRET` | Zorunlu, mevcut değerleri koru |
| `HF_TOKEN` | Çok önerilir: Hugging Face > Settings > Access Tokens, "Read" yetkisi yeter |
| `HF_SPACE` | İsteğe bağlı, varsayılan `tencent/Hunyuan3D-2.1` |
| `HF_FAST_SPACE` | İsteğe bağlı, varsayılan `trellis-community/TRELLIS` |
| `HF_API_NAME`, `HF_ARGS_JSON`, `HF_SHAPE_ARGS_JSON` | Artık okunmuyor, silmesen de olur |
| `HF_TEXTURE_API_NAME`, `HF_SHAPE_API_NAME` | Yalnızca Space uç nokta adını değiştirirse |
| `HF_EXTRA_ARGS` | İsteğe bağlı ince ayar, ör. `{"guidance_scale": 7.5}` |
| `MAX_FACES` | "Orijinal" boyutta üst sınır, varsayılan 300000 (512 MB bellek için) |

Gizli anahtarları GitHub'a yükleme.

## Menü

- **Hızlı Dokulu:** TRELLIS ile dokulu model, günlük kotayı daha az kullanır (varsayılan)
- **Dokulu:** Hunyuan3D-2.1 ile dokulu model, tek üretim için 270 saniye GPU hakkı ister
- **Dokusuz:** Hunyuan3D-2.1 ile yalnızca şekil
- **Düşük / Orta / Yüksek**, **GLB / OBJ / STL**
- **Boyut:** Mobil (10 bin üçgen, 1024 px doku), Oyun (30 bin, 2048 px), Orijinal
- **Kemik:** Kemiksiz, İnsan (21 kemik, Mixamo düzeninde adlar), Nesne (2 kemik)
- **Animasyon:** İnsan için Bekleme, Yürüme, Koşma, El sallama, Zıplama, Dans; nesne için Dönme, Süzülme, Zıplama. Hepsi aynı GLB'nin içindedir, seçtiğin ilk sırada gelir.
- **Son modeli işle:** Son modeli yeni ayarlarla yeniden verir, GPU kotası harcamaz. Sunucu yeniden başlarsa kayıt silinir.
- Bota `.glb`, `.obj` veya `.stl` dosyası da gönderilebilir (en çok 20 MB); kemik ve animasyon GPU kullanmadan eklenir.

## Sınırlar

- Kemik ve animasyon yalnızca GLB biçiminde taşınır. Dokulu OBJ, resmiyle birlikte ZIP olarak gelir. STL doku taşımaz.
- İnsan iskeleti ayakta duran, iki kollu ve iki bacaklı karakterler içindir. En iyi sonuç kolları gövdeden ayrı, boydan bir fotoğrafla alınır. Kollar gövdeye kaynamışsa gövdeyle birlikte hareket eder. Karakter algılanmazsa nesne iskeleti kullanılır. Dört ayaklı hayvan iskeleti yoktur.
- Ücretsiz GPU günlük kotayla sınırlıdır: girişsiz 2 dakika, ücretsiz hesap 5 dakika, PRO 40 dakika. Dokulu tür 270 saniye hak istediği için ücretsiz hesapla günde bir kez çalışır.
- Ayarlar bellekte tutulur, yeniden başlatmada sıfırlanır.

## Test durumu

Sahte Telegram ve sahte Space ile uçtan uca, örnek modellerle görsel olarak test edildi; GLB çıktıları Khronos glTF doğrulayıcısından hatasız geçti. Gerçek GPU ile üretim ve Render üzerinde çalışma henüz denenmedi.
