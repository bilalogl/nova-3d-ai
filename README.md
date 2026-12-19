# NOVA 3D AI V3

Telegram'a gönderilen fotoğrafı Hunyuan3D-2.1 veya TRELLIS ile 3B modele çevirir; isteğe bağlı olarak kemik, animasyon ve optimizasyon ekler.

## Kurulum (V1 veya V2 üstüne)

1. Bu ZIP'i aç. İçinde 9 dosya var: `app.py`, `engines.py`, `model_tools.py`, `enhance.py`, `preview.py`, `viewer.html`, `studio.html`, `requirements.txt`, `README.md`.
2. GitHub'da `bilalogl/nova-3d-ai` deposunu aç, **Add file > Upload files** de, 9 dosyayı birden seç, **Commit changes** de. Bir dosya eksik kalırsa bot açılmaz.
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
| `HF_EXTRA_ARGS` | Hunyuan türleri için ince ayar, ör. `{"guidance_scale": 7.5}` |
| `FAL_KEY` | İsteğe bağlı, ücretli: fal.ai > Dashboard > API Keys. Varsa ücretsiz kota bitince model fal.ai ile üretilir (TRELLIS, model başı yaklaşık 0,02 $). Anahtarı yalnızca Render ayarlarına kendin gir |
| `FAL_MODEL`, `FAL_EXTRA_ARGS` | İsteğe bağlı: fal.ai modeli (varsayılan `fal-ai/trellis`) ve ek parametreler |
| `PUBLIC_URL` | Yalnızca Render dışında: "3B aç" sayfasının https adresi |
| `MAX_FACES` | "Orijinal" boyutta üst sınır, varsayılan 200000 (512 MB bellek için) |

Gizli anahtarları GitHub'a yükleme.

## Menü

- **Tür** (fotoğraftan modeli üreten servis):

| Düğme | Doku | Space'in ayırdığı GPU süresi | Ne için |
|---|---|---|---|
| TRELLIS | Var | 120 sn | Varsayılan, kalite ve kota dengeli |
| Hunyuan 2.0 | Var | 90 sn | 2.1'den az kota |
| Hunyuan 2.1 | Var | 180 sn (kotadan 270 sn hak ister) | En ayrıntılı, ücretsiz hesapla günde bir |
| TripoSG | Var | 60 + 90 + 120 sn, üç adım | Ayrı şekil ve doku adımı |
| Hunyuan Mini | Var | 60 sn | En hızlı deneme |
| Dokusuz | Yok | 60 sn | Yalnızca şekil, 3B baskı |
| fal TRELLIS | Var | Kota yok, ücretli (~0,02 $) | Beklemeden üretim; `FAL_KEY` gerekir |

`FAL_KEY` tanımlıysa diğer türlerde ücretsiz servis olmayınca (kota dolu, GPU yok, servis kapalı) bot aynı fotoğrafı kendiliğinden fal.ai ile üretir ve bunu mesajda söyler. Kota dolduğunda en çok bir saat boyunca Hugging Face'e hiç bağlanmadan doğrudan fal.ai'ye gider.

- **Düşük / Orta / Yüksek**, **GLB / OBJ / STL**
- **Boyut:** Mobil (10 bin üçgen, 1024 px doku), Oyun (30 bin, 2048 px), Orijinal
- **Kemik:** Kemiksiz, İnsan (gövdede 21 kemik, el başına 15 parmak kemiğine kadar; Mixamo düzeninde adlar), Nesne (2 kemik)
- **Animasyon:** İnsan için Bekleme, Yürüme, Koşma, El sallama, Parmaklar, Zıplama, Dans, Kılıç, Savunma, Darbe, Düşme; nesne için Dönme, Süzülme, Zıplama. Hepsi aynı GLB'nin içindedir, seçtiğin ilk sırada gelir. Düşme yerde biter, oyunda döngüye alma.
- **Önizleme:** Her modelden sonra dönen, seçili animasyonu oynatan bir görüntü gelir. Altındaki **3B aç** düğmesi modeli Telegram içinde açar; parmakla çevrilir, animasyonlar ve kemikler gezilir.
- **Son modeli işle:** Son modeli yeni ayarlarla yeniden verir, GPU kotası harcamaz.
- **Doku netleştirme:** Fotoğraftan üretilen dokulu modelde, fotoğraftaki yüz ve ayrıntılar modelin görünen yüzeyine kendiliğinden işlenir. Ayak altında kalan koyu gölge parçası silinir. GPU harcamaz. Fotoğraf modele güvenle oturtulamazsa doku olduğu gibi kalır ve mesajda yazar.
- **Dokuyu düzelt:** Aynı işlemi kayıtlı son modele uygular: düğmeye bas, modeli üretirken kullandığın fotoğrafı gönder.
- **Stüdyo:** Yazı kutusunun yanındaki **Stüdyo** düğmesi (veya menüdeki "Stüdyo") Telegram içinde tek sayfa açar: fotoğraftan üretme, dokuyu düzeltme, kemik, hareketleri canlı deneme, ışık ve fon seçme, görüntüyü ya da modeli sohbete gönderme. Sayfa yalnızca botun sahibine çalışır; kimliği Telegram'ın imzasıyla doğrulanır.
- **Kalıcı kayıt:** Ayarların ve son ham model, sohbette sabitlenen "NOVA kayıt" mesajında durur. Sunucu uyuyup uyansa da oradan geri gelir. Bu mesajı silme veya sabitlemesini kaldırma.
- Bota `.glb`, `.obj` veya `.stl` dosyası da gönderilebilir (en çok 20 MB); kemik ve animasyon GPU kullanmadan eklenir.

## Sınırlar

- Kemik ve animasyon yalnızca GLB biçiminde taşınır. Dokulu OBJ, resmiyle birlikte ZIP olarak gelir. STL doku taşımaz.
- İnsan iskeleti ayakta duran, iki kollu ve iki bacaklı karakterler içindir. En iyi sonuç kolları gövdeden ayrı, boydan bir fotoğrafla alınır. Kollar gövdeye kaynamışsa gövdeyle birlikte hareket eder. Karakter algılanmazsa nesne iskeleti kullanılır. Dört ayaklı hayvan iskeleti yoktur. Bitişik çıkan parmaklar yan yana bölünür; el seçilemezse parmak kemiği eklenmez.
- Doku netleştirme yalnızca fotoğrafta görünen tarafı düzeltir; sırt ve yanlar servisin ürettiği gibi kalır. Düz arka planlı fotoğraf ister. En iyi sonuç için fotoğrafı dosya olarak gönder, yerde gölge ve elde yay gibi ince eşya olmasın.
- Ücretsiz GPU günlük kotayla sınırlıdır: girişsiz 2 dakika, ücretsiz hesap 5 dakika; PRO üyelikte daha fazla (güncel süreye Hugging Face sayfasından bak). Kota bütün türler için ortaktır.
- 20 MB'tan büyük ham model sabit mesaja sığmazsa yalnızca ayarlar saklanır.

## Test durumu

Sahte Telegram ve sahte Space ile uçtan uca, örnek modellerle görsel olarak test edildi; GLB çıktıları Khronos glTF doğrulayıcısından hatasız geçti. Render üzerinde çalışıyor; gerçek GPU ile dokulu ve dokusuz üretim ve "3B aç" sayfası kullanımda görüldü. Doku netleştirme örnek modellerle ve gerçek bir fotoğraf-model çiftiyle denendi, gerçek bir servis dokusuyla henüz denenmedi. Stüdyo gerçek telefonda kullanıldı; doku netleştirme gerçek modellerde çalıştı. İskelet yerleşimi gerçek iskeletli örnek modellerle ölçülür (kollar yanda, gövdeye yapışık, ceketli, baş eğik pozlar): kol eklemlerinde ortalama sapma boyun %3–5'i.
