# AI Dubbing · 4-bosqich

## BS-RoFormer

CUDA muhiti uchun avval torch==2.11.0, torchaudio==2.11.0 va torchvision==0.26.0 paketlarini https://download.pytorch.org/whl/cu128 indeksidan o‘rnating. Keyin requirements-ai.txt ni o‘rnating. AUDIO_SEPARATOR_MODEL=model_bs_roformer_ep_317_sdr_12.9755.ckpt va AUDIO_DEVICE=auto belgilang. CPU uchun AUDIO_DEVICE=cpu ishlaydi. Model ai_models ichida bir marta saqlanadi, server ishlayotgan paytda xotirada qayta ishlatiladi.

Worker audio ajratilgach separating_dialogue bosqichini bajaradi. Natija stems ichida part_XXXXXX_dialogue.wav va part_XXXXXX_background.wav fayllari. stems_ready keyingi transkripsiya uchun tayyorlikni bildiradi. Bu model vocals/instrumental uchun o‘qitilgan, kino dialogi va effektlarini mukammal ajratishi kafolatlanmaydi. Natijani tinglash kerak.

Multichannel original saqlanadi, hozir model uchun stereo nusxa ishlatiladi. Surround fon eksporti hali bajarilmagan. 30 soniyalik bloklar 5 soniyalik kontekst bilan bajariladi. Model paytida bekor qilish joriy blok tugagach aniqlanadi. CPU inference bu kompyuterda vaqt bo‘yicha sinovdan o‘tkazilmagan. Birinchi lokal tekshiruv uchun python test_separation_sample.py buyrug‘i temp ichidagi MP4 dan 30 soniya oladi. test_separation_sample.py odatdagi pytest to‘plamiga kirmaydi.

Python 3.12 va Node 20.20.2 bilan tekshirildi. PowerShell’da loyiha ildizidan ikkita terminal oching.

## Backend

```powershell
cd server
.\.venv\Scripts\python.exe main.py
```

Yangi kompyuterda avval `py -3.12 -m venv .venv`, keyin `.\.venv\Scripts\python.exe -m pip install -r requirements.txt` buyrug‘ini bajaring. .env mavjud bo‘lmasa .env.example nusxasini oling. FFmpeg va FFprobe PATH orqali topilishi yoki .env da to‘liq yo‘l berilishi kerak.

## Frontend

```powershell
cd client
npm.cmd run dev -- --strictPort
```

Yangi nusxada avval npm.cmd ci ishlating. http://localhost:5173 manzilini oching. VITE_API_BASE_URL standart qiymati http://127.0.0.1:8000. Frontendga maxfiy qiymat yozmang.

## Atlas

server/.env ichida MONGODB_URI ga Atlas Drivers ulanish satrini yozing. Paroldagi maxsus belgilarni URL formatida kodlang. Atlas Network Access’da joriy IP va foydalanuvchining dubbing.jobs uchun o‘qish, yozish va indeks yaratish ruxsatlarini tekshiring. Sozlama o‘zgarganda serverni qayta ishga tushiring. Ulanishsiz Jobs so‘rovlari 503 qaytaradi.

Lifespan bitta MongoClient ochadi. jobId uchun sparse unique va purgeAt uchun TTL indeks yaratiladi. Faqat ownerApp=ai-dubbing-v1 va joriy provider yozuvlari boshqariladi. Har 5 daqiqada expiresAt muddati tugagan faol bo‘lmagan vazifalar tozalanadi. Fayllar o‘chirilgach purgeAt belgilanadi. Saqlash turini almashtirishdan oldin eski vazifalarni tozalang.

Standart local rejimida temp/<uuid> ishlatiladi. R2 uchun private bucket, R2_ACCOUNT_ID, R2_ACCESS_KEY_ID, R2_SECRET_ACCESS_KEY, R2_BUCKET_NAME va R2_ENDPOINT_URL=https://<account>.r2.cloudflarestorage.com kerak. Imzolangan havola 600 soniya amal qiladi. R2 ga video yuborish hali ulanmagan.

## API

- GET /api/health backend va MongoDB holatini qaytaradi.
- GET /api/system/info faqat development rejimida ishlaydi. GPU ro‘yxati CUDA testi emas.
- POST /api/jobs uchun JSON namunasi `{"sourceLanguage":"auto","targetLanguage":"uz"}`.
- GET va DELETE /api/jobs/{job_id} vazifani o‘qiydi va fayllari bilan o‘chiradi.

## Video yuklash

Atlas va local saqlash rejimi kerak. Bir dona server jarayonini ishlating. Job yaratib, POST /api/jobs/{job_id}/upload ga multipart/form-data ichida video maydonini yuboring. MP4, MOV, MKV va WebM uchun standart chegara 10000 × 1024² bayt. FFprobe konteyner oilasi, video oqimi, o‘lchamlari va davomiyligini tekshiradi. Natija uploaded bo‘ladi. Audio treklar soni, kodek va hajm video maydonida qaytadi.

Brauzer progressi jo‘natilgan baytlarni bildiradi. So‘rovni uzish orqali bekor qiling. Server uzilishni aniqlaganda qisman yozilgan faylni o‘chiradi. Server kutilmaganda to‘xtasa, keyingi ishga tushishda yarim yuklangan vazifalar failed holatiga o‘tadi. failed yoki cancelled uchun shu ID bilan boshidan qayta yuklash mumkin.

## Navbat va fon tekshiruvi

Bitta lokal server jarayonida bitta worker ishlaydi. Shu Atlas bazasiga bir vaqtda ikkinchi server yoki qo‘shimcha Uvicorn worker ulamang. MongoDB navbati queuedAt va _id bo‘yicha tartiblanadi.

1. Video yuklang va “Audioni ajratish” tugmasini bosing. POST /api/jobs/{job_id}/start audio trekli videoni navbatga qo‘shadi.
2. GET /api/jobs/{job_id} orqali status, currentStage va progress ni oling. React faol vazifani har 1,5 soniyada tekshiradi. Sahifa yangilansa ID sessionStorage orqali tiklanadi.
3. POST /api/jobs/{job_id}/cancel navbatdagi ishni bekor qiladi. Ishlayotgan vazifada cancelRequested belgilanadi. Worker to‘xtagach cancelled qaytadi. Fayl saqlanadi.
4. Xato yoki bekor qilishdan keyin /start orqali davom eting. Server qayta ochilganda processing vazifalari navbatga qaytadi. Har 64 MiB uchun SHA-256 saqlanadi. Fayl o‘zgarmagan bo‘lsa, oxirgi to‘liq bo‘lakdan keyin davom etadi.

## Original audio

GET /api/jobs/{job_id} javobida video.tracks ichidagi index FFprobe oqimi raqami. POST /api/jobs/{job_id}/start?track=2 tanlangan trekni navbatga qo‘shadi. Parametrsiz oldingi tanlov, standart trek yoki birinchi audio trek olinadi. Tayyor vazifada boshqa trekni tanlab qayta boshlash mumkin. Yangi muvaffaqiyatli natija avvalgi WAV to‘plamini almashtiradi.

ready va audio_ready tanlangan trek tayyorligini bildiradi. Umumiy progress fayl tekshiruvi va manifest uchun 20%, audio ajratish va tekshirish uchun 80% vazn ishlatadi. Bu dublajning tugash foizi emas.

temp/<job_id>/audio/original/part_000000.wav va keyingi fayllar 32-bit float PCM formatida. Asl kanal soni va sample rate saqlanadi. Standart bo‘lak taxminan 600 soniya, juda yuqori sample rate uchun fayl hajmi cheklanadi. audio.parts elementlaridagi startFrame va frames bo‘yicha ketma-ket o‘qing. audio.peak va audio.rms chiziqli amplitudalar. Past sifatli original trek WAV orqali yaxshilanmaydi. Audio ajratish to‘xtasa shu qadam boshidan bajariladi.

### Worker bosqichlarini boshqarish

app/workers/dubbing_worker.py ichidagi STAGES ketma-ket ishlaydi. Har bir Stage noyob nom, funksiya, versiya va musbat vaznga ega. Funksiya path va context oladi, kichik BSON lug‘atini qaytaradi. Katta natijalarni vazifa papkasiga yozing. context.results orqali oldingi natijalarni o‘qing. Uzoq amallarda context.check_stop() va context.report(foiz) ni muntazam chaqiring. Qayta bajarish xavfsiz bo‘lishi kerak.

MongoDB stageResults maydonida tugagan qadam versiyasi, natijasi va vaqti saqlanadi. Fayl o‘zgarsa tekshiruv yangidan boshlanadi. Versiya almashsa shu qadam va undan keyingilari qayta bajariladi. TemporaryFailure, TimeoutError yoki ConnectionError uchun jami 3 urinish bor. Kutish 1 va 2 soniya. Doimiy xatoda vazifa failed bo‘ladi. /start orqali oxirgi saqlangan natijadan davom ettirish mumkin.

Keyingi bosqichlar uchun /api/jobs/{job_id} ostidagi shartnomalar

| Usul va yo‘l | Natija |
|---|---|
| GET /download | Oqim yoki vaqtinchalik havola |
| POST /download/confirm | Muvaffaqiyatli saqlash tasdiqlangach tozalash |

Bu yo‘llar hozir ro‘yxatdan o‘tmagan. AI xizmatlari kelajakda ish papkasi va manifestni qabul qiladi. Model va API kalitlari hozir talab qilinmaydi. Hozir faqat lokal foydalaning. Ommaviy chiqarishdan avval autentifikatsiya, vazifa egasini tekshirish va limitlar zarur. Faqat foydalanish huquqi bor kontent va ovozlarni ishlating.

## Testlar

server papkasida quyidagi buyruqlarni bajaring. Ikkinchi test haqiqiy Atlas’da sinov vazifasini yaratadi, o‘qiydi va o‘chiradi. Server ishga tushganda odatdagi indekslash va muddati tugagan vazifalarni tozalash ham ishlaydi.

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-dev.txt
.\.venv\Scripts\python.exe -m pytest -q tests/test_api.py tests/test_upload.py tests/test_queue.py tests/test_audio.py
$env:TEST_ATLAS='1'
.\.venv\Scripts\python.exe -m pytest -q -p no:cacheprovider tests/test_atlas.py
Remove-Item Env:TEST_ATLAS
```

client papkasida npm.cmd run lint va npm.cmd run build ishlating.

## Gemini va xarajatlar

6-bosqich faqat Gemini ishlatadi. OpenAI maydonlari eski konfiguratsiyadan saqlangan va ishlatilmaydi. GEMINI_API_KEY ni server/.env ichiga yozing. Model nomlari 2026-12-22 kuni https://ai.google.dev/gemini-api/docs/models va https://ai.google.dev/gemini-api/docs/pricing orqali tekshirildi. Default Gemini 3.5 Flash-Lite umumiy vazifalar uchun, Gemini 2.5 Flash Preview TTS ovoz uchun belgilangan. Rasmiy katalog mavjudligi sizning akkauntingizdagi ruxsatni kafolatlamaydi. GeminiClient.validate_model bilan akkauntdagi mavjudlik tekshiriladi.

GeminiClient worker oqimida ishlatiladi. Pipeline.generate(workspace, model, payload, estimated_usage=..., audio_seconds=...) orqali chaqiring. estimated_usage lug‘ati input, output, cached yoki audio_output tokenlaridan iborat. Sekundlar alohida kuzatiladi va token narxiga qayta qo‘shilmaydi. Kelajakdagi audio adapterlari haqiqiy davomiylikni uzatishi kerak.

pricing.json standart pulli tariflarni 1 million token uchun USD ko‘rinishida saqlaydi. Bepul tier, batch, grounding, cache saqlash va soliq hisoblanmaydi. Hozirgi gateway tool yoki server cache yaratmaydi. Tarif yoki billing rejimi o‘zgarsa faylni yangilang. Model qaytargan usageMetadata va tarifdan hisoblangan actualCost provayder invoice’i bilan aynan bir xil bo‘lishi kafolatlanmaydi.

Har job papkasidagi ai_usage.sqlite javob, token sarfi, tarif asosidagi hisob va taxminni saqlaydi. Fayl cleanup orqali boshqa vaqtinchalik fayllar bilan o‘chadi. Bir xil model va payload uchun saqlangan javob olinadi. Yangi prompt yoki model yangi so‘rov bo‘ladi. 429 uchun eng ko‘pi uchta urinish, Retry-After bo‘yicha eng ko‘pi 60 soniya kutish ishlaydi. Boshqa xatolar yashirilgan matn bilan qaytadi. Timeout yoki server 5xx dan keyin pending yozuv qoladi. Noma’lum natijani avtomatik qayta yuborish mumkin emas. Uni billing bo‘yicha tekshirmasdan o‘chirmang.

Token metadata yoki tarif yetishmasa actualCost null bo‘ladi. knownCost ma’lum qismini ko‘rsatadi. summary va sync_job MongoDB’dagi dubbing.jobs xarajat maydonlarini yangilaydi. Ishchi pipeline hali tashqi AI so‘rovlarini bajarmaydi, ular keyingi bosqichlarda ulanadi. GET /api/ai/status faqat development muhitida kalit borligini, modellar va tariflarni ko‘rsatadi, kalitning o‘zini qaytarmaydi.

Haqiqiy API kaliti yo‘qligida testlar MockTransport yordamida tarmoqsiz ishlaydi. Testlar uchun tests/test_gemini.py ni bajaring.

## 7-bosqich transkripsiya

Worker transcribing bosqichida stems dialog fayllarini 60 soniyalik oynalarda va ikki tomonda 2 soniya kontekst bilan o‘qiydi. Har oyna mono 16 kHz PCM nusxasi sifatida Gemini generateContent ga yuboriladi. Original WAV o‘zgarmaydi. Faqat aniq raqamli sukut so‘rovsiz o‘tkaziladi. Fon shovqinini nutq deb avtomatik taxmin qiladigan lokal VAD hozir ulanmagan.

transcripts/transcript.json original til, segment ID, original matn, boshlanish/tugash soniyalari, til va uncertain belgisini saqlaydi. noDialogueIntervals transkripsiyada nutq yozilmagan oraliqlar, ular tasdiqlangan akustik sukut emas. Model vaqtlarni taxmin qiladi. Pauza chegaralari ham shulardan olinadi. Har qismning vaqt siljishi hisoblanadi, chegaradagi takroriy matnlar kamaytiriladi. Tuzilma, segment chegaralari va to‘liq API javobi tekshiriladi. Bu tekshiruv matnning eshitilgan nutqqa aynan mosligini kafolatlamaydi. manualReviewRequired doim saqlanadi.

Job ready/transcript_ready bo‘lganda GET /api/jobs/{job_id}/transcript JSON faylni beradi. UI original til va dialoglar sonini ko‘rsatadi. Gemini javoblari job cache ichida saqlanadi, takroriy so‘rovlar qayta to‘lanmaydi. Transkripsiya qayta boshlansa, o‘zgarmagan oynalar cache’dan olinadi.

Real sinov uchun test_transcription_sample.py faqat alohida ruxsat bilan bajariladi. U temp/separation_sample ichidagi 30 soniyalik dialogni Google Gemini’ga yuboradi va pulli so‘rov bo‘lishi mumkin. pytest bu skriptni bajarmaydi.
