# AI Dubbing Backend & Lokal Ilova

Mustaqil o‘zbekcha AI Dubbing tizimi (FastAPI + React + Gemini Free Tier + BS-RoFormer + FFmpeg).

## Tezkor ishga tushirish (Windows)

1. `server/.env.example` dan `server/.env` yarating va kamida `GEMINI_API_KEY` hamda `MONGODB_URI` ni kiriting.
2. Frontend (`client/dist`) bir marta build qilingan bo‘lishi kerak:
   ```powershell
   cd client
   npm.cmd run build
   ```
3. Loyiha ildizidagi **`start_dubbing.bat`** faylini ikki marta bosing:
   - Backend `http://127.0.0.1:8000` da ishga tushadi.
   - Tayyor React UI ham `http://127.0.0.1:8000` da (alohida ilova oynasida) avtomatik ochiladi.

## Muhim muhit sozlamalari (`server/.env`)

- `STORAGE_PROVIDER=local` (lokal disk) yoki `r2` (Cloudflare R2 private bucket)
- `AUDIO_DEVICE=auto` (NVIDIA CUDA bo‘lsa GPU, bo‘lmasa avtomatik CPU)
- `GEMINI_FREE_PROJECT_CONFIRMED=true` (Google AI Studio Free Tier tasdig‘i; `429` da to‘xtaydi)
- `API_ACCESS_TOKEN=` (ixtiyoriy: to‘ldirilsa `/api/*` so‘rovlari `X-API-Key` yoki `Authorization: Bearer` talab qiladi)
- `RATE_LIMIT_PER_MINUTE=120` (IP bo‘yicha daqiqalik so‘rov chegarasi)

## Asl nutqni tekshirish

Yangi transkripsiyada Gemini dastlabki matnni tayyorlaydi. Silero VAD nutq
oraliqlarini aniqlaydi, Whisper Small esa ajratilgan ovozni lokal ravishda
so‘zma-so‘z qayta tekshiradi. Bir xil so‘zlarning vaqt belgilari siljigan
bo‘lsa, tizim ularni ovozga moslaydi. Tushib qolgan gapni qo‘shish uchun
alohida parchani qayta tinglaganda ham matn mos kelishi kerak. Asl audio
yo‘li mavjud bo‘lsa, tasdiqlashda shu yo‘l ishlatiladi. Qo‘shimcha
tekshiruv ovozni tashqi xizmatga yubormaydi.

Yangi kompyuterda `server` papkasidan quyidagi buyruqlarni bajaring.

```powershell
.\.venv\Scripts\python.exe -m pip install openai-whisper==20250625 silero-vad==6.2.0
.\.venv\Scripts\python.exe install_source_audit.py
```

`TRANSCRIPT_AUDIT=auto` mahalliy model mavjud bo‘lsa tekshiradi. Model
topilmasa, `source_audit_unavailable` ogohlantirishi yoziladi. `required`
model bo‘lmasa ishni to‘xtatadi. `off` qo‘shimcha tekshiruvni o‘chiradi.
`TRANSCRIPT_WHISPER_PATH` odatda `ai_models/whisper/small.pt` bo‘ladi.

`temp/<jobId>/transcripts/transcript.json` tekshirilgan matnni saqlaydi.
`source_audit.json` ichidagi `primarySegments` dastlabki matn, `events`
esa tuzatishlar va tinglab tekshirilishi kerak bo‘lgan joylardir.
`retimed` vaqti o‘zgargan gapni, `recovered` tiklangan gapni, `restored_name`
qayta tekshirilgan ismni bildiradi. `uncovered_voice` joyida nafas yoki
fon ovozi ham bo‘lishi mumkin. Faqat asl trekda qolgan nutq `original_only`
deb belgilanadi. Bahsli so‘zlar, qayta tiklangan gaplar va ismlar
`uncertain` bilan ajratiladi. Eski dublyajni faqat qayta ovozlashtirish
transkripsiyani boshidan ishga tushirmaydi.

### Qahramonlarning ismlari

Har bir video uchun ism ro‘yxati boshidan tuziladi. Gemini odatdagi
transkripsiya javobida eshitilgan ismlarni `personNames` maydonida ham
berishi mumkin. Tizim faqat shu parchadagi matnda uchragan ismlarni
qabul qiladi. Eski javoblarda bu maydon bo‘lmasa, bosh harflar va
yonma-yon kelgan ism qismlaridan foydalanadi. Buning uchun qo‘shimcha
Gemini so‘rovi yuborilmaydi.

Ism, familiya yoki to‘liq ism boshqa replikada ham uchrashi va mahalliy
tekshiruvda tasdiqlanishi kerak. Tizim gapning qolgan qismi mos kelganda
shubhali joyni alohida qayta tinglaydi. Bitta ismning bir necha imlosi
mos kelsa yoki tasdiq yetarli bo‘lmasa, matn saqlanadi. Bir martagina
aytilgan ismning imlosini bu usul bilan ishonchli aniqlab bo‘lmaydi.

`source_audit.json` faylida `nameCandidates` aniqlangan yozilishlar va
ularning vaqtini saqlaydi. `restored_name` yozuvidagi `referenceStart`
qaysi replikaga tayanilganini soniyalarda ko‘rsatadi. `name_conflict`
yozuvlarida variantlar va o‘zgartirish kiritilmagani sababi beriladi.

## Navoiy bilan ovozlash

Ovoz generatsiyasi menyusida **Navoiy TTS (Lokal, bepul)** ni tanlang. Ovoz kompyuterda
yaratiladi. Transkripsiya, tarjima, ijro tahlili va AI sifat tekshiruvi uchun loyiha
Gemini xizmatidan foydalanadi. TTS uchun `ai_models/navoiy-tts` ichida
`emotion_600h_joint.pt`, `emotions_40h.json` va `uztts`, shuningdek
`ai_models/CosyVoice` va `ai_models/CosyVoice2-0.5B` kerak.

Yangi tarjima qoidalari yangi vazifalarda ishlaydi. Ovozlashni qayta ishga tushirish
mavjud tarjima va qo‘lda kiritilgan tahrirlarni saqlaydi. Matn, ovoz namunasi yoki
ijro o‘zgarsa, tegishli replika qayta yaratiladi.

Talaffuzni tekshirish uchun `temp/<jobId>` ichidagi fayllarni solishtiring.

- `translated/dialogue_uz.json` yakuniy dialogni saqlaydi. Vaqt uchun qisqartirilgan
  matnning oldingi varianti `beforeTimingEdit` maydonida qoladi.
- `tts/manifest.json` ichidagi `spokenText` modelga berilgan matnni ko‘rsatadi.
  `retries` qayta urinishlar soni, `audioWarnings` esa ovozdagi ehtimoliy muammolar.
  Bu tekshiruv har bir so‘z to‘g‘ri aytilganini kafolatlamaydi.
- `sync/manifest.json` dagi `tempo` tezlik koeffitsiyenti. `1.0` tabiiy tezlikni,
  `1.10` esa 10 foiz tezlashtirilganini bildiradi. `addedPauseSeconds` mavjud sukutga
  qancha vaqt qo‘shilganini, `overflowSeconds` esa replikaga ajratilgan vaqtdan qancha
  oshilganini ko‘rsatadi. `needsReview` belgilangan joylarni tinglab tekshiring.

### Navoiy talaffuzini lokal tekshirish

Bu kompyuterda tekshiruvchi `ai_models/uzbek-ctc` papkasiga o‘rnatiladi. Boshqa
kompyuterga ko‘chirganda `server` ichidan quyidagi buyruqni bajaring.

```powershell
.\.venv\Scripts\python.exe install_uzbek_verifier.py
```

Skript [o‘zbekcha Wav2Vec2 modelining](https://huggingface.co/AlexAnoshka/wav2vec2-xls-r-uzbek-cv8)
belgilangan versiyasini yuklaydi (taxminan 1,26 GB) va fayllarning SHA-256
qiymatlarini solishtiradi. Mavjud to‘g‘ri fayllar qayta yuklanmaydi.
Tekshiruv CPU da ishlaydi va internetga ovoz jo‘natmaydi. Loyihaning avvaldan
mavjud Gemini bosqichlari alohida ishlaydi.

1. Navoiy bir xil qahramon va ijro ko‘rsatmasi bilan kamida ikki variantni sinaydi.
   Tushib qolgan tovush, shubhali so‘z, uzilish yoki vaqt muammosida qo‘shimcha
   urinish mumkin. Uzoq replikani qayta o‘qishda ikki tugallangan gap alohida
   yozilishi mumkin. Har bir variant butun matn bilan solishtiriladi.
2. Tekshiruvchi avval ovozdan mustaqil matn chiqaradi. Keyin harflar ovozning
   qaysi qismiga mos tushishini baholaydi. So‘zlarning to‘liqligi, pauza va
   davomiylik, namuna ovoziga o‘xshashlik, asl ovozdagi ohang va kuch o‘zgarishi
   tanlovga ta’sir qiladi. Bu baho aktyor mahoratini o‘lchamaydi. Ayniqsa ism,
   qisqa undov yoki tez gapda nutqni tanish modeli adashishi mumkin.
3. **Dialoglar** ichida shubhali replikalarni saralab, ularni tinglang.
   **Yangi ijro uchun belgilash** va keyin **Qayta ovozlashtirish (TTS)** orqali
   matnni saqlab, yangi variant oling. O‘zgarmagan, avval shu sozlamalarda
   tayyorlangan replikalar keshdan olinadi. Birinchi yangilashda eski formatdagi
   ovozlar qayta yaratiladi. Bir necha ijro hisobiga vaqt ko‘proq ketadi.

`pronunciation_uz.json` faylida talaffuzni kiriting. Masalan, `"New York": "Nyu York"`
faqat ovozga ta’sir qiladi. To‘liq so‘z yoki ibora mos tushishi kerak.
Qo‘shimchali shakllar kerak bo‘lsa, ularni alohida kiriting. Qiymatga teg
yoki tinish belgisi qo‘shmang. Bo‘sh lug‘at uchun `{}` ishlating.

| `.env` parametri | Vazifasi |
| --- | --- |
| `NAVOIY_VERIFICATION=auto` | Model o‘rnatilganida tekshiradi. Topilmasa hisobotda ogohlantiradi. `required` model bo‘lmasa ishni to‘xtatadi, `off` tekshiruvni o‘chiradi. |
| `NAVOIY_MAX_TAKES=3` | Bir ijro bo‘lagi uchun 2 dan 5 gacha urinish. Jim yoki buzilgan ovozlar ham hisoblanadi. |
| `NAVOIY_VERIFIER_DIR=ai_models/uzbek-ctc` | Tekshiruvchi model joylashuvi. |
| `NAVOIY_LEXICON=pronunciation_uz.json` | Talaffuz lug‘ati. |

`tts/manifest.json` dagi `verification.spans` har bir variant va tanlangan
`selectedSeed` ni saqlaydi. `speech.errorRate` o‘zbekcha harf birikmalarini
hisobga olgan matn farqi. `weakLetters` va `omittedUnits` tinglab tekshirish uchun
taxminlar. `sync/manifest.json` dagi `speechCheck` sezilarli o‘zgarishdan keyingi
tekshiruv, `qc/report.json` esa yakuniy xulosani beradi.

## Testlar

```powershell
cd server
.\.venv\Scripts\python.exe -m pytest -q
```
