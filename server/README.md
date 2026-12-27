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

## Testlar

```powershell
cd server
.\.venv\Scripts\python.exe -m pytest -q
```
