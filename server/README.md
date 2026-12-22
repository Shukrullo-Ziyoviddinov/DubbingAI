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

## Testlar

```powershell
cd server
.\.venv\Scripts\python.exe -m pytest -q
```
