# AI Dubbing · 1-bosqich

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

Keyingi bosqichlar uchun /api/jobs/{job_id} ostidagi shartnomalar

| Usul va yo‘l | Natija |
|---|---|
| POST /upload multipart video | Hajm va haqiqiy media tekshiruvidan keyin uploaded |
| POST /start | queued |
| POST /cancel | cancelled |
| GET /download | Oqim yoki vaqtinchalik havola |
| POST /download/confirm | Muvaffaqiyatli saqlash tasdiqlangach tozalash |

Bu yo‘llar hozir ro‘yxatdan o‘tmagan. AI xizmatlari kelajakda ish papkasi va manifestni qabul qiladi. Model va API kalitlari hozir talab qilinmaydi. Hozir faqat lokal foydalaning. Ommaviy chiqarishdan avval autentifikatsiya, vazifa egasini tekshirish va limitlar zarur. Faqat foydalanish huquqi bor kontent va ovozlarni ishlating.

## Testlar

server papkasida quyidagi buyruqlarni bajaring. Ikkinchi test haqiqiy Atlas’da sinov vazifasini yaratadi, o‘qiydi va o‘chiradi. Server ishga tushganda odatdagi indekslash va muddati tugagan vazifalarni tozalash ham ishlaydi.

```powershell
.\.venv\Scripts\python.exe -m pytest -q -p no:cacheprovider tests/test_api.py
$env:TEST_ATLAS='1'
.\.venv\Scripts\python.exe -m pytest -q -p no:cacheprovider tests/test_atlas.py
Remove-Item Env:TEST_ATLAS
```

client papkasida npm.cmd run lint va npm.cmd run build ishlating.
