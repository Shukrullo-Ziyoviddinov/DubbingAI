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

## Gemini bilan kino dialoglarini tarjima qilish

Yangi vazifada bir odamga tegishli deb belgilangan qisqa savol va javob
alohida qoladi. Bir gapning ishonchli davomi birlashtirilsa,
`transcripts/speakers.json` ichidagi `sourceSegmentIds` asl replikalarni ko‘rsatadi.
Bu qoida transkripsiyada allaqachon bitta replikaga yozilgan ikki ovozni ajratmaydi.

Tarjima sahnadagi pauza va gap chegaralariga qarab guruhlanadi. Har guruh uchun
Gemini avval dialog yozadi, keyin uni asl suhbat bilan solishtirib tahrirlaydi.
Ikkala bosqich ham oldingi va keyingi replikalarni ko‘radi. Murojaatni saqlash uchun
oldingi tahrirlangan matndan misollar beriladi. Oldindan ma’lum ism va atamalarni
`translated/glossary.json` faylida `source`, `target` va `kind` maydonlari bilan
JSON ro‘yxati sifatida berish mumkin. `kind` qiymati `name`, `term` yoki `phrase`.

`translated/dialogue_uz.json` ichida `needsReview` belgilangan gaplarni asl nutq
bilan solishtiring. `source_uncertain` asl matn noaniqligini, `interruption_reworded`
bo‘lingan gap tahrirda o‘zgarganini, `check_address` murojaat almashganini bildiradi.
`review_edit_rejected` bo‘lsa, tahrirda ism, summa yoki bo‘lingan gap yo‘qolishi
mumkinligi sababli birinchi variant saqlangan. Inglizcha matnda inkor va raqam
bilan yozilgan butun pul miqdorlari ham tekshiriladi. Bu ogohlantirishlar
taxminiy. Masalan, ritorik savol o‘zbekchada undovga aylanishi mumkin.

## Dublyaj vaqtini qisqartirish

### Cloudflare R2

`STORAGE_PROVIDER=r2` bo‘lsa, server videoni diskda tekshirgach dublyajni
boshlash mumkin. Asl video R2’ga fonda yuboriladi. Eksport tugagach MP4 va
MP3 darhol mahalliy serverdan ochiladi. Server bu ikki faylni R2’ga parallel
yuboradi va ikkalasi tayyor bo‘lgach `manifest.json` faylini joylaydi.

Vazifa ma’lumotlarida `r2Input.state` va `r2Output.state` bulutga yuborish
holatini ko‘rsatadi. `pending` navbat yoki yuklashni, `retry` qayta urinishni,
`synced` esa bulutdagi nusxa tayyorligini bildiradi. Server qayta ishga tushsa,
MongoDB’da saqlangan navbat davom etadi. Muvaffaqiyatli yuborilgan fayllar
qayta jo‘natilmaydi. Uzilgan fayl boshidan yuklanadi. Bulutga yuborish
tugaguncha mahalliy fayllarni saqlang. Tozalash tasdiqlansa, server shu
vazifadagi faol yuklash tugashini kutib, ikkala joydagi fayllarni o‘chiradi.

### Server va modellar

Sahna chegaralari audio ajratish paytida fonda aniqlanadi. Dekoder barcha
kadrlarni asl tartibda tekshirish uchun 12 tadan o‘qiydi. Audio oynalari
60 soniyalik, chegaralarda ikki soniyalik kontekst saqlanadi.

Kamida 4 GiB bo‘sh CUDA xotirasi bo‘lsa, Pyannote nutqni matnga o‘tkazish
bilan bir vaqtda ishlay boshlaydi. Aks holda tahlil navbat bilan bajariladi.
Gemini orqali personajlarni tekshirish matn va kadrlar tayyor bo‘lgach boshlanadi.
Bosqich natijalaridagi `analysisPrefetched` fon natijasi ishlatilganini ko‘rsatadi.
`localAnalysisSeconds` va `backgroundScanSeconds` boshqa bosqichlar bilan
ustma-ust tushishi mumkin, ularni umumiy vaqtga qayta qo‘shmang.

Gemini emotsiya tahlilida bo‘shagan o‘ringa navbatdagi so‘rovni yuboradi.
Javoblar video tartibida saqlanadi. Oxirgi so‘rovlar bajarilayotganda bo‘sh
o‘rin bo‘lsa va birinchi tarjima guruhi uchun barcha emotsiyalar tayyor
bo‘lsa, dastlabki tarjima fonda boshlanadi. Tarjima bosqichi model va so‘rov
matni aynan mos kelgandagina bu javobni ishlatadi (`firstDraftPrefetched`).
Keyingi guruhlar oldingi tarjimaning tahriri tugashini kutadi.
`draftWaitSeconds` va `reviewWaitSeconds` tarjima bosqichida dastlabki matn
va tahrir javoblarini kutishga ketgan vaqtni alohida ko‘rsatadi.

Yangi Navoiy dublyajida sinxronlash ketma-ket ikki dialogning ovozi
tayyor bo‘lgach boshlanadi. Uzun gap uchun Gemini matnni qisqartirayotgan
vaqtda Navoiy keyingi dialogni ovozlay oladi. Qayta ovozlash va talaffuz
tekshiruvi asosiy ishchi oqimda qoladi. Tiklangan loyihalar hamda Gemini
TTS avval barcha ovozlarni tayyorlaydi. Ikkala provayderda ham bir ish
davomida qayta sinxronlashda o‘zgarmagan audio va tekshiruvlar qayta ishlatiladi.

`earlyTimingRequests` oldindan boshlangan so‘rovlar sonini bildiradi.
`earlyRequestSeconds` ularning umumiy davomiyligi. `syncDuringTtsSeconds`
ovozlash bosqichida sinxronlashga sarflangan vaqt. Tezlikni solishtirganda
ovozlash va sinxronlash bosqichlarining jami vaqtini oling. Ushbu ikki
qo‘shimcha o‘lchovni jami vaqtga qo‘shmang.

Har bir bosqichda oddiy foiz yangilanishlari MongoDB’ga ko‘pi bilan sekundiga
bir marta fon rejimida yoziladi. Bosqich boshlanishi, tugashi, fayl bloklari
va tiklash ma’lumotlari darhol saqlanadi. Gemini so‘rovlarining hisobi avval
loyihaning SQLite bazasida saqlanadi va navbatdagi yangilanish bilan MongoDB’ga
o‘tadi. `stageResults` ichida `progressReports` oddiy foiz xabarlari sonini,
`progressWrites` esa shular uchun yuborilgan yozuvlar sonini ko‘rsatadi.

`GEMINI_PARALLEL_REQUESTS=3` bir vaqtda javob kutiladigan mustaqil so‘rovlar
sonini belgilaydi (1–4). 1 qiymati bilan ular ketma-ket bajariladi.
`GEMINI_MIN_INTERVAL_SECONDS` so‘rovlarni boshlash orasidagi eng kam vaqt.
Bir xil so‘rov bir marta yuboriladi. 429 javobidan keyin navbatda turgan
so‘rovlar to‘xtatiladi. Avval yuborilgan so‘rovlar yakunlanishi mumkin.

Transkripsiya, emotsiya tahlili, Gemini TTS va yakuniy ovoz tekshiruvi
mustaqil bo‘laklarda ishlaydi. Natijalar video tartibida yoziladi. Tarjima
avvalgi suhbat, murojaat va lug‘atga bog‘liq bo‘lgani uchun ketma-ket qoladi.
Shu vaqtda mahalliy ovoz modellari xotiraga yuklanadi.
Yangi Navoiy ishida tarjimaning dastlabki uch guruhidan 24 tagacha tekshirilgan
replika qolgan guruhlar tarjima qilinayotganda ovozlanishi mumkin. Yakuniy
sozlamalar va matn mos tushgandagina shu audio ishlatiladi. Bunday replikalar
soni tarjima natijasidagi `earlySpeechCount` maydonida ko‘rsatiladi. Navoiy ovoz yaratishda
bitta videokartadan navbat bilan foydalanadi.

`GEMINI_CUDA_VERIFIER=true` Gemini yaratgan ovozni mahalliy tekshirishda
videoxotira yetarli bo‘lsa GPU ishlatadi. Sozlamalarni o‘zgartirgach,
worker jarayonini qayta ishga tushiring. Tezlikni solishtirganda
`stageResults` ichidagi `elapsedSeconds` va `synthesizing_tts.output.cachedCount`
qiymatlarini birga tekshiring. Eski ishning tayyor audio fayllarini qayta ishlatish
yangi videoning ovozlash vaqtini ko‘rsatmaydi.

## ElevenLabs bilan ovozlash

Serverning `.env` faylida `ELEVENLABS_API_KEY` qiymatini kiriting. Kalitga
ovozlar ro‘yxatini o‘qish va Text to Speech ruxsatlari kerak. Serverni qayta
ishga tushiring va ovoz generatsiyasidan **ElevenLabs · Eleven v4 Turbo**
variantini tanlang. Hisobdagi jins belgisi yo‘q ovozlarni qo‘lda tanlash mumkin.
Ovozlar ro‘yxati `/v2/voices` orqali olinadi. Har bir dialog uchun alohida
Text to Dialogue WebSocket ulanadi. Faqat `eleven_v4_turbo`, o‘zbek tili
va 24 kHz mono PCM ishlatiladi. `ELEVENLABS_PARALLEL_REQUESTS` 1 dan 4 gacha,
dastlabki qiymati 2. Obunangizdagi bir vaqtdagi so‘rovlar limitiga moslang.

Har bir yangi ijro ElevenLabs kreditini sarflaydi. Matn va ovoz mos kelsa
saqlangan ijro qayta ishlatiladi. Sinxronlash va sifat nazorati o‘zicha
qo‘shimcha pullik ijro buyurmaydi. Muammoli satr uchun muharrirda yangi
ijroni tanlash mumkin. Hisobdagi aniq sarfni ElevenLabs panelidan ko‘ring.
Tarjima va boshqa umumiy tahlillar uchun Gemini sozlamalari kerak.

## Navoiy bilan ovozlash

### Tahrirdan keyin qayta dublyaj

Navoiy dialog matni yoki ovozi saqlangach, bo‘sh turgan ishchi 0,7 soniyadan
so‘ng shu dialogni fonda tayyorlaydi. Fonda Gemini so‘rovi yuborilmaydi.
Yangi tahrir oldingi ijroni bekor qiladi. Tayyor ovozlar 30 daqiqagacha
operativ xotirada turadi (ko‘pi bilan 128 ta yoki 48 MiB audio). Server
qayta ishga tushsa, saqlangan tahrirlar asosida zarur ovozlar qayta yaratiladi.
Fonda tayyorlangan ijro faqat yakuniy so‘rov kaliti bilan to‘liq mos kelsa
ishlatiladi. Yangi ijro so‘rovi alohida kalit oladi.

Sinxronlash har safar vaqt chizig‘ini qayta hisoblaydi. Kirish va chiqish
audio fayllari, tempo, pauzalar va talaffuz nazorati mos kelganda oldingi
sinxron ovoz saqlanadi. Avval rad etilgan bir xil mahalliy qisqartirish va
tuzatish urinishlari `tts/rejected.json` orqali eslab qolinadi.
Gemini sifat bahosi dialog yoki yonidagi replika o‘zgarganda yangilanadi.
Mahalliy nazorat va yakuniy miks tekshiruvi barcha dialoglar uchun ishlaydi.
Eski loyihada kerakli tekshiruv ma’lumotlari bo‘lmasa, ular birinchi qayta
dublyajda yaratiladi.

`stageResults.<bosqich>.output` ichida `preparedEditCount` fonda tayyorlangan
va ishlatilgan ijrolarni, `reusedAudioCount` saqlangan sinxron fayllarni,
`skippedRejectedTakes` va `skippedRejectedRepairs` takrorlanmagan urinishlarni,
`reusedVerdictCount` esa oldingi sifat baholari sonini ko‘rsatadi.

### Model va videoxotira

Navoiy bir xil ovoz namunasining xususiyatlarini xotirada saqlaydi.
O‘zbekcha model barcha kerakli vaznlar va buferlarni o‘z ichiga olsa,
ishchi jarayon CosyVoice2 bazaviy `llm.pt` faylini qayta yuklamaydi.
Qisman vaznlar yoki mos kelmaydigan format uchun odatiy yuklash yo‘li saqlanadi.
NVIDIA kartasida CosyVoice2 dekoderi odatda CUDA Graph bilan ishlaydi.
Mos kelmagan yoki uzun replikalar odatiy dekoderga qaytadi.
Ovoz yaratishda bir replikadagi takroriy hisoblar bir xil CUDA Graph orqali
bajariladi. Har bir yangi replika uchun alohida hisob boshlanadi. Barcha
diffuziya qadamlari saqlanadi. Faqat shu qismni o‘chirish uchun
`NAVOIY_FLOW_GRAPH=false` ni belgilang.
Ikkala tezlashtirishni o‘chirish uchun `.env` faylida `NAVOIY_CUDA_GRAPH=false`
deb yozib, worker jarayonini qayta ishga tushiring. Ijrolar soni va talaffuz
tekshiruvi o‘zgarmaydi. Har bir tugagan bosqichning davomiyligi soniyalarda
`stageResults.<bosqich>.elapsedSeconds` maydoniga yoziladi.
Shu yerda `navoiy` maydoni ovozlangan satrlar, barcha urinishlar va ularga
ketgan vaqtni ko‘rsatadi. `inferenceSeconds` ovoz yaratish, `assessmentSeconds`
esa ijrolarni baholashga ketgan vaqtni bildiradi. Ikkalasi ham `seconds`
ichiga kiradi. 8 GiB gacha bo‘lgan kartalarda yoki 4 GiB dan kam joy qolganda
ishchi jarayon ovozlashdan oldin audio ajratish va personajlarni aniqlash
modellari keshini bo‘shatadi. Birinchi ijrodan so‘ng tekshiruv modeli va
qo‘shimcha 1 GiB uchun joy bo‘lsa, talaffuz CUDA orqali FP32 aniqlikda tekshiriladi.
Joy yetishmasa, keyingi tekshiruv kamida 10 soniyadan so‘ng yana GPUga
o‘tishga urinadi. Bo‘sh joy 512 MiB dan kamayganda yoki CUDA xotira xatosida
tekshiruv CPUga o‘tadi va 30 soniyadan keyin joy yana tekshiriladi.
Faqat protsessorda tekshirish uchun `NAVOIY_CUDA_VERIFIER=false` deb belgilang.

`tts/manifest.json` ichidagi har bir yangi dialogning `renderStats` maydonida
`gpuChecks`, `cpuChecks`, `gpuCheckSeconds`, `cpuCheckSeconds` va CPUga o‘tish
sababi (`lastCpuReason`) yoziladi. Tekshiruv vaqti `assessmentSeconds` ichiga kiradi.
`minFreeMiB` kuzatilgan eng kam bo‘sh joy, `torchPeakMiB` esa shu dublyajda
ovozlash boshlanganidan beri PyTorch ajratgan eng katta faol xotira miqdori.
`verifierMiB` tekshiruv modelining vazni va buferlari hajmini bildiradi.
Bosqich statistikasi `stageResults.<bosqich>.navoiy` da jamlanadi.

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
- `tts/manifest.json` ichidagi `spokenText` kutilgan talaffuz matnini ko‘rsatadi.
  Agar qayta o‘qishda harf registri o‘zgarsa, variantdagi `modelText` modelga
  berilgan shaklni saqlaydi. Tarjima va subtitrlar o‘zgarmaydi.
  `retries` qayta urinishlar soni, `audioWarnings` esa ovozdagi ehtimoliy muammolar.
  Bu tekshiruv har bir so‘z to‘g‘ri aytilganini kafolatlamaydi.
- `sync/manifest.json` dagi `tempo` tezlik koeffitsiyenti. `1.0` tabiiy tezlikni,
  `1.10` esa 10 foiz tezlashtirilganini bildiradi. `addedPauseSeconds` mavjud sukutga
  qancha vaqt qo‘shilganini, `overflowSeconds` esa replikaga ajratilgan vaqtdan qancha
  oshilganini ko‘rsatadi. `needsReview` belgilangan joylarni tinglab tekshiring.

## Navoiy va Gemini TTS uchun umumiy sifat nazorati

### Gemini TTS ijrosini sahnaga moslash

Gemini uchun `gemini_prosody.py` ajratilgan asl nutqdan ohangning ko‘tarilishi yoki
pasayishi, ovoz kuchi, ritm va sukutlarni lokal baholaydi. Yonma-yon replikalardan
savol, javob va bo‘lingan fikrga oid qisqa ko‘rsatma tanlanadi. Qo‘shni gaplarning
matni va asl ovoz shu sababli TTS xizmatiga yuborilmaydi.

Gemini 3.8 bir replikani bitta so‘rovda oladi. Ohang o‘zgarishi `speechMetadata.style`
orqali beriladi. Urg‘u uchun tanlangan so‘z faqat ovozlash so‘rovida katta harflar
bilan yoziladi. Nafas, kulgi va yig‘i belgilari ijro tahlili yoki tasdiqlangan
matn belgilaridan olinadi. Sukutning o‘zi nafas hisoblanmaydi. Tarjimada so‘z
tartibi o‘zgarishi sababli urg‘u va pauzaning joyi taxminiy.

`tts/manifest.json` faylidagi `prosody` maydoni lokal tahlilni, `speechStyle`
esa Gemini 3.8 ga berilgan ohangni ko‘rsatadi. Emotsiya mos kelmasligi sifat
hisobotida belgilanadi. Faqat shu sabab bilan yangi Gemini ijrosi yaratilmaydi.

### Ijro va talaffuzni tekshirish

Ikkala xizmat bir xil talaffuz lug‘ati va lokal tekshiruvdan foydalanadi.
Gemini TTS ovoz hosil qilish uchun matnni Google xizmatiga yuboradi.
Navoiy ovozni lokal yaratadi. Gemini avval bitta ijro oladi. Ovozda uzilish
yoki talaffuzda shubha aniqlansa, sukut bo‘yicha yana bir marta urinadi.
Qo‘shimcha so‘rovlar ham API limitidan foydalanadi. Vaqtga moslab qisqartirish,
yakuniy sifat nazorati va qo‘lda tanlangan yangi ijro alohida so‘rovlar bo‘lishi mumkin.
Tarmoq xatosi yoki noma’lum natijani yangi ijro sifatida takrorlamaydi.

Umumiy sozlamalar `TTS_VERIFICATION`, `TTS_VERIFIER_DIR`, `TTS_LEXICON`.
Ular berilmasa, quyidagi eski `NAVOIY_*` qiymatlari ikkala xizmatga ham qo‘llanadi.
`GEMINI_TTS_MAX_TAKES=2` bir ovozlash bosqichidagi urinishlar sonini 1 dan
5 gacha chegaralaydi. 1 qiymatida avtomatik qo‘shimcha ijro olinmaydi.

### Yangi ovoz xizmatini ulash

`app/services/tts.py` ichidagi `prepare_take` dastlabki ijro, vaqtga moslash
va qayta ijro uchun bitta kirish nuqtasi. Yangi modul `SpeechProvider.prepare`
orqali `TakeRequest` oladi va matn, kesh parametrlari hamda WAV va ijro
ma’lumotlarini qaytaruvchi funksiyani beradi. Butun replikani WAV shaklida
oladigan xizmatlar `take_selection.select_wav` dan foydalanishi mumkin.
Ovoz tanlash, API kaliti, tariflar, so‘rov shakli va qayta urinish limitlari
xizmatga xos. Yangi xizmat uchun `_adapter`, sozlamalar, vazifa sxemasi,
ovozlar ro‘yxati va interfeysdagi tanlovni ham yangilang.

### Lokal tekshiruv

Bu kompyuterda tekshiruvchi `ai_models/uzbek-ctc` papkasiga o‘rnatiladi. Boshqa
kompyuterga ko‘chirganda `server` ichidan quyidagi buyruqni bajaring.

```powershell
.\.venv\Scripts\python.exe install_uzbek_verifier.py
```

Skript [o‘zbekcha Wav2Vec2 modelining](https://huggingface.co/AlexAnoshka/wav2vec2-xls-r-uzbek-cv8)
belgilangan versiyasini yuklaydi (taxminan 1,26 GB) va fayllarning SHA-256
qiymatlarini solishtiradi. Mavjud to‘g‘ri fayllar qayta yuklanmaydi.
Tekshiruv kompyuterning o‘zida ishlaydi va internetga ovoz jo‘natmaydi. Loyihaning avvaldan
mavjud Gemini bosqichlari alohida ishlaydi.

1. Navoiy bir xil ovoz bilan kamida ikki variantni sinaydi. Tovush tushsa yoki
   undosh almashsa, ko‘pi bilan besh marta o‘qiydi. Betaraf ohangdagi gapda
   Q yoki G‘ noaniq chiqsa, qo‘shimcha ohang ko‘rsatmasisiz ham sinaydi.
   Uzoq replikalarda tugallangan gaplarni alohida tekshirishi mumkin.
   Har bir variant o‘sha bo‘lakning to‘liq matni bilan solishtiriladi.
2. Tekshiruvchi avval ovozdan mustaqil matn chiqaradi. Keyin harflar ovozning
   qaysi qismiga mos tushishini baholaydi. So‘zlarning to‘liqligi, pauza va
   davomiylik, namuna ovoziga o‘xshashlik, asl ovozdagi ohang va kuch o‘zgarishi
   tanlovga ta’sir qiladi. Bu baho aktyor mahoratini o‘lchamaydi. Ayniqsa ism,
   qisqa undov yoki tez gapda nutqni tanish modeli adashishi mumkin.
3. Tezlatilgan ovozda tovushlar noaniq chiqsa, mos keladigan hollarda
   ikkinchi usul ham sinaladi. U faqat vaqt chegarasiga sig‘sa va matn bilan
   farq kamaysa tanlanadi.
4. **Dialoglar** ichida shubhali replikalarni saralab, ularni tinglang.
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
| `NAVOIY_MAX_TAKES=5` | Bir ijro bo‘lagi uchun 2 dan 5 gacha urinish. Jim yoki buzilgan ovozlar ham hisoblanadi. |
| `NAVOIY_VERIFIER_DIR=ai_models/uzbek-ctc` | Tekshiruvchi model joylashuvi. |
| `NAVOIY_LEXICON=pronunciation_uz.json` | Talaffuz lug‘ati. |

`tts/manifest.json` dagi `verification.spans` har bir variant va tanlangan
`selectedIndex` ni saqlaydi. Bir xil `selectedSeed` turli ko‘rsatmalar bilan
ishlatilishi mumkin. `speech.errorRate` o‘zbekcha harf birikmalarini
hisobga olgan matn farqi. `letterIssues` so‘z, tovushning o‘rni hamda kutilgan
va tanilgan tovushni ko‘rsatadi. `weakLetters` va `omittedUnits` tinglab tekshirish uchun
taxminlar. `sync/manifest.json` dagi `speechCheck` sezilarli o‘zgarishdan keyingi
tekshiruv, `qc/report.json` esa yakuniy xulosani beradi.

## Testlar

```powershell
cd server
.\.venv\Scripts\python.exe -m pytest -q
```
