function formatEta(seconds) {
  if (!Number.isFinite(seconds) || seconds <= 0) return null
  if (seconds < 60) return `~${Math.ceil(seconds)} soniya`
  const mins = Math.floor(seconds / 60)
  const secs = Math.round(seconds % 60)
  return secs > 0 ? `~${mins} daqiqa ${secs} soniya` : `~${mins} daqiqa`
}

export default function DubbingProgress({job, sending, percent}) {
  const done = !!job?.inputFileKey
  const stages = {uploaded:'Video yuklandi', queued:'Navbatda', preparing:'Tayyorlanmoqda',
    verifying:'Fayl tekshirilmoqda', manifest:'Video ma’lumotlari jamlanmoqda',
    exporting_video:'Video va audio eksport qilinmoqda', export_ready:'Dublaj yuklab olishga tayyor',
    completed:'Yuklab olindi va vaqtinchalik fayllar tozalandi',
    checking_quality:'Sifat nazorati tekshirilmoqda', qc_ready:'Sifat nazorati yakunlandi',
    mixing_audio:'Dialog va fon audiosi aralashtirilmoqda', mix_ready:'O‘zbekcha dublaj audiosi tayyor',
    synchronizing_audio:'Ovozlar video vaqtiga sinxronlashtirilmoqda', sync_ready:'Sinxronizatsiya tayyor',
    synthesizing_tts:'O‘zbekcha ovozlar generatsiya qilinmoqda', tts_ready:'Sun’iy ovozlar tayyor',
    assigning_voices:'Personaj ovozlari tanlanmoqda',voices_ready:'Personaj ovozlari tayyor',
    translating:'O‘zbekcha tarjima tayyorlanmoqda',translation_ready:'Tarjima tayyor',
    analyzing_emotions:'Hissiyot va ijro tahlil qilinmoqda',emotions_ready:'Ijro ko‘rsatmalari tayyor',
    extracting_frames:'Muhim kadrlar ajratilmoqda',
    detecting_speakers:'Gapiruvchilar aniqlanmoqda', speakers_ready:'Gapiruvchilar tayyor',
    transcribing:'Nutq matnga aylantirilmoqda', transcript_ready:'Transkripsiya tayyor',
    separating_dialogue:'Dialog va fon ajratilmoqda', stems_ready:'Dialog va fon tayyor',
    extracting_audio:'WAV tayyorlanmoqda', audio_ready:'Original audio tayyor',
    awaiting_audio:'Fayl tekshirildi', cancelled:'Bekor qilindi', verification_failed:'Tekshiruvda xato'}
  const label = done ? stages[job.currentStage] ?? job.currentStage : sending ?
    (percent === 100 ? 'Video tekshirilmoqda' : 'Yuklanmoqda') : 'Yuklash kutilmoqda'
  const value = done ? (job.status === 'uploaded' ? 100 : job.progress) : percent
  let eta = null
  if (job?.status === 'processing' && job.progress >= 3 && job.progress < 100) {
    const startMs = Date.parse(job.queuedAt || job.createdAt)
    const nowMs = Date.parse(job.updatedAt)
    if (Number.isFinite(startMs) && Number.isFinite(nowMs) && nowMs > startMs) {
      const elapsedSec = (nowMs - startMs) / 1000
      eta = formatEta(elapsedSec * (100 - job.progress) / job.progress)
    }
  }
  return <div aria-live="polite">
    {job?.status === 'processing' && <>
      <p>{label} · {job.stageProgress}%</p>
      {eta && <p>Taxminiy qolgan vaqt: {eta}</p>}
      {job.retryAt ? <p>Qayta urinish kutilmoqda</p> :
        job.attempt > 1 && <p>{job.attempt}-urinish</p>}
    </>}
    <div className="row"><b>{job?.status === 'processing' ? 'Umumiy jarayon' :
      job?.status === 'failed' ? 'Jarayon to‘xtadi' : label}</b><b>{value}%</b></div>
    <progress aria-label={label} value={value} max="100"/>
    {done && job.video && <>
      <p>{job.video.width} × {job.video.height} · {job.video.codec.toUpperCase()}</p>
      <p>{job.durationSeconds.toFixed(1)} soniya · {job.video.audioTracks} ta audio trek</p>
      {!job.video.audioTracks && <p role="alert">Videoda audio trek yo‘q.</p>}
    </>}
    {job?.audio && <div className="audio-result">
      <b>WAV · 32-bit float</b>
      <p>{job.audio.track.language} · {job.audio.track.layout} · {job.audio.track.sampleRate} Hz</p>
      <p>{job.audio.durationSeconds.toFixed(2)} soniya · {job.audio.parts.length} ta qism</p>
      <p>Cho‘qqi darajasi {job.audio.peak ? (20*Math.log10(job.audio.peak)).toFixed(1)+' dBFS' : '—'}</p>
      {!job.audio.peak && <p role="alert">Trekda ovoz aniqlanmadi.</p>}
      {job.audio.peak > 1 && <p role="alert">Signal 0 dBFS dan yuqori.</p>}
    </div>}
    {job?.stems && <div className="audio-result">
      <b>Dialog va fon ajratildi</b>
      <p>{job.stems.parts.length} qism · {job.stems.sampleRate} Hz · stereo</p>
      <p>Natijani tinglab tekshirish kerak.</p>
    </div>}
    {job?.transcript && <div className="audio-result"><b>{job.transcript.segmentCount} ta dialog</b>
      <p>Original til · {job.transcript.language}</p>
      <p>Matn va vaqtlarni tekshirib chiqish tavsiya etiladi.</p>
      <a href={(import.meta.env.VITE_API_BASE_URL || 'http://127.0.0.1:8000')+'/api/jobs/'+job.jobId+'/transcript'} target="_blank" rel="noreferrer">Vaqt belgili matnni ochish</a>
    </div>}
    {job?.speakers && <div className="audio-result"><b>{job.speakers.speakerCount} ta gapiruvchi</b>
      {job.speakers.speakers.map(s=><p key={s.id}>{s.id} · {s.name}</p>)}
      <p>{job.speakers.overlapCount} ta ustma-ust nutq oralig‘i</p>
      <a href={(import.meta.env.VITE_API_BASE_URL || 'http://127.0.0.1:8000')+'/api/jobs/'+job.jobId+'/speakers'} target="_blank" rel="noreferrer">Gapiruvchilar ma’lumotini ochish</a>
    </div>}
    {job?.frames && <div className="audio-result"><b>{job.frames.frameCount} ta muhim kadr</b>
      <p>{job.frames.sceneCount} ta sahna · AI uchun optimallashtirilgan</p></div>}
    {job?.emotions && <div className="audio-result"><b>{job.emotions.segmentCount} ta ijro ko‘rsatmasi</b>
      <p>{job.emotions.uncertainCount} ta noaniq tahlil · tekshirish kerak</p>
      <a href={(import.meta.env.VITE_API_BASE_URL || 'http://127.0.0.1:8000')+'/api/jobs/'+job.jobId+'/emotions'} target="_blank" rel="noreferrer">Ijro ko‘rsatmalarini ochish</a></div>}
    {job?.translation && <div className="audio-result"><b>{job.translation.segmentCount} ta o‘zbekcha dialog</b>
      <p>{job.translation.reviewCount} ta dialog tekshirish uchun belgilandi</p>
      <a href={(import.meta.env.VITE_API_BASE_URL || 'http://127.0.0.1:8000')+'/api/jobs/'+job.jobId+'/translation'} target="_blank" rel="noreferrer">O‘zbekcha tarjimani ochish</a></div>}
    {job?.tts && <div className="audio-result"><b>{job.tts.segmentCount} ta sun’iy ovoz</b>
      <p>{job.tts.generatedCount} ta yangi · {job.tts.cachedCount} ta keshdan · {job.tts.totalDurationSeconds.toFixed(1)} soniya</p>
      <a href={(import.meta.env.VITE_API_BASE_URL || 'http://127.0.0.1:8000')+'/api/jobs/'+job.jobId+'/tts'} target="_blank" rel="noreferrer">TTS natijasini ochish</a></div>}
    {job?.sync && <div className="audio-result"><b>{job.sync.segmentCount} ta sinxronlangan dialog</b>
      <p>{job.sync.stretchedCount} ta tezlik moslandi · {job.sync.condensedCount} ta qisqartirildi · {job.sync.durationSeconds.toFixed(1)} soniya</p>
      <a href={(import.meta.env.VITE_API_BASE_URL || 'http://127.0.0.1:8000')+'/api/jobs/'+job.jobId+'/sync'} target="_blank" rel="noreferrer">Sinxronizatsiya hisobotini ochish</a></div>}
    {job?.mix && <div className="audio-result"><b>Tayyor o‘zbekcha dublaj audiosi</b>
      <p>{job.mix.sampleRate} Hz · {job.mix.channels} kanal · cho‘qqi {job.mix.peakDbfs} dBFS</p>
      <a href={(import.meta.env.VITE_API_BASE_URL || 'http://127.0.0.1:8000')+'/api/jobs/'+job.jobId+'/mix/audio'} target="_blank" rel="noreferrer">Tayyor audioni yuklab olish</a></div>}
    {job?.qc && <div className="audio-result"><b>Sifat nazorati · {job.qc.passed ? 'O‘tdi' : 'Tekshirish kerak'}</b>
      <p>{job.qc.passedCount}/{job.qc.segmentCount} ta o‘tdi · {job.qc.repairedCount} ta qayta ishlandi · {job.qc.reviewCount} ta ko‘rib chiqish</p>
      <a href={(import.meta.env.VITE_API_BASE_URL || 'http://127.0.0.1:8000')+'/api/jobs/'+job.jobId+'/qc'} target="_blank" rel="noreferrer">Sifat hisobotini ochish</a></div>}
    {job?.export && <div className="audio-result"><b>Tayyor dublaj eksport qilindi</b>
      <p>Video qayta kodlanmadi · {job.export.originalAudioPreserved ? 'Original trek saqlandi' : 'Faqat o‘zbekcha trek'}</p>
      <div className="row">
        <a href={(import.meta.env.VITE_API_BASE_URL || 'http://127.0.0.1:8000')+'/api/jobs/'+job.jobId+'/download?format=mp4'} target="_blank" rel="noreferrer">MP4</a>
        <a href={(import.meta.env.VITE_API_BASE_URL || 'http://127.0.0.1:8000')+'/api/jobs/'+job.jobId+'/download?format=mkv'} target="_blank" rel="noreferrer">MKV</a>
        <a href={(import.meta.env.VITE_API_BASE_URL || 'http://127.0.0.1:8000')+'/api/jobs/'+job.jobId+'/download?format=wav'} target="_blank" rel="noreferrer">WAV</a>
        <a href={(import.meta.env.VITE_API_BASE_URL || 'http://127.0.0.1:8000')+'/api/jobs/'+job.jobId+'/download?format=mp3'} target="_blank" rel="noreferrer">MP3</a>
      </div></div>}
    {job && <p>ID · {job.jobId}</p>}
  </div>
}
