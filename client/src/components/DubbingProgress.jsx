function formatEta(seconds) {
  if (!Number.isFinite(seconds) || seconds <= 0) return null
  if (seconds < 60) return `~${Math.ceil(seconds)} soniya`
  const mins = Math.floor(seconds / 60)
  const secs = Math.round(seconds % 60)
  return secs > 0 ? `~${mins} daqiqa ${secs} soniya` : `~${mins} daqiqa`
}

export default function DubbingProgress({job, sending, percent}) {
  const done = !!job?.inputFileKey
  const stages = {
    uploaded: 'Video yuklandi',
    queued: 'Navbatda',
    preparing: 'Tayyorlanmoqda',
    verifying: 'Fayl tekshirilmoqda',
    manifest: 'Video ma’lumotlari jamlanmoqda',
    extracting_audio: 'Audio ajratilmoqda',
    separating_dialogue: 'Dialog va fon ajratilmoqda',
    transcribing: 'Nutq matnga aylantirilmoqda',
    extracting_frames: 'Muhim kadrlar ajratilmoqda',
    detecting_speakers: 'Gapiruvchilar aniqlanmoqda',
    analyzing_emotions: 'Hissiyot va ijro tahlil qilinmoqda',
    translating: 'O‘zbekcha tarjima tayyorlanmoqda',
    assigning_voices: 'Personaj ovozlari tanlanmoqda',
    synthesizing_tts: 'O‘zbekcha ovozlar generatsiya qilinmoqda',
    synchronizing_audio: 'Ovozlar video vaqtiga moslanmoqda',
    mixing_audio: 'Dialog va fon aralashtirilmoqda',
    checking_quality: 'Sifat nazorati tekshirilmoqda',
    exporting_video: 'Tayyor video eksport qilinmoqda',
    export_ready: 'Dublaj yuklab olishga tayyor',
    completed: 'Yuklab olindi va vaqtinchalik fayllar tozalandi',
    cancelled: 'Bekor qilindi',
    failed: 'Jarayon to‘xtadi',
  }
  const label = sending
    ? (percent === 100 ? 'Video tekshirilmoqda' : 'Video yuklanmoqda')
    : done
      ? (stages[job.currentStage] ?? job.currentStage)
      : 'Yuklash kutilmoqda'
  const value = sending ? percent : (done ? (job.status === 'uploaded' ? 10 : job.progress) : percent)

  let eta = null
  if (job?.status === 'processing' && job.progress >= 3 && job.progress < 100) {
    const startMs = Date.parse(job.queuedAt || job.createdAt)
    const nowMs = Date.parse(job.updatedAt)
    if (Number.isFinite(startMs) && Number.isFinite(nowMs) && nowMs > startMs) {
      eta = formatEta(((nowMs - startMs) / 1000) * (100 - job.progress) / job.progress)
    }
  }

  return <div aria-live="polite">
    {job?.status === 'processing' && <>
      <p>{label} · {job.stageProgress}%</p>
      {eta && <p>Taxminiy qolgan vaqt: {eta}</p>}
      {job.retryAt ? <p>Qayta urinish kutilmoqda</p> : job.attempt > 1 && <p>{job.attempt}-urinish</p>}
    </>}
    <div className="row">
      <b>{job?.status === 'processing' ? 'Dublaj jarayoni' : job?.status === 'failed' ? 'Jarayon to‘xtadi' : label}</b>
      <b>{value}%</b>
    </div>
    <progress aria-label={label} value={value} max="100"/>
    {done && job.video && <p>{job.video.width} × {job.video.height} · {job.durationSeconds.toFixed(1)} soniya</p>}
  </div>
}
