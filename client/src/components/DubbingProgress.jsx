export default function DubbingProgress({job, sending, percent}) {
  const done = !!job?.inputFileKey
  const stages = {uploaded:'Video yuklandi', queued:'Navbatda', preparing:'Tayyorlanmoqda',
    verifying:'Fayl tekshirilmoqda', manifest:'Video ma’lumotlari jamlanmoqda',
    transcribing:'Nutq matnga aylantirilmoqda', transcript_ready:'Transkripsiya tayyor',
    separating_dialogue:'Dialog va fon ajratilmoqda', stems_ready:'Dialog va fon tayyor',
    extracting_audio:'WAV tayyorlanmoqda', audio_ready:'Original audio tayyor',
    awaiting_audio:'Fayl tekshirildi', cancelled:'Bekor qilindi', verification_failed:'Tekshiruvda xato'}
  const label = done ? stages[job.currentStage] ?? job.currentStage : sending ?
    (percent === 100 ? 'Video tekshirilmoqda' : 'Yuklanmoqda') : 'Yuklash kutilmoqda'
  const value = done ? (job.status === 'uploaded' ? 100 : job.progress) : percent
  return <div aria-live="polite">
    {job?.status === 'processing' && <>
      <p>{label} · {job.stageProgress}%</p>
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
    {job && <p>ID · {job.jobId}</p>}
  </div>
}
