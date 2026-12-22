import { useCallback, useEffect, useState } from 'react'
import Header from '../components/Header'
import VoiceManager from '../components/VoiceManager'
import Dropdown from '../components/Dropdown'
import Sidebar from '../components/Sidebar'
import VideoUpload from '../components/VideoUpload'
import LanguageSelector from '../components/LanguageSelector'
import DubbingProgress from '../components/DubbingProgress'
import CostSummary from '../components/CostSummary'
import DownloadResult from '../components/DownloadResult'
import AccessGate from '../components/AccessGate'
import AdminPanel from '../components/AdminPanel'
import useDubbingJob from '../hooks/useDubbingJob'
import { api, getDeviceId } from '../services/api'

export default function DubbingPage() {
  const [page, setPage] = useState(()=>['subtitles','speech','admin'].includes(location.hash.slice(1)) ? location.hash.slice(1) : 'dubbing')
  const [access, setAccess] = useState(null)
  const refreshAccess = useCallback(async () => {
    const res = await api('access/status?deviceId=' + encodeURIComponent(getDeviceId())).catch(() => null)
    if (res) setAccess(res)
  }, [])
  useEffect(() => {
    let active = true
    api('access/status?deviceId=' + encodeURIComponent(getDeviceId())).then(res => {
      if (active && res) setAccess(res)
    }).catch(() => {})
    return () => { active = false }
  }, [])
  const {health, job, busy, action, error, send, remove, sending, percent, cancel} = useDubbingJob()
  const [source, setSource] = useState('auto')
  const [selection, setSelection] = useState(null)
  const tracks = job?.video?.tracks ?? []
  const track = (selection?.id === job?.jobId ? selection?.index : null) ??
    job?.selectedTrack ?? tracks.find(t=>t.default)?.index ?? tracks[0]?.index
  const current = tracks.find(t=>t.index === track)
  const [file, setFile] = useState(null)
  const ready = health?.mongodb === 'connected'
  const done = !!job?.inputFileKey
  const active = ['queued','processing'].includes(job?.status)
  const canStart = done && (['uploaded','failed','cancelled'].includes(job.status) ||
    (job.status === 'ready' && (!job.export || track !== job.selectedTrack))) && job.video?.audioTracks > 0
  return <>
    <Sidebar active={page} onChange={setPage}/>
    <div className="workspace">
    <Header health={health}/>
    {page === 'admin' && <main><AdminPanel/></main>}
    {['subtitles','speech'].includes(page) && <main>
      <section className="coming-soon"><span className="feature-tag">Tez kunda</span>
        <h2>Bu vosita tayyorlanmoqda</h2><p>Funksiya mavjud bo‘lganda shu sahifadan foydalanasiz.</p>
        <button onClick={()=>{setPage('dubbing');location.hash='dubbing'}}>Dublyajga qaytish</button>
      </section></main>}
    <main hidden={page !== 'dubbing'}>
      {access?.enabled && access.status !== 'approved' ? <AccessGate access={access} onRefresh={refreshAccess}/> : <div className="grid">
        <section>
          <VideoUpload limit={health?.maxUploadSizeMB ?? 10000} file={done ? {name:job.originalFileName,size:job.video.sizeBytes} : file} setFile={setFile} locked={busy || done}/>
          <LanguageSelector value={job?.sourceLanguage ?? source} onChange={setSource} locked={!!job || busy}/>
          {done && current && <div className="track">
            <Dropdown label="Original audio trek" disabled={busy || active} value={track}
              onChange={index=>setSelection({id:job.jobId,index})}
              options={tracks.map((t,i)=>({value:t.index,label:`${i+1}. ${t.language === 'und' ? 'Til noma’lum' : t.language} · ${t.layout} · ${t.codec.toUpperCase()}`}))}/>
            <p>{current.channels} kanal · {current.sampleRate} Hz
              {current.bitrate ? ' · '+Math.round(current.bitrate/1000)+' kb/s' : ''}</p>
          </div>}
          {sending ? <button onClick={cancel}>Yuklashni bekor qilish</button> :
            !done && <button disabled={!ready || !file || busy}
              onClick={()=>send({sourceLanguage:source,targetLanguage:'uz'}, file)}>
              {busy?'Kuting…':job?'Qayta yuklash':'Videoni yuklash'}
            </button>}
          {job && !busy && !active && <button className="remove" onClick={remove}>Vazifa va fayllarni o‘chirish</button>}
          {(error || job?.error) && <p className="alert-error" role="alert">{error || job.error}</p>}
          {!ready && <p>{health ? 'Video yuklash uchun MongoDB ulanishini sozlang.' : 'Serverga ulanish kutilmoqda.'}</p>}
        </section>
        <aside>
          <h2>{done ? 'Video tayyorlash' : 'Video yuklash'}</h2>
          <DubbingProgress job={job} sending={sending} percent={percent}/>
          <CostSummary job={job}/>
          {Object.keys(job?.voiceAssignments ?? {}).length>0 && <VoiceManager key={job.jobId} job={job}/>}
          {active && <button disabled={busy || job.cancelRequested} onClick={()=>action('cancel')}>
            {job.cancelRequested ? 'To‘xtatilmoqda…' : 'Vazifani bekor qilish'}
          </button>}
          {canStart && <button disabled={busy || !ready} onClick={()=>action(track == null ? 'start' : 'start?track='+track)}>
            {job.status === 'uploaded' ? 'Dublyajni boshlash' : job.status === 'ready' ? 'Qayta ishlash' : 'Qayta urinish'}
          </button>}
          {done && job.status === 'failed' && job.translation && <button className="remove" disabled={busy || !ready} onClick={()=>action('tts/retry')}>
            Faqat TTS va keyingilarini qayta urinish
          </button>}
          <div className="test"><DownloadResult job={job} busy={busy} onConfirm={()=>action('download/confirm')}/></div>
        </aside>
      </div>}
    </main>
    </div>
  </>
}
