import { useEffect, useState } from 'react'
import Header from '../components/Header'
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
  const [adminTab, setAdminTab] = useState('requests')
  const [adminPassword, setAdminPassword] = useState(()=>sessionStorage.getItem('dubbingAdminPwd') || '')
  const adminAuthed = !!adminPassword
  function handleAdminAuth(pwd) {
    sessionStorage.setItem('dubbingAdminPwd', pwd)
    setAdminPassword(pwd)
  }
  const [access, setAccess] = useState(null)
  async function refreshAccess() {
    const res = await api('access/status?deviceId=' + encodeURIComponent(getDeviceId())).catch(() => null)
    if (res) setAccess(res)
  }
  useEffect(() => {
    let active = true
    api('access/status?deviceId=' + encodeURIComponent(getDeviceId())).then(res => {
      if (active && res) setAccess(res)
    }).catch(() => {})
    return () => { active = false }
  }, [])
  const {health, job, busy, action, error, send, remove, sending, percent, cancel} = useDubbingJob()
  const [source, setSource] = useState('auto')
  const [ttsProvider, setTtsProvider] = useState('gemini')
  const [navoiyVoices, setNavoiyVoices] = useState({male: 'auto', female: 'auto'})
  const [selection, setSelection] = useState(null)
  const [voiceCatalog, setVoiceCatalog] = useState([])
  const [voiceBusy, setVoiceBusy] = useState(false)
  const [voiceChanged, setVoiceChanged] = useState(false)
  const activeProvider = job?.ttsProvider ?? ttsProvider
  useEffect(() => {
    let mounted = true
    api('voices?provider=' + encodeURIComponent(activeProvider)).then(res => {
      if (mounted && res?.voices) setVoiceCatalog(res.voices)
    }).catch(() => {})
    return () => { mounted = false }
  }, [activeProvider])

  async function changeSpeakerVoice(speakerId, voice) {
    if (!job || voiceBusy) return
    setVoiceBusy(true)
    try {
      await api('jobs/' + job.jobId + '/voices/' + encodeURIComponent(speakerId), 'PATCH', {
        voice,
        revision: job.voiceRevision ?? 0,
      })
      setVoiceChanged(true)
    } catch {
      // Errors are surfaced on retry or next status poll
    } finally {
      setVoiceBusy(false)
    }
  }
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
    <Sidebar
      active={page === 'admin' ? `admin:${adminTab}` : page}
      isAdmin={adminAuthed}
      onChange={id=>{
        if (id.startsWith('admin:')) {
          setAdminTab(id.split(':')[1])
          setPage('admin')
          location.hash = 'admin'
        } else {
          setPage(id)
          location.hash = id
        }
      }}
    />
    <div className="workspace">
    <Header
      health={health}
      access={access}
      page={page}
      onSelectMode={next=>{setPage(next); location.hash = next}}
    />
    {page === 'admin' && <main><AdminPanel tab={adminTab} authed={adminAuthed} password={adminPassword} onAuth={handleAdminAuth}/></main>}
    {page !== 'admin' && access?.enabled && access.status !== 'approved' ? <main><AccessGate access={access} onRefresh={refreshAccess}/></main> : <>
      {['subtitles','speech'].includes(page) && <main>
        <section className="coming-soon"><span className="feature-tag">Tez kunda</span>
          <h2>Bu vosita tayyorlanmoqda</h2><p>Funksiya mavjud bo‘lganda shu sahifadan foydalanasiz.</p>
          <button onClick={()=>{setPage('dubbing');location.hash='dubbing'}}>Dublyajga qaytish</button>
        </section></main>}
      <main hidden={page !== 'dubbing'}>
        <div className="grid">
        <section>
          <VideoUpload limit={health?.maxUploadSizeMB ?? 10000} file={file || (done ? {name:job.originalFileName,size:job.video.sizeBytes} : null)} setFile={setFile} locked={busy || sending || active || done}/>
          <LanguageSelector value={job?.sourceLanguage ?? source} onChange={setSource} locked={!!job || busy}/>
          <Dropdown
            label="Ovoz generatsiyasi (TTS)"
            options={[
              {value:'gemini', label:'Gemini TTS (Bulutli)'},
              {value:'navoiy', label:'Navoiy TTS (Lokal, bepul)'},
            ]}
            value={job?.ttsProvider ?? ttsProvider}
            onChange={setTtsProvider}
            disabled={!!job || busy}
          />
          {activeProvider === 'navoiy' && !done && voiceCatalog.length > 0 && (
            <div className="track">
              <Dropdown
                label="Erkak qahramonlar ovozi"
                disabled={busy}
                value={navoiyVoices.male}
                onChange={v => setNavoiyVoices(prev => ({...prev, male: v}))}
                options={[
                  {value: 'auto', label: 'Avtomatik (Admin faol ovozlaridan)'},
                  ...voiceCatalog.filter(v => v.gender !== 'female' && v.enabled !== false).map(v => ({value: v.name, label: v.isCustom ? `${v.style} (Admin)` : v.style})),
                ]}
              />
              <Dropdown
                label="Ayol qahramonlar ovozi"
                disabled={busy}
                value={navoiyVoices.female}
                onChange={v => setNavoiyVoices(prev => ({...prev, female: v}))}
                options={[
                  {value: 'auto', label: 'Avtomatik (Admin faol ovozlaridan)'},
                  ...voiceCatalog.filter(v => v.gender !== 'male' && v.enabled !== false).map(v => ({value: v.name, label: v.isCustom ? `${v.style} (Admin)` : v.style})),
                ]}
              />
            </div>
          )}
          {done && current && <div className="track">
            <Dropdown label="Original audio trek" disabled={busy || active} value={track}
              onChange={index=>setSelection({id:job.jobId,index})}
              options={tracks.map((t,i)=>({value:t.index,label:`${i+1}. ${t.language === 'und' ? 'Til noma’lum' : t.language} · ${t.layout} · ${t.codec.toUpperCase()}`}))}/>
            <p>{current.channels} kanal · {current.sampleRate} Hz
              {current.bitrate ? ' · '+Math.round(current.bitrate/1000)+' kb/s' : ''}</p>
          </div>}
          {sending ? <button onClick={cancel}>Yuklashni bekor qilish</button> :
            active ? <button disabled={busy || job.cancelRequested} onClick={()=>action('cancel')}>
              {job.cancelRequested ? 'To‘xtatilmoqda…' : 'Dublajni bekor qilish'}
            </button> :
            !done ? <button disabled={!ready || !file || busy}
              onClick={()=>send({sourceLanguage:source,targetLanguage:'uz',ttsProvider,navoiyVoices:ttsProvider==='navoiy'?navoiyVoices:{}}, file)}>
              {busy ? 'Kuting…' : 'Dublaj qilish'}
            </button> :
            canStart && <button disabled={busy || !ready} onClick={()=>action(track == null ? 'start' : 'start?track='+track)}>
              {job.status === 'failed' || job.status === 'cancelled' ? 'Qayta urinish' : 'Dublaj qilish'}
            </button>}
          {done && job.voiceAssignments && Object.keys(job.voiceAssignments).length > 0 && voiceCatalog.length > 0 && (
            <div className="track">
              {Object.entries(job.voiceAssignments).map(([spId, info]) => (
                <Dropdown
                  key={spId}
                  label={`${spId} (${info.gender === 'female' ? 'Ayol' : info.gender === 'male' ? 'Erkak' : 'Noma’lum'})`}
                  disabled={busy || active || voiceBusy}
                  value={info.voice}
                  onChange={v => changeSpeakerVoice(spId, v)}
                  options={voiceCatalog.map(v => ({value: v.name, label: `${v.name === 'navoiy_clone' ? v.style : v.name + ' · ' + v.style}`}))}
                />
              ))}
            </div>
          )}
          {done && (job.status === 'failed' || voiceChanged) && job.translation && <button className="remove" disabled={busy || !ready || voiceBusy} onClick={()=>{setVoiceChanged(false);action('tts/retry')}}>
            Qayta ovozlashtirish (TTS)
          </button>}
          {job && !busy && !active && <button className="remove" onClick={()=>{setFile(null);remove()}}>Vazifa va fayllarni o‘chirish</button>}
          {(error || job?.error) && <p className="alert-error" role="alert">{error || job.error}</p>}
          {!ready && <p>{health ? 'Video yuklash uchun MongoDB ulanishini sozlang.' : 'Serverga ulanish kutilmoqda.'}</p>}
        </section>
        <aside>
          <h2>{sending || active ? 'Jarayon holati' : job?.export ? 'Tayyor natija' : 'Video yuklash'}</h2>
          <DubbingProgress job={job} sending={sending} percent={percent}/>
          <CostSummary job={job}/>
          <div className="test"><DownloadResult job={job} busy={busy} onConfirm={()=>action('download/confirm')}/></div>
        </aside>
      </div>
    </main>
    </>}
    </div>
  </>
}
