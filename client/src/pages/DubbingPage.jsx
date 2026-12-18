import { useState } from 'react'
import Header from '../components/Header'
import VideoUpload from '../components/VideoUpload'
import LanguageSelector from '../components/LanguageSelector'
import DubbingProgress from '../components/DubbingProgress'
import CostSummary from '../components/CostSummary'
import DownloadResult from '../components/DownloadResult'
import useDubbingJob from '../hooks/useDubbingJob'

export default function DubbingPage() {
  const {health, job, busy, error, change} = useDubbingJob()
  const [source, setSource] = useState('auto')
  const ready = health?.mongodb === 'connected'
  return <>
    <Header health={health}/>
    <main>
      <h1>Video dublaji</h1>
      <p>Videoni tanlang va tarjima tilini belgilang.</p>
      <div className="grid">
        <section>
          <VideoUpload limit={health?.maxUploadSizeMB ?? 10000}/>
          <LanguageSelector value={source} onChange={setSource} locked={!!job || busy}/>
          <button disabled>Dublajni boshlash</button>
          <p>Hozir video faqat qurilmangizda tanlanadi. Serverga yuklash va ovozlashtirish hali ulanmagan.</p>
        </section>
        <aside>
          <h2>Jarayon</h2>
          <DubbingProgress job={job}/>
          <CostSummary job={job}/>
          <DownloadResult/>
          <div className="test">
            <b>Sinov vazifasi</b>
            <p>{ready?'Faqat til sozlamalari MongoDB’da saqlanadi.':'Vazifa yaratish uchun server va MongoDB ulanishi kerak.'}</p>
            <button disabled={busy || !ready} onClick={()=>change({sourceLanguage:source,targetLanguage:'uz'})}>
              {busy?'Kuting…':job?'Vazifani o‘chirish':'Sinov vazifasini yaratish'}
            </button>
            {error && <p role="alert">{error}</p>}
          </div>
        </aside>
      </div>
    </main>
  </>
}
