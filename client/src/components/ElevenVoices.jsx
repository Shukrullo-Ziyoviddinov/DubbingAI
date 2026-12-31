import { useEffect, useRef, useState } from 'react'
import { api } from '../services/api'

const groups = [['male','Erkak ovozlari'], ['female','Ayol ovozlari'], ['neutral','Neytral ovozlar']]

export default function ElevenVoices({password}) {
  const [voices, setVoices] = useState([])
  const [busy, setBusy] = useState(true)
  const [message, setMessage] = useState('')
  const [error, setError] = useState('')
  const [refresh, setRefresh] = useState(0)
  const player = useRef(null)
  const [playing, setPlaying] = useState('')

  useEffect(() => {
    let active = true
    api('admin/elevenlabs/voices', 'GET', undefined, 30000, {'X-Admin-Password': password})
      .then(data => { if (active) setVoices(data.voices) })
      .catch(err => { if (active) setError(err.message) })
      .finally(() => { if (active) setBusy(false) })
    return () => {
      active = false
      player.current?.pause()
      player.current = null
    }
  }, [password, refresh])

  function preview(v) {
    player.current?.pause()
    player.current = null
    setPlaying('')
    if (playing === v.name) return
    const audio = new Audio(v.audioUrl)
    player.current = audio
    setPlaying(v.name)
    setError('')
    const stop = failed => {
      if (player.current !== audio) return
      player.current = null
      setPlaying('')
      if (failed) setError('Namuna ochilmadi. Ro‘yxatni yangilang.')
    }
    audio.onended = () => stop(false)
    audio.onerror = () => stop(true)
    audio.play().catch(() => stop(true))
  }

  const selected = voices.filter(v => v.enabled)
  async function save() {
    setBusy(true)
    setError('')
    setMessage('')
    try {
      await api('admin/elevenlabs/voices/enabled', 'PUT', {voiceIds:selected.map(v=>v.name)},
        30000, {'X-Admin-Password':password})
      setMessage('Ovozlar saqlandi.')
    } catch (err) { setError(err.message) }
    finally { setBusy(false) }
  }

  function change(test, enabled) {
    setMessage('')
    setVoices(list => list.map(v => test(v) ? {...v,enabled} : v))
  }

  return <section className="coming-soon admin-card">
    <div className="row">
      <h2>ElevenLabs · O‘zbekcha ovozlar</h2>
      <button className="refresh-btn" disabled={busy} onClick={()=>{
        setBusy(true); setPlaying(''); setError(''); setMessage(''); setRefresh(n=>n+1)
      }}>Yangilash</button>
    </div>
    <p>Hisobingiz va ElevenLabs kutubxonasidagi o‘zbekcha ovozlar. Namunani tinglab, dublyaj uchun ovozlarni belgilang. Namunalar kredit sarflamaydi.</p>
    <div style={{position:'sticky',top:0,background:'white',zIndex:1,padding:'10px 0'}}>
      <div className="row">
        <b>{selected.length} / {voices.length} ta ovoz faol</b>
        <button style={{width:'auto',margin:0}} disabled={busy || !voices.length} onClick={save}>
          {busy ? 'Kuting…' : 'Tanlovni saqlash'}
        </button>
      </div>
      {message && <p role="status">{message}</p>}
      {error && <p role="alert" className="alert-error">{error}</p>}
    </div>
    {groups.map(([gender,title]) => {
      const list = voices.filter(v=>v.gender===gender).sort((a,b)=>a.style.localeCompare(b.style,'uz'))
      if (!list.length) return null
      const all = list.every(v=>v.enabled)
      return <div key={gender} style={{marginTop:20}}>
        <div className="row">
          <h3>{title} · {list.filter(v=>v.enabled).length}/{list.length}</h3>
          <button className="refresh-btn" disabled={busy} onClick={()=>change(v=>v.gender===gender,!all)}>
            {all ? 'Belgilarni olib tashlash' : 'Barchasini tanlash'}
          </button>
        </div>
        <div className="admin-list">
          {list.map(v=><div className="admin-row" key={v.name}>
            <label style={{display:'flex',gap:10,alignItems:'center',margin:0}}>
              <input type="checkbox" style={{width:'auto',margin:0}} checked={v.enabled} disabled={busy}
                onChange={e=>change(x=>x.name===v.name,e.target.checked)}/>
              {v.style}
            </label>
            <button className="refresh-btn" disabled={!v.audioUrl} onClick={()=>preview(v)}
              aria-pressed={playing===v.name} aria-label={v.style+' namunasini tinglash'}>
              {!v.audioUrl ? 'Namuna yo‘q' : playing===v.name ? '■ To‘xtatish' : '▶ Tinglash'}
            </button>
          </div>)}
        </div>
      </div>
    })}
  </section>
}
