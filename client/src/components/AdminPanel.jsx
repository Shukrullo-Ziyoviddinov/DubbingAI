import { useEffect, useState } from 'react'
import { API_BASE, api } from '../services/api'

export default function AdminPanel({tab = 'requests', authed = false, password = '', onAuth}) {
  const [inputPwd, setInputPwd] = useState(password)
  const [items, setItems] = useState([])
  const [voices, setVoices] = useState([])
  const [vName, setVName] = useState('')
  const [vGender, setVGender] = useState('male')
  const [vAge, setVAge] = useState('young')
  const [vFile, setVFile] = useState(null)
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState('')

  async function loadRequests(pwd) {
    const [reqRes, voiceRes] = await Promise.all([
      api('admin/requests', 'GET', undefined, 15000, {'X-Admin-Password': pwd}),
      api('admin/navoiy/voices', 'GET', undefined, 15000, {'X-Admin-Password': pwd}).catch(()=>({voices:[]})),
    ])
    setItems(reqRes.requests || [])
    setVoices(voiceRes.voices || [])
  }

  useEffect(() => {
    if (!authed || !password) return
    let active = true
    Promise.all([
      api('admin/requests', 'GET', undefined, 15000, {'X-Admin-Password': password}),
      api('admin/navoiy/voices', 'GET', undefined, 15000, {'X-Admin-Password': password}).catch(()=>({voices:[]})),
    ]).then(([reqRes, voiceRes]) => {
      if (!active) return
      setItems(reqRes.requests || [])
      setVoices(voiceRes.voices || [])
    }).catch(() => {})
    return () => { active = false }
  }, [authed, password])

  async function uploadVoice(e) {
    e.preventDefault()
    if (!vFile || !vName.trim()) return
    setBusy(true); setError('')
    try {
      const form = new FormData()
      form.append('name', vName.trim())
      form.append('gender', vGender)
      form.append('ageGroup', vAge)
      form.append('audio', vFile)
      const res = await fetch(API_BASE + '/api/admin/navoiy/voices', {
        method: 'POST',
        headers: {'X-Admin-Password': password},
        body: form,
      })
      const data = await res.json()
      if (!res.ok) throw new Error(data.detail || 'Ovoz yuklanmadi')
      setVName(''); setVFile(null)
      await loadRequests(password)
    } catch (err) {
      setError(err.message)
    } finally {
      setBusy(false)
    }
  }

  async function deleteVoice(id) {
    setBusy(true); setError('')
    try {
      await api(`admin/navoiy/voices/${id}`, 'DELETE', undefined, 15000, {'X-Admin-Password': password})
      await loadRequests(password)
    } catch (err) {
      setError(err.message)
    } finally {
      setBusy(false)
    }
  }

  async function login(e) {
    e.preventDefault()
    setBusy(true); setError('')
    try {
      await api('admin/login', 'POST', {password: inputPwd})
      await loadRequests(inputPwd)
      onAuth?.(inputPwd)
    } catch (err) {
      setError(err.message)
    } finally {
      setBusy(false)
    }
  }

  async function act(deviceId, action) {
    setBusy(true); setError('')
    try {
      await api(`admin/requests/${deviceId}/${action}`, 'POST', {}, 15000, {'X-Admin-Password': password})
      await loadRequests(password)
    } catch (err) {
      setError(err.message)
    } finally {
      setBusy(false)
    }
  }

  if (!authed) {
    return <section className="coming-soon gate-card">
      <span className="feature-tag">Admin kabinet</span>
      <h2>Admin kirishi</h2>
      <p>Foydalanuvchi so‘rovlarini tasdiqlash uchun admin parolini kiriting.</p>
      <form className="gate-form" onSubmit={login}>
        <label>Admin paroli
          <input type="password" required value={inputPwd} onChange={e=>setInputPwd(e.target.value)} placeholder="Parolni kiriting"/>
        </label>
        <button type="submit" disabled={busy || !inputPwd}>{busy ? 'Tekshirilmoqda…' : 'Kirish'}</button>
      </form>
      {error && <p className="alert-error" role="alert">{error}</p>}
    </section>
  }

  const labels = {pending: 'Kutilmoqda', approved: 'Tasdiqlangan', revoked: 'Bloklangan'}
  if (tab === 'voices') {
    return <section className="coming-soon admin-card">
      <div className="row">
        <h2>Navoiy TTS maxsus ovozlari</h2>
        <button className="refresh-btn" disabled={busy} onClick={()=>loadRequests(password)}>Yangilash</button>
      </div>
      {error && <p className="alert-error" role="alert">{error}</p>}
      <p>3–10 soniyalik toza diktor ovozini yuklang. Navoiy TTS dublajida tanlash mumkin bo‘ladi.</p>
      <form className="gate-form" onSubmit={uploadVoice}>
        <label>Ovoz nomi
          <input type="text" required value={vName} onChange={e=>setVName(e.target.value)} placeholder="Masalan: Sardor diktor"/>
        </label>
        <label>Jinsi
          <select value={vGender} onChange={e=>setVGender(e.target.value)}>
            <option value="male">Erkak</option>
            <option value="female">Ayol</option>
          </select>
        </label>
        <label>Yoshi
          <select value={vAge} onChange={e=>setVAge(e.target.value)}>
            <option value="young">Yosh</option>
            <option value="adult">Katta</option>
            <option value="child">Bola</option>
          </select>
        </label>
        <label>Audio namuna (WAV, MP3, M4A)
          <input type="file" accept="audio/*" required onChange={e=>setVFile(e.target.files?.[0] || null)}/>
        </label>
        <button type="submit" disabled={busy || !vFile || !vName.trim()}>{busy ? 'Yuklanmoqda…' : 'Ovozni saqlash'}</button>
      </form>
      <div className="admin-list" style={{marginTop:14}}>
        {voices.map(v=><div className="admin-row" key={v.id}>
          <div>
            <b>{v.label}</b> · <span>{v.gender === 'female' ? 'Ayol' : 'Erkak'} · {v.durationSeconds}s</span>
            {v.audioUrl && <div style={{marginTop:6}}><audio controls src={API_BASE + v.audioUrl} style={{height:32}}/></div>}
          </div>
          <div className="admin-actions">
            <button className="remove" disabled={busy} onClick={()=>deleteVoice(v.id)}>O‘chirish</button>
          </div>
        </div>)}
      </div>
    </section>
  }

  return <section className="coming-soon admin-card">
    <div className="row">
      <h2>Foydalanuvchilar ruxsati</h2>
      <button className="refresh-btn" disabled={busy} onClick={()=>loadRequests(password)}>Yangilash</button>
    </div>
    {error && <p className="alert-error" role="alert">{error}</p>}
    {!items.length && <p>Hozircha ruxsat so‘rovlari yo‘q.</p>}
    <div className="admin-list">
      {items.map(item=><div className="admin-row" key={item.deviceId}>
        <div>
          <b>{item.name}</b> · <span>{item.phone}</span>
          <p className="device-id">ID: {item.deviceId}</p>
        </div>
        <div className="admin-actions">
          <span className={`badge badge-${item.status}`}>{labels[item.status] ?? item.status}</span>
          {item.status !== 'approved' && <button disabled={busy} onClick={()=>act(item.deviceId, 'approve')}>Tasdiqlash</button>}
          {item.status !== 'revoked' && <button className="remove" disabled={busy} onClick={()=>act(item.deviceId, 'revoke')}>Bloklash</button>}
        </div>
      </div>)}
    </div>
  </section>
}
