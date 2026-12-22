import { useState } from 'react'
import { api } from '../services/api'

export default function AdminPanel() {
  const [password, setPassword] = useState('')
  const [authed, setAuthed] = useState(false)
  const [items, setItems] = useState([])
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState('')

  async function loadRequests(pwd) {
    const res = await api('admin/requests', 'GET', undefined, 15000, {'X-Admin-Password': pwd})
    setItems(res.requests || [])
  }

  async function login(e) {
    e.preventDefault()
    setBusy(true); setError('')
    try {
      await api('admin/login', 'POST', {password})
      await loadRequests(password)
      setAuthed(true)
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
          <input type="password" required value={password} onChange={e=>setPassword(e.target.value)} placeholder="Parolni kiriting"/>
        </label>
        <button type="submit" disabled={busy || !password}>{busy ? 'Tekshirilmoqda…' : 'Kirish'}</button>
      </form>
      {error && <p className="alert-error" role="alert">{error}</p>}
    </section>
  }

  const labels = {pending: 'Kutilmoqda', approved: 'Tasdiqlangan', revoked: 'Bloklangan'}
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
