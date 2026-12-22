import { useState } from 'react'
import { api, getDeviceId } from '../services/api'

export default function AccessGate({access, onRefresh}) {
  const [name, setName] = useState(access?.name || '')
  const [phone, setPhone] = useState(access?.phone || '')
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState('')

  async function submit(e) {
    e.preventDefault()
    setBusy(true); setError('')
    try {
      await api('access/request', 'POST', {deviceId: getDeviceId(), name, phone})
      await onRefresh()
    } catch (err) {
      setError(err.message)
    } finally {
      setBusy(false)
    }
  }

  if (access?.status === 'pending') {
    return <section className="coming-soon gate-card">
      <span className="feature-tag">Tasdiqlash kutilmoqda</span>
      <h2>Admin ruxsati kutilmoqda</h2>
      <p>{access.name} ({access.phone}) uchun so‘rov yuborildi. Admin tasdiqlagach ilova ochiladi.</p>
      <button disabled={busy} onClick={onRefresh}>{busy ? 'Tekshirilmoqda…' : 'Holatni tekshirish'}</button>
      {error && <p className="alert-error" role="alert">{error}</p>}
    </section>
  }

  if (access?.status === 'revoked') {
    return <section className="coming-soon gate-card">
      <span className="feature-tag">Ruxsat cheklangan</span>
      <h2>Kirish ruxsati bekor qilingan</h2>
      <p>Ushbu qurilma uchun kirish ruxsati to‘xtatilgan. Admin bilan bog‘laning.</p>
    </section>
  }

  return <section className="coming-soon gate-card">
    <span className="feature-tag">Ro‘yxatdan o‘tish</span>
    <h2>Ilovadan foydalanish uchun ruxsat so‘rang</h2>
    <p>Ism va telefon raqamingizni kiriting. Admin tasdiqlagach barcha dublaj funksiyalari ochiladi.</p>
    <form className="gate-form" onSubmit={submit}>
      <label>Ismingiz
        <input type="text" required minLength={2} maxLength={100} value={name} onChange={e=>setName(e.target.value)} placeholder="Masalan: Sardor"/>
      </label>
      <label>Telefon raqamingiz
        <input type="tel" required minLength={7} maxLength={30} value={phone} onChange={e=>setPhone(e.target.value)} placeholder="+998 90 123 45 67"/>
      </label>
      <button type="submit" disabled={busy || !name.trim() || !phone.trim()}>
        {busy ? 'Yuborilmoqda…' : 'Ruxsat so‘rash'}
      </button>
    </form>
    {error && <p className="alert-error" role="alert">{error}</p>}
  </section>
}
