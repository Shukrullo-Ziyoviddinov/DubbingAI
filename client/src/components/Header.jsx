import { useEffect, useRef, useState } from 'react'
import { api } from '../services/api'

export default function Header({health, access, page, onSelectMode}) {
  const [open, setOpen] = useState(false)
  const [stopping, setStopping] = useState(false)
  const [stopped, setStopped] = useState(false)
  const isStopped = stopped
  const ref = useRef(null)
  const initial = access?.name ? access.name.trim().charAt(0).toUpperCase() : ''
  const isAdminPage = page === 'admin'

  useEffect(() => {
    function onDocClick(e) {
      if (ref.current && !ref.current.contains(e.target)) setOpen(false)
    }
    document.addEventListener('mousedown', onDocClick)
    return () => document.removeEventListener('mousedown', onDocClick)
  }, [])

  async function stopServer() {
    if (stopping || isStopped) return
    if (!window.confirm('Serverni to‘xtatasizmi? Davom etayotgan dublaj bo‘lsa to‘xtaydi.')) return
    setStopping(true)
    try {
      await api('system/shutdown', 'POST', undefined, 5000)
      setStopped(true)
    } catch {
      // Server may close before response completes
      setStopped(true)
    } finally {
      setStopping(false)
    }
  }

  return <header><div className="bar">
    <small className={health && !isStopped ? 'online' : ''}>
      {isStopped ? 'Server to‘xtatildi' : health === null ? 'Tekshirilmoqda' : health ? 'Server ulangan' : 'Server ulanmagan'}
    </small>
    {access?.status === 'approved' && access?.name && (
      <div className="user-chip" title={access.deviceId || ''}>
        <span className="user-avatar" aria-hidden="true">{initial}</span>
        <span className="user-meta"><b>{access.name}</b>{access.phone && <small>{access.phone}</small>}</span>
      </div>
    )}
    <div className="mode-menu" ref={ref}>
      <button type="button" className={'bar-admin' + (isAdminPage ? ' active' : '')} aria-expanded={open} onClick={()=>setOpen(o=>!o)}>
        <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.7" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true">
          <path d="M12 3l7 4v5c0 5-3.5 8.5-7 9.5-3.5-1-7-4.5-7-9.5V7l7-4z"/>
        </svg>
        <span>{isAdminPage ? 'Admin' : 'Studio'}</span>
        <svg viewBox="0 0 20 20" fill="none" stroke="currentColor" strokeWidth="1.8" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true" style={{width:14,height:14}}>
          <path d="M5 8l5 5 5-5"/>
        </svg>
      </button>
      {open && (
        <div className="mode-dropdown" role="menu">
          <button type="button" role="menuitem" className={isAdminPage ? 'selected' : ''} onClick={()=>{setOpen(false);onSelectMode('admin')}}>Admin</button>
          <button type="button" role="menuitem" className={!isAdminPage ? 'selected' : ''} onClick={()=>{setOpen(false);onSelectMode('dubbing')}}>Studio</button>
        </div>
      )}
    </div>
    {health && !isStopped && (
      <button type="button" className="bar-stop" disabled={stopping} onClick={stopServer} title="Backend serverni to‘liq o‘chirish">
        <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.8" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true">
          <path d="M12 2v10"/><path d="M18.36 6.64a9 9 0 1 1-12.73 0"/>
        </svg>
        <span>{stopping ? 'O‘chirilmoqda...' : 'Serverni to‘xtatish'}</span>
      </button>
    )}
  </div></header>
}
