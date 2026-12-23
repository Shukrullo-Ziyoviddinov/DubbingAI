export default function Header({health, access, page, onAdminClick}) {
  const initial = access?.name ? access.name.trim().charAt(0).toUpperCase() : ''
  return <header><div className="bar">
    <small className={health ? 'online' : ''}>{health === null ? 'Tekshirilmoqda' : health ? 'Server ulangan' : 'Server ulanmagan'}</small>
    {access?.status === 'approved' && access?.name && (
      <div className="user-chip" title={access.deviceId || ''}>
        <span className="user-avatar" aria-hidden="true">{initial}</span>
        <span className="user-meta"><b>{access.name}</b>{access.phone && <small>{access.phone}</small>}</span>
      </div>
    )}
    <button type="button" className={'bar-admin' + (page === 'admin' ? ' active' : '')} onClick={onAdminClick}>
      <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.7" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true">
        <path d="M12 3l7 4v5c0 5-3.5 8.5-7 9.5-3.5-1-7-4.5-7-9.5V7l7-4z"/>
      </svg>
      <span>{page === 'admin' ? 'Dublyajga' : 'Admin'}</span>
    </button>
  </div></header>
}
