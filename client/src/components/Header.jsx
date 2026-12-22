export default function Header({health}) {
  return <header><div className="bar">
    <small className={health ? 'online' : ''}>{health === null ? 'Tekshirilmoqda' : health ? 'Server ulangan' : 'Server ulanmagan'}</small>
  </div></header>
}
