export default function Header({health}) {
  return <header><div className="bar">
    <strong><span className="logo" aria-hidden="true">{[9,18,26,15,7].map(h=><i key={h} style={{height:h}}/>)}</span> AI Dubbing</strong>
    <small className={health ? 'online' : ''}>{health === null ? 'Tekshirilmoqda' : health ? 'Server ulangan' : 'Server ulanmagan'}</small>
  </div></header>
}
