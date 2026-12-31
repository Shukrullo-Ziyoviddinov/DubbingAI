const items = [
  {id:'dubbing', label:'Dublyaj', description:'Videoga yangi ovoz', icon:'M4 5h16v14H4z M9 5v14 M4 10h5 M4 14h5 M13 10l4 2-4 2z'},
  {id:'subtitles', label:'Subtitr', description:'Video uchun matn', icon:'M3 6h18v12H3z M6 11h4 M6 14h4 M13 11h5 M13 14h5'},
  {id:'speech', label:'Matndan ovoz', description:'Matnni ovozlashtirish', icon:'M7 4h10v10H7z M4 11v3a8 8 0 0 0 16 0v-3 M12 22v-4'}
]

const adminItems = [
  {id:'admin:elevenlabs', label:'ElevenLabs ovozlari', description:'Namunalar va tanlov', icon:'M3 9v6 M7 5v14 M11 2v20 M15 6v12 M19 4v16 M23 9v6'},
  {id:'admin:requests', label:'Ruxsatlar', description:'Foydalanuvchilar ruxsati', icon:'M12 3l7 4v5c0 5-3.5 8.5-7 9.5-3.5-1-7-4.5-7-9.5V7l7-4z'},
  {id:'admin:voices', label:'Navoiy ovozlari', description:'Ovoz qo‘shish va boshqarish', icon:'M12 2a3 3 0 0 0-3 3v7a3 3 0 0 0 6 0V5a3 3 0 0 0-3-3z M19 10v2a7 7 0 0 1-14 0v-2 M12 19v3'}
]

export default function Sidebar({active, onChange, isAdmin}) {
  const visibleItems = isAdmin ? [...items, ...adminItems] : items
  return <aside className="sidebar">
    <a href="#dubbing" className="brand" onClick={()=>onChange('dubbing')}>
      <span className="logo" aria-hidden="true">{[9,18,26,15,7].map(h=><i key={h} style={{height:h}}/>)}</span>
      <span>AI Dubbing</span>
    </a>
    <div className="nav-caption">ISH QUROLLARI</div>
    <nav aria-label="Asosiy menyu">{visibleItems.map(item=><a key={item.id} href={'#'+item.id}
      className={'nav-item '+(active===item.id?'selected':'')} aria-current={active===item.id?'page':undefined}
      onClick={e=>{e.preventDefault();onChange(item.id)}}>
      <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.6" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true"><path d={item.icon}/></svg>
      <span><b>{item.label}</b><span className="nav-description">{item.description}</span></span>
    </a>)}</nav>
    <div className="sidebar-footer"><span className="studio-dot"/> Shaxsiy ish maydoni</div>
  </aside>
}
