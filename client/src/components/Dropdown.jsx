import { useEffect, useId, useRef, useState } from 'react'

export default function Dropdown({label, value, options, onChange, disabled=false}) {
  const id = useId()
  const root = useRef(null)
  const [open, setOpen] = useState(false)
  const [cursor, setCursor] = useState(0)
  const selected = options.findIndex(o=>o.value===value)
  const expanded = open && !disabled
  useEffect(()=>{
    const close = e=>{if (!root.current?.contains(e.target)) setOpen(false)}
    document.addEventListener('pointerdown',close)
    return ()=>document.removeEventListener('pointerdown',close)
  },[])
  const choose = index=>{onChange?.(options[index].value);setOpen(false)}
  function key(e) {
    if (['ArrowDown','ArrowUp','Home','End'].includes(e.key)) {
      e.preventDefault()
      let next = !expanded ? Math.max(0,selected) : (cursor+(e.key==='ArrowUp'?-1:1)+options.length)%options.length
      if(e.key==='Home') next=0
      if(e.key==='End') next=options.length-1
      setCursor(next);setOpen(true)
      requestAnimationFrame(()=>document.getElementById(id+'-'+next)?.scrollIntoView({block:'nearest'}))
    } else if(e.key==='Escape' || e.key==='Tab') setOpen(false)
    else if(expanded && (e.key==='Enter' || e.key===' ')) {e.preventDefault();choose(cursor)}
  }
  return <div className="dropdown" ref={root} onBlur={e=>{if(!e.currentTarget.contains(e.relatedTarget))setOpen(false)}}>
    <span className="dropdown-label" id={id+'-label'}>{label}</span>
    <button type="button" className="dropdown-trigger" disabled={disabled} role="combobox"
      aria-labelledby={id+'-label'} aria-expanded={expanded} aria-controls={id} aria-haspopup="listbox"
      aria-activedescendant={expanded?id+'-'+cursor:undefined} onKeyDown={key}
      onClick={()=>{setCursor(Math.max(0,selected));setOpen(!expanded)}}>
      <span>{options[selected]?.label ?? 'Tanlang'}</span>
      <svg className={expanded?'rotated':''} width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.7" aria-hidden="true"><path d="m6 9 6 6 6-6"/></svg>
    </button>
    {expanded && <div className="dropdown-menu" role="listbox" id={id} aria-labelledby={id+'-label'}>
      {options.map((o,i)=><div role="option" key={o.value} id={id+'-'+i} aria-selected={value===o.value}
        className={'dropdown-option '+(cursor===i?'highlighted':'')} onPointerMove={()=>setCursor(i)}
        onMouseDown={e=>e.preventDefault()} onClick={()=>choose(i)}>
        <span>{o.label}</span><span aria-hidden="true">{value===o.value?'✓':''}</span>
      </div>)}
    </div>}
  </div>
}
