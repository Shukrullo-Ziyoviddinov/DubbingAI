import { useEffect, useId, useRef, useState } from 'react'

export default function MultiVoiceDropdown({label, value = [], options = [], onChange, disabled = false, single = false}) {
  const id = useId()
  const root = useRef(null)
  const audioRef = useRef(null)
  const [open, setOpen] = useState(false)
  const [playingId, setPlayingId] = useState(null)
  const expanded = open && !disabled

  const stopPreview = () => {
    if (audioRef.current) {
      audioRef.current.pause()
      audioRef.current.currentTime = 0
      audioRef.current = null
    }
    setPlayingId(null)
  }

  useEffect(() => {
    const close = e => {
      if (!root.current?.contains(e.target)) {
        setOpen(false)
        stopPreview()
      }
    }
    document.addEventListener('pointerdown', close)
    return () => {
      document.removeEventListener('pointerdown', close)
      stopPreview()
    }
  }, [])

  const selectedLabels = options.filter(o => value.includes(o.value)).map(o => o.label)
  const summary = single ? selectedLabels[0] || 'Ovoz tanlang' : value.length === 0
    ? 'Avtomatik (barcha faol ovozlardan)'
    : `${value.length} ta tanlandi: ${selectedLabels.join(', ')}`

  function toggle(optValue) {
    if (single) {
      stopPreview()
      setOpen(false)
      if (!value.includes(optValue)) onChange?.([optValue])
      return
    }
    if (value.includes(optValue)) {
      onChange?.(value.filter(v => v !== optValue))
    } else {
      onChange?.([...value, optValue])
    }
  }

  function togglePreview(e, opt) {
    e.stopPropagation()
    e.preventDefault()
    if (!opt.audioUrl) return
    if (playingId === opt.value) {
      stopPreview()
      return
    }
    stopPreview()
    const audio = new Audio(opt.audioUrl)
    audioRef.current = audio
    setPlayingId(opt.value)
    audio.onended = () => setPlayingId(null)
    audio.onerror = () => setPlayingId(null)
    audio.play().catch(() => setPlayingId(null))
  }

  return (
    <div className="dropdown" ref={root}>
      <span className="dropdown-label" id={id + '-label'}>{label}</span>
      <button
        type="button"
        className="dropdown-trigger"
        disabled={disabled}
        aria-labelledby={id + '-label'}
        aria-expanded={expanded}
        aria-controls={id}
        aria-haspopup="listbox"
        onClick={() => {
          if (expanded) stopPreview()
          setOpen(!expanded)
        }}
      >
        <span style={{overflow: 'hidden', textOverflow: 'ellipsis', whiteSpace: 'nowrap'}}>{summary}</span>
        <svg className={expanded ? 'rotated' : ''} width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.7" aria-hidden="true">
          <path d="m6 9 6 6 6-6"/>
        </svg>
      </button>
      {expanded && (
        <div className="dropdown-menu" role="listbox" id={id} aria-labelledby={id + '-label'} aria-multiselectable={!single}>
          {!single && <div
            role="option"
            aria-selected={value.length === 0}
            className="dropdown-option"
            onMouseDown={e => e.preventDefault()}
            onClick={() => onChange?.([])}
          >
            <span>Avtomatik (barcha faol ovozlardan)</span>
            <span aria-hidden="true">{value.length === 0 ? '✓' : ''}</span>
          </div>}
          {options.map(o => {
            const checked = value.includes(o.value)
            const isPlaying = playingId === o.value
            return (
              <div
                role="option"
                key={o.value}
                aria-selected={checked}
                className="dropdown-option"
                onMouseDown={e => e.preventDefault()}
                onClick={() => toggle(o.value)}
              >
                <span style={{display: 'flex', alignItems: 'center', gap: 8, minWidth: 0, flex: 1}}>
                  <input type="checkbox" readOnly checked={checked} style={{width: 'auto', margin: 0, pointerEvents: 'none'}}/>
                  <span style={{overflow: 'hidden', textOverflow: 'ellipsis', whiteSpace: 'nowrap'}}>{o.label}</span>
                </span>
                <span style={{display: 'flex', alignItems: 'center', gap: 8, flexShrink: 0}}>
                  {o.audioUrl && (
                    <button
                      type="button"
                      title={isPlaying ? 'To‘xtatish' : 'Eshitib ko‘rish'}
                      aria-label={isPlaying ? `${o.label} to‘xtatish` : `${o.label} eshitib ko‘rish`}
                      onMouseDown={e => e.preventDefault()}
                      onClick={e => togglePreview(e, o)}
                      style={{
                        width: 28,
                        height: 28,
                        padding: 0,
                        margin: 0,
                        borderRadius: 999,
                        border: '1px solid #cbd5e1',
                        background: isPlaying ? '#0f766e' : '#f8fafc',
                        color: isPlaying ? '#ffffff' : '#0f172a',
                        display: 'inline-flex',
                        alignItems: 'center',
                        justifyContent: 'center',
                        fontSize: 12,
                        cursor: 'pointer',
                      }}
                    >
                      {isPlaying ? '■' : '▶'}
                    </button>
                  )}
                  <span aria-hidden="true" style={{width: 14, textAlign: 'center'}}>{checked ? '✓' : ''}</span>
                </span>
              </div>
            )
          })}
        </div>
      )}
    </div>
  )
}
