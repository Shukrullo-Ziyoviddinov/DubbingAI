import { useEffect, useState } from 'react'

export default function VideoUpload({limit, file, setFile, locked}) {
  const [error, setError] = useState('')
  const [drag, setDrag] = useState(false)
  const [preview, setPreview] = useState('')
  useEffect(() => {
    if (!(file instanceof File)) return
    const url = URL.createObjectURL(file)
    const timer = setTimeout(() => setPreview(url), 0)
    return () => { clearTimeout(timer); URL.revokeObjectURL(url) }
  }, [file])
  const previewUrl = file instanceof File ? preview : ''
  function choose(f) {
    if (locked || !f) return
    const valid = /\.(mp4|mov|mkv|webm)$/i.test(f.name) && f.size > 0 && f.size <= limit*1024**2
    setFile(valid ? f : null)
    setError(valid ? '' : 'Video hajmi yoki formati mos emas.')
  }
  return <>
    <label className={'drop '+(drag?'drag':'')} onDragOver={e=>{e.preventDefault();setDrag(true)}}
      onDragLeave={()=>setDrag(false)} onDrop={e=>{e.preventDefault();setDrag(false);choose(e.dataTransfer.files[0])}}>
      <input disabled={locked} type="file" accept=".mp4,.mov,.mkv,.webm" onChange={e=>{choose(e.target.files[0]);e.target.value=""}}/>
      {previewUrl ? <>
        <video controls controlsList="nodownload noplaybackrate" disablePictureInPicture src={previewUrl} onClick={e=>e.preventDefault()} style={{width:'100%',borderRadius:12,maxHeight:260,background:'#000'}}/>
        <b>{file.name}</b>
        <span>{(file.size/1024**2).toFixed(2)} MB</span>
        {!locked && <em>Boshqa video tanlash</em>}
      </> : <>
        <svg width="44" height="44" viewBox="0 0 32 32" fill="none" stroke="currentColor" strokeWidth="1.8" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true"><path d="M16 21V4m-7 7 7-7 7 7M5 19v6q0 3 3 3h16q3 0 3-3v-6"/></svg>
        <b>{file ? file.name : 'Videoni shu yerga tashlang'}</b>
        <span>{file ? (file.size/1024**2).toFixed(2)+' MB' : 'MP4, MKV, MOV, WebM · '+limit+' MB gacha'}</span>
        <em>{locked?'Video yuklangan':file?'Boshqa video tanlash':'Video tanlash'}</em>
      </>}
    </label>
    {error && <p className="alert-error" role="alert">{error}</p>}
  </>
}
