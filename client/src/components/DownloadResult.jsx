import { useState } from 'react'
import Dropdown from './Dropdown'

const base = import.meta.env.VITE_API_BASE_URL || 'http://127.0.0.1:8000'
const FORMATS = [
  {value: 'mp4', label: 'MP4 · Dublaj qilingan video'},
  {value: 'mkv', label: 'MKV · Dublaj qilingan video'},
  {value: 'wav', label: 'WAV · Yuqori sifatli audio'},
  {value: 'mp3', label: 'MP3 · Ixcham audio'},
]

export default function DownloadResult({job, busy, onConfirm}) {
  const [format, setFormat] = useState('mp4')
  if (!job?.export) return <button disabled>Natijani yuklab olish</button>
  if (job.purgeAt || job.status === 'completed') {
    return <div className="audio-result"><b>Yuklab olish yakunlandi</b><p>Vaqtinchalik fayllar xavfsiz tozalandi.</p></div>
  }
  const url = `${base}/api/jobs/${job.jobId}/download?format=${format}`
  const previewUrl = `${base}/api/jobs/${job.jobId}/download?format=mp4`
  return <div className="download-box">
    <video controls controlsList="nodownload noplaybackrate" disablePictureInPicture src={previewUrl} style={{width:'100%',borderRadius:12,maxHeight:240,background:'#000'}}/>
    <Dropdown label="Yuklab olish formati" value={format} disabled={busy} options={FORMATS} onChange={setFormat}/>
    <a className="download-btn" href={url} download={`dubbed.${format}`}>Natijani yuklab olish ({format.toUpperCase()})</a>
    <button className="remove" disabled={busy} onClick={onConfirm}>
      {busy ? 'Tozalanmoqda…' : 'Yuklab oldim — fayllarni tozalash'}
    </button>
  </div>
}
