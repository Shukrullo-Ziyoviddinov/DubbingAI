import { useEffect, useState } from 'react'
import Dropdown from './Dropdown'
import { api } from '../services/api'

const base=import.meta.env.VITE_API_BASE_URL || 'http://127.0.0.1:8000'

export default function VoiceManager({job}) {
  const [catalog,setCatalog]=useState([])
  const [mapping,setMapping]=useState(job.voiceAssignments)
  const [revision,setRevision]=useState(job.voiceRevision)
  const [busy,setBusy]=useState(false)
  const [error,setError]=useState('')
  const [samples,setSamples]=useState({})
  useEffect(()=>{let active=true;api('voices').then(data=>{if(active)setCatalog(data.voices)}).catch(()=>{if(active)setError('Ovoz katalogi olinmadi')});return()=>{active=false}},[])
  async function change(id,voice) {
    setBusy(true);setError('')
    try {
      const result=await api('jobs/'+job.jobId+'/voices/'+id,'PATCH',{voice,revision})
      setMapping(result.voiceAssignments);setRevision(result.voiceRevision)
    } catch(e){setError(e.message)} finally{setBusy(false)}
  }
  async function preview(id,voice) {
    setBusy(true);setError('')
    try {
      const result=await api('jobs/'+job.jobId+'/voices/'+id+'/sample','POST',undefined,150000)
      setSamples({...samples,[voice]:base+result.url})
    } catch(e){setError(e.message)} finally{setBusy(false)}
  }
  return <div className="test"><h2>Personaj ovozlari</h2>
    <p>Ovozni tanlang va o‘zbekcha namunasini tinglang.</p>
    {Object.entries(mapping).map(([id,value])=><div className="audio-result" key={id}>
      <Dropdown label={id} value={value.voice} disabled={busy || job.status!=='ready'}
        options={catalog.map(v=>({value:v.name,label:v.name+' · '+v.style}))} onChange={voice=>change(id,voice)}/>
      <button style={{marginTop:10}} disabled={busy || job.status!=='ready'} onClick={()=>preview(id,value.voice)}>{busy?'Kuting…':'Ovoz namunasini tayyorlash'}</button>
      {samples[value.voice] && <audio style={{width:'100%',marginTop:12}} controls src={samples[value.voice]}/>}
    </div>)}
    {error && <p role="alert">{error}</p>}
  </div>
}
