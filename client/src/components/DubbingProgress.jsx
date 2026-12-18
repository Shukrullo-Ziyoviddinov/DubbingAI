export default function DubbingProgress({job}) {
  return <div aria-live="polite"><div className="row"><b>{job?'Vazifa yaratildi':'Boshlanmagan'}</b>
    <b>{job?.progress ?? 0}%</b></div>
    <progress aria-label="Dublaj jarayoni" value={job?.progress ?? 0} max="100"/>
    {job && <p>ID · {job.jobId}</p>}
  </div>
}
