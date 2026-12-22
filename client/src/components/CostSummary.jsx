export default function CostSummary({job}) {
  const cost = n => n == null ? '—' : '$'+n.toFixed(3)
  return <div className="cost">
    <div className="row">Taxminiy xarajat<b>{cost(job?.estimatedCost)}</b></div>
    <div className="row">Haqiqiy xarajat<b>{cost(job?.actualCost)}</b></div>
    {job?.requests > 0 && <p>{job.requests} ta AI so‘rovi · {job.audioSeconds.toFixed(1)} soniya audio</p>}
    {job?.requests > 0 && !job.costComplete && <p>Xarajat hisobi hali to‘liq emas.</p>}
  </div>
}
