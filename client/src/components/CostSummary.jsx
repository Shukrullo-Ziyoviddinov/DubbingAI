export default function CostSummary({job}) {
  const cost = n => n == null ? '—' : '$'+n.toFixed(3)
  return <div className="cost">
    <div className="row">Taxminiy xarajat<b>{cost(job?.estimatedCost)}</b></div>
    <div className="row">Haqiqiy xarajat<b>{cost(job?.actualCost)}</b></div>
  </div>
}
