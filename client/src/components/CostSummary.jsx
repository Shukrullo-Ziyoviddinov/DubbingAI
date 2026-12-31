export default function CostSummary({job}) {
  const cost = n => n == null ? '—' : '$'+n.toFixed(3)
  return <div className="cost">
    {job?.ttsProvider === 'elevenlabs' && <p>Quyidagi hisob Gemini uchun. ElevenLabs kreditlari alohida hisoblanadi.
      {job.tts?.elevenInputCharacters != null && ` Ovozlash uchun ${job.tts.elevenInputCharacters} ta belgi.`}</p>}
    <div className="row">Taxminiy xarajat<b>{cost(job?.estimatedCost)}</b></div>
    <div className="row">{job?.billingMode === 'free' ? 'Bepul limit' : 'Haqiqiy xarajat'}<b>{job?.billingMode === 'free' ? 'Free Tier' : cost(job?.actualCost)}</b></div>
    {job?.tariffEquivalentCost != null && <div className="row">Tarif ekvivalenti (to‘lov olinmaydi)<b>{cost(job.tariffEquivalentCost)}</b></div>}
    {job?.requests > 0 && <p>{job.requests} ta AI so‘rovi · {job.audioSeconds.toFixed(1)} soniya audio</p>}
    {job?.requests > 0 && !job.costComplete && <p>Xarajat hisobi hali to‘liq emas.</p>}
  </div>
}
