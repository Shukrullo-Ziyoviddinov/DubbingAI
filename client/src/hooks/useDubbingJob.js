import { useEffect, useState } from 'react'
import { api } from '../services/api'

export default function useDubbingJob() {
  const [health, setHealth] = useState(null)
  const [job, setJob] = useState(null)
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState('')
  useEffect(() => {
    let active = true
    async function check() {
      const result = await api('health').catch(() => false)
      if (active) setHealth(result)
    }
    check()
    const timer = setInterval(check, 30000)
    return () => { active = false; clearInterval(timer) }
  }, [])

  async function change(languages) {
    setBusy(true)
    setError('')
    try {
      if (job) {
        await api('jobs/' + job.jobId, 'DELETE')
        setJob(null)
      } else {
        const created = await api('jobs', 'POST', languages)
        setJob(created)
        setJob(await api('jobs/' + created.jobId))
      }
    } catch (e) {
      setError(e.message)
    } finally { setBusy(false) }
  }
  return {health, job, busy, error, change}
}
