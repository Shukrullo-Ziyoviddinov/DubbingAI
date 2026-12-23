import { useEffect, useRef, useState } from 'react'
import { api, uploadVideo } from '../services/api'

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

  const [tracked, track] = useState(() => sessionStorage.getItem('jobId'))
  const [offline, setOffline] = useState(false)
  const polling = !job || ['queued','processing','uploading'].includes(job.status)
  useEffect(() => {
    if (!tracked || busy || !polling) return
    let active = true
    let timer
    async function refresh() {
      try {
        const result = await api('jobs/' + tracked)
        if (active) {
          setJob(result)
          setOffline(false)
        }
      } catch (err) {
        if (active && err.status === 404) {
          sessionStorage.removeItem('jobId')
          track(null)
          setJob(null)
          setOffline(false)
          return
        }
        if (active) setOffline(true)
      }
      if (active) timer = setTimeout(refresh, 1500)
    }
    refresh()
    return () => {active = false; clearTimeout(timer)}
  }, [tracked, busy, polling])

  async function action(name) {
    setBusy(true)
    setError('')
    try {
      setJob(await api('jobs/' + job.jobId + '/' + name, 'POST'))
    } catch (err) {
      setError(err.message)
      const current = await api('jobs/' + job.jobId).catch(() => null)
      if (current) setJob(current)
    } finally { setBusy(false) }
  }

  const controller = useRef(null)
  const [percent, setPercent] = useState(0)
  const [sending, setSending] = useState(false)

  async function send(languages, file) {
    setBusy(true)
    setError('')
    setPercent(0)
    let current = job
    try {
      current = current || await api('jobs', 'POST', languages)
      sessionStorage.setItem('jobId', current.jobId)
      track(current.jobId)
      setJob(current)
      controller.current = new AbortController()
      setSending(true)
      const uploaded = await uploadVideo(current.jobId, file, controller.current.signal, setPercent)
      setJob(uploaded)
      setSending(false)
      setJob(await api('jobs/' + uploaded.jobId + '/start', 'POST'))
    } catch (e) {
      setError(e.message)
      setPercent(0)
      if (current) {
        const updated = await api('jobs/' + current.jobId).catch(() => null)
        if (updated) setJob(updated)
        if (updated?.status === 'uploaded') setError('')
      }
    } finally {
      controller.current = null
      setSending(false)
      setBusy(false)
    }
  }

  async function remove() {
    setBusy(true)
    setError('')
    try {
      await api('jobs/' + job.jobId, 'DELETE')
      sessionStorage.removeItem('jobId')
      track(null)
      setOffline(false)
      setJob(null)
      setPercent(0)
    } catch (e) {
      setError(e.message)
    } finally { setBusy(false) }
  }
  return {health, job, action, busy: busy || (!!tracked && !job), error: offline ? "Holatni olish uchun qayta ulanmoqda…" : error, send, remove, sending, percent, cancel: () => controller.current?.abort()}
}
