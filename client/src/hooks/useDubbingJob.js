import { useEffect, useRef, useState } from 'react'
import { API_BASE, api, uploadVideo } from '../services/api'

const lastJob = 'dubbing:lastJob:' + API_BASE
const validId = id => /^[a-f0-9]{8}-(?:[a-f0-9]{4}-){3}[a-f0-9]{12}$/i.test(id)

function restoreJob() {
  const linked = new URLSearchParams(location.hash.slice(1)).get('job')
  return [linked, sessionStorage.getItem('jobId'), localStorage.getItem(lastJob)].find(validId) || null
}

function rememberJob(id) {
  sessionStorage.setItem('jobId', id)
  localStorage.setItem(lastJob, id)
  if (location.hash === '#job=' + id) history.replaceState(null, '', location.pathname + location.search)
}

function forgetJob(id) {
  if (sessionStorage.getItem('jobId') === id) sessionStorage.removeItem('jobId')
  if (localStorage.getItem(lastJob) === id) localStorage.removeItem(lastJob)
  if (location.hash === '#job=' + id) history.replaceState(null, '', location.pathname + location.search)
}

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

  const [tracked, track] = useState(restoreJob)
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
          if (result.purgeAt || result.status === 'expired') {
            forgetJob(tracked)
            track(null)
            setJob(null)
            setOffline(false)
            return
          }
          if (sessionStorage.getItem('jobId') !== tracked || location.hash === '#job=' + tracked ||
              !localStorage.getItem(lastJob)) rememberJob(tracked)
          setJob(result)
          setOffline(false)
        }
      } catch (err) {
        if (active && err.status === 404) {
          forgetJob(tracked)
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
      rememberJob(current.jobId)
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
      forgetJob(job.jobId)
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
