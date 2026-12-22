const base = import.meta.env.VITE_API_BASE_URL || 'http://127.0.0.1:8000'

export async function api(path, method = 'GET', data, timeout = 15000) {
  const response = await fetch(base + '/api/' + path, {
    method, signal: AbortSignal.timeout(timeout),
    headers: data ? {'Content-Type':'application/json'} : {},
    body: JSON.stringify(data)
  })
  if (response.status === 204) return null
  const result = await response.json()
  if (!response.ok) throw Object.assign(new Error(result.detail || 'So‘rov bajarilmadi'), {status:response.status})
  return result
}

export function uploadVideo(id, file, signal, progress) {
  return new Promise((resolve, reject) => {
    const xhr = new XMLHttpRequest()
    const body = new FormData()
    body.append('video', file)
    xhr.open('POST', base + '/api/jobs/' + id + '/upload')
    xhr.responseType = 'json'
    xhr.upload.onprogress = e => {
      if (e.lengthComputable) progress(Math.floor(100 * e.loaded / e.total))
    }
    xhr.upload.onload = () => progress(100)
    xhr.onload = () => {
      if (xhr.status === 200 && xhr.response?.status === 'uploaded') resolve(xhr.response)
      else reject(new Error(xhr.response?.detail || 'Yuklash bajarilmadi'))
    }
    xhr.onerror = () => reject(new Error('Server bilan aloqa uzildi'))
    xhr.onabort = () => reject(new Error('Yuklash bekor qilindi'))
    signal.addEventListener('abort', () => xhr.abort(), {once: true})
    xhr.send(body)
  })
}
