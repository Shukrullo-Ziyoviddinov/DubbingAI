const base = import.meta.env.VITE_API_BASE_URL || 'http://127.0.0.1:8000'

export async function api(path, method = 'GET', data) {
  const response = await fetch(base + '/api/' + path, {
    method, signal: AbortSignal.timeout(15000),
    headers: data ? {'Content-Type':'application/json'} : {},
    body: JSON.stringify(data)
  })
  if (response.status === 204) return null
  const result = await response.json()
  if (!response.ok) throw new Error(result.detail || 'So‘rov bajarilmadi')
  return result
}
