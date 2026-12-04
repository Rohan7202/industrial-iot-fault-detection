/**
 * API client.
 *
 * The base URL is injected at build time via VITE_API_BASE_URL. When it is
 * absent (local dev) we use relative /api paths, which Vite proxies to the
 * backend on :8000 so the browser never needs to reach localhost directly.
 */
const RAW_BASE = import.meta.env.VITE_API_BASE_URL || ''
const BASE = RAW_BASE.replace(/\/+$/, '')

export const API_BASE = BASE || '(relative /api via dev proxy)'

class ApiError extends Error {
  constructor(message, status, detail) {
    super(message)
    this.name = 'ApiError'
    this.status = status
    this.detail = detail
  }
}

async function request(path, options = {}) {
  const url = `${BASE}/api${path}`
  let response
  try {
    response = await fetch(url, {
      headers: { Accept: 'application/json', ...(options.headers || {}) },
      ...options,
    })
  } catch (cause) {
    throw new ApiError(
      'Could not reach the API. It may be waking up (Render free instances sleep) or the URL is wrong.',
      0,
      cause?.message,
    )
  }

  const text = await response.text()
  let body = null
  try {
    body = text ? JSON.parse(text) : null
  } catch {
    body = { detail: text }
  }

  if (!response.ok) {
    const detail = body?.detail
    const message =
      typeof detail === 'string'
        ? detail
        : detail?.message || detail?.code || `Request failed (${response.status})`
    throw new ApiError(message, response.status, detail)
  }
  return body
}

export const api = {
  health: () => request('/health'),
  datasetSummary: () => request('/dataset/summary'),
  uploadDataset: (file) => {
    const form = new FormData()
    form.append('file', file)
    return request('/dataset/upload', { method: 'POST', body: form })
  },
  resetDataset: () => request('/dataset/reset', { method: 'POST' }),
  models: () => request('/models'),
  experimentConfig: () => request('/experiment/config'),
  runExperiment: () => request('/experiment/run', { method: 'POST' }),
  results: () => request('/experiment/results'),
  curves: () => request('/experiment/curves'),
  leaderboard: () => request('/experiment/leaderboard'),
  degradation: () => request('/experiment/degradation'),
  predict: (payload) =>
    request('/predict', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
    }),
}

export { ApiError }
