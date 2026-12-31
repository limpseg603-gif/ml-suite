// 本机 API 封装：所有请求同源，失败时抛出后端给出的可读信息
async function parse(res) {
  const text = await res.text()
  let data = null
  try { data = text ? JSON.parse(text) : null } catch { data = { detail: text } }
  if (!res.ok) {
    const msg = (data && (data.detail || data.error)) || `请求失败（HTTP ${res.status}）`
    throw new Error(typeof msg === 'string' ? msg : JSON.stringify(msg))
  }
  return data
}

export async function getJSON(url) {
  return parse(await fetch(url))
}

export async function postJSON(url, body) {
  return parse(await fetch(url, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(body),
  }))
}

export async function postForm(url, form) {
  return parse(await fetch(url, { method: 'POST', body: form }))
}

export const fmtInt = (v) => Number(v).toLocaleString('zh-CN', { maximumFractionDigits: 0 })
export const fmtWan = (v) => (Number(v) / 1e4).toLocaleString('zh-CN', { minimumFractionDigits: 1, maximumFractionDigits: 1 })
export const pct = (v, d = 1) => `${(Number(v) * 100).toFixed(d)}%`
