import { useCallback, useEffect, useMemo, useState } from 'react'
import { fmtInt, getJSON, pct, postJSON } from '../api.js'
import { Num, PageHead, NumInput, Select, Tabs, FigureGallery, usePulse, useRise } from '../ui.jsx'

const GRADE_LABEL = { 1: 'Ⅰ类', 2: 'Ⅱ类', 3: 'Ⅲ类', 4: 'Ⅳ类', 5: 'Ⅴ类', 6: '劣Ⅴ类' }
const GRADE_SHORT = { 1: 'Ⅰ', 2: 'Ⅱ', 3: 'Ⅲ', 4: 'Ⅳ', 5: 'Ⅴ', 6: '劣Ⅴ' }
const GRADE_COLOR = {
  1: '#2E7D5B', 2: '#4C8C5E', 3: '#B8651A', 4: '#C2610F', 5: '#A33A22', 6: '#7A1B12',
}
const GRADE_WASH = {
  1: '#E6F1EA', 2: '#E9F2EA', 3: '#F6EDE0', 4: '#F7E7D6', 5: '#F6E1DA', 6: '#F1DDDB',
}
const G_BY_SHORT = Object.fromEntries(
  Object.entries(GRADE_SHORT).map(([g, s]) => [s, Number(g)]),
)
const PERF_TABS = [
  { key: 'metrics', label: '指标对比' },
  { key: 'figs', label: '图版' },
  { key: 'class', label: '逐类指标' },
  { key: 'dist', label: '类别分布' },
]

function fmtVal(v) {
  if (v === '' || v === null || v === undefined) return '—'
  const n = Number(v)
  return Math.abs(n - Math.round(n)) < 1e-9 ? String(Math.round(n)) : n.toFixed(2).replace(/0$/, '')
}

export default function Water() {
  const [meta, setMeta] = useState(null)
  const [form, setForm] = useState(null)
  const [res, setRes] = useState(null)
  const [busy, setBusy] = useState(false)
  const [err, setErr] = useState('')
  const [tab, setTab] = useState('metrics')
  const [crawl, setCrawl] = useState({ busy: false, res: null, err: '' })
  const ref = useRise()
  const pulse = usePulse(res ? `${res.pred}|${res.model_key}|${res.rule.grade}|${JSON.stringify(res.checks.map((c) => c.value))}` : null)

  useEffect(() => {
    let alive = true
    getJSON('/api/water/meta').then((m) => {
      if (!alive) return
      setMeta(m)
      const init = {
        province: m.defaults.province, river: m.defaults.river,
        model_key: m.defaults.model_key,
        values: {
          ...m.defaults.values,
          ...(m.river_medians?.[`${m.defaults.province}|${m.defaults.river}`]
            || m.province_medians?.[m.defaults.province] || {}),
        },
      }
      setForm(init)
      run(init)
    }).catch((e) => setErr(e.message))
    return () => { alive = false }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [])

  const run = useCallback(async (payload) => {
    setBusy(true); setErr('')
    try {
      const r = await postJSON('/api/water/predict', payload)
      setRes(r)
    } catch (e) {
      setErr(e.message)
    } finally {
      setBusy(false)
    }
  }, [])

  const setVal = (key) => (v) => setForm((f) => ({ ...f, values: { ...f.values, [key]: v } }))
  const applyAndRun = (next) => { setForm(next); run(next) }
  const pairPreset = (prov, river) => (
    meta?.river_medians?.[`${prov}|${river}`] || meta?.province_medians?.[prov] || {}
  )
  const onProvince = (v) => {
    // 采样位置 = 省 + 流域；省份与流域都是模型的类别特征（不参与 GB3838 规则）。
    // 切换省份时连带切到该省首个流域，并载入「该省 · 该流域」九项中位数作为起点。
    const r = (meta?.rivers?.[v] || [''])[0]
    applyAndRun({ ...form, province: v, river: r, values: { ...form.values, ...pairPreset(v, r) } })
  }
  const onRiver = (v) => {
    // 与切省同口径：载入「该省 · 该流域」九项中位数并立即重判
    applyAndRun({ ...form, river: v, values: { ...form.values, ...pairPreset(form.province, v) } })
  }

  const doCrawl = async () => {
    setCrawl({ busy: true, res: null, err: '' })
    try {
      const r = await postJSON('/api/water/crawl', {})
      if (r.ok === false) setCrawl({ busy: false, res: null, err: r.error || '抓取失败' })
      else setCrawl({ busy: false, res: r, err: '' })
    } catch (e) {
      setCrawl({ busy: false, res: null, err: e.message })
    }
  }

  if (!meta || !form) {
    return (
      <div ref={ref}>
        <PageHead title="全国地表水水质分类" lede="模型与数据文件加载中…" />
        {err && <p className="notice error" role="alert">{err}</p>}
      </div>
    )
  }

  const rivers = meta.rivers[form.province] || ['—']
  const riverCount = meta.river_counts?.[`${form.province}|${form.river}`]
  const modelOptions = [{ value: 'best', label: `自动择优（${meta.best_name}）` },
    ...meta.model_options.map((o) => ({ value: o.key, label: o.name }))]
  const ruleRow = meta.metrics.rule_baseline
  const onSubmit = (e) => {
    e.preventDefault()
    const empty = meta.indicators.filter((i) => form.values[i.key] === '' || form.values[i.key] === null)
    if (empty.length) {
      setErr(`请填写监测指标：${empty.map((i) => i.label).join('、')}`)
      return
    }
    run(form)
  }
  const grades = [1, 2, 3, 4, 5, 6]
  const markerTx = (g) => (g > 4 ? '-88%' : g < 2 ? '-12%' : '-50%')
  const pos = (g) => ((g - 0.5) / 6) * 100

  return (
    <div ref={ref}>
      <PageHead
        title="全国地表水水质分类"
        lede={`国家水质自动综合监管平台爬取并清洗后的 ${fmtInt(meta.dataset.n)} 条记录，覆盖 31 个省级行政区；输入九项监测指标，模型分类结果与 GB 3838-2002 单因子评价并列给出。`}
        aside={<span className="head-stamp">规则基线准确率 {pct(ruleRow.accuracy, 2)}</span>}
      />

      <div className="work">
        <form className="form-col" onSubmit={onSubmit} noValidate data-rise>
          <h2 className="col-title">断面指标</h2>

          <div className="form-section">
            <div className="form-section-title">采样位置</div>
            <div className="grid-2">
              <Select label="省份" value={form.province} onChange={onProvince}
                options={meta.provinces} id="w-province" />
              <Select label="流域" value={form.river} onChange={onRiver}
                options={rivers} id="w-river" />
            </div>
            <p className="form-hint">
              切换省份或流域会载入当前「该省 · 该流域」九项指标的中位数并立即重判
              {riverCount ? `（当前组合 ${fmtInt(riverCount)} 条样本）` : ''}；省份、流域作为模型类别特征参与判别，不参与下方 GB3838 规则评价。
            </p>
          </div>

          <div className="form-section">
            <div className="form-section-title">监测指标（9 项）</div>
            <div className="ind-grid">
              {meta.indicators.map((ind) => (
                <NumInput key={ind.key} label={ind.label} unit={ind.unit}
                  value={form.values[ind.key]} onChange={setVal(ind.key)}
                  min={ind.min} max={ind.max} step={ind.step} id={`w-${ind.label}`} />
              ))}
            </div>
          </div>

          <div className="form-section">
            <div className="form-section-title">判别模型</div>
            <Select label="使用模型" value={form.model_key}
              onChange={(v) => applyAndRun({ ...form, model_key: v })}
              options={modelOptions} id="w-model" />
          </div>

          <button type="submit" className="btn btn-primary btn-block" disabled={busy}>
            {busy ? '判定中…' : '判别水质类别'}
          </button>
          <p className="form-foot">
            规则评价只使用溶解氧、高锰酸盐指数、氨氮、总磷四项；总氮、pH、水温、电导率、浊度仅进入模型。
          </p>
        </form>

        <div className="result-col">
          {err && <p className="notice error" role="alert">{err}</p>}
          {!res && !err && <p className="note">模型推理中…</p>}

          {res && (
            <>
              <div className="verdict" ref={pulse} data-rise>
                <div className="verdict-grid">
                  <div>
                    <div className="result-label">模型判别 · {res.model_name}</div>
                    <div className="verdict-grade" style={{ color: GRADE_COLOR[res.pred] }}>{res.label}</div>
                    <div className="result-sub">
                      四模型给出 {res.distinct === 1 ? '同一类别（4 / 4 一致）' : `${res.distinct} 种结论`}
                    </div>
                  </div>
                  <div>
                    <div className="result-label">GB 3838-2002 单因子评价</div>
                    <div className="verdict-grade" style={{ color: GRADE_COLOR[res.rule.grade] }}>{res.rule.label}</div>
                    <div className="result-sub">首要超标指标：{res.rule.driver}</div>
                  </div>
                </div>

                {!res.agree && (
                  <p className="notice warn">
                    两者不一致：模型判为 {res.label}，规则判为 {res.rule.label}。规则是国标硬阈值，判定以规则为准；
                    模型同时用到水温、电导率、浊度等非评价指标，可提示「该断面存在异常特征」。
                  </p>
                )}
                {res.agree && (
                  <p className="agree-line">
                    <span className="tick">✓</span> 模型与单因子评价结论一致。
                  </p>
                )}

                <div className="ladder" role="img"
                  aria-label={`类别标尺：模型判为${res.label}，规则判为${res.rule.label}`}>
                  <div className="ladder-lane">
                    <span className="ladder-dot is-model"
                      style={{ left: `${pos(res.pred)}%`, transform: `translateX(${markerTx(res.pred)})` }}>
                      <i aria-hidden="true" />模型 · {res.label}
                    </span>
                  </div>
                  <div className="ladder-lane">
                    <span className="ladder-dot is-rule"
                      style={{ left: `${pos(res.rule.grade)}%`, transform: `translateX(${markerTx(res.rule.grade)})` }}>
                      <i aria-hidden="true" />规则 · {res.rule.label}
                    </span>
                  </div>
                  <div className="ladder-bar">
                    {grades.map((g) => (
                      <span key={g} className="ladder-cell"
                        style={{
                          background: GRADE_COLOR[g],
                          opacity: g === res.pred || g === res.rule.grade ? 1 : 0.22,
                        }} />
                    ))}
                  </div>
                  <div className="ladder-labels">
                    {grades.map((g) => (
                      <span key={g} className={g === res.pred ? 'is-on' : ''}>{GRADE_SHORT[g]}</span>
                    ))}
                  </div>
                </div>
              </div>

              <section className="block" data-rise>
                <h2>单因子评价的阈值位置</h2>
                <p className="block-note">
                  横轴为指标浓度（溶解氧为饱含程度，越大越好）；短竖线是五项类别阈值，粗竖线是当前值。
                </p>
                <div className="checks">
                  {res.checks.map((c) => {
                    const max = c.scale_max
                    const p = Math.max(0, Math.min(100, (c.value / max) * 100))
                    return (
                      <div className="check-row" key={c.key}>
                        <div className="check-name">
                          {c.label}
                          <em>{fmtVal(c.value)} {c.unit}</em>
                        </div>
                        <div className="check-scale" title={`阈值：${c.thresholds.join(' / ')} ${c.unit}`}>
                          <span className="cs-base" />
                          {c.thresholds.map((t, i) => (
                            <span key={i} className="cs-tick"
                              style={{ left: `${Math.max(0, Math.min(100, (t / max) * 100))}%` }} />
                          ))}
                          <span className="cs-mark" style={{ left: `${p}%` }} />
                        </div>
                        <span className="grade-chip"
                          style={{ background: GRADE_WASH[c.grade], color: GRADE_COLOR[c.grade] }}>
                          {GRADE_LABEL[c.grade]}
                        </span>
                      </div>
                    )
                  })}
                </div>
              </section>

              <section className="block" data-rise>
                <h2>四模型判别与测试集表现</h2>
                <p className="block-note">同一组指标输入下，四个模型的判别结果及其在测试集（2,938 条）上的表现。</p>
                <div className="table-wrap">
                  <table className="data-table">
                    <thead>
                      <tr>
                        <th>模型</th>
                        <th>判别类别</th>
                        <th className="num">测试集准确率</th>
                        <th className="num">macro-F1</th>
                      </tr>
                    </thead>
                    <tbody>
                      {res.models.map((m) => (
                        <tr key={m.key} className={m.key === res.model_key ? 'row-active' : ''}>
                          <td>{m.key === res.model_key && <span className="dot-mark">●</span>}{m.name}</td>
                          <td><span className="grade-inline" style={{ color: GRADE_COLOR[m.grade] }}>{m.label}</span></td>
                          <td className="num">{pct(m.accuracy, 2)}</td>
                          <td className="num">{m.macro_f1.toFixed(4)}</td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              </section>
            </>
          )}

          <section className="block" data-rise>
            <h2>模型性能</h2>
            <p className="block-note">
              水质类别由溶解氧、高锰酸盐指数、氨氮、总磷按国标单因子评价决定，因此「指标 → 类别」存在确定性映射；
              规则基线 {pct(ruleRow.accuracy, 2)} 是这一上限的参照，模型在其之上多出的正确判例来自国标未纳入的总氮等指标。
            </p>
            <Tabs tabs={PERF_TABS} active={tab} onChange={setTab} />
            {tab === 'metrics' && (
              <div className="table-wrap tab-panel">
                <table className="data-table">
                  <thead>
                    <tr>
                      <th>模型</th>
                      <th className="num">准确率</th>
                      <th className="num">macro-F1</th>
                      <th className="num">weighted-F1</th>
                      <th className="num">Ⅴ / 劣Ⅴ 召回率</th>
                    </tr>
                  </thead>
                  <tbody>
                    {meta.metrics.rows.map((r) => (
                      <tr key={r.model} className={r.model === meta.best_name ? 'row-active' : ''}>
                        <td>{r.model === meta.best_name && <span className="dot-mark">●</span>}{r.model}</td>
                        <td className="num">{pct(r.accuracy, 2)}</td>
                        <td className="num">{r.macro_f1.toFixed(4)}</td>
                        <td className="num">{r.weighted_f1.toFixed(4)}</td>
                        <td className="num">{pct(r.recall_minority, 1)}</td>
                      </tr>
                    ))}
                    <tr>
                      <td>{ruleRow.model}</td>
                      <td className="num">{pct(ruleRow.accuracy, 2)}</td>
                      <td className="num">{ruleRow.macro_f1.toFixed(4)}</td>
                      <td className="num">{ruleRow.weighted_f1.toFixed(4)}</td>
                      <td className="num">{pct(ruleRow.recall_minority, 1)}</td>
                    </tr>
                  </tbody>
                </table>
              </div>
            )}
            {tab === 'figs' && (
              <div className="tab-panel">
                <FigureGallery figures={meta.figures} base="/figures/water" />
              </div>
            )}
            {tab === 'class' && (
              <div className="table-wrap tab-panel">
                <table className="data-table">
                  <thead>
                    <tr>
                      <th>类别</th>
                      <th className="num">precision</th>
                      <th className="num">recall</th>
                      <th className="num">F1</th>
                      <th className="num">测试样本数</th>
                    </tr>
                  </thead>
                  <tbody>
                    {['Ⅰ', 'Ⅱ', 'Ⅲ', 'Ⅳ', 'Ⅴ', '劣Ⅴ']
                      .filter((k) => meta.metrics.per_class[k] && typeof meta.metrics.per_class[k] === 'object')
                      .map((k) => {
                        const v = meta.metrics.per_class[k]
                        return (
                          <tr key={k}>
                            <td><span className="grade-inline" style={{ color: GRADE_COLOR[G_BY_SHORT[k]] }}>{k}</span></td>
                            <td className="num">{v.precision.toFixed(3)}</td>
                            <td className="num">{v.recall.toFixed(3)}</td>
                            <td className="num">{v['f1-score'].toFixed(3)}</td>
                            <td className="num">{fmtInt(v.support)}</td>
                          </tr>
                        )
                      })}
                  </tbody>
                </table>
              </div>
            )}
            {tab === 'dist' && (
              <div className="table-wrap tab-panel">
                <table className="data-table">
                  <thead>
                    <tr>
                      <th>水质类别</th>
                      <th className="num">样本数</th>
                      <th className="num">占比</th>
                    </tr>
                  </thead>
                  <tbody>
                    {Object.entries(meta.dataset.by_class).map(([k, n]) => (
                      <tr key={k}>
                        <td>{k}</td>
                        <td className="num">{fmtInt(n)}</td>
                        <td className="num">{pct(n / meta.dataset.n, 2)}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            )}
          </section>

          <section className="block" data-rise>
            <h2>数据采集（加分项）</h2>
            <p className="block-note">
              实时爬虫直连国家水质自动综合监管平台：<code>POST /GJZ/Ajax/Publish.ashx</code>，
              <code>action=getRealDatas</code> 分页抓取全国断面，单元格优先取 <code>title</code> 里的未取整原始值。
              点击按钮抓取一份最新快照并保存到本地 <code>data/raw/</code>。
            </p>
            <button className="btn btn-secondary" onClick={doCrawl} disabled={crawl.busy}>
              {crawl.busy ? '正在抓取…' : '抓取最新快照'}
            </button>
            {crawl.err && <p className="notice error" role="alert">抓取失败：{crawl.err}</p>}
            {crawl.res && (
              <div className="crawl-result">
                <p className="agree-line"><span className="tick">✓</span> 抓取成功：{crawl.res.count} 行，已保存 {crawl.res.file}。以下为前 10 行。</p>
                <div className="table-wrap table-scroll">
                  <table className="data-table compact">
                    <thead>
                      <tr>{crawl.res.columns.map((c) => <th key={c}>{c}</th>)}</tr>
                    </thead>
                    <tbody>
                      {crawl.res.rows.map((r, i) => (
                        <tr key={i}>{crawl.res.columns.map((c) => <td key={c}>{r[c] ?? '—'}</td>)}</tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              </div>
            )}
          </section>
        </div>
      </div>
    </div>
  )
}
