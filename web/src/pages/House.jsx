import { useCallback, useEffect, useMemo, useState } from 'react'
import { fmtInt, fmtWan, getJSON, pct, postJSON } from '../api.js'
import { Num, PageHead, Select, NumInput, Tabs, FigureGallery, usePulse, useRise } from '../ui.jsx'

const PERF_TABS = [
  { key: 'table', label: '指标表' },
  { key: 'perf', label: '性能图' },
  { key: 'eda', label: '数据探索' },
]

export default function House() {
  const [meta, setMeta] = useState(null)
  const [form, setForm] = useState(null)
  const [res, setRes] = useState(null)
  const [busy, setBusy] = useState(false)
  const [err, setErr] = useState('')
  const [tab, setTab] = useState('table')
  const ref = useRise()
  const pulse = usePulse(res ? res.pred + '|' + res.model_key : null)

  useEffect(() => {
    let alive = true
    getJSON('/api/house/meta').then((m) => {
      if (!alive) return
      setMeta(m)
      const d = m.defaults
      const init = {
        district: d.district, street: d.street, area: d.area, rooms: d.rooms,
        halls: d.halls, kitchens: d.kitchens, baths: d.baths, floor_cat: d.floor_cat,
        total_floor: d.total_floor, decoration: d.decoration, elevator: d.elevator,
        btype: d.btype, structure: d.structure, layout: d.layout, face: d.face,
        n_elev: d.n_elev, n_house: d.n_house, model_key: d.model_key,
      }
      setForm(init)
      run(init, m)
    }).catch((e) => setErr(e.message))
    return () => { alive = false }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [])

  const run = useCallback(async (payload) => {
    setBusy(true); setErr('')
    try {
      const r = await postJSON('/api/house/predict', payload)
      setRes(r)
    } catch (e) {
      setErr(e.message)
    } finally {
      setBusy(false)
    }
  }, [])

  const set = (k) => (v) => setForm((f) => ({ ...f, [k]: v }))
  const onDistrict = (v) => {
    const streets = meta ? meta.streets[v] : []
    setForm((f) => ({ ...f, district: v, street: streets[0] || '' }))
  }

  const modelOptions = useMemo(() => {
    if (!meta) return []
    return [{ value: 'best', label: `自动择优（${meta.best_name}）` },
      ...meta.model_options.map((o) => ({ value: o.key, label: o.name }))]
  }, [meta])

  if (!meta || !form) {
    return (
      <div ref={ref}>
        <PageHead title="宁波二手房房价预测" lede="模型与数据文件加载中…" />
        {err && <p className="notice error" role="alert">{err}</p>}
      </div>
    )
  }

  const streets = meta.streets[form.district] || []
  const onSubmit = (e) => {
    e.preventDefault()
    const need = ['area', 'rooms', 'halls', 'kitchens', 'baths', 'total_floor', 'n_elev', 'n_house']
    if (need.some((k) => form[k] === '' || form[k] === null)) {
      setErr('请把面积、户型、楼层等数值填写完整后再估算。')
      return
    }
    run(form)
  }

  return (
    <div ref={ref}>
      <PageHead
        title="宁波二手房房价预测"
        lede={`清洗后 ${fmtInt(meta.dataset.n)} 套挂牌房源、${meta.dataset.n_districts} 个区县；目标为挂牌总价（元），单价与计算单价两个确定性泄漏字段已剔除。`}
        aside={<span className="head-stamp">测试集 R² 最高 {Math.max(...meta.metrics.rows.map((r) => r.R2)).toFixed(4)}</span>}
      />

      <div className="work">
        <form className="form-col" onSubmit={onSubmit} noValidate data-rise>
          <h2 className="col-title">房源信息</h2>

          <div className="form-section">
            <div className="form-section-title">位置</div>
            <div className="grid-2">
              <Select label="区县" value={form.district} onChange={onDistrict}
                options={meta.districts} id="h-district" />
              <Select label="街道" value={form.street} onChange={set('street')}
                options={streets.length ? streets : ['未知']} id="h-street" />
            </div>
          </div>

          <div className="form-section">
            <div className="form-section-title">面积与户型</div>
            <NumInput label="建筑面积" unit="㎡" value={form.area} onChange={set('area')}
              min={15} max={800} step={5} id="h-area" />
            <div className="grid-4">
              <NumInput label="室" value={form.rooms} onChange={set('rooms')} min={0} max={9} step={1} id="h-rooms" />
              <NumInput label="厅" value={form.halls} onChange={set('halls')} min={0} max={4} step={1} id="h-halls" />
              <NumInput label="厨" value={form.kitchens} onChange={set('kitchens')} min={0} max={3} step={1} id="h-kitchens" />
              <NumInput label="卫" value={form.baths} onChange={set('baths')} min={0} max={7} step={1} id="h-baths" />
            </div>
          </div>

          <div className="form-section">
            <div className="form-section-title">楼层</div>
            <div className="grid-2">
              <Select label="楼层类别" value={form.floor_cat} onChange={set('floor_cat')}
                options={meta.options.floor_cat} id="h-floor" />
              <NumInput label="总层数" value={form.total_floor} onChange={set('total_floor')}
                min={1} max={60} step={1} id="h-total-floor" />
            </div>
            <div className="grid-2">
              <NumInput label="梯数" value={form.n_elev} onChange={set('n_elev')} min={1} max={10} step={1} id="h-elev" />
              <NumInput label="每层户数" value={form.n_house} onChange={set('n_house')} min={1} max={60} step={1} id="h-house" />
            </div>
          </div>

          <div className="form-section">
            <div className="form-section-title">配置</div>
            <div className="grid-2">
              <Select label="装修" value={form.decoration} onChange={set('decoration')}
                options={meta.options.decoration} id="h-dec" />
              <Select label="电梯" value={form.elevator} onChange={set('elevator')}
                options={meta.options.elevator} id="h-elevator" />
            </div>
            <div className="grid-2">
              <Select label="建筑类型" value={form.btype} onChange={set('btype')}
                options={meta.options.btype} id="h-btype" />
              <Select label="建筑结构" value={form.structure} onChange={set('structure')}
                options={meta.options.structure} id="h-struct" />
            </div>
            <div className="grid-2">
              <Select label="户型结构" value={form.layout} onChange={set('layout')}
                options={meta.options.layout} id="h-layout" />
              <Select label="朝向" value={form.face} onChange={set('face')}
                options={meta.faces} id="h-face" />
            </div>
          </div>

          <div className="form-section">
            <div className="form-section-title">预测模型</div>
            <Select label="使用模型" value={form.model_key} onChange={set('model_key')}
              options={modelOptions} id="h-model" />
          </div>

          <button type="submit" className="btn btn-primary btn-block" disabled={busy}>
            {busy ? '估算中…' : '估算这套房'}
          </button>
          <p className="form-foot">改动任一参数后点击按钮重新估算；区间为 ±1×RMSE 的经验估计，不是统计置信区间。</p>
        </form>

        <div className="result-col">
          {err && <p className="notice error" role="alert">{err}</p>}
          {!res && !err && <p className="note">模型推理中…</p>}

          {res && (
            <>
              <div className="verdict" ref={pulse} data-rise>
                <div className="result-label">预测总价 · {res.model_name}</div>
                <div className="result-big">
                  <Num value={res.pred} format={fmtWan} /><span className="big-unit">万元</span>
                </div>
                <div className="result-sub">
                  单价 <strong>{fmtInt(res.unit_price)}</strong> 元/㎡ · 测试集 R² {res.r2.toFixed(4)}
                  {' · '}MAPE {pct(res.mape, 2)} · RMSE {fmtWan(res.rmse)} 万元
                </div>

                <div className="band" role="img"
                  aria-label={`预测区间 ${fmtWan(res.band[0])} 至 ${fmtWan(res.band[1])} 万元，估计值 ${fmtWan(res.pred)} 万元`}>
                  <div className="band-track">
                    <div className="band-range"
                      style={{
                        left: `${Math.min(100, res.band[0] / res.band[1] * 100)}%`,
                        width: `${(res.band[1] - res.band[0]) / res.band[1] * 100}%`,
                      }} />
                    <div className="band-mark"
                      style={{ left: `${Math.min(100, res.pred / res.band[1] * 100)}%` }}>
                      <span className="band-mark-label">{fmtWan(res.pred)} 万</span>
                    </div>
                  </div>
                  <div className="band-ends">
                    <span>{fmtWan(res.band[0])} 万（−1 RMSE）</span>
                    <span>{fmtWan(res.band[1])} 万（+1 RMSE）</span>
                  </div>
                </div>
              </div>

              <section className="block" data-rise>
                <h2>四模型预测对比</h2>
                <p className="block-note">同一房源输入下，四个模型各自给出的总价；● 为本次采用的模型。</p>
                <div className="table-wrap">
                  <table className="data-table">
                    <thead>
                      <tr>
                        <th>模型</th>
                        <th className="num">预测总价（万元）</th>
                        <th className="num">与采用模型偏差</th>
                        <th className="num">R²</th>
                        <th className="num">RMSE（万元）</th>
                      </tr>
                    </thead>
                    <tbody>
                      {res.all.map((m) => (
                        <tr key={m.key} className={m.key === res.model_key ? 'row-active' : ''}>
                          <td>
                            {m.key === res.model_key && <span className="dot-mark" aria-label="当前采用">●</span>}
                            {m.name}
                          </td>
                          <td className="num">{fmtWan(m.pred)}</td>
                          <td className="num">{m.key === res.model_key ? '—' : `${m.diff_pct > 0 ? '+' : ''}${m.diff_pct.toFixed(1)}%`}</td>
                          <td className="num">{m.r2.toFixed(4)}</td>
                          <td className="num">{fmtWan(m.rmse)}</td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              </section>

              <section className="block" data-rise>
                <h2>同区县、面积 ±15% 的挂牌房源</h2>
                <p className="block-note">
                  共 {res.similar.count} 套可比房源（该区县挂牌 {res.similar.total_in_district} 套）
                  {res.similar.median_unit
                    ? `，挂牌单价中位数 ${fmtInt(res.similar.median_unit)} 元/㎡；模型单价较其中位数 ${res.similar.diff_pct > 0 ? '高' : '低'} ${Math.abs(res.similar.diff_pct).toFixed(1)}%。`
                    : '。'}
                </p>
                <div className="table-wrap">
                  <table className="data-table">
                    <thead>
                      <tr>
                        <th>所在街道</th>
                        <th className="num">面积（㎡）</th>
                        <th>户型</th>
                        <th>装修</th>
                        <th>楼层</th>
                        <th className="num">挂牌总价（万元）</th>
                        <th className="num">单价（元/㎡）</th>
                      </tr>
                    </thead>
                    <tbody>
                      {res.similar.rows.map((r, i) => (
                        <tr key={i}>
                          <td>{r.street}</td>
                          <td className="num">{r.area.toFixed(1)}</td>
                          <td>{r.layout}</td>
                          <td>{r.decoration}</td>
                          <td>{r.floor}</td>
                          <td className="num">{fmtWan(r.total)}</td>
                          <td className="num">{fmtInt(r.unit)}</td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
                <p className="fine-note">距离较近的可比房源越多，挂牌单价中位数越能代表该片区的真实成交氛围；这里只列前 8 条。</p>
              </section>
            </>
          )}

          <section className="block block-wide" data-rise>
            <h2>模型性能</h2>
            <p className="block-note">
              按 7:3 划分、在留出测试集上衡量的四模型指标；主模型为 {meta.best_name}。目标变量取对数后训练，指标均还原到元。
            </p>
            <Tabs tabs={PERF_TABS} active={tab} onChange={setTab} />
            {tab === 'table' && (
              <div className="table-wrap tab-panel">
                <table className="data-table">
                  <thead>
                    <tr>
                      <th>模型</th>
                      <th className="num">R²</th>
                      <th className="num">RMSE（万元）</th>
                      <th className="num">MAE（万元）</th>
                      <th className="num">MAPE</th>
                      <th className="num">误差 ≤10%</th>
                      <th className="num">残差中位数（万元）</th>
                    </tr>
                  </thead>
                  <tbody>
                    {meta.metrics.rows.map((r) => (
                      <tr key={r.model} className={r.model === meta.best_name ? 'row-active' : ''}>
                        <td>{r.model === meta.best_name && <span className="dot-mark">●</span>}{r.model}</td>
                        <td className="num">{r.R2.toFixed(4)}</td>
                        <td className="num">{fmtWan(r.RMSE)}</td>
                        <td className="num">{fmtWan(r.MAE)}</td>
                        <td className="num">{pct(r.MAPE, 2)}</td>
                        <td className="num">{pct(r.within10pct, 1)}</td>
                        <td className="num">{fmtWan(r.bias_median)}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
                <p className="fine-note">
                  泄漏对照：只用「建筑面积」时 R² 约 0.59；加入「单价」后升至 1.0000——单价即总价÷面积，属确定性泄漏，
                  因此建模时整体剔除，主模型 R² {meta.metrics.rows.find((r) => r.model === meta.best_name)?.R2.toFixed(4)} 才是脱离泄漏后的真实水平。
                </p>
              </div>
            )}
            {tab === 'perf' && (
              <div className="tab-panel">
                <FigureGallery figures={meta.figures} base="/figures/house" />
              </div>
            )}
            {tab === 'eda' && (
              <div className="tab-panel">
                <FigureGallery figures={meta.figures_eda} base="/figures/house" />
              </div>
            )}
          </section>
        </div>
      </div>
    </div>
  )
}
