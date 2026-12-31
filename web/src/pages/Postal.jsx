import { useEffect, useMemo, useRef, useState } from 'react'
import { fmtInt, getJSON, pct, postForm } from '../api.js'
import { PageHead, StatStrip, Tabs, Toggle, FigureGallery, usePulse, useRise } from '../ui.jsx'

const SUB_TABS = [
  { key: 'detect', label: '识别' },
  { key: 'history', label: '检测历史' },
  { key: 'perf', label: '模型性能' },
]

export default function Postal() {
  const [meta, setMeta] = useState(null)
  const [tab, setTab] = useState('detect')
  const [thr, setThr] = useState(0.30)
  const [keep, setKeep] = useState(true)
  const [busy, setBusy] = useState(false)
  const [err, setErr] = useState('')
  const [res, setRes] = useState(null)
  const [preview, setPreview] = useState('')
  const [dragging, setDragging] = useState(false)
  const [camOn, setCamOn] = useState(false)
  const [camErr, setCamErr] = useState('')
  const fileRef = useRef(null)
  const objectUrl = useRef('')
  const videoRef = useRef(null)
  const streamRef = useRef(null)
  const ref = useRise()
  const pulse = usePulse(res ? res.annotated.slice(-40) : null)

  // 历史记录
  const [kwInput, setKwInput] = useState('')
  const [kw, setKw] = useState('')
  const [province, setProvince] = useState('')
  const [hist, setHist] = useState(null)
  const [histBusy, setHistBusy] = useState(false)
  const [histErr, setHistErr] = useState('')
  const [histTick, setHistTick] = useState(0)

  useEffect(() => {
    let alive = true
    getJSON('/api/postal/meta').then((m) => { if (alive) setMeta(m) }).catch((e) => alive && setErr(e.message))
    return () => { alive = false }
  }, [])

  useEffect(() => () => { if (objectUrl.current) URL.revokeObjectURL(objectUrl.current) }, [])

  // 关键字输入 250ms 防抖
  useEffect(() => {
    const t = setTimeout(() => setKw(kwInput.trim()), 250)
    return () => clearTimeout(t)
  }, [kwInput])

  useEffect(() => {
    if (tab !== 'history') return undefined
    let alive = true
    setHistBusy(true)
    getJSON(`/api/postal/history?kw=${encodeURIComponent(kw)}&province=${encodeURIComponent(province)}`)
      .then((d) => { if (alive) { setHist(d); setHistErr('') } })
      .catch((e) => { if (alive) setHistErr(e.message) })
      .finally(() => { if (alive) setHistBusy(false) })
    return () => { alive = false }
  }, [tab, kw, province, histTick])

  // 摄像头：按需开启，关闭或卸载时释放轨道
  useEffect(() => {
    if (!camOn) return undefined
    let cancelled = false
    setCamErr('')
    ;(async () => {
      try {
        if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
          throw new Error('当前浏览器不支持摄像头调用')
        }
        const stream = await navigator.mediaDevices.getUserMedia({
          video: { facingMode: 'environment', width: { ideal: 1280 }, height: { ideal: 960 } },
          audio: false,
        })
        if (cancelled) { stream.getTracks().forEach((t) => t.stop()); return }
        streamRef.current = stream
        if (videoRef.current) {
          videoRef.current.srcObject = stream
          await videoRef.current.play().catch(() => {})
        }
      } catch (e) {
        if (!cancelled) setCamErr(`无法打开摄像头：${e.message || e.name || '未知错误'}。请检查浏览器地址栏的摄像头授权，或改用上传照片。`)
      }
    })()
    return () => {
      cancelled = true
      if (streamRef.current) {
        streamRef.current.getTracks().forEach((t) => t.stop())
        streamRef.current = null
      }
    }
  }, [camOn])

  async function runDetect(file) {
    if (!file) return
    if (file.type && !file.type.startsWith('image/')) {
      setErr('请选择图像文件（jpg / png）。')
      return
    }
    setErr(''); setBusy(true)
    if (objectUrl.current) URL.revokeObjectURL(objectUrl.current)
    const url = URL.createObjectURL(file)
    objectUrl.current = url
    setPreview(url)
    const fd = new FormData()
    fd.append('file', file, file.name || 'envelope.jpg')
    fd.append('thr', String(thr))
    fd.append('keep', String(keep))
    try {
      const r = await postForm('/api/postal/detect', fd)
      setRes(r)
      setHistTick((t) => t + 1)
    } catch (e) {
      setErr(e.message)
    } finally {
      setBusy(false)
    }
  }

  function onPick(e) {
    const f = e.target.files && e.target.files[0]
    e.target.value = ''
    runDetect(f)
  }

  function onDrop(e) {
    e.preventDefault(); setDragging(false)
    const f = e.dataTransfer && e.dataTransfer.files && e.dataTransfer.files[0]
    runDetect(f)
  }

  function capture() {
    const v = videoRef.current
    if (!v || !v.videoWidth) { setCamErr('摄像头画面尚未就绪，请稍候再拍。'); return }
    const canvas = document.createElement('canvas')
    canvas.width = v.videoWidth
    canvas.height = v.videoHeight
    canvas.getContext('2d').drawImage(v, 0, 0, canvas.width, canvas.height)
    canvas.toBlob((blob) => {
      if (!blob) { setCamErr('拍照失败，请重试。'); return }
      const f = new File([blob], 'camera_envelope.jpg', { type: 'image/jpeg' })
      setCamOn(false)
      runDetect(f)
    }, 'image/jpeg', 0.92)
  }

  const figs = useMemo(() => {
    if (!meta) return []
    return [...(meta.figures_data || []), ...(meta.figures || [])]
  }, [meta])

  const gradeBar = hist && hist.stats ? hist.stats : null

  return (
    <div ref={ref}>
      <PageHead
        title="邮政编码自动识别"
        lede="上传信封照片或调用摄像头，自研检测器定位并逐位识别 6 个邮政编码字符，按前缀折算省级行政区，检测记录写入 SQLite 可随时回溯。"
        aside={<span className="head-stamp">mAP@0.5 {meta ? meta.mAP50.toFixed(4) : '—'} · 参数量 {meta ? fmtInt(meta.params) : '—'}</span>}
      />

      <div className="sub-tabs-wrap" data-rise>
        <Tabs tabs={SUB_TABS} active={tab} onChange={setTab} />
      </div>

      {tab === 'detect' && (
        <div className="work" data-rise>
          <div className="form-col">
            <h2 className="col-title">信封照片</h2>

            <label
              className={'dropzone' + (dragging ? ' is-drag' : '')}
              onDragOver={(e) => { e.preventDefault(); setDragging(true) }}
              onDragLeave={() => setDragging(false)}
              onDrop={onDrop}
            >
              <input ref={fileRef} type="file" accept="image/png,image/jpeg" onChange={onPick} className="sr-only" />
              <span className="dz-title">拖入照片，或点击选择</span>
              <span className="dz-sub">支持 jpg / png；合成信封测试图在 data/test/images/</span>
            </label>

            <div className="cam-row">
              <button type="button" className="btn btn-secondary" onClick={() => setCamOn((v) => !v)}>
                {camOn ? '关闭摄像头' : '调用摄像头拍照'}
              </button>
              <span className="cam-hint">画面仅在本机浏览器内处理，不上传</span>
            </div>

            {camOn && (
              <div className="cam-box">
                <video ref={videoRef} playsInline muted className="cam-video" />
                <div className="cam-actions">
                  <button type="button" className="btn btn-primary" onClick={capture}>拍照并识别</button>
                  <button type="button" className="btn btn-ghost" onClick={() => setCamOn(false)}>取消</button>
                </div>
                <p className="fine-note">让 6 个邮编框占画面宽度一半以上，光线均匀、信封平展，识别更稳。</p>
              </div>
            )}
            {camErr && <p className="notice warn" role="alert">{camErr}</p>}

            <div className="form-section">
              <div className="form-section-title">识别参数</div>
              <div className="field">
                <label className="field-label" htmlFor="p-thr">字符置信度阈值 <span className="label-val">{thr.toFixed(2)}</span></label>
                <input id="p-thr" className="range" type="range" min="0.15" max="0.90" step="0.05"
                  value={thr} onChange={(e) => setThr(Number(e.target.value))} />
                <p className="field-hint">默认 0.30。漏检时下调，误检或重复时上调。</p>
              </div>
              <Toggle checked={keep} onChange={setKeep} label="识别出完整 6 位后自动写入检测历史" id="p-keep" />
            </div>

            {preview && (
              <div className="preview-thumb">
                <div className="form-section-title">待识别照片</div>
                <img src={preview} alt="待识别的信封照片预览" />
              </div>
            )}
          </div>

          <div className="result-col">
            {err && <p className="notice error" role="alert">{err}</p>}

            {busy && <p className="note">模型识别中…首次推理需要加载检测器，约 3–5 秒。</p>}

            {!busy && !res && !err && (
              <div className="empty-state">
                <div className="digit-tiles" aria-hidden="true">
                  {[0, 1, 2, 3, 4, 5].map((i) => <span key={i} className="digit-tile is-ghost">—</span>)}
                </div>
                <p className="empty-title">还没有识别结果</p>
                <p className="empty-text">
                  选择左侧的信封照片，或打开摄像头拍一张；识别结果会在这里给出六位邮编、逐位置信度与所属省份。
                </p>
              </div>
            )}

            {res && !busy && (
              <div ref={pulse}>
                <div className="postal-result-grid">
                  <figure className="annotated">
                    <img src={res.annotated} alt={`检测结果：识别邮编 ${res.code || '未识别'}`} />
                    <figcaption>检测框与数字（推理输入 320×240，放大 2 倍显示）</figcaption>
                  </figure>
                  <div>
                    <div className="result-label">识别邮编</div>
                    <div className="digit-tiles">
                      {res.digits.map((d, i) => (
                        <span className="digit-tile" key={i}>
                          <b>{d.digit}</b>
                          <i>{(d.score * 100).toFixed(0)}%</i>
                        </span>
                      ))}
                      {res.n_digits < 6 && Array.from({ length: 6 - res.n_digits }).map((_, i) => (
                        <span className="digit-tile is-ghost" key={`g${i}`}>—</span>
                      ))}
                    </div>
                    <dl className="kv">
                      <div><dt>所属省份</dt><dd>{res.province || '—'}</dd></div>
                      <div><dt>邮区中心</dt><dd>{res.city || '—'}</dd></div>
                      <div><dt>平均置信度</dt><dd>{pct(res.confidence, 1)}</dd></div>
                      <div><dt>检测字符数</dt><dd>{res.n_digits} / 6</dd></div>
                    </dl>
                    {res.saved_id && (
                      <p className="notice ok"><span className="tick">✓</span> 已写入检测历史，记录号 {res.saved_id}。</p>
                    )}
                    {!res.saved_id && res.n_digits === 6 && !keep && (
                      <p className="notice">识别成功；未开启自动入库，本次结果不写入历史。</p>
                    )}
                    {res.n_digits !== 6 && (
                      <p className="notice warn">
                        检测到 {res.n_digits} 个字符（应为 6 个），本次未入库。可下调阈值后重新上传。
                      </p>
                    )}
                  </div>
                </div>
                <p className="fine-note">
                  邮编前两位对应省级行政区、前三位对应邮区中心局；查不到的编码段会显示为「未知」
                </p>
              </div>
            )}
          </div>
        </div>
      )}

      {tab === 'history' && (
        <div className="history-wrap" data-rise>
          <StatStrip stats={[
            { label: '累计识别次数', value: gradeBar ? fmtInt(gradeBar.total) : '—', unit: '次' },
            { label: '平均置信度', value: gradeBar ? pct(gradeBar.avg_conf, 1) : '—' },
            { label: '最常出现省份', value: gradeBar && gradeBar.by_province.length ? gradeBar.by_province[0][0] : '—', sub: gradeBar && gradeBar.by_province.length ? `${gradeBar.by_province[0][1]} 条` : '暂无记录' },
          ]} />

          <div className="filter-row">
            <div className="field">
              <label className="field-label" htmlFor="h-kw">按邮编筛选</label>
              <input id="h-kw" className="input" type="text" inputMode="numeric" placeholder="如 315"
                value={kwInput} onChange={(e) => setKwInput(e.target.value.replace(/[^\d]/g, '').slice(0, 6))} />
            </div>
            <div className="field">
              <label className="field-label" htmlFor="h-prov">按省份筛选</label>
              <select id="h-prov" className="input select" value={province}
                onChange={(e) => setProvince(e.target.value)}>
                <option value="">全部</option>
                {(gradeBar?.by_province || []).map(([p]) => <option key={p} value={p}>{p}</option>)}
              </select>
            </div>
            <button type="button" className="btn btn-ghost" onClick={() => setHistTick((t) => t + 1)}>刷新</button>
          </div>

          {histErr && <p className="notice error" role="alert">{histErr}</p>}
          {histBusy && !hist && <p className="note">读取历史记录…</p>}
          {hist && hist.rows.length === 0 && (
            <div className="empty-state is-wide">
              <p className="empty-title">没有匹配的检测记录</p>
              <p className="empty-text">先在「识别」页上传信封照片，识别出完整 6 位邮编后会自动写入这里；也可以放宽上面的筛选条件。</p>
            </div>
          )}
          {hist && hist.rows.length > 0 && (
            <>
              <p className="count-line">共 {hist.rows.length} 条（最多显示 200 条）</p>
              <div className="table-wrap">
                <table className="data-table">
                  <thead>
                    <tr>
                      <th>记录号</th>
                      <th>时间</th>
                      <th>邮编</th>
                      <th>省份</th>
                      <th>邮区中心</th>
                      <th className="num">平均置信度</th>
                      <th className="num">字符数</th>
                    </tr>
                  </thead>
                  <tbody>
                    {hist.rows.map((r) => (
                      <tr key={r.id}>
                        <td className="num-col">{r.id}</td>
                        <td>{r.created_at}</td>
                        <td className="code-cell">{r.code}</td>
                        <td>{r.province}</td>
                        <td>{r.city || '—'}</td>
                        <td className="num">{pct(r.confidence, 1)}</td>
                        <td className="num">{r.n_digits}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </>
          )}
        </div>
      )}

      {tab === 'perf' && meta && (
        <div className="perf-wrap" data-rise>
          <StatStrip stats={[
            { label: '整串邮编准确率（测试集）', value: pct(meta.test.string_accuracy, 2), sub: `验证集 ${pct(meta.val.string_accuracy, 2)}` },
            { label: '检测 F1 @IoU 0.5', value: meta.test.det_f1.toFixed(4), sub: `精确率 ${meta.test.det_precision.toFixed(4)} · 召回率 ${meta.test.det_recall.toFixed(4)}` },
            { label: '字符级平均准确率', value: pct(meta.test.position_accuracy.reduce((a, b) => a + b, 0) / meta.test.position_accuracy.length, 2), sub: '从左到右 6 位平均' },
            { label: '模型参数量', value: fmtInt(meta.params), unit: '个', sub: 'ShadowNet-YOLO v3' },
          ]} />

          <section className="block">
            <h2>测试集指标</h2>
            <p className="block-note">
              最终权重在 700 张干净字形测试集上的成绩；检测指标以预测框与真值框 IoU ≥ 0.5 且数字类别一致记为命中。
              mAP@0.5 = {meta.mAP50.toFixed(4)}。
            </p>
            <div className="table-wrap">
              <table className="data-table">
                <thead>
                  <tr>
                    <th>指标</th>
                    <th className="num">验证集（700 张）</th>
                    <th className="num">测试集（700 张）</th>
                  </tr>
                </thead>
                <tbody>
                  {[
                    ['整串邮编准确率', pct(meta.val.string_accuracy, 2), pct(meta.test.string_accuracy, 2)],
                    ['检测精确率', pct(meta.val.det_precision, 2), pct(meta.test.det_precision, 2)],
                    ['检测召回率', pct(meta.val.det_recall, 2), pct(meta.test.det_recall, 2)],
                    ['检测 F1', pct(meta.val.det_f1, 2), pct(meta.test.det_f1, 2)],
                    ['逐位准确率（6 位）',
                      meta.val.position_accuracy.map((x) => (x * 100).toFixed(1)).join(' / '),
                      meta.test.position_accuracy.map((x) => (x * 100).toFixed(1)).join(' / ')],
                  ].map(([k, a, b]) => (
                    <tr key={k}><td>{k}</td><td className="num">{a}</td><td className="num">{b}</td></tr>
                  ))}
                </tbody>
              </table>
            </div>
            {meta.test_old && (
              <p className="fine-note">
                分布说明：同一权重在旧版混合 8×8 手写字形测试集（700 张）上的整串准确率为 {pct(meta.test_old.string_accuracy, 2)}。
                两套测试集字形分布不同，不能直接比较；干净字形集代表印刷体风格，旧集代表块状手写风格。
              </p>
            )}
          </section>

          <section className="block">
            <h2>图版</h2>
            <FigureGallery figures={figs} base="/figures/postal" />
          </section>
        </div>
      )}
    </div>
  )
}
