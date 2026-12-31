import { useEffect, useLayoutEffect, useRef } from 'react'
import { NavLink } from 'react-router-dom'
import gsap from 'gsap'

export const reduceMotion = () =>
  typeof window !== 'undefined' && window.matchMedia('(prefers-reduced-motion: reduce)').matches

export function Mark({ size = 22 }) {
  return (
    <svg width={size} height={size} viewBox="0 0 24 24" aria-hidden="true">
      <rect x="1.5" y="1.5" width="21" height="21" rx="4" fill="#FFFFFF" stroke="#1B133C" strokeWidth="1.8" />
      <path d="M5 16.5 L9.2 11 L13 13.2 L18 6.5" fill="none" stroke="#B8651A" strokeWidth="1.9"
        strokeLinecap="round" strokeLinejoin="round" />
      <circle cx="18" cy="6.5" r="2" fill="#B8651A" />
    </svg>
  )
}

const NAV = [
  { to: '/', label: '总览', end: true },
  { to: '/house', label: '房价回归' },
  { to: '/water', label: '水质分类' },
  { to: '/postal', label: '邮编检测' },
]

export function TopBar() {
  return (
    <header className="topbar">
      <div className="topbar-inner">
        <NavLink to="/" className="brand" aria-label="机器学习三系统 · 返回总览">
          <Mark />
          <span className="brand-name">机器学习 · 三系统</span>
          <span className="brand-sub">ML SUITE</span>
        </NavLink>
        <nav className="nav" aria-label="系统导航">
          {NAV.map((n) => (
            <NavLink key={n.to} to={n.to} end={n.end}
              className={({ isActive }) => 'nav-link' + (isActive ? ' is-active' : '')}>
              {n.label}
            </NavLink>
          ))}
        </nav>
      </div>
    </header>
  )
}

export function Footer() {
  return (
    <footer className="site-foot">
      <div className="site-foot-inner">
        <span>机器学习三系统 · 三套应用</span>
        <span>独立研发 · 本机推理 · 离线可运行</span>
        <span>本机推理 · 离线可运行 · 数据均为本地文件</span>
      </div>
    </footer>
  )
}

export function PageHead({ title, lede, aside }) {
  return (
    <div className="page-head" data-rise>
      <div>
        <h1>{title}</h1>
        {lede && <p className="lede">{lede}</p>}
      </div>
      {aside && <div className="page-head-aside">{aside}</div>}
    </div>
  )
}

export function Field({ label, unit, children, hint, htmlFor }) {
  return (
    <div className="field">
      <label className="field-label" htmlFor={htmlFor}>{label}</label>
      <div className="field-control">
        {children}
        {unit && <span className="field-unit">{unit}</span>}
      </div>
      {hint && <p className="field-hint">{hint}</p>}
    </div>
  )
}

export function Select({ label, value, onChange, options, id, unit, hint }) {
  const fid = id || `sel-${label}`
  return (
    <Field label={label} htmlFor={fid} unit={unit} hint={hint}>
      <select id={fid} className="input select" value={value} onChange={(e) => onChange(e.target.value)}>
        {options.map((o) => {
          const val = typeof o === 'string' ? o : o.value
          const text = typeof o === 'string' ? o : o.label
          return <option key={val} value={val}>{text}</option>
        })}
      </select>
    </Field>
  )
}

export function NumInput({ label, value, onChange, min, max, step, unit, id, hint, disabled }) {
  const fid = id || `num-${label}`
  return (
    <Field label={label} htmlFor={fid} unit={unit} hint={hint}>
      <input id={fid} className="input" type="number" inputMode="decimal"
        value={value} min={min} max={max} step={step} disabled={disabled}
        onChange={(e) => onChange(e.target.value === '' ? '' : Number(e.target.value))} />
    </Field>
  )
}

export function Toggle({ checked, onChange, label, id }) {
  const fid = id || `tg-${label}`
  return (
    <label className="toggle" htmlFor={fid}>
      <input id={fid} type="checkbox" checked={checked} onChange={(e) => onChange(e.target.checked)} />
      <span className="toggle-track" aria-hidden="true"><span className="toggle-knob" /></span>
      <span className="toggle-label">{label}</span>
    </label>
  )
}

export function Tabs({ tabs, active, onChange }) {
  return (
    <div className="tabs" role="tablist">
      {tabs.map((t) => (
        <button key={t.key} role="tab" aria-selected={active === t.key}
          className={'tab' + (active === t.key ? ' is-active' : '')}
          onClick={() => onChange(t.key)}>
          {t.label}
        </button>
      ))}
    </div>
  )
}

export function FigureGallery({ figures, base }) {
  if (!figures || !figures.length) return <p className="note">暂无已生成的图。</p>
  return (
    <div className="gallery">
      <div className="gallery-nav" role="tablist">
        {figures.map((f) => (
          <a key={f.file} href={`${base}/${f.file}`} target="_blank" rel="noreferrer"
            className="gallery-item">
            <img src={`${base}/${f.file}`} alt={f.title} loading="lazy" />
            <span>{f.title}</span>
          </a>
        ))}
      </div>
    </div>
  )
}

export function StatStrip({ stats }) {
  return (
    <div className="stat-strip">
      {stats.map((s) => (
        <div className="stat" key={s.label}>
          <div className="stat-label">{s.label}</div>
          <div className="stat-value">
            {s.node ? s.node : s.value}
            {s.unit && <span className="stat-unit">{s.unit}</span>}
          </div>
          {s.sub && <div className="stat-sub">{s.sub}</div>}
        </div>
      ))}
    </div>
  )
}

/** 数值变化时做一次短补间（GSAP）；首屏直接落在终值，避免闪动。 */
export function Num({ value, format, className }) {
  const ref = useRef(null)
  useLayoutEffect(() => {
    const el = ref.current
    if (!el) return undefined
    const target = Number(value)
    const from = el.dataset.v === undefined ? target : Number(el.dataset.v)
    el.dataset.v = String(target)
    el.textContent = format(target)
    if (reduceMotion() || !isFinite(from) || from === target) return undefined
    const obj = { v: from }
    const tw = gsap.to(obj, {
      v: target, duration: 0.5, ease: 'power2.out',
      onUpdate: () => { el.textContent = format(obj.v) },
      onComplete: () => { el.textContent = format(target) },
    })
    return () => tw.kill()
  }, [value])
  return <span ref={ref} className={className} />
}

/** 路由切换时的入场动画：只做一次轻微上移 + 淡入，尊重 reduced-motion。 */
export function useRise(deps = []) {
  const ref = useRef(null)
  useEffect(() => {
    const root = ref.current
    if (!root) return undefined
    const els = root.querySelectorAll('[data-rise]')
    if (!els.length || reduceMotion()) return undefined
    const ctx = gsap.context(() => {
      gsap.fromTo(els, { y: 14, autoAlpha: 0 }, {
        y: 0, autoAlpha: 1, duration: 0.5, stagger: 0.055, ease: 'power2.out',
        clearProps: 'transform,opacity,visibility',
      })
    }, root)
    return () => ctx.revert()
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, deps)
  return ref
}

/** 结果块更新后的一次性反馈：轻微上移，不做循环或炫技。 */
export function usePulse(dep, key = 'pulse') {
  const ref = useRef(null)
  useEffect(() => {
    const el = ref.current
    if (!el || dep === undefined || dep === null) return undefined
    if (reduceMotion()) return undefined
    const tw = gsap.fromTo(el, { y: 10, autoAlpha: 0 }, {
      y: 0, autoAlpha: 1, duration: 0.4, ease: 'power2.out', clearProps: 'transform,opacity,visibility',
    })
    return () => tw.kill()
  }, [dep, key])
  return ref
}
