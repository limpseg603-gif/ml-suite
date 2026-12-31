import { useEffect, useState } from 'react'
import { Link } from 'react-router-dom'
import { getJSON, pct } from '../api.js'
import { useRise } from '../ui.jsx'

// 页面主句与各系统的短问题固定写在文案里；大数字从后端真实指标读取，避免手抄漂移。
const LEDGER = [
  ['01', '房价回归', '宁波二手房'],
  ['02', '水质分类', '全国地表水'],
  ['03', '邮编检测', '手写信封'],
]

export default function Home() {
  const [facts, setFacts] = useState(null)
  const ref = useRise()

  useEffect(() => {
    let alive = true
    Promise.all([
      getJSON('/api/house/meta'),
      getJSON('/api/water/meta'),
      getJSON('/api/postal/meta'),
    ]).then(([h, w, p]) => {
      if (!alive) return
      const hBest = (h.metrics.rows.find((r) => r.model === h.metrics.best_model) || h.metrics.rows[0])
      const wBest = (w.metrics.rows.find((r) => r.model === w.best_name) || w.metrics.rows[0])
      const wRule = w.metrics.rule_baseline
      setFacts({
        house: {
          n: h.dataset.n, r2: hBest.R2, name: hBest.model,
        },
        water: {
          n: w.dataset.n, acc: wBest.accuracy, name: wBest.model,
          rule: wRule.accuracy,
        },
        postal: {
          acc: p.test.string_accuracy, old: p.test_old ? p.test_old.string_accuracy : null,
          map: p.mAP50, n: p.test.n,
        },
      })
    }).catch(() => {})
    return () => { alive = false }
  }, [])

  return (
    <div ref={ref}>
      <section className="home-hero">
        <div>
          <h1 data-rise>机器学习三系统</h1>
          <p className="home-lede" data-rise>
            三个任务，三套能动手的系统：二手房房价回归、地表水水质分类、信封邮政编码检测。
            每套都在本机完成推理，模型、测试集指标与图表随工程文件一起保存，断网也能演示。
          </p>
        </div>
        <div className="ledger" data-rise aria-label="三套系统概览">
          <div className="ledger-title">三套系统</div>
          <dl>
            {LEDGER.map(([no, name, score]) => (
              <div className="ledger-row" key={no}>
                <dt><span className="ledger-no">{no}</span>{name}</dt>
                <dd>{score}</dd>
              </div>
            ))}
          </dl>
        </div>
      </section>

      <section className="tasks" aria-labelledby="tasks-title">
        <h2 id="tasks-title" className="section-title" data-rise>三套系统</h2>
        <p className="section-note" data-rise>
          三套系统共用同一个本机进程：数据清洗、四模型对比、指标图表和交互界面都在这里。
        </p>

        <div className="task-list">
          <Link to="/house" className="task-row" data-rise>
            <div>
              <h3>宁波二手房房价预测</h3>
              <p className="task-q">这套房子值多少？输入区县、面积、户型、楼层与装修，四个回归模型同屏给出总价和每平米单价。</p>
            </div>
            <div className="task-metric">
              <div className="metric-value">{facts ? facts.house.r2.toFixed(4) : '—'}</div>
              <div className="metric-label">测试集 R² · {facts ? facts.house.name : '集成模型'}</div>
              <div className="metric-sub">{facts ? `清洗后 ${facts.house.n.toLocaleString('zh-CN')} 套挂牌房源` : '读取指标中…'}</div>
            </div>
            <div className="task-go">进入系统 <span aria-hidden="true">≫</span></div>
          </Link>

          <Link to="/water" className="task-row" data-rise>
            <div>
              <h3>全国地表水水质分类</h3>
              <p className="task-q">这个断面属于几类水？九项监测指标输入后，四个模型与 GB 3838 单因子评价并列对照，并指出首要超标指标。</p>
            </div>
            <div className="task-metric">
              <div className="metric-value">{facts ? pct(facts.water.acc, 2) : '—'}</div>
              <div className="metric-label">测试集准确率 · {facts ? facts.water.name : '集成模型'}</div>
              <div className="metric-sub">{facts ? `${facts.water.n.toLocaleString('zh-CN')} 条记录 · 规则基线 ${pct(facts.water.rule, 2)}` : '读取指标中…'}</div>
            </div>
            <div className="task-go">进入系统 <span aria-hidden="true">≫</span></div>
          </Link>

          <Link to="/postal" className="task-row" data-rise>
            <div>
              <h3>信封邮政编码识别</h3>
              <p className="task-q">信封上那六位数字是什么？自研检测器逐位定位识别，按前缀折算省级行政区，并把每次检测写入历史库。</p>
            </div>
            <div className="task-metric">
              <div className="metric-value">{facts ? pct(facts.postal.acc, 2) : '—'}</div>
              <div className="metric-label">测试集整串准确率（{facts ? facts.postal.n : 700} 张）</div>
              <div className="metric-sub">
                {facts
                  ? `旧手写分布 ${pct(facts.postal.old, 2)} · mAP@0.5 ${facts.postal.map.toFixed(4)}`
                  : '读取指标中…'}
              </div>
            </div>
            <div className="task-go">进入系统 <span aria-hidden="true">≫</span></div>
          </Link>
        </div>
      </section>
    </div>
  )
}
