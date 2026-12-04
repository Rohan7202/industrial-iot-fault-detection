import { useState, useMemo } from 'react'
import { Card, SectionTitle, MetricBar, Badge } from '../components/ui'
import { ConfusionMatrix, MetricSelector, NoiseCurveChart } from '../components/Charts'
import { METRIC_LABELS, num, pct } from '../lib/format'

const SORTABLE = ['accuracy', 'precision', 'recall', 'f1', 'roc_auc']

export default function Models({ results, curves }) {
  const [metric, setMetric] = useState('f1')
  const [sortKey, setSortKey] = useState('f1')
  const [sortDir, setSortDir] = useState('desc')
  const [arm, setArm] = useState('matched')
  const [sigmaFilter, setSigmaFilter] = useState('all')
  const [selected, setSelected] = useState(null)

  const cells = useMemo(() => {
    let rows = (results?.cells || []).filter((c) => c.arm === arm)
    if (sigmaFilter !== 'all') rows = rows.filter((c) => c.test_sigma === Number(sigmaFilter))
    return [...rows].sort((a, b) => {
      const d = sortDir === 'desc' ? -1 : 1
      if (sortKey === 'model_label') return d * a.model_label.localeCompare(b.model_label)
      return d * (a[sortKey] - b[sortKey])
    })
  }, [results, arm, sigmaFilter, sortKey, sortDir])

  const toggleSort = (key) => {
    if (sortKey === key) setSortDir(sortDir === 'desc' ? 'asc' : 'desc')
    else {
      setSortKey(key)
      setSortDir('desc')
    }
  }

  const sigmas = arm === 'matched' ? [0, 0.1, 0.2, 0.3] : [0.1, 0.2, 0.3]

  return (
    <div className="space-y-8">
      <section>
        <SectionTitle
          eyebrow="All 42 experiments"
          title="Full results table"
          description="Every model × noise condition combination, with all five metrics and the confusion matrix. Click any row to inspect its matrix."
        />
        <Card className="overflow-hidden">
          <div className="flex flex-wrap items-center gap-3 border-b border-white/[0.07] px-5 py-4">
            <div className="flex rounded-lg border border-white/10 p-0.5">
              {[
                ['matched', 'Arm A · matched'],
                ['robustness', 'Arm B · clean-trained'],
              ].map(([key, label]) => (
                <button
                  key={key}
                  onClick={() => {
                    setArm(key)
                    setSigmaFilter('all')
                  }}
                  className={`rounded-md px-3 py-1.5 text-xs font-semibold transition-colors ${
                    arm === key ? 'bg-accent-500 text-ink-950' : 'text-slate-400 hover:text-slate-200'
                  }`}
                >
                  {label}
                </button>
              ))}
            </div>
            <select
              value={sigmaFilter}
              onChange={(e) => setSigmaFilter(e.target.value)}
              className="rounded-lg border border-white/10 bg-ink-850 px-3 py-1.5 text-xs text-slate-300"
            >
              <option value="all">All noise levels</option>
              {sigmas.map((s) => (
                <option key={s} value={s}>
                  {s === 0 ? 'Clean (σ=0)' : `σ=${s}`}
                </option>
              ))}
            </select>
            <span className="ml-auto text-xs text-slate-500">{cells.length} rows</span>
          </div>
          <div className="overflow-x-auto">
            <table className="table-base">
              <thead>
                <tr>
                  <th
                    className="cursor-pointer select-none"
                    onClick={() => toggleSort('model_label')}
                  >
                    Model {sortKey === 'model_label' && (sortDir === 'desc' ? '↓' : '↑')}
                  </th>
                  <th>Family</th>
                  <th>Train σ</th>
                  <th>Test σ</th>
                  {SORTABLE.map((k) => (
                    <th
                      key={k}
                      className="cursor-pointer select-none"
                      onClick={() => toggleSort(k)}
                    >
                      {METRIC_LABELS[k]} {sortKey === k && (sortDir === 'desc' ? '↓' : '↑')}
                    </th>
                  ))}
                  <th>Fit (s)</th>
                </tr>
              </thead>
              <tbody>
                {cells.map((c, i) => (
                  <tr
                    key={`${c.model}-${c.test_sigma}-${i}`}
                    onClick={() => setSelected(selected === c ? null : c)}
                    className={
                      selected === c ? 'bg-accent-500/[0.08] cursor-pointer' : 'cursor-pointer'
                    }
                  >
                    <td className="font-medium text-white">{c.model_label}</td>
                    <td className="text-xs text-slate-500">{c.family}</td>
                    <td className="font-mono text-xs">{c.train_sigma}</td>
                    <td className="font-mono text-xs">
                      {c.test_sigma === 0 ? 'clean' : c.test_sigma}
                    </td>
                    {SORTABLE.map((k) => (
                      <td key={k}>
                        <MetricBar value={c[k]} />
                      </td>
                    ))}
                    <td className="font-mono text-xs text-slate-500">{c.fit_seconds}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </Card>
      </section>

      {selected && (
        <section>
          <SectionTitle
            eyebrow="Confusion matrix"
            title={`${selected.model_label} · ${selected.arm === 'matched' ? 'train σ=' + selected.train_sigma : 'clean-trained'} · test σ=${selected.test_sigma}`}
            description={`n = ${selected.n_test} test rows. Positive class is Faulty. FN (bottom-left) is the dangerous cell — a fault the system called Normal.`}
            right={
              <button onClick={() => setSelected(null)} className="btn-ghost">
                Close
              </button>
            }
          />
          <Card className="card-pad">
            <div className="flex flex-wrap items-start gap-10">
              <ConfusionMatrix matrix={selected.confusion_matrix.matrix} />
              <div className="grid grid-cols-2 gap-x-8 gap-y-3 text-sm">
                {[
                  ['Accuracy', selected.accuracy],
                  ['Precision (Faulty)', selected.precision],
                  ['Recall (Faulty)', selected.recall],
                  ['F1 (Faulty)', selected.f1],
                  ['F1 (macro)', selected.f1_macro],
                  ['ROC-AUC', selected.roc_auc],
                ].map(([label, v]) => (
                  <div key={label} className="flex items-center justify-between gap-6">
                    <span className="text-xs text-slate-500">{label}</span>
                    <span className="font-mono text-sm tabular-nums text-white">{num(v, 4)}</span>
                  </div>
                ))}
                <div className="col-span-2 mt-2 flex gap-2">
                  <Badge tone="ok">TN {selected.confusion_matrix.tn}</Badge>
                  <Badge tone="danger">FP {selected.confusion_matrix.fp}</Badge>
                  <Badge tone="danger">FN {selected.confusion_matrix.fn}</Badge>
                  <Badge tone="ok">TP {selected.confusion_matrix.tp}</Badge>
                </div>
              </div>
            </div>
          </Card>
        </section>
      )}

      <section>
        <SectionTitle
          eyebrow="Per-model detail"
          title="Individual noise-response curves"
          right={<MetricSelector metrics={curves?.metrics || []} value={metric} onChange={setMetric} />}
        />
        <div className="grid gap-4 lg:grid-cols-2">
          {(curves?.matched || []).map((s) => {
            const last = s.metrics[s.metrics.length - 1]
            const first = s.metrics[0]
            const drop = first && last ? first[metric] - last[metric] : null
            return (
              <Card key={s.model} className="card-pad">
                <div className="mb-2 flex items-baseline justify-between">
                  <p className="text-sm font-semibold text-white">{s.model_label}</p>
                  <p className="font-mono text-xs text-slate-500">
                    Δ {drop >= 0 ? '−' : '+'}
                    {Math.abs(drop * 100).toFixed(1)} pts
                  </p>
                </div>
                <div className="h-[200px]">
                  <NoiseCurveChart series={[s]} metric={metric} />
                </div>
              </Card>
            )
          })}
        </div>
      </section>
    </div>
  )
}
