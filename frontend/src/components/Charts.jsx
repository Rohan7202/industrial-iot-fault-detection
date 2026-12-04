import { useMemo, useState } from 'react'
import {
  CartesianGrid,
  Legend,
  Line,
  LineChart,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
  BarChart,
  Bar,
  Cell,
} from 'recharts'
import { MODEL_COLORS, METRIC_LABELS, sigmaLabel } from '../lib/format'

const AXIS = { stroke: '#475569', fontSize: 11 }
const GRID = '#1e293b'

/**
 * Pivots the API's per-model series into Recharts rows:
 *   { sigma, sigma_label, logistic_regression: 0.97, ... }
 */
export function usePivot(series, metric) {
  return useMemo(() => {
    if (!series?.length) return []
    const bySigma = new Map()
    for (const s of series) {
      for (const point of s.metrics) {
        if (!bySigma.has(point.sigma)) {
          bySigma.set(point.sigma, {
            sigma: point.sigma,
            sigma_label: sigmaLabel(point.sigma),
          })
        }
        bySigma.get(point.sigma)[s.model] = point[metric]
      }
    }
    return [...bySigma.values()].sort((a, b) => a.sigma - b.sigma)
  }, [series, metric])
}

export function MetricSelector({ value, onChange, metrics }) {
  return (
    <div className="flex flex-wrap gap-1.5">
      {metrics.map((m) => (
        <button
          key={m}
          onClick={() => onChange(m)}
          className={`rounded-md px-2.5 py-1 text-xs font-semibold transition-colors ${
            value === m
              ? 'bg-accent-500 text-ink-950'
              : 'border border-white/10 bg-white/[0.03] text-slate-400 hover:bg-white/[0.07]'
          }`}
        >
          {METRIC_LABELS[m] || m}
        </button>
      ))}
    </div>
  )
}

export function NoiseCurveChart({ series, metric, showZero = true }) {
  const data = usePivot(series, metric)
  const models = (series || []).map((s) => ({ key: s.model, label: s.model_label }))
  return (
    <div className="h-[340px] w-full">
      <ResponsiveContainer width="100%" height="100%">
        <LineChart data={data} margin={{ top: 8, right: 16, bottom: 8, left: -8 }}>
          <CartesianGrid stroke={GRID} strokeDasharray="3 3" vertical={false} />
          <XAxis dataKey="sigma_label" tick={AXIS} tickLine={false} axisLine={{ stroke: GRID }} />
          <YAxis
            tick={AXIS}
            tickLine={false}
            axisLine={false}
            domain={[0, 1]}
            tickFormatter={(v) => v.toFixed(2)}
          />
          <Tooltip
            formatter={(v, key) => [
              typeof v === 'number' ? v.toFixed(4) : v,
              models.find((m) => m.key === key)?.label || key,
            ]}
            labelStyle={{ color: '#e2e8f0' }}
          />
          <Legend
            wrapperStyle={{ fontSize: 11, paddingTop: 8 }}
            formatter={(key) => (
              <span className="text-slate-400">
                {models.find((m) => m.key === key)?.label || key}
              </span>
            )}
          />
          {models.map((m) => (
            <Line
              key={m.key}
              type="monotone"
              dataKey={m.key}
              stroke={MODEL_COLORS[m.key]}
              strokeWidth={2}
              dot={{ r: 3, strokeWidth: 0, fill: MODEL_COLORS[m.key] }}
              activeDot={{ r: 5 }}
              connectNulls
              isAnimationActive={false}
            />
          ))}
        </LineChart>
      </ResponsiveContainer>
    </div>
  )
}

export function ConfusionMatrix({ matrix, labels = ['Normal', 'Faulty'] }) {
  const flat = matrix.flat()
  const max = Math.max(...flat, 1)
  return (
    <div className="inline-block">
      <div className="grid grid-cols-[auto_1fr_1fr] gap-1 text-[11px]">
        <div />
        <div className="px-2 py-1 text-center font-semibold uppercase tracking-wide text-slate-500">
          Pred {labels[0]}
        </div>
        <div className="px-2 py-1 text-center font-semibold uppercase tracking-wide text-slate-500">
          Pred {labels[1]}
        </div>
        {matrix.map((row, i) => (
          <div key={i} className="contents">
            <div className="flex items-center justify-end pr-2 font-semibold uppercase tracking-wide text-slate-500">
              Act {labels[i]}
            </div>
            {row.map((cell, j) => {
              const correct = i === j
              const intensity = 0.12 + 0.68 * (cell / max)
              return (
                <div
                  key={j}
                  className="flex h-16 min-w-[76px] flex-col items-center justify-center rounded-md border"
                  style={{
                    backgroundColor: correct
                      ? `rgba(34,197,94,${intensity})`
                      : `rgba(244,63,94,${intensity})`,
                    borderColor: correct ? 'rgba(34,197,94,0.4)' : 'rgba(244,63,94,0.4)',
                  }}
                >
                  <span className="font-mono text-lg font-semibold tabular-nums text-white">
                    {cell}
                  </span>
                  <span className="text-[10px] uppercase tracking-wide text-white/60">
                    {correct ? 'correct' : 'error'}
                  </span>
                </div>
              )
            })}
          </div>
        ))}
      </div>
    </div>
  )
}

export function ModelComparisonBar({ rows, metric = 'f1' }) {
  const data = useMemo(
    () =>
      (rows || [])
        .map((r) => ({ name: r.model_label || r.model, value: r[metric], key: r.model }))
        .sort((a, b) => b.value - a.value),
    [rows, metric],
  )
  return (
    <div className="h-[300px] w-full">
      <ResponsiveContainer width="100%" height="100%">
        <BarChart data={data} layout="vertical" margin={{ top: 4, right: 40, bottom: 4, left: 8 }}>
          <CartesianGrid stroke={GRID} strokeDasharray="3 3" horizontal={false} />
          <XAxis type="number" domain={[0, 1]} tick={AXIS} tickFormatter={(v) => v.toFixed(2)} />
          <YAxis
            type="category"
            dataKey="name"
            width={150}
            tick={{ ...AXIS, fontSize: 10 }}
            tickLine={false}
            axisLine={false}
          />
          <Tooltip formatter={(v) => [v.toFixed(4), METRIC_LABELS[metric]]} />
          <Bar dataKey="value" radius={[0, 4, 4, 0]} isAnimationActive={false}>
            {data.map((d) => (
              <Cell key={d.key} fill={MODEL_COLORS[d.key] || '#38bdf8'} />
            ))}
          </Bar>
        </BarChart>
      </ResponsiveContainer>
    </div>
  )
}

export function ProbabilityBars({ probabilities }) {
  return (
    <div className="space-y-2">
      {probabilities.map((p) => {
        const faulty = p.label === 'Faulty'
        return (
          <div key={p.label}>
            <div className="mb-1 flex items-center justify-between text-xs">
              <span className="font-semibold text-slate-300">{p.label}</span>
              <span className="font-mono tabular-nums text-slate-400">
                {(p.value * 100).toFixed(2)}%
              </span>
            </div>
            <div className="h-2 overflow-hidden rounded-full bg-white/10">
              <div
                className={`h-full rounded-full ${faulty ? 'bg-danger' : 'bg-ok'}`}
                style={{ width: `${Math.max(p.value * 100, 0.5)}%` }}
              />
            </div>
          </div>
        )
      })}
    </div>
  )
}
