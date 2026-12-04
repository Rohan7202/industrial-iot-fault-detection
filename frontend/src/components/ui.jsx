import { pct } from '../lib/format'

export function Card({ children, className = '' }) {
  return <div className={`card ${className}`}>{children}</div>
}

export function SectionTitle({ eyebrow, title, description, right }) {
  return (
    <div className="mb-4 flex flex-wrap items-end justify-between gap-3">
      <div>
        {eyebrow && <p className="label mb-1">{eyebrow}</p>}
        <h2 className="text-lg font-semibold tracking-tight text-white">{title}</h2>
        {description && (
          <p className="mt-1 max-w-3xl text-sm leading-relaxed text-slate-400">{description}</p>
        )}
      </div>
      {right}
    </div>
  )
}

export function Stat({ label, value, hint, tone = 'default' }) {
  const toneClass = {
    default: 'text-white',
    ok: 'text-ok',
    warn: 'text-warn',
    danger: 'text-danger',
    accent: 'text-accent-400',
  }[tone]
  return (
    <div className="card card-pad">
      <p className="label">{label}</p>
      <p className={`mt-2 font-mono text-2xl font-semibold tabular-nums ${toneClass}`}>{value}</p>
      {hint && <p className="mt-1 text-xs text-slate-500">{hint}</p>}
    </div>
  )
}

export function Badge({ children, tone = 'default' }) {
  const tones = {
    default: 'border-white/10 bg-white/[0.04] text-slate-300',
    accent: 'border-accent-500/30 bg-accent-500/10 text-accent-400',
    ok: 'border-ok/30 bg-ok/10 text-ok',
    warn: 'border-warn/30 bg-warn/10 text-warn',
    danger: 'border-danger/30 bg-danger/10 text-danger',
  }
  return <span className={`pill ${tones[tone]}`}>{children}</span>
}

export function Spinner({ label = 'Loading…' }) {
  return (
    <div className="flex items-center gap-3 py-10 text-sm text-slate-400">
      <span className="h-4 w-4 animate-spin rounded-full border-2 border-accent-500/30 border-t-accent-400" />
      {label}
    </div>
  )
}

export function ErrorState({ error, onRetry }) {
  return (
    <div className="card card-pad border-danger/30 bg-danger/[0.06]">
      <p className="text-sm font-semibold text-danger">Request failed</p>
      <p className="mt-1 text-sm text-slate-300">{error?.message || String(error)}</p>
      {error?.detail && typeof error.detail === 'string' && (
        <p className="mt-1 font-mono text-xs text-slate-500">{error.detail}</p>
      )}
      {onRetry && (
        <button onClick={onRetry} className="btn-ghost mt-4">
          Retry
        </button>
      )}
    </div>
  )
}

export function EmptyState({ title, children, action }) {
  return (
    <div className="card card-pad text-center">
      <p className="text-base font-semibold text-white">{title}</p>
      <div className="mx-auto mt-2 max-w-xl text-sm leading-relaxed text-slate-400">{children}</div>
      {action && <div className="mt-5">{action}</div>}
    </div>
  )
}

export function MetricBar({ value }) {
  const v = Math.max(0, Math.min(1, value || 0))
  const color = v >= 0.9 ? 'bg-ok' : v >= 0.75 ? 'bg-accent-500' : v >= 0.6 ? 'bg-warn' : 'bg-danger'
  return (
    <div className="flex items-center gap-2">
      <div className="h-1.5 w-16 overflow-hidden rounded-full bg-white/10">
        <div className={`h-full rounded-full ${color}`} style={{ width: `${v * 100}%` }} />
      </div>
      <span className="font-mono text-xs tabular-nums text-slate-300">{pct(v)}</span>
    </div>
  )
}
