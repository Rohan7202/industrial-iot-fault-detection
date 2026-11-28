import { useState } from 'react'
import { Badge } from './ui'

/**
 * Surfaces the permutation-test result. Without this, a dashboard full of
 * near-baseline metrics reads as a broken pipeline instead of a data finding.
 */
export default function SignalBanner({ signal }) {
  const [open, setOpen] = useState(false)
  if (!signal) return null

  const negative = !signal.signal_detectable

  return (
    <div
      className={`card overflow-hidden border ${
        negative ? 'border-warn/30 bg-warn/[0.05]' : 'border-ok/30 bg-ok/[0.05]'
      }`}
    >
      <div className="flex flex-wrap items-start gap-4 p-5">
        <div
          className={`flex h-9 w-9 shrink-0 items-center justify-center rounded-lg text-lg font-bold ${
            negative ? 'bg-warn/15 text-warn' : 'bg-ok/15 text-ok'
          }`}
        >
          {negative ? '!' : '✓'}
        </div>
        <div className="min-w-0 flex-1">
          <div className="flex flex-wrap items-center gap-2">
            <p className="text-sm font-semibold text-white">
              {negative
                ? 'No learnable signal detected in this dataset'
                : 'Statistically significant signal detected'}
            </p>
            <Badge tone={negative ? 'warn' : 'ok'}>
              permutation p = {signal.p_value}
            </Badge>
          </div>
          <p className="mt-1.5 max-w-4xl text-sm leading-relaxed text-slate-300">
            {signal.verdict}
          </p>
          <button
            onClick={() => setOpen(!open)}
            className="mt-2 text-xs font-semibold text-accent-400 hover:text-accent-300"
          >
            {open ? 'Hide test details' : 'Show test details'}
          </button>

          {open && (
            <div className="mt-3 grid gap-4 border-t border-white/10 pt-3 sm:grid-cols-2">
              <div className="space-y-1.5 text-xs">
                <p className="label">Permutation test</p>
                {[
                  ['Observed CV ROC-AUC', signal.observed_cv_auc],
                  ['Null mean', signal.null_auc_mean],
                  ['Null std dev', signal.null_auc_std],
                  ['Null max', signal.null_auc_max],
                  ['Permutations', signal.n_permutations],
                  ['Significance level', signal.alpha],
                ].map(([k, v]) => (
                  <div key={k} className="flex justify-between gap-4">
                    <span className="text-slate-500">{k}</span>
                    <span className="font-mono tabular-nums text-slate-300">{v}</span>
                  </div>
                ))}
              </div>
              <div className="space-y-1.5 text-xs">
                <p className="label">Feature correlation with label</p>
                {Object.entries(signal.per_feature_correlation || {}).map(([k, v]) => (
                  <div key={k} className="flex justify-between gap-4">
                    <span className="truncate text-slate-500">{k}</span>
                    <span
                      className={`font-mono tabular-nums ${
                        Math.abs(v) > 0.1 ? 'text-slate-300' : 'text-slate-500'
                      }`}
                    >
                      {v > 0 ? '+' : ''}
                      {v}
                    </span>
                  </div>
                ))}
                <p className="pt-2 text-[11px] leading-relaxed text-slate-500">
                  {signal.method}
                </p>
              </div>
            </div>
          )}
        </div>
      </div>
    </div>
  )
}
