import { Card, SectionTitle, Stat, Badge } from '../components/ui'
import { MetricSelector, NoiseCurveChart, ModelComparisonBar } from '../components/Charts'
import { pct, num } from '../lib/format'

export default function Overview({ summary, results, curves, leaderboard, metric, setMetric }) {
  const cells = results?.cells || []
  const matched = cells.filter((c) => c.arm === 'matched')
  const best = matched.reduce((a, b) => (!a || b.f1 > a.f1 ? b : a), null)
  const worst = matched.reduce((a, b) => (!a || b.f1 < a.f1 ? b : a), null)
  const clean = matched.filter((c) => c.test_sigma === 0)
  const noisy = matched.filter((c) => c.test_sigma === 0.3)
  const avg = (rows, key) =>
    rows.length ? rows.reduce((s, r) => s + r[key], 0) / rows.length : null

  return (
    <div className="space-y-8">
      <div className="grid gap-4 sm:grid-cols-2 xl:grid-cols-4">
        <Stat
          label="Dataset rows"
          value={summary?.n_rows?.toLocaleString() ?? '—'}
          hint={summary?.dataset_name}
          tone="accent"
        />
        <Stat
          label="Experiments run"
          value={cells.length || '—'}
          hint="6 models × 4 noise levels + robustness arm"
        />
        <Stat
          label="Best F1 (any condition)"
          value={best ? pct(best.f1) : '—'}
          hint={best ? `${best.model_label} @ ${best.test_sigma === 0 ? 'Clean' : 'σ=' + best.test_sigma}` : ''}
          tone="ok"
        />
        <Stat
          label="Features used"
          value={results?.features?.used_for_training?.length ?? '—'}
          hint={`${results?.features?.constant_dropped?.length ?? 0} constant feature(s) dropped`}
          tone="warn"
        />
      </div>

      <Card className="card-pad">
        <div className="flex flex-wrap items-start justify-between gap-4">
          <div>
            <p className="label">Binary label mapping</p>
            <div className="mt-2 flex flex-wrap items-center gap-2 text-sm">
              <Badge tone="ok">No Fault (0) → Normal</Badge>
              <Badge tone="danger">Bearing Fault (1) → Faulty</Badge>
              <Badge tone="danger">Overheating (2) → Faulty</Badge>
            </div>
            <p className="mt-2 max-w-2xl text-xs leading-relaxed text-slate-500">
              The original three-class Kaggle labels are collapsed into a binary target, as required:
              label 0 becomes Normal (0), while labels 1 and 2 both become Faulty (1).
            </p>
          </div>
          {summary?.binary_label_counts && (
            <div className="grid grid-cols-2 gap-4 text-right">
              <div>
                <p className="label">Normal</p>
                <p className="font-mono text-xl font-semibold text-ok">
                  {summary.binary_label_counts['0']}
                </p>
              </div>
              <div>
                <p className="label">Faulty</p>
                <p className="font-mono text-xl font-semibold text-danger">
                  {summary.binary_label_counts['1']}
                </p>
              </div>
            </div>
          )}
        </div>
      </Card>

      <section>
        <SectionTitle
          eyebrow="Headline result"
          title="Model performance across noise levels"
          description="Arm A (matched): each model is trained and tested at the same noise level. Noise is Gaussian, applied in standardised feature space, where σ is measured in training-set standard deviations."
          right={<MetricSelector metrics={curves?.metrics || []} value={metric} onChange={setMetric} />}
        />
        <Card className="card-pad">
          <NoiseCurveChart series={curves?.matched} metric={metric} />
          {results?.signal_assessment && (
            <p className="mt-2 border-t border-white/[0.07] pt-3 text-[11px] leading-relaxed text-slate-500">
              Majority-class baseline accuracy for this split is{' '}
              <span className="font-mono text-slate-400">
                {(results.signal_assessment.majority_class_baseline_accuracy * 100).toFixed(1)}%
              </span>
              . A model that always predicts “Normal” scores exactly that while achieving F1 = 0
              on the Faulty class — which is what the flat curves show.
            </p>
          )}
        </Card>
      </section>

      <section className="grid gap-6 lg:grid-cols-2">
        <div>
          <SectionTitle
            eyebrow="Arm B"
            title="Clean-trained models under noisy input"
            description="Training held at σ = 0, evaluation corrupted. This isolates how much a model trained on clean data degrades when the field data is noisy."
          />
          <Card className="card-pad">
            <NoiseCurveChart series={curves?.robustness} metric={metric} />
          </Card>
        </div>
        <div>
          <SectionTitle
            eyebrow="Mean ranking"
            title="Mean F1 across all four conditions"
            description="Averaged over clean and the three noise levels — the single number to quote for 'overall robustness'."
          />
          <Card className="card-pad">
            <ModelComparisonBar rows={leaderboard?.overall} metric="mean_f1" />
          </Card>
        </div>
      </section>

      <div className="grid gap-4 sm:grid-cols-3">
        <Stat
          label="Mean F1 · clean"
          value={pct(avg(clean, 'f1'))}
          hint="Averaged over the 6 models"
          tone="ok"
        />
        <Stat
          label="Mean F1 · σ = 0.3"
          value={pct(avg(noisy, 'f1'))}
          hint="Averaged over the 6 models"
          tone="danger"
        />
        <Stat
          label="Worst condition"
          value={worst ? pct(worst.f1) : '—'}
          hint={worst ? `${worst.model_label} @ ${worst.test_sigma === 0 ? 'Clean' : 'σ=' + worst.test_sigma}` : ''}
          tone="warn"
        />
      </div>
    </div>
  )
}
