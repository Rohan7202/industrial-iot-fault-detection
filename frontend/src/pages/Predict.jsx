import { useEffect, useState } from 'react'
import { api } from '../lib/api'
import { Card, SectionTitle, Badge, ErrorState } from '../components/ui'
import { ProbabilityBars } from '../components/Charts'

const DEFAULTS = {
  vibration_mm_s: 0.85,
  temperature_c: 118.0,
  pressure_bar: 8.2,
  rms_vibration: 0.6017,
  mean_temp: 90.56,
}

const FIELDS = [
  { key: 'vibration_mm_s', label: 'Vibration', unit: 'mm/s', step: 0.01, min: 0 },
  { key: 'temperature_c', label: 'Temperature', unit: '°C', step: 0.1, min: -40 },
  { key: 'pressure_bar', label: 'Pressure', unit: 'bar', step: 0.01, min: 0 },
]

const NOISE = [
  { value: 0, label: 'Clean', hint: 'No noise added' },
  { value: 0.1, label: 'σ = 0.1', hint: '' },
  { value: 0.2, label: 'σ = 0.2', hint: '' },
  { value: 0.3, label: 'σ = 0.3', hint: '' },
]

export default function Predict({ models, summary }) {
  const [form, setForm] = useState(DEFAULTS)
  const [model, setModel] = useState('random_forest')
  const [sigma, setSigma] = useState(0)
  const [result, setResult] = useState(null)
  const [error, setError] = useState(null)
  const [loading, setLoading] = useState(false)

  useEffect(() => {
    if (models?.length && !models.some((m) => m.key === model)) setModel(models[0].key)
  }, [models, model])

  const ranges = summary?.feature_ranges || {}
  const rangeFor = (key) => ranges[key]

  const submit = async (e) => {
    e.preventDefault()
    setLoading(true)
    setError(null)
    try {
      const payload = {
        ...form,
        vibration_mm_s: Number(form.vibration_mm_s),
        temperature_c: Number(form.temperature_c),
        pressure_bar: Number(form.pressure_bar),
        rms_vibration: Number(form.rms_vibration),
        mean_temp: Number(form.mean_temp),
        model,
        noise_sigma: sigma,
      }
      setResult(await api.predict(payload))
    } catch (err) {
      setError(err)
      setResult(null)
    } finally {
      setLoading(false)
    }
  }

  const loadExample = (label) => {
    if (label === 'Normal') {
      setForm({ ...DEFAULTS, vibration_mm_s: 0.35, temperature_c: 62.5, pressure_bar: 8.1 })
    } else {
      setForm({ ...DEFAULTS, vibration_mm_s: 0.92, temperature_c: 126.0, pressure_bar: 7.4 })
    }
    setResult(null)
  }

  const faulty = result?.prediction === 1

  return (
    <div className="space-y-6">
      <SectionTitle
        eyebrow="Live inference"
        title="Classify a single sensor reading"
        description="Choose one of the six trained classifiers and a noise level, then enter raw sensor values. The reading is corrupted with Gaussian noise in standardised space before classification, mirroring the experiment protocol."
        right={
          <div className="flex gap-2">
            <button className="btn-ghost" onClick={() => loadExample('Normal')}>
              Load normal example
            </button>
            <button className="btn-ghost" onClick={() => loadExample('Faulty')}>
              Load faulty example
            </button>
          </div>
        }
      />

      <div className="grid gap-6 lg:grid-cols-[1.1fr_1fr]">
        <Card className="card-pad">
          <form onSubmit={submit} className="space-y-5">
            <div>
              <p className="label mb-2">Classifier</p>
              <div className="grid gap-1.5 sm:grid-cols-2">
                {(models || []).map((m) => (
                  <button
                    type="button"
                    key={m.key}
                    onClick={() => setModel(m.key)}
                    className={`rounded-lg border px-3 py-2 text-left text-xs font-semibold transition-colors ${
                      model === m.key
                        ? 'border-accent-500/60 bg-accent-500/10 text-accent-400'
                        : 'border-white/10 bg-white/[0.02] text-slate-400 hover:bg-white/[0.05]'
                    }`}
                  >
                    {m.label}
                    <span className="mt-0.5 block text-[10px] font-normal text-slate-500">
                      {m.family}
                    </span>
                  </button>
                ))}
              </div>
            </div>

            <div>
              <p className="label mb-2">Noise condition</p>
              <div className="flex flex-wrap gap-1.5">
                {NOISE.map((n) => (
                  <button
                    type="button"
                    key={n.value}
                    onClick={() => setSigma(n.value)}
                    className={`rounded-md px-3 py-1.5 text-xs font-semibold transition-colors ${
                      sigma === n.value
                        ? 'bg-accent-500 text-ink-950'
                        : 'border border-white/10 bg-white/[0.03] text-slate-400 hover:bg-white/[0.07]'
                    }`}
                  >
                    {n.label}
                  </button>
                ))}
              </div>
            </div>

            <div className="space-y-3">
              {FIELDS.map((f) => {
                const r = rangeFor(f.key)
                return (
                  <div key={f.key}>
                    <div className="mb-1 flex items-baseline justify-between">
                      <label className="text-xs font-medium text-slate-300" htmlFor={f.key}>
                        {f.label} <span className="text-slate-500">({f.unit})</span>
                      </label>
                      {r && (
                        <span className="font-mono text-[10px] text-slate-600">
                          dataset {r.min.toFixed(2)}–{r.max.toFixed(2)} · std {r.std.toFixed(3)}
                        </span>
                      )}
                    </div>
                    <input
                      id={f.key}
                      className="input"
                      type="number"
                      step={f.step}
                      min={f.min}
                      value={form[f.key]}
                      onChange={(e) => setForm({ ...form, [f.key]: e.target.value })}
                      required
                    />
                  </div>
                )
              })}
            </div>

            <div className="rounded-lg border border-warn/20 bg-warn/[0.06] p-3">
              <p className="text-xs font-semibold text-warn">Constant features carried but never used</p>
              <p className="mt-1 text-[11px] leading-relaxed text-slate-400">
                In the source dataset <code className="text-slate-300">RMS Vibration</code> and{' '}
                <code className="text-slate-300">Mean Temp</code> have a single constant value
                across all rows (zero variance). They are excluded from every model rather than
                being used as meaningless predictors.
              </p>
            </div>

            <button type="submit" className="btn-primary w-full" disabled={loading}>
              {loading ? 'Classifying…' : 'Classify reading'}
            </button>
          </form>
        </Card>

        <div className="space-y-4">
          {error && <ErrorState error={error} />}

          {!result && !error && (
            <Card className="card-pad flex min-h-[240px] items-center justify-center text-center">
              <div>
                <p className="text-sm font-semibold text-slate-300">No prediction yet</p>
                <p className="mx-auto mt-1 max-w-xs text-xs leading-relaxed text-slate-500">
                  Enter a reading and press Classify. You'll get the predicted class, class
                  probabilities, and exactly which features the model used.
                </p>
              </div>
            </Card>
          )}

          {result && (
            <>
              <Card
                className={`card-pad border-l-4 ${
                  faulty ? 'border-l-danger' : 'border-l-ok'
                }`}
              >
                <div className="flex items-start justify-between">
                  <div>
                    <p className="label">Prediction</p>
                    <p
                      className={`mt-1 text-3xl font-bold tracking-tight ${
                        faulty ? 'text-danger' : 'text-ok'
                      }`}
                    >
                      {result.prediction_label}
                    </p>
                    <p className="mt-1 text-xs text-slate-500">
                      {result.model_label} · {sigma === 0 ? 'clean input' : `σ = ${sigma}`}
                    </p>
                  </div>
                  <Badge tone={faulty ? 'danger' : 'ok'}>
                    {faulty ? 'Fault detected' : 'No fault'}
                  </Badge>
                </div>
                <div className="mt-5">
                  <ProbabilityBars probabilities={result.probabilities} />
                </div>
              </Card>

              <Card className="card-pad">
                <p className="label mb-3">Features used by the model</p>
                <div className="flex flex-wrap gap-1.5">
                  {result.features_used.map((f) => (
                    <Badge key={f} tone="accent">
                      {f}
                    </Badge>
                  ))}
                </div>
                <p className="label mb-2 mt-4">Excluded (zero variance)</p>
                <div className="flex flex-wrap gap-1.5">
                  {result.features_dropped_zero_variance.map((f) => (
                    <Badge key={f}>{f}</Badge>
                  ))}
                </div>
                <div className="mt-4 grid grid-cols-2 gap-x-4 gap-y-1.5 border-t border-white/[0.07] pt-3 text-xs">
                  {Object.entries(result.input.raw).map(([k, v]) => (
                    <div key={k} className="flex justify-between gap-3">
                      <span className="truncate text-slate-500">{k}</span>
                      <span className="font-mono tabular-nums text-slate-300">{v}</span>
                    </div>
                  ))}
                </div>
                {sigma > 0 && (
                  <p className="mt-3 text-[11px] leading-relaxed text-slate-500">
                    Noise is sampled fresh per request, so repeated calls with σ &gt; 0 may return
                    different probabilities. Set σ = 0 for a deterministic result.
                  </p>
                )}
              </Card>
            </>
          )}
        </div>
      </div>
    </div>
  )
}
