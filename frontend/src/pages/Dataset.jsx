import { useRef, useState } from 'react'
import { api } from '../lib/api'
import { Card, SectionTitle, Badge, ErrorState, Stat } from '../components/ui'
import { num } from '../lib/format'
import { CANONICAL_FEATURE_ORDER } from '../lib/constants'

export default function Dataset({ summary, onChanged }) {
  const [uploading, setUploading] = useState(false)
  const [error, setError] = useState(null)
  const [notice, setNotice] = useState(null)
  const inputRef = useRef(null)

  const upload = async (file) => {
    if (!file) return
    setUploading(true)
    setError(null)
    setNotice(null)
    try {
      const res = await api.uploadDataset(file)
      setNotice(
        `Loaded ${res.dataset_name} — ${res.n_rows} rows. Run the experiment to regenerate results.`,
      )
      onChanged?.()
    } catch (err) {
      setError(err)
    } finally {
      setUploading(false)
      if (inputRef.current) inputRef.current.value = ''
    }
  }

  const reset = async () => {
    setUploading(true)
    setError(null)
    setNotice(null)
    try {
      await api.resetDataset()
      setNotice('Reverted to the bundled dataset file.')
      onChanged?.()
    } catch (err) {
      setError(err)
    } finally {
      setUploading(false)
    }
  }

  const original = summary?.original_label_counts || {}
  const binary = summary?.binary_label_counts || {}
  const features = summary?.feature_columns || []
  const ranges = summary?.feature_ranges || {}
  const constantKeys = new Set((summary?.constant_features || []).map((c) => c.key))

  return (
    <div className="space-y-8">
      <section>
        <SectionTitle
          eyebrow="Source data"
          title="Dataset"
          description="The application loads the real Kaggle export from data/ or an uploaded CSV. No synthetic data is generated at any point."
        />
        <div className="grid gap-4 sm:grid-cols-2 xl:grid-cols-4">
          <Stat label="Rows" value={summary?.n_rows?.toLocaleString() ?? '—'} tone="accent" />
          <Stat label="Columns" value={summary?.n_columns ?? '—'} />
          <Stat
            label="Source"
            value={summary?.source === 'upload' ? 'Uploaded' : 'Bundled'}
            hint={summary?.dataset_name}
          />
          <Stat
            label="Dropped rows"
            value={summary?.dropped_rows ?? 0}
            hint="Unparseable or missing"
            tone={summary?.dropped_rows ? 'warn' : 'default'}
          />
        </div>
      </section>

      <section className="grid gap-6 lg:grid-cols-2">
        <Card className="card-pad">
          <p className="label mb-3">Original labels (three-class)</p>
          <div className="space-y-2">
            {[
              ['0', 'No Fault', 'ok'],
              ['1', 'Bearing Fault', 'danger'],
              ['2', 'Overheating', 'warn'],
            ].map(([k, label, tone]) => (
              <div key={k} className="flex items-center justify-between">
                <div className="flex items-center gap-2">
                  <Badge tone={tone}>
                    {k} · {label}
                  </Badge>
                </div>
                <span className="font-mono text-sm tabular-nums text-slate-300">
                  {original[k] ?? '—'}
                </span>
              </div>
            ))}
          </div>
        </Card>

        <Card className="card-pad">
          <p className="label mb-3">Mapped binary labels</p>
          <div className="space-y-2">
            <div className="flex items-center justify-between">
              <Badge tone="ok">0 · Normal (from original 0)</Badge>
              <span className="font-mono text-sm tabular-nums text-slate-300">
                {binary['0'] ?? '—'}
              </span>
            </div>
            <div className="flex items-center justify-between">
              <Badge tone="danger">1 · Faulty (from original 1 + 2)</Badge>
              <span className="font-mono text-sm tabular-nums text-slate-300">
                {binary['1'] ?? '—'}
              </span>
            </div>
          </div>
          <p className="mt-3 border-t border-white/[0.07] pt-3 text-[11px] leading-relaxed text-slate-500">
            {summary?.label_mapping?.explanation}
          </p>
        </Card>
      </section>

      <section>
        <SectionTitle
          eyebrow="Feature audit"
          title="Sensors and constant-feature detection"
          description="Columns with zero variance carry no information. They are flagged here and removed from training before any noise is injected."
        />
        <Card className="overflow-hidden">
          <div className="overflow-x-auto">
            <table className="table-base">
              <thead>
                <tr>
                  <th>Feature</th>
                  <th>Min</th>
                  <th>Max</th>
                  <th>Mean</th>
                  <th>Std dev</th>
                  <th>Unique</th>
                  <th>Status</th>
                </tr>
              </thead>
              <tbody>
                {features.map((name) => {
                  const key = CANONICAL_FEATURE_ORDER[name] || Object.keys(ranges).find((k) => {
                    const canon = { vibration_mm_s: 'Vibration (mm/s)', temperature_c: 'Temperature (°C)', pressure_bar: 'Pressure (bar)', rms_vibration: 'RMS Vibration', mean_temp: 'Mean Temp' }
                    return canon[k] === name
                  })
                  const r = ranges[key] || {}
                  const isConst = constantKeys.has(key)
                  return (
                    <tr key={name}>
                      <td className="font-medium text-white">{name}</td>
                      <td className="font-mono text-xs">{r.min != null ? num(r.min, 4) : '—'}</td>
                      <td className="font-mono text-xs">{r.max != null ? num(r.max, 4) : '—'}</td>
                      <td className="font-mono text-xs">{r.mean != null ? num(r.mean, 4) : '—'}</td>
                      <td className="font-mono text-xs">{r.std != null ? r.std.toExponential(2) : '—'}</td>
                      <td className="font-mono text-xs">{r.unique_values ?? '—'}</td>
                      <td>
                        {isConst ? (
                          <Badge tone="warn">Constant — excluded</Badge>
                        ) : (
                          <Badge tone="ok">Used in training</Badge>
                        )}
                      </td>
                    </tr>
                  )
                })}
              </tbody>
            </table>
          </div>
        </Card>
        {(summary?.constant_features || []).length > 0 && (
          <div className="mt-3 rounded-lg border border-warn/20 bg-warn/[0.06] p-4">
            <p className="text-sm font-semibold text-warn">
              {summary.constant_features.length} zero-variance feature(s) detected
            </p>
            <p className="mt-1 text-xs leading-relaxed text-slate-400">
              {summary.constant_features.map((c) => c.name).join(' and ')} hold the same value in
              every row, so they cannot separate Normal from Faulty. They are reported here for
              transparency and excluded from every one of the 42 experiments.
            </p>
          </div>
        )}
      </section>

      <section>
        <SectionTitle
          eyebrow="Bring your own data"
          title="Upload a CSV"
          description="Accepts the Kaggle export with its original headers, or the same columns in any order. Required: Vibration (mm/s), Temperature (°C), Pressure (bar), RMS Vibration, Mean Temp, Fault Label."
        />
        <Card className="card-pad">
          <div className="flex flex-wrap items-center gap-3">
            <input
              ref={inputRef}
              type="file"
              accept=".csv,text/csv"
              onChange={(e) => upload(e.target.files?.[0])}
              className="block w-full max-w-md cursor-pointer rounded-lg border border-white/10 bg-ink-850 px-3 py-2 text-xs text-slate-400 file:mr-3 file:rounded-md file:border-0 file:bg-accent-500 file:px-3 file:py-1.5 file:text-xs file:font-semibold file:text-ink-950 hover:border-white/20"
              disabled={uploading}
            />
            <button onClick={reset} className="btn-ghost" disabled={uploading}>
              Revert to bundled file
            </button>
          </div>
          {uploading && <p className="mt-3 text-xs text-accent-400">Uploading…</p>}
          {notice && (
            <p className="mt-3 rounded-lg border border-ok/20 bg-ok/[0.07] px-3 py-2 text-xs text-ok">
              {notice}
            </p>
          )}
          {error && (
            <div className="mt-3">
              <ErrorState error={error} />
            </div>
          )}
          <p className="mt-4 border-t border-white/[0.07] pt-3 text-[11px] leading-relaxed text-slate-500">
            Uploaded data lives in this server process only and is cleared on restart. After
            uploading, run the experiment from the header to regenerate all 42 results.
          </p>
        </Card>
      </section>
    </div>
  )
}
