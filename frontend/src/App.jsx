import { useCallback, useEffect, useState } from 'react'
import { api } from './lib/api'
import { SectionTitle, Spinner, ErrorState, EmptyState, Badge } from './components/ui'
import SignalBanner from './components/SignalBanner'
import Overview from './pages/Overview'
import Models from './pages/Models'
import Predict from './pages/Predict'
import Dataset from './pages/Dataset'
import Methodology from './pages/Methodology'

const TABS = [
  { key: 'overview', label: 'Overview' },
  { key: 'models', label: 'Models & Results' },
  { key: 'predict', label: 'Predict' },
  { key: 'dataset', label: 'Dataset' },
  { key: 'methodology', label: 'Methodology' },
]

export default function App() {
  const [tab, setTab] = useState('overview')
  const [metric, setMetric] = useState('f1')
  const [boot, setBoot] = useState({ loading: true, error: null })
  const [summary, setSummary] = useState(null)
  const [results, setResults] = useState(null)
  const [curves, setCurves] = useState(null)
  const [leaderboard, setLeaderboard] = useState(null)
  const [models, setModels] = useState(null)
  const [datasetError, setDatasetError] = useState(null)
  const [running, setRunning] = useState(false)
  const [runMsg, setRunMsg] = useState(null)

  const load = useCallback(async () => {
    setBoot({ loading: true, error: null })
    setDatasetError(null)

    const [modelsRes, health] = await Promise.allSettled([api.models(), api.health()])
    if (modelsRes.status === 'fulfilled') setModels(modelsRes.value.models)

    if (health.status === 'rejected') {
      setBoot({ loading: false, error: health.reason })
      return
    }

    try {
      const summaryRes = await api.datasetSummary()
      setSummary(summaryRes)
    } catch (err) {
      setSummary(null)
      setDatasetError(err)
    }

    try {
      const [resultsRes, curvesRes, lbRes] = await Promise.all([
        api.results(),
        api.curves(),
        api.leaderboard(),
      ])
      setResults(resultsRes)
      setCurves(curvesRes)
      setLeaderboard(lbRes)
    } catch {
      setResults(null)
      setCurves(null)
      setLeaderboard(null)
    }
    setBoot({ loading: false, error: null })
  }, [])

  useEffect(() => {
    load()
  }, [load])

  const runExperiment = async () => {
    setRunning(true)
    setRunMsg(null)
    try {
      const res = await api.runExperiment()
      setRunMsg(`Completed ${res.n_cells} experiments.`)
      await load()
    } catch (err) {
      setRunMsg(err.message)
    } finally {
      setRunning(false)
    }
  }

  const ready = results && curves && leaderboard
  const needsData = !summary && datasetError?.status === 404
  const needsRun = summary && !results

  return (
    <div className="min-h-screen bg-ink-950">
      <div className="pointer-events-none fixed inset-x-0 top-0 h-64 bg-gradient-to-b from-accent-600/[0.07] to-transparent" />

      <header className="relative border-b border-white/[0.07]">
        <div className="mx-auto max-w-[1400px] px-4 py-6 sm:px-6 lg:px-8">
          <div className="flex flex-wrap items-start justify-between gap-4">
            <div>
              <div className="mb-2 flex items-center gap-2">
                <span className="flex h-6 w-6 items-center justify-center rounded bg-accent-500 text-[11px] font-bold text-ink-950">
                  FD
                </span>
                <span className="label !text-slate-400">Industrial IoT · Predictive Maintenance</span>
              </div>
              <h1 className="max-w-3xl text-xl font-bold leading-tight tracking-tight text-white sm:text-2xl">
                Fault Detection in Industrial Sensor Data Under Different Noise Levels
              </h1>
              <p className="mt-1.5 max-w-2xl text-sm leading-relaxed text-slate-400">
                Binary classification of vibration, temperature and pressure readings into{' '}
                <span className="text-ok">Normal</span> vs <span className="text-danger">Faulty</span>{' '}
                across six classifiers and four Gaussian noise levels.
              </p>
            </div>

            <div className="flex flex-wrap items-center gap-2">
              {summary && (
                <Badge tone="accent">
                  {summary.n_rows.toLocaleString()} rows · {summary.source === 'upload' ? 'uploaded' : 'bundled'}
                </Badge>
              )}
              {ready && <Badge tone="ok">{(results.cells || []).length} experiments</Badge>}
              <button
                onClick={runExperiment}
                disabled={running || !summary}
                className="btn-primary"
                title={!summary ? 'Load a dataset first' : 'Retrain all 42 cells'}
              >
                {running ? 'Running…' : 'Run experiment'}
              </button>
            </div>
          </div>

          {runMsg && (
            <p className="mt-3 rounded-lg border border-white/10 bg-white/[0.03] px-3 py-2 text-xs text-slate-300">
              {runMsg}
            </p>
          )}

          <nav className="mt-6 flex flex-wrap gap-1 border-b border-white/[0.07] pb-0">
            {TABS.map((t) => (
              <button
                key={t.key}
                onClick={() => setTab(t.key)}
                className={`-mb-px border-b-2 px-3 py-2 text-sm font-medium transition-colors ${
                  tab === t.key
                    ? 'border-accent-500 text-white'
                    : 'border-transparent text-slate-500 hover:text-slate-300'
                }`}
              >
                {t.label}
              </button>
            ))}
          </nav>
        </div>
      </header>

      <main className="relative mx-auto max-w-[1400px] px-4 py-8 sm:px-6 lg:px-8">
        {boot.loading && <Spinner label="Connecting to the API…" />}

        {!boot.loading && boot.error && (
          <ErrorState error={boot.error} onRetry={load} />
        )}

        {!boot.loading && !boot.error && (
          <>
            {tab === 'dataset' && summary && <Dataset summary={summary} onChanged={load} />}
            {tab === 'dataset' && !summary && <DatasetMissing error={datasetError} onRetry={load} />}
            {tab === 'methodology' && <Methodology results={results} />}

            {tab !== 'dataset' && tab !== 'methodology' && needsData && (
              <DatasetMissing error={datasetError} onRetry={load} />
            )}

            {tab !== 'dataset' && tab !== 'methodology' && needsRun && (
              <EmptyState
                title="Dataset loaded — experiment not run yet"
                action={
                  <button onClick={runExperiment} disabled={running} className="btn-primary">
                    {running ? 'Running…' : 'Run the 42 experiments'}
                  </button>
                }
              >
                <p>
                  {summary.n_rows.toLocaleString()} rows are loaded from{' '}
                  <span className="text-slate-300">{summary.dataset_name}</span>. Running the
                  experiment trains all six classifiers at four noise levels plus the
                  clean-trained robustness arm — 42 cells in total.
                </p>
              </EmptyState>
            )}

            {tab !== 'dataset' && tab !== 'methodology' && ready && (
              <>
                <div className="mb-6">
                  <SignalBanner signal={results.signal_assessment} />
                </div>
                {tab === 'overview' && (
                  <Overview
                    summary={summary}
                    results={results}
                    curves={curves}
                    leaderboard={leaderboard}
                    metric={metric}
                    setMetric={setMetric}
                  />
                )}
                {tab === 'models' && <Models results={results} curves={curves} />}
                {tab === 'predict' && <Predict models={models} summary={summary} />}
              </>
            )}
          </>
        )}
      </main>

      <footer className="relative border-t border-white/[0.07] py-6">
        <div className="mx-auto flex max-w-[1400px] flex-wrap items-center justify-between gap-2 px-4 text-xs text-slate-600 sm:px-6 lg:px-8">
          <p>
            Dataset:{' '}
            <a
              href="https://www.kaggle.com/datasets/ziya07/industrial-iot-fault-detection-dataset"
              target="_blank"
              rel="noreferrer"
              className="text-slate-500 underline decoration-slate-700 hover:text-accent-400"
            >
              Industrial IoT Fault Detection Dataset
            </a>{' '}
            (Kaggle, CC0)
          </p>
          <p>React · Vite · FastAPI · scikit-learn</p>
        </div>
      </footer>
    </div>
  )
}

function DatasetMissing({ error, onRetry }) {
  const msg = error?.detail?.message || error?.message
  return (
    <div className="space-y-4">
      <SectionTitle
        eyebrow="Action required"
        title="No dataset loaded"
        description="This application never substitutes synthetic data. It needs the real Kaggle export."
      />
      <div className="card card-pad">
        <p className="text-sm leading-relaxed text-slate-300">
          {msg || 'The dataset file was not found on the server.'}
        </p>
        <p className="mt-3 text-sm font-semibold text-white">Option 1 · commit the file to the repo</p>
        <pre className="mt-2 overflow-x-auto rounded-lg border border-white/10 bg-ink-950 p-4 font-mono text-xs text-slate-300">
{`kaggle datasets download \\
  -d ziya07/industrial-iot-fault-detection-dataset \\
  -p data/ --unzip`}
        </pre>
        <p className="mt-1 text-xs text-slate-500">
          Expected at <code className="text-slate-400">data/industrial_fault_detection_data_1000.csv</code>
        </p>

        <p className="mt-4 text-sm font-semibold text-white">Option 2 · upload it through the UI</p>
        <p className="mt-1 text-xs leading-relaxed text-slate-400">
          Open the <span className="text-slate-300">Dataset</span> tab and select the CSV. Uploads
          are held in memory and cleared when the service restarts.
        </p>

        <button onClick={onRetry} className="btn-ghost mt-5">
          Check again
        </button>
      </div>
    </div>
  )
}
