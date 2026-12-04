import { Card, SectionTitle, Badge } from '../components/ui'

export default function Methodology({ results }) {
  const d = results?.design
  const f = results?.features

  return (
    <div className="space-y-8">
      <SectionTitle
        eyebrow="Methods"
        title="Experimental methodology"
        description="Everything needed to reproduce or defend the results: label transformation, split, preprocessing, noise model, and the full grid."
      />

      <div className="grid gap-6 lg:grid-cols-2">
        <Card className="card-pad">
          <h3 className="text-sm font-semibold text-white">1 · Label transformation</h3>
          <p className="mt-2 text-sm leading-relaxed text-slate-400">
            The Kaggle dataset is three-class. The academic requirement is binary, so labels are
            collapsed. Only original label 0 is treated as healthy.
          </p>
          <div className="mt-3 space-y-2 font-mono text-xs">
            <div className="flex items-center gap-2">
              <Badge tone="ok">0 No Fault</Badge>
              <span className="text-slate-600">→</span>
              <Badge tone="ok">0 Normal</Badge>
            </div>
            <div className="flex items-center gap-2">
              <Badge tone="danger">1 Bearing Fault</Badge>
              <span className="text-slate-600">→</span>
              <Badge tone="danger">1 Faulty</Badge>
            </div>
            <div className="flex items-center gap-2">
              <Badge tone="warn">2 Overheating</Badge>
              <span className="text-slate-600">→</span>
              <Badge tone="danger">1 Faulty</Badge>
            </div>
          </div>
          <p className="mt-3 text-[11px] leading-relaxed text-slate-500">
            Consequence worth stating in a report: the two fault modes are no longer
            distinguishable, so the model answers "is this machine faulting?" rather than "which
            fault?". The original three-class labels are preserved in the dataset table for
            reference.
          </p>
        </Card>

        <Card className="card-pad">
          <h3 className="text-sm font-semibold text-white">2 · Split and preprocessing</h3>
          <ul className="mt-2 space-y-2 text-sm leading-relaxed text-slate-400">
            <li>
              <span className="text-slate-300">Split:</span> single stratified 80:20 hold-out,
              <code className="ml-1 rounded bg-white/5 px-1 text-xs text-accent-400">
                random_state={d?.random_state ?? 42}
              </code>
              , created once and reused by all 42 cells.
            </li>
            <li>
              <span className="text-slate-300">Leakage control:</span> the scaler is fitted inside
              each pipeline on that cell's training data only; the test split is never seen during
              fitting.
            </li>
            <li>
              <span className="text-slate-300">Constant features:</span> zero-variance columns are
              detected on the clean training split and{' '}
              <span className="text-slate-300">removed before noise is injected</span> — otherwise
              additive noise would give them variance and smuggle them back in.
            </li>
          </ul>
          {f && (
            <div className="mt-3 rounded-lg border border-white/[0.07] bg-white/[0.02] p-3">
              <p className="label mb-2">Feature audit</p>
              <div className="flex flex-wrap gap-1.5">
                {f.used_for_training?.map((c) => (
                  <Badge key={c} tone="accent">
                    {c}
                  </Badge>
                ))}
                {f.constant_dropped?.map((c) => (
                  <Badge key={c} tone="warn">
                    {c} (dropped)
                  </Badge>
                ))}
              </div>
            </div>
          )}
        </Card>

        <Card className="card-pad">
          <h3 className="text-sm font-semibold text-white">3 · Noise model</h3>
          <p className="mt-2 text-sm leading-relaxed text-slate-400">
            Gaussian noise is added in <span className="text-slate-200">standardised feature
            space</span>: each sensor is z-scored using training-split statistics,{' '}
            <code className="rounded bg-white/5 px-1 text-xs text-accent-400">
              N(0, σ²)
            </code>{' '}
            is added, and the values are mapped back to physical units. σ is therefore measured in
            training-set standard deviations and affects every sensor equally.
          </p>
          <p className="mt-2 text-[11px] leading-relaxed text-slate-500">
            Rationale: raw-unit noise would be meaningless here — vibration spans ~0.1–1.0 mm/s
            while temperature spans ~50–130 °C, so σ = 0.3 in raw units would obliterate the
            vibration channel while barely touching temperature.
          </p>
          <p className="mt-2 text-[11px] leading-relaxed text-slate-500">
            Noise realisations are seeded per (σ, split) and reused across all six models, so model
            differences reflect the estimators, not luck in the noise draw.
          </p>
        </Card>

        <Card className="card-pad">
          <h3 className="text-sm font-semibold text-white">4 · Experimental grid</h3>
          <div className="mt-3 space-y-3 text-sm">
            <div className="flex items-start gap-3">
              <Badge tone="accent">Arm A</Badge>
              <p className="text-slate-400">
                <span className="text-slate-200">Matched, 24 cells:</span> train and test at the
                same σ ∈ {'{0, 0.1, 0.2, 0.3}'}. 6 models × 4 levels.
              </p>
            </div>
            <div className="flex items-start gap-3">
              <Badge tone="warn">Arm B</Badge>
              <p className="text-slate-400">
                <span className="text-slate-200">Robustness, 18 cells:</span> train at σ = 0, test
                at σ ∈ {'{0.1, 0.2, 0.3}'}. 6 models × 3 levels.
              </p>
            </div>
            <div className="rounded-lg border border-white/[0.07] bg-white/[0.02] p-3 font-mono text-xs text-slate-400">
              <div>Models: 6 → Logistic Regression, SVM linear,</div>
              <div className="pl-[3.9rem]">SVM poly d=2, SVM poly d=3,</div>
              <div className="pl-[3.9rem]">Decision Tree, Random Forest</div>
              <div>Noise levels: 4</div>
              <div className="text-accent-400">
                Total cells: {d?.n_matched_cells ?? 24} + {d?.n_robustness_cells ?? 18} ={' '}
                {(d?.n_matched_cells ?? 24) + (d?.n_robustness_cells ?? 18)}
              </div>
            </div>
          </div>
        </Card>

        <Card className="card-pad">
          <h3 className="text-sm font-semibold text-white">5 · Metrics</h3>
          <p className="mt-2 text-sm leading-relaxed text-slate-400">
            Binary classification with <span className="text-slate-200">Faulty (1)</span> as the
            positive class.
          </p>
          <ul className="mt-2 space-y-1.5 text-sm text-slate-400">
            <li>
              <span className="text-slate-300">Accuracy</span> — overall correctness; misleading
              under the 61/39 class imbalance, so never the sole metric.
            </li>
            <li>
              <span className="text-slate-300">Precision / Recall / F1</span> — reported for the
              Faulty class, which is the operationally interesting one.
            </li>
            <li>
              <span className="text-slate-300">ROC-AUC</span> — threshold-free separability from
              calibrated probabilities.
            </li>
            <li>
              <span className="text-slate-300">Confusion matrix</span> — a false negative (fault
              called Normal) is the costly error; it is shown per cell.
            </li>
          </ul>
        </Card>

        <Card className="card-pad">
          <h3 className="text-sm font-semibold text-white">6 · Implementation notes</h3>
          <ul className="mt-2 space-y-2 text-sm leading-relaxed text-slate-400">
            <li>
              <span className="text-slate-300">Six classifiers, unchanged:</span> SVCs use
              <code className="mx-1 rounded bg-white/5 px-1 text-xs text-accent-400">
                CalibratedClassifierCV(SVC(...), ensemble=False, cv=5)
              </code>
              because <code className="text-xs">SVC(probability=True)</code> is deprecated in
              scikit-learn 1.9; the calibrated form yields identical probabilities.
            </li>
            <li>
              <span className="text-slate-300">Variance guard:</span> a
              <code className="mx-1 text-xs">VarianceThreshold(0)</code>
              remains inside each pipeline as a second line of defence.
            </li>
            <li>
              <span className="text-slate-300">Reproducibility:</span> every estimator is seeded
              with <code className="text-xs">random_state=42</code>; Random Forest uses 300 trees.
            </li>
          </ul>
        </Card>
      </div>

      {results?.signal_assessment && (
        <Card className="card-pad">
          <h3 className="text-sm font-semibold text-white">7 · Signal diagnostic</h3>
          <p className="mt-2 text-sm leading-relaxed text-slate-400">
            Because a pure-noise dataset still trains successfully, the pipeline runs a
            permutation test to distinguish{" "}
            <span className="text-slate-200">“no signal in the data”</span> from{" "}
            <span className="text-slate-200">“broken pipeline”</span>.
          </p>
          <div className="mt-3 grid gap-2 font-mono text-xs text-slate-400 sm:grid-cols-2">
            <div className="flex justify-between gap-3">
              <span>Observed CV ROC-AUC</span>
              <span className="text-slate-200">{results.signal_assessment.observed_cv_auc}</span>
            </div>
            <div className="flex justify-between gap-3">
              <span>Null AUC (mean ± sd)</span>
              <span className="text-slate-200">
                {results.signal_assessment.null_auc_mean} ± {results.signal_assessment.null_auc_std}
              </span>
            </div>
            <div className="flex justify-between gap-3">
              <span>Empirical p-value</span>
              <span className="text-slate-200">{results.signal_assessment.p_value}</span>
            </div>
            <div className="flex justify-between gap-3">
              <span>Decision (α = 0.05)</span>
              <span className={results.signal_assessment.signal_detectable ? 'text-ok' : 'text-warn'}>
                {results.signal_assessment.signal_detectable ? 'signal present' : 'no signal'}
              </span>
            </div>
          </div>
          <p className="mt-3 text-[11px] leading-relaxed text-slate-500">
            {results.signal_assessment.method}
          </p>
        </Card>
      )}

      <Card className="card-pad">
        <h3 className="text-sm font-semibold text-white">Reproduce locally</h3>
        <pre className="mt-3 overflow-x-auto rounded-lg border border-white/10 bg-ink-950 p-4 font-mono text-xs leading-relaxed text-slate-300">
{`# 1. Fetch the real dataset (Kaggle API token required)
kaggle datasets download -d ziya07/industrial-iot-fault-detection-dataset -p data/ --unzip

# 2. Train all 42 cells and write artifacts
cd backend && pip install -r ../requirements.txt
python -m app.train

# 3. Serve the API
uvicorn app.main:app --reload --port 8000

# 4. Serve the UI (separate terminal)
cd frontend && npm ci && npm run dev`}
        </pre>
      </Card>
    </div>
  )
}
