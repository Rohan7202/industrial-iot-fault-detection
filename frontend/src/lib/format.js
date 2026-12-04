export const MODEL_COLORS = {
  logistic_regression: '#38bdf8',
  svm_linear: '#a78bfa',
  svm_poly_2: '#f472b6',
  svm_poly_3: '#fb923c',
  decision_tree: '#facc15',
  random_forest: '#34d399',
}

export const METRIC_LABELS = {
  accuracy: 'Accuracy',
  precision: 'Precision',
  recall: 'Recall',
  f1: 'F1-score',
  roc_auc: 'ROC-AUC',
}

export const NOISE_LABELS = {
  0: 'Clean (σ = 0)',
  0.1: 'σ = 0.1',
  0.2: 'σ = 0.2',
  0.3: 'σ = 0.3',
}

export const pct = (v) => (v == null || Number.isNaN(v) ? '—' : `${(v * 100).toFixed(1)}%`)
export const num = (v, d = 3) => (v == null || Number.isNaN(v) ? '—' : v.toFixed(d))
export const sigmaLabel = (s) => (s === 0 ? 'Clean' : `σ=${s}`)
