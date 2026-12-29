

import json
from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.metrics import (
    cohen_kappa_score,
    f1_score,
    classification_report,
    confusion_matrix
)

# =====================================================
# R1_C03 - Prior-scaled HMM emission sensitivity analysis
# =====================================================

ROOT = Path(__import__('sys').argv[1])

CKPT = ROOT / 'results' / 'R1_C01' / 'checkpoints'
OUT = ROOT / 'results' / 'R1_C03'
TABLE = ROOT / 'tables' / 'R1_C03'

OUT.mkdir(parents=True, exist_ok=True)
TABLE.mkdir(parents=True, exist_ok=True)

LABELS = [0, 1, 2, 3]
NAMES = ['Wake', 'Light', 'Deep', 'REM']
PROB_COLS = ['prob_0', 'prob_1', 'prob_2', 'prob_3']

EPS = 1e-10

# -----------------------------------------------------
# 1. Viterbi decoding
# -----------------------------------------------------

def viterbi_decode(emissions, transition, start):

    emissions = np.asarray(emissions, dtype=float)

    n_epochs, n_states = emissions.shape

    log_emission = np.log(emissions + EPS)
    log_transition = np.log(transition + EPS)
    log_start = np.log(start + EPS)

    dp = np.zeros((n_epochs, n_states))
    back = np.zeros((n_epochs, n_states), dtype=int)

    dp[0] = log_start + log_emission[0]

    for t in range(1, n_epochs):

        scores = dp[t - 1, :, None] + log_transition

        back[t] = np.argmax(scores, axis=0)

        dp[t] = np.max(scores, axis=0) + log_emission[t]

    path = np.zeros(n_epochs, dtype=int)
    path[-1] = np.argmax(dp[-1])

    for t in range(n_epochs - 2, -1, -1):
        path[t] = back[t + 1, path[t + 1]]

    return path


# -----------------------------------------------------
# 2. Checkpoints ve fold bazinda prior hesaplamasi
# -----------------------------------------------------

all_predictions = []
prior_records = []

print('R1_C03 analysis started.')

for fold in range(5):

    print(f'\nFold {fold + 1}/5')

    df = pd.read_parquet(CKPT / f'fold_{fold}.parquet')

    with open(
        CKPT / f'fold_{fold}_metadata.json',
        'r'
    ) as f:
        meta = json.load(f)

    required = [
        'subject', 'night', 'epoch', 'y_true',
        'pred_rf', 'pred_hmm'
    ] + PROB_COLS

    missing = set(required) - set(df.columns)

    if missing:
        raise ValueError(f'Missing columns: {missing}')

    df = df.sort_values(
        ['subject', 'night', 'epoch']
    ).reset_index(drop=True)

    counts = np.asarray(
        meta['class_counts'], dtype=float
    )

    if len(counts) != 4 or np.any(counts <= 0):
        raise ValueError('Invalid training class counts')

    priors = counts / counts.sum()

    # sklearn class_weight="balanced"
    class_weights = counts.sum() / (4 * counts)

    transition = np.asarray(
        meta['transition_matrix'], dtype=float
    )

    start = np.asarray(
        meta['start_probs'], dtype=float
    )

    np.testing.assert_allclose(
        transition.sum(axis=1), 1
    )

    np.testing.assert_allclose(start.sum(), 1)

    for i, name in enumerate(NAMES):

        prior_records.append({
            'fold': fold,
            'class': name,
            'training_count': int(counts[i]),
            'training_prior': priors[i],
            'balanced_class_weight': class_weights[i]
        })

    original_check = np.zeros(len(df), dtype=int)
    prior_scaled_pred = np.zeros(len(df), dtype=int)

    # Decode each night independently
    for _, night_df in df.groupby(
        ['subject', 'night'], sort=False
    ):

        idx = night_df.index.to_numpy()

        prob = night_df[PROB_COLS].to_numpy(dtype=float)

        # Original HMM: classifier posteriors
        original_check[idx] = viterbi_decode(
            prob, transition, start
        )

        # Sensitivity analysis: empirical training priors
        scaled_emissions = prob / priors[None, :]

        prior_scaled_pred[idx] = viterbi_decode(
            scaled_emissions, transition, start
        )

    # Original HMM reproduction check
    mismatch = np.sum(
        original_check != df['pred_hmm'].to_numpy()
    )

    print('Original HMM mismatches:', mismatch)
    print('Training class priors:', np.round(priors, 4))

    if mismatch != 0:
        raise RuntimeError(
            'Original HMM could not be reproduced exactly. '
            'Check probabilities and epoch ordering.'
        )

    df['pred_hmm_prior_scaled'] = prior_scaled_pred
    df['fold'] = fold

    all_predictions.append(
        df[[
            'subject', 'night', 'epoch', 'fold',
            'y_true', 'pred_rf', 'pred_hmm',
            'pred_hmm_prior_scaled'
        ]].copy()
    )

# -----------------------------------------------------
# 3. Combine predictions
# -----------------------------------------------------

pred = pd.concat(all_predictions, ignore_index=True)

print('\n=== DATA VERIFICATION ===')
print('Participants:', pred['subject'].nunique())
print('Nights:', pred[['subject', 'night']].drop_duplicates().shape[0])
print('Epochs:', len(pred))

assert pred['subject'].nunique() == 47
assert pred[['subject', 'night']].drop_duplicates().shape[0] == 241
assert len(pred) == 197965

models = {
    'Raw RF': 'pred_rf',
    'RF+HMM Original': 'pred_hmm',
    'RF+HMM Prior-scaled': 'pred_hmm_prior_scaled'
}

# -----------------------------------------------------
# 4. Participant-level and night-level performance
# -----------------------------------------------------

subject_rows = []
night_rows = []
summary_rows = []
class_rows = []

for model, col in models.items():

    for subject, g in pred.groupby('subject'):

        subject_rows.append({
            'Model': model,
            'subject': subject,
            'Kappa': cohen_kappa_score(g['y_true'], g[col]),
            'Macro_F1': f1_score(
                g['y_true'], g[col],
                average='macro', zero_division=0
            )
        })

    for (subject, night), g in pred.groupby(
        ['subject', 'night']
    ):

        night_rows.append({
            'Model': model,
            'subject': subject,
            'night': night,
            'Kappa': cohen_kappa_score(g['y_true'], g[col]),
            'Macro_F1': f1_score(
                g['y_true'], g[col],
                average='macro', zero_division=0
            )
        })

    # Pooled class-specific results
    report = classification_report(
        pred['y_true'],
        pred[col],
        labels=LABELS,
        target_names=NAMES,
        output_dict=True,
        zero_division=0
    )

    for name in NAMES:

        class_rows.append({
            'Model': model,
            'Class': name,
            'Precision': report[name]['precision'],
            'Recall': report[name]['recall'],
            'F1': report[name]['f1-score'],
            'Support': int(report[name]['support'])
        })

    # Confusion matrices
    cm = confusion_matrix(
        pred['y_true'], pred[col], labels=LABELS
    )

    cm_pct = cm / cm.sum(axis=1, keepdims=True) * 100

    filename = model.replace(' ', '_').replace('+', '_')

    pd.DataFrame(
        cm, index=NAMES, columns=NAMES
    ).to_csv(TABLE / f'{filename}_confusion_counts.csv')

    pd.DataFrame(
        cm_pct, index=NAMES, columns=NAMES
    ).to_csv(TABLE / f'{filename}_confusion_percent.csv')

# -----------------------------------------------------
# 5. Prepare comparison tables
# -----------------------------------------------------

subject_df = pd.DataFrame(subject_rows)
night_df = pd.DataFrame(night_rows)
class_df = pd.DataFrame(class_rows)
prior_df = pd.DataFrame(prior_records)

for model in models:

    s = subject_df[subject_df['Model'] == model]
    n = night_df[night_df['Model'] == model]

    summary_rows.append({
        'Model': model,
        'Participant_Kappa': s['Kappa'].mean(),
        'Participant_Macro_F1': s['Macro_F1'].mean(),
        'Night_Kappa': n['Kappa'].mean(),
        'Night_Macro_F1': n['Macro_F1'].mean()
    })

summary_df = pd.DataFrame(summary_rows)

# -----------------------------------------------------
# 6. Save results
# -----------------------------------------------------

pred.to_parquet(
    OUT / 'R1_C03_predictions.parquet',
    index=False
)

subject_df.to_csv(
    OUT / 'R1_C03_participant_metrics.csv',
    index=False
)

night_df.to_csv(
    OUT / 'R1_C03_night_metrics.csv',
    index=False
)

prior_df.to_csv(
    OUT / 'R1_C03_training_priors_weights.csv',
    index=False
)

summary_df.to_csv(
    TABLE / 'R1_C03_overall_performance.csv',
    index=False
)

class_df.to_csv(
    TABLE / 'R1_C03_class_specific_performance.csv',
    index=False
)

# -----------------------------------------------------
# 7. Display results
# -----------------------------------------------------

print('\n=== OVERALL PERFORMANCE ===')
print(summary_df.round(4).to_string(index=False))

print('\n=== CLASS-SPECIFIC PERFORMANCE ===')
print(class_df.round(4).to_string(index=False))

print('\n=== MEAN TRAINING PRIORS AND CLASS WEIGHTS ===')
print(
    prior_df.groupby('class')[
        ['training_prior', 'balanced_class_weight']
    ].mean().round(4)
)

print('\nAll results saved successfully.')
print('Results:', OUT)
print('Tables:', TABLE)
