


from pathlib import Path
import numpy as np
import pandas as pd

# =====================================================
# R1_C06 - Personalization weight and paired analysis
# =====================================================

ROOT = Path(__import__('sys').argv[1])
REV = ROOT

ORI = ROOT / 'bidsleep_results_v5_normalized_v15'

CKPT = REV / 'results' / 'R1_C01' / 'checkpoints'

OUT = REV / 'results' / 'R1_C06'
TABLE = REV / 'tables' / 'R1_C06'

OUT.mkdir(parents=True, exist_ok=True)
TABLE.mkdir(parents=True, exist_ok=True)

rng = np.random.default_rng(2026)

# -----------------------------------------------------
# 1. Load original personalization results
# -----------------------------------------------------

# 2. Load valid epochs and original fold assignments
# -----------------------------------------------------

epochs = pd.concat([

    pd.read_parquet(
        CKPT / f'fold_{fold}.parquet',
        columns=['subject', 'night', 'fold', 'y_true']
    )

    for fold in range(5)

], ignore_index=True)

assert len(epochs) == 197965

assert epochs['subject'].nunique() == 47

plan=[]
for (fold,subject),g in epochs.groupby(["fold","subject"]):
    nights=sorted(g.night.unique())
    for k in range(min(4,len(nights)-1)+1):
        plan.append(dict(subject=subject,fold=fold,k=k,test_night=nights[-1]))
pers=pd.DataFrame(plan)
fixed_subjects=set(pers.loc[pers.k.eq(4),"subject"])
assert len(pers)==213 and len(fixed_subjects)==31
# Class counts for each participant-night
night_counts = (
    epochs.groupby(['subject', 'night', 'y_true'])
    .size()
    .unstack(fill_value=0)
    .reindex(columns=[0, 1, 2, 3], fill_value=0)
)

# Training-pool counts for each fold
pool_counts = {}

for fold in range(5):

    pool_counts[fold] = (

        epochs.loc[
            epochs['fold'] != fold, 'y_true'
        ]

        .value_counts()

        .reindex([0, 1, 2, 3], fill_value=0)

        .to_numpy(dtype=float)
    )

# -----------------------------------------------------
# 3. Estimate nominal and class-weighted contributions
# -----------------------------------------------------

rows = []

for _, r in pers.iterrows():

    subject = r['subject']
    fold = int(r['fold'])
    K = int(r['k'])

    subject_counts = night_counts.loc[
        subject
    ].sort_index()

    assert subject_counts.index[-1] == r['test_night']

    calib_counts = (

        subject_counts.iloc[:K]

        .sum(axis=0)

        .to_numpy(dtype=float)
    )

    pool = pool_counts[fold]

    combined = pool + calib_counts

    class_weights = (
        combined.sum() / (4 * combined)
    )

    nominal_pool = pool.sum()

    nominal_calib = 3 * calib_counts.sum()

    nominal_share = (

        nominal_calib /

        (nominal_pool + nominal_calib)

        * 100
    )

    effective_pool = np.sum(
        pool * class_weights
    )

    effective_calib = np.sum(
        3 * calib_counts * class_weights
    )

    effective_share = (

        effective_calib /

        (effective_pool + effective_calib)

        * 100
    )

    rows.append({

        'subject': subject,
        'fold': fold,
        'K': K,

        'fixed_sample':
            subject in fixed_subjects,

        'pool_epochs':
            int(pool.sum()),

        'calibration_epochs':
            int(calib_counts.sum()),

        'nominal_weight_percent':
            nominal_share,

        'class_adjusted_weight_percent':
            effective_share
    })

weight_df = pd.DataFrame(rows)

weight_df.to_csv(
    OUT / 'R1_C06_participant_weight_details.csv',
    index=False
)

# -----------------------------------------------------
# 4. Weight comparison: fixed sample
# -----------------------------------------------------

fixed_weight = weight_df[
    weight_df['fixed_sample']
]

weight_summary = fixed_weight.groupby('K').agg(

    Participants=('subject', 'nunique'),

    Mean_calibration_epochs=(
        'calibration_epochs', 'mean'
    ),

    Mean_nominal_weight_percent=(
        'nominal_weight_percent', 'mean'
    ),

    Mean_class_adjusted_weight_percent=(
        'class_adjusted_weight_percent', 'mean'
    ),

    Minimum_adjusted_weight_percent=(
        'class_adjusted_weight_percent', 'min'
    ),

    Maximum_adjusted_weight_percent=(
        'class_adjusted_weight_percent', 'max'
    )

).reset_index()

weight_summary.to_csv(
    TABLE / 'R1_C06_weight_summary.csv',
    index=False
)

print('=== FIXED SAMPLE WEIGHT SUMMARY ===')

print(
    weight_summary.round(4).to_string(index=False)
)

# -----------------------------------------------------
