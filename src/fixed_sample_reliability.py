

from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# =====================================================
# R1_C05 - Fixed-sample reliability sensitivity analysis
# =====================================================

ROOT = Path(__import__('sys').argv[1])

SOURCE = ROOT / 'results' / 'R1_C01'
OUT = ROOT / 'results' / 'R1_C05'
TABLE = ROOT / 'tables' / 'R1_C05'
FIG = ROOT / 'figures' / 'R1_C05'

for folder in [OUT, TABLE, FIG]:
    folder.mkdir(parents=True, exist_ok=True)

N_BOOT = 1000
SEED = 2026

rng = np.random.default_rng(SEED)

# -----------------------------------------------------
# 1. Load existing R1_C01 results
# -----------------------------------------------------

night = pd.read_csv(
    SOURCE / 'R1_C01_per_night_RF_vs_HMM.csv'
)

original = pd.read_csv(
    SOURCE / 'R1_C01_reliability_comparison.csv'
)

required = {
    'subject', 'night', 'kappa_rf', 'kappa_hmm'
}

assert required.issubset(night.columns)

assert night['subject'].nunique() == 47
assert len(night) == 241

assert not night.duplicated(
    ['subject', 'night']
).any()

assert np.isfinite(
    night[['kappa_rf', 'kappa_hmm']]
).all().all()

night = night.sort_values(
    ['subject', 'night']
).reset_index(drop=True)

counts = night.groupby('subject')['night'].nunique()

# -----------------------------------------------------
# 2. Sample-size and reference-night summary
# -----------------------------------------------------

sample_rows = []

for N in range(1, 8):

    naive_eligible = counts[counts >= N]
    eligible = counts[counts >= N + 1]

    remaining = eligible - N

    sample_rows.append({

        'N': N,

        'Naive_n': len(naive_eligible),

        'Leave_N_out_n': len(eligible),

        'Reference_nights_min':
            remaining.min() if len(remaining) else np.nan,

        'Reference_nights_mean':
            remaining.mean() if len(remaining) else np.nan,

        'Reference_nights_max':
            remaining.max() if len(remaining) else np.nan
    })

sample_df = pd.DataFrame(sample_rows)

sample_df.to_csv(
    TABLE / 'R1_C05_sample_sizes_reference_nights.csv',
    index=False
)

print('=== SAMPLE SIZE AND REFERENCE NIGHTS ===')
print(sample_df.round(3).to_string(index=False))

# -----------------------------------------------------
# 3. Fixed participant sample
# -----------------------------------------------------

fixed_subjects = counts[counts >= 6].index.tolist()

assert len(fixed_subjects) == 21

fixed = night[
    night['subject'].isin(fixed_subjects)
].copy()

print('\n=== FIXED SAMPLE ===')

print('Participants:', len(fixed_subjects))
print('Nights:', len(fixed))

print(
    'Night-count distribution:',
    counts.loc[fixed_subjects].value_counts()
    .sort_index().to_dict()
)

# -----------------------------------------------------
# 4. Pearson correlation across participants
# -----------------------------------------------------

def rowwise_pearson(x, y):

    xc = x - x.mean(axis=1, keepdims=True)
    yc = y - y.mean(axis=1, keepdims=True)

    numerator = np.sum(xc * yc, axis=1)

    denominator = np.sqrt(
        np.sum(xc**2, axis=1) *
        np.sum(yc**2, axis=1)
    )

    return np.divide(
        numerator,
        denominator,
        out=np.full(len(x), np.nan),
        where=denominator > 0
    )

# -----------------------------------------------------
# 5. Paired random night selection
# -----------------------------------------------------

MODELS = {
    'Raw RF': 'kappa_rf',
    'RF+HMM': 'kappa_hmm'
}

# Identical night selections for both models.
# The last permuted night is held as an independent
# single-night reference in the fixed-reference analysis.

permutations = {}

for subject in fixed_subjects:

    m = int(counts.loc[subject])

    permutations[subject] = np.argsort(
        rng.random((N_BOOT, m)),
        axis=1
    )

rows = []

for model, metric in MODELS.items():

    for N in range(1, 6):

        estimates = []
        remaining_refs = []
        single_refs = []

        for subject in fixed_subjects:

            values = fixed.loc[
                fixed['subject'] == subject, metric
            ].to_numpy()

            ordered = values[
                permutations[subject]
            ]

            # N estimation nights
            estimates.append(
                ordered[:, :N].mean(axis=1)
            )

            # All independent remaining nights
            remaining_refs.append(
                ordered[:, N:].mean(axis=1)
            )

            # Same independent reference night
            # across all N in each repetition
            single_refs.append(
                ordered[:, -1]
            )

        est = np.column_stack(estimates)

        ref_all = np.column_stack(remaining_refs)

        ref_one = np.column_stack(single_refs)

        for design, ref in [

            ('Fixed sample', ref_all),

            ('Fixed sample + single reference', ref_one)

        ]:

            r = rowwise_pearson(est, ref)
            r = r[np.isfinite(r)]

            if len(r) == 0:
                raise ValueError(
                    'No valid Pearson correlations'
                )

            rows.append({

                'Model': model,
                'Design': design,
                'N': N,
                'Participants': len(fixed_subjects),
                'Valid_iterations': len(r),
                'Mean_r': r.mean(),
                'CI_lower': np.percentile(r, 2.5),
                'CI_upper': np.percentile(r, 97.5)
            })

        print(f'{model} | N={N} completed')

fixed_results = pd.DataFrame(rows)

# -----------------------------------------------------
# 6. Combine with original variable-sample results
# -----------------------------------------------------

variable = original.dropna(
    subset=['corrected_correlation_mean']
).copy()

variable = variable.rename(columns={

    'n_nights': 'N',
    'n_eligible_subjects_corrected': 'Participants',
    'corrected_correlation_mean': 'Mean_r',
    'corrected_ci_lower': 'CI_lower',
    'corrected_ci_upper': 'CI_upper'

})

variable['Design'] = 'Variable sample'

variable = variable[[
    'Model', 'Design', 'N', 'Participants',
    'Mean_r', 'CI_lower', 'CI_upper'
]]

variable['Participants'] = variable[
    'Participants'
].astype(int)

comparison = pd.concat(
    [variable, fixed_results],
    ignore_index=True
)

comparison.to_csv(
    TABLE / 'R1_C05_reliability_comparison.csv',
    index=False
)

fixed_results.to_csv(
    OUT / 'R1_C05_fixed_sample_results.csv',
    index=False
)

pd.DataFrame({
    'subject': fixed_subjects,
    'n_nights': counts.loc[fixed_subjects].to_numpy()
}).to_csv(
    OUT / 'R1_C05_fixed_participants.csv',
    index=False
)

print('\n=== FIXED-SAMPLE RESULTS ===')

print(
    fixed_results.round(4).to_string(index=False)
)

# -----------------------------------------------------
# 7. Prepare comparison figure
# -----------------------------------------------------

styles = {

    'Variable sample': {
        'color': 'black',
        'marker': 'o',
        'linestyle': '-'
    },

    'Fixed sample': {
        'color': 'dimgray',
        'marker': 's',
        'linestyle': '--'
    },

    'Fixed sample + single reference': {
        'color': '#4575B4',
        'marker': '^',
        'linestyle': ':'
    }
}

fig, axes = plt.subplots(
    1, 2,
    figsize=(10, 4.5),
    sharey=True
)

for ax, model, panel in zip(
    axes, MODELS.keys(), ['(a)', '(b)']
):

    subset = comparison[
        comparison['Model'] == model
    ]

    for design, style in styles.items():

        g = subset[
            subset['Design'] == design
        ].sort_values('N')

        ax.plot(
            g['N'],
            g['Mean_r'],
            linewidth=1.5,
            markersize=5,
            label=design,
            **style
        )

        ax.fill_between(
            g['N'].to_numpy(),
            g['CI_lower'].to_numpy(),
            g['CI_upper'].to_numpy(),
            color=style['color'],
            alpha=0.10
        )

    ax.axhline(
        0.8,
        color='gray',
        linestyle='-.',
        linewidth=1,
        label='Reference threshold (r = 0.80)'
    )

    ax.text(
        0.03, 0.96, panel,
        transform=ax.transAxes,
        ha='left', va='top',
        fontweight='bold'
    )

    ax.set_xlabel('Number of nights (N)')
    ax.set_xticks(range(1, 7))

    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)

axes[0].set_ylabel('Pearson correlation (r)')

handles, labels = axes[0].get_legend_handles_labels()

fig.legend(
    handles, labels,
    loc='lower center',
    ncol=2,
    frameon=False,
    fontsize=9
)

fig.tight_layout(rect=[0, 0.14, 1, 1])

for ext in ['png', 'tiff', 'pdf']:

    path = FIG / f'R1_C05_Fixed_Sample_Reliability.{ext}'

    kwargs = dict(
        dpi=600,
        bbox_inches='tight'
    )

    if ext == 'tiff':
        kwargs['pil_kwargs'] = {
            'compression': 'tiff_lzw'
        }

    fig.savefig(path, **kwargs)

plt.show()

print('\nAll results saved successfully.')
print('Results:', OUT)
print('Tables:', TABLE)
print('Figures:', FIG)
