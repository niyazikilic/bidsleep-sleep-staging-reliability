
# ==========================================================
# BPEX REVISION - R1_C01
# RAW RF vs RF+HMM: ICC ve Varyans Ayrıştırması
# ==========================================================

from pathlib import Path
import sys
import pandas as pd
import numpy as np
import pingouin
import statsmodels

# 1. Drive bağlantısı

# 2. Klasör tanımları
ROOT = Path(sys.argv[1])
REV_DIR = ROOT
CODE_DIR = Path(__file__).parent

OUT = REV_DIR / 'results' / 'R1_C01'
TABLE_DIR = REV_DIR / 'tables' / 'R1_C01'

OUT.mkdir(parents=True, exist_ok=True)
TABLE_DIR.mkdir(parents=True, exist_ok=True)

sys.path.insert(0, str(CODE_DIR))

# 3. Kütüphane sürümleri
print('Pandas:', pd.__version__)
print('Pingouin:', pingouin.__version__)
print('Statsmodels:', statsmodels.__version__)

# 4. Orijinal istatistiksel analiz fonksiyonları
from variability_analysis import (
    compute_icc,
    fit_mixed_model,
    variance_decomposition
)

# 5. Kayıtlı gece bazlı sonuçları yükle
night_results = pd.read_csv(
    OUT / 'R1_C01_per_night_RF_vs_HMM.csv'
)

assert len(night_results) == 241
assert night_results['subject'].nunique() == 47

print('\nKatılımcı:', night_results['subject'].nunique())
print('Gece:', len(night_results))

# 6. Her iki model için analiz
summary_rows = []
icc_tables = []

for model in ['rf', 'hmm']:

    metric = f'kappa_{model}'

    # Mixed-effects model
    mixed_result = fit_mixed_model(
        night_results,
        metric=metric
    )

    # Varyans bileşenleri
    var = variance_decomposition(mixed_result)

    # Klasik ICC
    classic_icc, min_nights = compute_icc(
        night_results,
        metric=metric
    )

    classic_icc['Model'] = model.upper()
    icc_tables.append(classic_icc)

    # Pingouin sürüm uyumluluğu
    icc_1_1 = classic_icc.loc[
        classic_icc['Type'].isin(['ICC1', 'ICC(1,1)']),
        'ICC'
    ].iloc[0]

    summary_rows.append({
        'Model': 'Raw RF' if model == 'rf' else 'RF+HMM',
        'Participants': night_results['subject'].nunique(),
        'Nights': len(night_results),
        'Between_subject_variance':
            var['var_between_subject'],
        'Within_subject_variance':
            var['var_within_subject'],
        'Mixed_model_ICC':
            var['icc_from_mixed_model'],
        'Between_subject_percent':
            100 - var['pct_variance_within_subject'],
        'Within_subject_percent':
            var['pct_variance_within_subject'],
        'ICC_1_1': icc_1_1,
        'Night_order_p':
            mixed_result.pvalues['night_order'],
        'Converged':
            mixed_result.converged
    })

    print(f'\n=== {model.upper()} ===')
    print(mixed_result.summary())

# 7. Karşılaştırma tablosu
summary = pd.DataFrame(summary_rows)

# 8. Sonuçları kaydet
summary.to_csv(
    OUT / 'R1_C01_ICC_variance_comparison.csv',
    index=False
)

summary.round(6).to_csv(
    TABLE_DIR / 'R1_C01_ICC_variance_table.csv',
    index=False
)

pd.concat(icc_tables, ignore_index=True).to_csv(
    OUT / 'R1_C01_classical_ICC.csv',
    index=False
)

# 9. Nihai sonuçlar
print('\n=== RF vs RF+HMM ===')
print(summary.round(6).to_string(index=False))

print('\nTüm sonuçlar Drive klasörlerine kaydedildi.')
