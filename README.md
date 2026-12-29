# Evaluating the Reliability of Individual Sleep Staging Performance Across Multiple Nights

Biomedical Physics & Engineering Express — manuscript BPEX-107528. **Revision reproducibility package, version 2.0.0.**

This repository reproduces the four-stage wearable sleep-staging analyses (Wake, Light, Deep, REM), including the random forest (RF), posterior-score HMM/Viterbi post-processing, repeated-night reliability, variance decomposition, cumulative training, and participant-specific calibration.

## Data and environment

The public dataset is available at https://doi.org/10.13026/rees-1092 (PhysioNet). Download and extract the dataset separately. The original run used the 1.0.0 directory; the cited 1.0.1 release updated the author list. Do not assume raw ZIP checksums are identical. The original normalized feature table contained 204,353 labelled epochs across 241 nights from 47 participants, including 197,965 complete epochs and 46 features. Do not upload subject-level records or predictions to the repository.

Original training environment: Python 3.13.18, NumPy 2.4.6, pandas 2.2.3, scikit-learn 1.6.1. The revision analysis also recorded pingouin 0.5.5 and statsmodels 0.15.0. The observed dependency versions from the successful verification runtime are recorded in requirements.txt. If a recorded version is unavailable, stop rather than silently replacing it. Install into a dedicated environment, not an active notebook running another experiment.

## Reproduction

All commands assume the repository root as the current directory. Use a private, persistent work directory, e.g. a mounted Google Drive folder. Do not reuse a work directory from a different data file or software environment.

```bash
python -m pip install -r requirements.txt
python run.py prepare --raw /path/to/extracted-dataset --data /private/features.parquet --work /private/work
# Pilot: train only fold 0; CPU, not GPU.
python run.py baseline --data /private/features.parquet --work /private/work --fold 0
# Resume or complete all five folds.
python run.py baseline --data /private/features.parquet --work /private/work
python run.py analyses --data /private/features.parquet --work /private/work
python run.py cumulative --data /private/features.parquet --work /private/work
# First check K=0; then pilot one calibration fit; then resume all.
python run.py personalisation --data /private/features.parquet --work /private/work --max-new-fits 0
python run.py personalisation --data /private/features.parquet --work /private/work --max-new-fits 1
python run.py personalisation --data /private/features.parquet --work /private/work --max-new-fits -1
```

Unnormalised K=7 sensitivity (separate work directory):

```bash
python run.py prepare --raw /path/to/extracted-dataset --data /private/features_unnorm.parquet --work /private/unnorm --unnormalised
python run.py cumulative --data /private/features_unnorm.parquet --work /private/unnorm --k 7
```

Baseline fits use subject-wise GroupKFold, 150 trees, max depth 10, balanced class weights and seed 42. StandardScaler is fitted only on training epochs. Viterbi transitions and start probabilities are estimated only from training nights with Laplace alpha=1; decoding uses chronological epochs. The calibration protocol uses the last eligible night as test, the first K eligible nights as calibration, and weight 3 for calibration epochs. The 166 K=1–4 fits can be resumed; do not mix historical checkpoints with the portable run schema. Baseline checkpoints include training-only transition matrices and class counts.

### Fresh-fold comparison

Run `python tests/compare_fold.py /private/work/results/R1_C01/checkpoints/fold_0.parquet /private/archive/fold_0.parquet` after the pilot. The archived prediction file is not distributed here.

## Outputs

| Manuscript item | Command / generated result |
|---|---|
| Table 1 (recording and label characteristics) | baseline/summarise: night statistics and class distribution. Demographics require source dataset metadata. |
| Figure 1 / Table A1 | analyses: R2_C02 reliability and agreement bootstrap |
| Figure 2 / ICC | analyses: mixed-model variance and ICC cluster bootstrap |
| Table 2 | cumulative: normalized and K=7 unnormalised results |
| Figure 3 | personalisation: variable sample and fixed cohort, paired comparisons |
| Tables 3–4 | baseline/summarise: raw, moving mode, HMM, class-specific scores and confusion matrix |
| Table 5 | analyses: prior-scaled HMM sensitivity |
| Figure A1 | analyses: fixed cohort and single-reference sensitivity |

Raster figures are saved at 600 dpi, with vector PDFs. No overall titles are embedded in plots. Aggregate reference CSVs are in expected_results/ (not input training data).

## Reproduction verification (29 December 2026)

The verification used the original normalized and unnormalized v15 feature tables, in a separate Colab output directory. It did not overwrite the historical results.

- **Baseline**: all five RF fits were trained anew. The 197,965 test epochs, labels and RF/HMM class predictions matched the archived predictions exactly. Maximum posterior difference across folds: 4.44e-16. Participant mean kappa was 0.301092 / 0.367917 and macro-F1 0.476323 / 0.539901 (RF / RF+HMM).
- **Cumulative training**: all 35 K-by-fold fits (K=1–7) were repeated. Both participant-mean performance metrics and their bootstrap intervals matched the historical CSVs exactly (maximum difference 0.0).
- **Unnormalized K=7 sensitivity**: all five fits were repeated. Kappa 0.265275 (0.243763–0.285710) and macro-F1 0.444099 (0.424352–0.462021) matched the archived values at the reported precision.
- **Statistical analyses**: the complete analysis entry point ran successfully from the new OOF predictions, including ICC, variance decomposition, reliability/participant-cluster bootstrap, exploratory mixed models, prior-scaled emissions, fixed-cohort sensitivity and calibration weights. Figures 1, 2 and A1 were regenerated.
- **Personalisation**: K=0 was checked for all 47 participants against the chronological OOF predictions. One K=1 calibration model was freshly trained; all epoch keys, labels, raw and smoothed predictions matched, maximum posterior difference 3.33e-16, transition and initial-probability difference zero. All 166 archived nonzero-K checkpoints were then validated individually (including Viterbi replay), the 213-row result table and all three aggregate summaries reproduced within absolute tolerance 1e-12, and Figure 3 regenerated. The other 165 calibration models were not fitted again in the verification run.
- **Raw sensor preprocessing**: the feature extraction implementation is included, but the final verification began with the archived feature tables. Raw files were not reprocessed end-to-end in this verification. The archived normalized feature-table SHA-256 is 777a285093c657946fe35e9a5fd1292ff5331f9870dedd75003a86d298f1cbcc. A re-encoded parquet may differ in bytes despite equal rows; verify content and metadata rather than relying only on byte hashes.
- **Table 3 intervals**: the portable entry point uses a fresh deterministic bootstrap RNG. The original notebook's historical RNG state gave slightly different CI endpoints. Point estimates agree exactly; the fresh-seed intervals must be reconciled with the final manuscript before publication.
- The final unnormalized sensitivity uses K=7 only; no full unnormalized K curve was verified for the final cohort.

The fresh training and archived-checkpoint validation are distinct forms of verification. Aggregate reference results are provided; the underlying participant records and model checkpoints are not published.
