# Pilot test
Run a fresh fold with the recorded environment. Compare against the private archived fold using:
```
python tests/compare_fold.py /private/work/results/R1_C01/checkpoints/fold_0.parquet /private/archive/fold_0.parquet
```
Expected fold 0: 38,674 valid test epochs from 10 participants. This tool checks epoch keys, true labels, fold IDs, raw and HMM predictions, and posterior probabilities to absolute tolerance 1e-12. All five freshly trained folds passed this verifier on 29 December 2026; maximum absolute posterior deviation was 4.44e-16. The archived files are not distributed.

## Archived personalisation verification

For researchers with an existing private archive, the following command implements the archive validation used for the revision. It is optional; fresh reproduction does not require the archive.

```bash
python tests/verify_archived_personalisation.py --data /private/features.parquet --archive /private/original_personalisation --k0 /private/work/results/FINAL_HMM_PERSONALISATION_RECHECK/K0_chronological_verified.csv --out /private/verified
```

All 166 checkpoint and 213 metric rows passed the equivalent notebook test on 29 December 2026. This script is the portable form of that audit; it is not a replacement for independent retraining.
