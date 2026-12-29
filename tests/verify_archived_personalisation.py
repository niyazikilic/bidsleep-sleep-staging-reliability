"""Verify an existing private archive; no new RF fits or changes to the archive."""
import argparse
import json
import sys
from pathlib import Path
import pandas as pd

root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(root / "src"))
from personalisation import validate_checkpoint, bootstrap_summary, paired_summary
from cumulative_training_experiment import get_feature_cols

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--data", type=Path, required=True)
parser.add_argument("--archive", type=Path, required=True)
parser.add_argument("--k0", type=Path, required=True, help="K0_chronological_verified.csv from the portable run")
parser.add_argument("--out", type=Path, required=True)
args = parser.parse_args()
assert args.out.resolve() != args.archive.resolve(), "Never overwrite the historical archive."
args.out.mkdir(parents=True, exist_ok=True)
config = json.loads((args.archive / "run_config.json").read_text())
full = pd.read_parquet(args.data)
features = get_feature_cols(full)
df = full.dropna(subset=features + ["expert_label"]).reset_index(drop=True)
k0 = pd.read_csv(args.k0)
assert len(k0) == 47 and k0.subject.is_unique and k0.k.eq(0).all()
rows = k0.to_dict("records")
expected = set()
for row in k0.itertuples(index=False):
    g = df[df.subject == row.subject].sort_values(["night", "epoch"])
    nights = sorted(g.night.unique())
    test = g[g.night == nights[-1]]
    for k in range(1, min(4, len(nights)-1)+1):
        filename = f"fold{row.fold}_{row.subject}_K{k}.npz"
        expected.add(filename)
        rows.append(validate_checkpoint(args.archive/"checkpoints"/filename,
                    config["config_id"], row.subject, int(row.fold), k, test, nights[:k]))
        if len(expected) % 20 == 0:
            print(f"Verified {len(expected)}/166 checkpoints")
assert len(expected) == 166
assert {p.name for p in (args.archive/"checkpoints").glob("*.npz")} == expected
result = pd.DataFrame(rows).sort_values(["fold","subject","k"]).reset_index(drop=True)
assert len(result) == 213
reference = pd.read_csv(args.archive/"personalisation_chronological_FINAL.csv").sort_values(["fold","subject","k"]).reset_index(drop=True)
pd.testing.assert_frame_equal(result[reference.columns], reference, check_exact=False, check_dtype=False, atol=1e-12, rtol=0)
bootstrap_summary(result, args.out, False)
bootstrap_summary(result, args.out, True)
paired_summary(result, args.out)
for name in ["personalisation_summary_FIXED.csv", "personalisation_summary_VARIABLE.csv", "personalisation_paired_FIXED.csv"]:
    pd.testing.assert_frame_equal(pd.read_csv(args.out/name), pd.read_csv(args.archive/name), check_exact=False, check_dtype=False, atol=1e-12, rtol=0)
    print("PASS:", name)
result.to_csv(args.out/"personalisation_chronological_FINAL.csv", index=False)
print("PASS: all 166 archived checkpoints and all 213 metric rows verified.")
