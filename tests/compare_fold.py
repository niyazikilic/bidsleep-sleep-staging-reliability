"""Compare a fresh OOF fold with the archived revision reference in a private folder."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import cohen_kappa_score,f1_score

p=argparse.ArgumentParser(description=__doc__)
p.add_argument("fresh",type=Path);p.add_argument("reference",type=Path)
a=p.parse_args()
keys=["subject","night","epoch"]
x,y=(pd.read_parquet(q).sort_values(keys).reset_index(drop=True) for q in [a.fresh,a.reference])
assert x[keys].equals(y[keys]) and np.array_equal(x.y_true,y.y_true), "Different test rows or labels"
assert np.array_equal(x.fold,y.fold), "Fold mismatch"
print("Test epochs:",len(x),"participants:",x.subject.nunique())
max_prob=np.max(np.abs(x[[f"prob_{j}" for j in range(4)]].values-y[[f"prob_{j}" for j in range(4)]].values))
print("Maximum probability difference:",max_prob)
for m in ["rf","hmm"]:
    col=f"pred_{m}"
    mismatch=int((x[col]!=y[col]).sum())
    print(f"{m}: label mismatches={mismatch}; kappa={cohen_kappa_score(x.y_true,x[col]):.9f}; macro-F1={f1_score(x.y_true,x[col],average='macro',zero_division=0):.9f}")
    assert mismatch==0, f"{m} predictions differ from reference"
assert max_prob<1e-12,"Probability mismatch"
print("PASS: identical test sets and predictions; probabilities match within 1e-12.")
