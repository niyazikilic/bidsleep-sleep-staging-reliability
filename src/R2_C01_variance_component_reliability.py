"""Model-implied reliability of adjusted N-night means and correlations with independent M-night means.
Usage: python R2_C01_variance_component_reliability.py R1_C01_ICC_variance_comparison.csv OUTPUT_DIR
Input: verified R1_C01 variance component summary (47 participants, 241 nights).
Assumes independent, homoscedastic night-level residuals conditional on participant and night order.
"""
import math, csv, sys
from pathlib import Path
source=Path(sys.argv[1])
out=Path(sys.argv[2])
out.mkdir(parents=True,exist_ok=True)
rows=[]
with source.open() as f:
    for row in csv.DictReader(f):
        b=float(row['Between_subject_variance'])
        w=float(row['Within_subject_variance'])
        assert int(row['Participants'])==47 and int(row['Nights'])==241 and b>0 and w>0
        def reliability(n): return b/(b+w/n)
        assert math.isclose(reliability(1),float(row['Mixed_model_ICC']),rel_tol=1e-9)
        for n in range(1,8):
            rn=reliability(n)
            r1=reliability(1)
            rows.append(dict(Model=row['Model'],N=n,Mixed_model_ICC=r1,
                             Reliability_mean_N=rn,
                             Model_implied_r_N_vs_1=math.sqrt(rn*r1) if n<=6 else '',
                             Maximum_model_implied_r_vs_1=math.sqrt(r1)))
dest=out/'R2_C01_variance_component_reliability.csv'
with dest.open('w',newline='') as f:
    writer=csv.DictWriter(f,fieldnames=rows[0].keys())
    writer.writeheader()
    writer.writerows(rows)
print(dest.read_text())
