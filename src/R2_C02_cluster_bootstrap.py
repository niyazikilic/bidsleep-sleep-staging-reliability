"""Conditional participant-cluster bootstrap of non/overlapping performance-estimate correlations.
Usage: python script.py R1_C01_per_night_RF_vs_HMM.csv R1_C01_reliability_comparison.csv OUTPUT_DIR
Uses same 1000 night selections as R1_C01; 2000 draws of whole eligible participant clusters,
with replacement. Each draw is held fixed across all 1000 night allocations; mean Pearson r
and MAE over allocations are computed. OOF predictions are held fixed; no model retraining.
"""
import os
os.environ["OPENBLAS_NUM_THREADS"]="1"
os.environ["OMP_NUM_THREADS"]="1"
import sys
from pathlib import Path
import numpy as np
import pandas as pd
SPLITS=1000; B=2000; SEED_SPLITS=2026; SEED_BOOT=2027
src=Path(sys.argv[1]); baseline=Path(sys.argv[2]); out=Path(sys.argv[3]); out.mkdir(parents=True,exist_ok=True)
d=pd.read_csv(src)
assert len(d)==241 and d.subject.nunique()==47
assert not d.duplicated(["subject","night"]).any()
assert np.isfinite(d[["kappa_rf","kappa_hmm"]]).all().all()
groups={s:g[["kappa_rf","kappa_hmm"]].to_numpy() for s,g in d.groupby("subject",sort=True)}
old=pd.read_csv(baseline) if baseline.is_file() else None
rg=np.random.default_rng(SEED_SPLITS); rb=np.random.default_rng(SEED_BOOT)
records=[]
for design in ["naive","corrected"]:
    for n in range(1,8 if design=="naive" else 7):
        eligible=[v for v in groups.values() if len(v)>=n+(design=="corrected")]
        p=len(eligible)
        E=np.empty((SPLITS,p,2)); R=np.empty_like(E)
        for k in range(SPLITS):
            for i,g in enumerate(eligible):
                m=np.ones(len(g),bool); m[rg.choice(len(g),n,replace=False)]=False
                E[k,i]=g[~m].mean(axis=0)
                R[k,i]=(g if design=="naive" else g[m]).mean(axis=0)
        # Resample the identical eligible clusters for both pipelines.
        W=rb.multinomial(p,np.ones(p)/p,size=B).astype(float)/p
        for j,model in enumerate(["Raw RF","RF+HMM"]):
            x=E[:,:,j]; y=R[:,:,j]
            xc=x-x.mean(1,keepdims=True); yc=y-y.mean(1,keepdims=True)
            rs=(xc*yc).sum(1)/np.sqrt((xc*xc).sum(1)*(yc*yc).sum(1))
            point=rs.mean()
            nightlo,nighthi=np.percentile(rs,[2.5,97.5])
            if old is not None:
                ref=old[(old.Model==model)&(old.n_nights==n)].iloc[0]
                assert np.allclose([point,nightlo,nighthi],[ref[f"{design}_correlation_mean"],ref[f"{design}_ci_lower"],ref[f"{design}_ci_upper"]],atol=1e-12,rtol=0)
            absd=np.abs(x-y)
            mae=absd.mean()
            # Weighted Pearson correlation for each participant-resample and each allocation.
            mx=W@xc.T; my=W@yc.T
            vx=W@(xc*xc).T-mx*mx; vy=W@(yc*yc).T-my*my
            cv=W@(xc*yc).T-mx*my
            valid=(vx>1e-14)&(vy>1e-14)
            rr=np.full_like(cv,np.nan)
            rr[valid]=np.clip(cv[valid]/np.sqrt(vx[valid]*vy[valid]),-1,1)
            count=valid.sum(1); rboot=np.divide(np.nansum(rr,axis=1),count,out=np.full(B,np.nan),where=count>0)
            # MAE averages absolute differences across participants and selections.
            maeboot=W@absd.mean(0)
            rblo,rbhi=np.nanpercentile(rboot,[2.5,97.5])
            mblo,mbhi=np.percentile(maeboot,[2.5,97.5])
            records.append(dict(Model=model,Design=design,N=n,Participants=p,Night_selections=SPLITS,
                Participant_bootstrap_replicates=B,Valid_bootstrap_replicates=int(np.isfinite(rboot).sum()),
                Min_valid_splits_in_valid_bootstrap=int(count[count>0].min()),
                Pearson_r=point,Night_selection_lower=nightlo,Night_selection_upper=nighthi,
                Participant_bootstrap_r_lower=rblo,Participant_bootstrap_r_upper=rbhi,
                MAE_kappa=mae,Participant_bootstrap_MAE_lower=mblo,Participant_bootstrap_MAE_upper=mbhi))
            print(f"{model:7s} {design:9s} N={n}: r={point:.3f} ({rblo:.3f}, {rbhi:.3f}), MAE={mae:.3f} ({mblo:.3f}, {mbhi:.3f})",flush=True)
res=pd.DataFrame(records)
res.to_csv(out/"R2_C02_reliability_agreement_bootstrap.csv",index=False)
res[res.Design=="corrected"].to_csv(out/"R2_C02_leave_N_out_summary.csv",index=False)
if old is not None: print("All point estimates and night-selection intervals reproduce R1_C01.",flush=True)
parts=[]
for design in ["naive","corrected"]:
    part=res[res.Design.eq(design)][["Model","N","Participants","Pearson_r","Night_selection_lower","Night_selection_upper"]].rename(columns={"N":"n_nights","Participants":f"n_eligible_subjects_{design}","Pearson_r":f"{design}_correlation_mean","Night_selection_lower":f"{design}_ci_lower","Night_selection_upper":f"{design}_ci_upper"})
    parts.append(part)
parts[0].merge(parts[1],on=["Model","n_nights"],how="outer").sort_values(["Model","n_nights"]).to_csv(out/"R1_C01_reliability_comparison.csv",index=False)

