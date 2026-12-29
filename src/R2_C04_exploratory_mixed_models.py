"""Exploratory night-level random-intercept REML models, using the original feature table and R1_C01 OOF night metrics.
Usage: python script.py full_feature_table_v15.parquet R1_C01_per_night_RF_vs_HMM.csv OUTPUT_DIR
No refits of classifier; no raw sensor signals required.
Within-person centered covariates: three stage proportions per 10 percentage points (Light omitted),
known-label feature-table duration (hours), complete-feature epoch proportion per 10 percentage points.
REML is solved by profiled GLS for random-intercept covariance; independently checked against dense GLS.
"""
import os
os.environ["OPENBLAS_NUM_THREADS"]="1"
os.environ["OMP_NUM_THREADS"]="1"
import sys, json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar
from scipy.linalg import cho_factor,cho_solve
from scipy.stats import norm
import scipy
src,metrics,out=map(Path,sys.argv[1:4]);out.mkdir(exist_ok=True,parents=True)
d=pd.read_parquet(src)
base=["hr_mean","hr_std","hr_min","hr_max","hr_range","hr_median","hr_iqr",
      "hr_rmssd_approx","hr_mad_approx","motion_mag_mean","motion_mag_std",
      "motion_activity_mean","motion_activity_std","motion_activity_max"]
features=base+[c for c in d if c.endswith("_win_mean") or c.endswith("_win_std")]
key=["subject","night"]
assert len(features)==46 and len(d)==204353 and d.expert_label.isin([0,1,2,3]).all()
assert not d.duplicated(key+["epoch"]).any()
v=d.dropna(subset=features+["expert_label"])
assert len(v)==197965 and np.isfinite(v[features]).all().all()
assert v.expert_label.value_counts().sort_index().tolist()==[20788,87941,37429,51807]
g=d.groupby(key).size().rename("known_label_epochs").to_frame()
g["valid_epochs"]=v.groupby(key).size()
p=pd.crosstab([v.subject,v.night],v.expert_label).reindex(columns=[0.,1.,2.,3.],fill_value=0)
p=p.div(p.sum(axis=1),axis=0)
p.columns=["wake_prop","light_prop","deep_prop","rem_prop"]
g=g.join(p)
g["labelled_duration_h"]=g.known_label_epochs*30/3600
g["feature_completeness"]=g.valid_epochs/g.known_label_epochs
o=pd.read_csv(metrics)
a=o.merge(g.reset_index(),on=key,how="inner",validate="one_to_one").sort_values(key).reset_index(drop=True)
assert len(a)==241 and a.subject.nunique()==47 and (a.valid_epochs==a.n_epochs).all()
assert a.valid_epochs.sum()==197965 and a.known_label_epochs.sum()==204353
a["night_order"]=a.groupby("subject").cumcount()
covariates={"wake_prop":10,"deep_prop":10,"rem_prop":10,"labelled_duration_h":1,"feature_completeness":10}
for c,scale in covariates.items():
    a[c+"_within"]=(a[c]-a.groupby("subject")[c].transform("mean"))*scale
a.to_csv(out/"R2_C04_night_covariates.csv",index=False)
Z=pd.get_dummies(a.subject,dtype=float).to_numpy()
sizes=Z.sum(0);n=len(a)
identity=np.eye(n);ZZ=Z@Z.T

def fit_reml(y,X):
    n,p=X.shape
    assert np.linalg.matrix_rank(X)==p
    XY=np.column_stack([X,y])
    zxy=Z.T@XY
    def profile(t,full=False,dense=False):
        lam=np.expm1(t)
        if dense:
            cf=cho_factor(identity+lam*ZZ,lower=True,check_finite=False)
            inv=cho_solve(cf,XY,check_finite=False)
            ld=2*np.log(np.diag(cf[0])).sum()
        else:
            inv=XY-Z@((lam/(1+lam*sizes))[:,None]*zxy)
            ld=np.log1p(lam*sizes).sum()
        A=X.T@inv[:,:p]
        beta=np.linalg.solve(A,X.T@inv[:,p])
        err=y-X@beta
        inv_err=inv[:,p]-inv[:,:p]@beta
        q=err@inv_err
        sig2=q/(n-p)
        objective=(n-p)*(np.log(2*np.pi*sig2)+1)+ld+np.linalg.slogdet(A)[1]
        if full:
            return objective,lam*sig2,sig2,beta,np.sqrt(np.diag(sig2*np.linalg.inv(A)))
        return objective
    res=minimize_scalar(profile,bounds=(0,np.log1p(10000)),method="bounded",options={"xatol":1e-12})
    assert res.success
    t=0. if profile(0)<=res.fun else res.x
    r=profile(t,True)
    check=profile(t,True,dense=True)
    for i in [0,1,2,3,4]:
        assert np.allclose(r[i],check[i],rtol=1e-8,atol=1e-9)
    # Also independently optimise the dense covariance representation.
    dense=minimize_scalar(lambda t:profile(t,dense=True),bounds=(0,np.log1p(10000)),method="bounded",options={"xatol":1e-10})
    td=0. if profile(0,dense=True)<=dense.fun else dense.x
    assert abs(profile(td,dense=True)-r[0])<1e-8
    return r

summary=[];coefs=[]
for model,suf in [("Raw RF","rf"),("RF+HMM","hmm")]:
    for metric,pref in [("Cohen kappa","kappa"),("Macro-F1","f1")]:
        y=a[pref+"_"+suf].to_numpy()
        for design,cols in [("Night order only",["night_order"]),("Night order + covariates",["night_order"]+[c+"_within" for c in covariates])]:
            X=np.column_stack([np.ones(n),a[cols].to_numpy()])
            _,b,w,beta,se=fit_reml(y,X)
            if design=="Night order only":
                baseline_w=w
                if pref=="kappa":
                    expected=(0.00368453091414011,0.00920785005356456) if suf=="rf" else (0.006270829575067365,0.015571463534729067)
                    assert np.allclose([b,w],expected,rtol=.001,atol=1e-7),(b,w,expected)
            summary.append(dict(Model=model,Metric=metric,Design=design,Participants=47,Nights=n,
                Between_variance=b,Within_variance=w,ICC=b/(b+w),Within_percent=100*w/(b+w),
                Within_variance_reduction_percent=100*(1-w/baseline_w)))
            for term,val,s in zip(["Intercept"]+cols,beta,se):
                coefs.append(dict(Model=model,Metric=metric,Design=design,Term=term,
                    Estimate=val,SE=s,Wald_CI_lower=val-1.96*s,Wald_CI_upper=val+1.96*s))
s=pd.DataFrame(summary);c=pd.DataFrame(coefs)
s.to_csv(out/"R2_C04_variance_summary.csv",index=False)
c.to_csv(out/"R2_C04_fixed_effects.csv",index=False)
a[["wake_prop","light_prop","deep_prop","rem_prop","labelled_duration_h","feature_completeness"]].describe().to_csv(out/"R2_C04_covariate_descriptives.csv")
print(a[["wake_prop","light_prop","deep_prop","rem_prop","labelled_duration_h","feature_completeness"]].describe().round(4).to_string())
print(s.round(6).to_string(index=False))
print(c[(c.Design=="Night order + covariates") & (c.Metric=="Cohen kappa")].round(5).to_string(index=False))
print("Original kappa variance components verified, and independent dense GLS check passed.")
with (out/"R2_C04_config.json").open("w") as f:
 json.dump({"numpy":np.__version__,"pandas":pd.__version__,"scipy":scipy.__version__,
 "feature_cols":features,"input_rows":len(d),"valid_epochs":len(v),"label_mapping":{"0":"Wake","1":"Light","2":"Deep","3":"REM"},
 "covariate_scaling":covariates,"note":"Within-participant centered, Light omitted; duration proxy only; complete-feature fraction relative to known-label feature table; REML profile with independent dense check."},f,indent=2)
