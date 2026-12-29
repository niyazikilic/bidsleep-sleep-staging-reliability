"""Participant-cluster bootstrap confidence intervals for the primary night-order adjusted REML ICC.
Usage: python script.py R1_C01_per_night_RF_vs_HMM.csv OUTPUT_DIR
Resample 47 participant clusters with replacement; repeated participants are distinct clusters.
Identical bootstrap participant multiplicities used for both pipelines; retain every qualifying night
and its original night order. Profile the REML likelihood for a random-intercept model.
"""
import os
os.environ["OPENBLAS_NUM_THREADS"]="1"
os.environ["OMP_NUM_THREADS"]="1"
from pathlib import Path
import sys
import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar
from scipy.linalg import cho_factor, cho_solve
src,out=map(Path,sys.argv[1:3]);out.mkdir(parents=True,exist_ok=True)
d=pd.read_csv(src).sort_values(["subject","night"]).reset_index(drop=True)
assert len(d)==241 and d.subject.nunique()==47 and not d.duplicated(["subject","night"]).any()
d["night_order"]=d.groupby("subject").cumcount()
groups=list(d.groupby("subject",sort=True))
G=len(groups);B=2000;seed=2026
W=np.random.default_rng(seed).multinomial(G,np.ones(G)/G,size=B)
assert np.all(W.sum(1)==G)
sizes=np.array([len(g) for _,g in groups])
summaries=[];boots=[]
def fit(c,qq,ss):
    n=int(c@sizes);p=2
    assert n>p
    def profile(t,full=False):
        lam=np.expm1(t)
        S=np.einsum("g,gij->ij",c,qq)-np.einsum("g,gij->ij",c*lam/(1+lam*sizes),ss)
        A=S[:p,:p];b=S[:p,p];beta=np.linalg.solve(A,b)
        q=S[p,p]-b@beta
        sig2=q/(n-p)
        obj=(n-p)*(np.log(2*np.pi*sig2)+1)+c@np.log1p(lam*sizes)+np.linalg.slogdet(A)[1]
        if full:return obj,lam*sig2,sig2,lam/(1+lam)
        return obj
    res=minimize_scalar(profile,bounds=(0,np.log1p(10000)),method="bounded",options={"xatol":1e-10})
    assert res.success
    t=0. if profile(0)<=res.fun else res.x
    return profile(t,True)
def check_dense(c,metric,expected):
    # Expand repeated participants as distinct random-intercept clusters and fit dense GLS independently.
    matrices=[];ids=[];i=0
    for count,(_,g) in zip(c,groups):
        z=np.column_stack([np.ones(len(g)),g.night_order,g[metric]])
        for _ in range(int(count)):
            matrices.append(z);ids.extend([i]*len(g));i+=1
    z=np.concatenate(matrices);n=len(z);p=2;X=z[:,:2];y=z[:,2]
    Z=pd.get_dummies(pd.Series(ids),dtype=float).to_numpy();H=Z@Z.T;I=np.eye(n)
    def profile(t):
        lam=np.expm1(t)
        ch=cho_factor(I+lam*H,lower=True,check_finite=False)
        inv=cho_solve(ch,z,check_finite=False)
        A=X.T@inv[:,:p];beta=np.linalg.solve(A,X.T@inv[:,p])
        err=y-X@beta;sig2=err@(inv[:,p]-inv[:,:p]@beta)/(n-p)
        obj=(n-p)*(np.log(2*np.pi*sig2)+1)+2*np.log(np.diag(ch[0])).sum()+np.linalg.slogdet(A)[1]
        return obj
    res=minimize_scalar(profile,bounds=(0,np.log1p(10000)),method="bounded",options={"xatol":1e-10})
    t=0. if profile(0)<=res.fun else res.x
    assert np.isclose(profile(t),expected[0],atol=1e-9,rtol=0)
    assert np.isclose(np.expm1(t)/(1+np.expm1(t)),expected[3],atol=1e-6,rtol=0)

for model,col,target in [("Raw RF","kappa_rf",.2857913463284893),("RF+HMM","kappa_hmm",.2870957524260514)]:
    mats=[np.column_stack([np.ones(len(g)),g.night_order,g[col]]) for _,g in groups]
    qq=np.stack([z.T@z for z in mats]);ss=np.stack([np.outer(z.sum(0),z.sum(0)) for z in mats])
    point=fit(np.ones(G,dtype=int),qq,ss)
    assert np.isclose(point[3],target,rtol=0,atol=1e-6)
    check_dense(np.ones(G,dtype=int),col,point)
    check_dense(W[0],col,fit(W[0],qq,ss))
    values=[]
    for i,c in enumerate(W):
        _,vb,vw,icc=fit(c,qq,ss)
        assert np.isfinite(icc) and 0<=icc<1 and vb>=0 and vw>0
        values.append(icc)
        boots.append(dict(Model=model,Replicate=i+1,ICC=icc,Between_variance=vb,Within_variance=vw,
                          Resampled_participants=int(c.sum()),Resampled_nights=int(c@sizes),
                          Unique_original_participants=int((c>0).sum())))
    values=np.array(values)
    lo,hi=np.percentile(values,[2.5,97.5])
    summaries.append(dict(Model=model,Participants=G,Nights=len(d),Mixed_model_ICC=point[3],
                          CI_lower=lo,CI_upper=hi,Bootstrap_replicates=B,Valid_replicates=len(values),
                          Boundary_ICC_zero=int((values==0).sum()),Seed=seed))
    print(model,"ICC",point[3],"95% CI",lo,hi,"valid",len(values),"boundary",int((values==0).sum()),flush=True)
pd.DataFrame(summaries).to_csv(out/"R2_M04_mixed_ICC_confidence_intervals.csv",index=False)
pd.DataFrame(boots).to_csv(out/"R2_M04_ICC_bootstrap_replicates.csv",index=False)
print("Point estimates reproduced and selected bootstrap fit independently verified with dense GLS.",flush=True)
