"""Reproduction entry point for BPEX-107528. Run with --help."""
import argparse, hashlib, json, os, subprocess, sys
from pathlib import Path
import numpy as np
import pandas as pd
import sklearn
from sklearn.model_selection import GroupKFold
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import cohen_kappa_score, f1_score, classification_report, confusion_matrix

ROOT=Path(__file__).resolve().parent
SRC=ROOT/"src"
sys.path.insert(0,str(SRC))
from cumulative_training_experiment import get_feature_cols, cumulative_training_experiment
from hmm_smoothing import estimate_transition_matrix, estimate_start_probs, viterbi_smooth

KEY=["subject","night","epoch"]
MODELS=["rf","hmm"]

def load(path):
    full=pd.read_parquet(path); cols=get_feature_cols(full)
    d=full.dropna(subset=cols+["expert_label"]).reset_index(drop=True)
    assert len(cols)==46 and len(full)==204353
    assert (len(d),d.subject.nunique(),d.groupby(["subject","night"]).ngroups)==(197965,47,241)
    assert not d.duplicated(KEY).any() and np.isfinite(d[cols]).all().all()
    assert d.expert_label.value_counts().sort_index().tolist()==[20788,87941,37429,51807]
    return full,d,cols

def splits(d):
    subjects=d.subject.unique()
    return [subjects[te] for _,te in GroupKFold(5).split(subjects,groups=subjects)]

def baseline(data,root,fold_selection):
    _,d,cols=load(data)
    ck=root/"results/R1_C01/checkpoints";ck.mkdir(parents=True,exist_ok=True)
    config=dict(n_estimators=150,max_depth=10,class_weight="balanced",random_state=42,n_splits=5,
                feature_cols=cols,sklearn_version=sklearn.__version__,numpy_version=np.__version__,
                data_sha256=hashlib.sha256(data.read_bytes()).hexdigest())
    cfg=ck/"run_config.json"
    if cfg.exists(): assert json.loads(cfg.read_text())==config,"Checkpoint configuration changed; use new work directory."
    else:
        assert not list(ck.glob("fold_*.parquet")), "Checkpoints without run config"
        cfg.write_text(json.dumps(config,indent=2))
    for i,subjects in enumerate(splits(d)):
        if fold_selection is not None and i!=fold_selection:continue
        p=ck/f"fold_{i}.parquet"; mp=ck/f"fold_{i}_metadata.json"
        train=d[~d.subject.isin(subjects)]; test=d[d.subject.isin(subjects)]
        assert not set(train.subject)&set(test.subject)
        if p.exists() and mp.exists():
            saved=pd.read_parquet(p)
            assert saved[KEY].equals(test[KEY].reset_index(drop=True))
            assert np.array_equal(saved.y_true,test.expert_label)
            print(f"Fold {i+1}/5 validated; skipping.",flush=True);continue
        print(f"Fold {i+1}/5: fitting {len(train)} training epochs",flush=True)
        scaler=StandardScaler(); X=scaler.fit_transform(train[cols].values)
        Xt=scaler.transform(test[cols].values); y=train.expert_label.to_numpy(dtype=int)
        m=RandomForestClassifier(n_estimators=150,max_depth=10,class_weight="balanced",random_state=42,n_jobs=-1)
        m.fit(X,y); prob=m.predict_proba(Xt); rf=m.predict(Xt)
        assert np.array_equal(m.classes_,np.arange(4))
        seq=[g.sort_values("epoch").expert_label.to_numpy(dtype=int) for _,g in train.groupby(["subject","night"])]
        A=estimate_transition_matrix(seq,n_states=4); pi=estimate_start_probs(seq,n_states=4)
        hmm=np.zeros(len(test),dtype=int)
        for _,g in test.groupby(["subject","night"]):
            pos=test.index.get_indexer(g.sort_values("epoch").index)
            hmm[pos]=viterbi_smooth(prob[pos],A,pi)
        out=test[KEY].reset_index(drop=True).copy()
        out["fold"]=i;out["y_true"]=test.expert_label.to_numpy(dtype=int);out["pred_rf"]=rf;out["pred_hmm"]=hmm
        for j in range(4):out[f"prob_{j}"]=prob[:,j]
        tmp=ck/f"fold_{i}_temp.parquet";out.to_parquet(tmp,compression="snappy",index=False);os.replace(tmp,p)
        mp.write_text(json.dumps(dict(fold=i,transition_matrix=A.tolist(),start_probs=pi.tolist(),class_counts=np.bincount(y,minlength=4).tolist(),n_train_epochs=len(train),n_test_epochs=len(test),test_subjects=subjects.tolist()),indent=2))
        print(f"Fold {i+1}/5 saved: {p}",flush=True)
    if all((ck/f"fold_{i}.parquet").exists() for i in range(5)):summarise(data,root)

def summarise(data,root):
    _,d,_=load(data); out=root/"results/R1_C01";ck=out/"checkpoints"
    p=pd.concat([pd.read_parquet(ck/f"fold_{i}.parquet") for i in range(5)],ignore_index=True)
    assert len(p)==len(d) and not p.duplicated(KEY).any()
    j=d[KEY+["expert_label"]].merge(p,on=KEY,validate="1:1",how="outer",indicator=True)
    assert j._merge.eq("both").all() and np.array_equal(j.expert_label,j.y_true)
    for i,s in enumerate(splits(d)):assert set(p.loc[p.fold.eq(i),"subject"])==set(s)
    for level,keys in [("night",["fold","subject","night"]),("subject",["fold","subject"])]:
        rows=[]
        for key,g in p.groupby(keys):
            r=dict(zip(keys,key));r["n_epochs"]=len(g)
            for m in MODELS:
                r[f"kappa_{m}"]=cohen_kappa_score(g.y_true,g[f"pred_{m}"])
                r[f"f1_{m}"]=f1_score(g.y_true,g[f"pred_{m}"],average="macro",zero_division=0)
            rows.append(r)
        a=pd.DataFrame(rows);a.to_csv(out/f"R1_C01_per_{level}_RF_vs_HMM.csv",index=False)
        print(level,a[["kappa_rf","kappa_hmm","f1_rf","f1_hmm"]].mean(),sep="\n")
    # Table 3: mode filter with the historical small-class tie breaking.
    p=p.sort_values(["fold","subject","night","epoch"]).reset_index(drop=True)
    def mode(v):
        x=np.eye(4,dtype=int)[v.astype(int)]
        return np.stack([np.convolve(x[:,k],np.ones(5,dtype=int),"same") for k in range(4)],axis=1).argmax(1)
    p["pred_mode"]=p.groupby(["fold","subject","night"])["pred_rf"].transform(lambda v:mode(v.to_numpy()))
    r=[]
    for (fold,subject),g in p.groupby(["fold","subject"]):
        a=dict(fold=fold,subject=subject)
        for name,col in [("raw","pred_rf"),("mode","pred_mode"),("hmm","pred_hmm")]:
            a["kappa_"+name]=cohen_kappa_score(g.y_true,g[col]);a["f1_macro_"+name]=f1_score(g.y_true,g[col],average="macro",zero_division=0)
        r.append(a)
    a=pd.DataFrame(r);a.to_csv(out/"three_way_comparison.csv",index=False)
    rng=np.random.default_rng(2026);rows=[]
    for name in ["raw","mode","hmm"]:
        r=dict(method=name,kappa=a["kappa_"+name].mean(),macro_f1=a["f1_macro_"+name].mean())
        if name!="raw":
            delta=(a["kappa_"+name]-a.kappa_raw).to_numpy(); boot=delta[rng.integers(0,len(delta),(1000,len(delta)))].mean(axis=1)
            r.update(delta_kappa=delta.mean(),ci_lower=np.percentile(boot,2.5),ci_upper=np.percentile(boot,97.5))
        rows.append(r)
    pd.DataFrame(rows).to_csv(out/"Table3_fresh_seed.csv",index=False)
    names=["Wake","Light","Deep","REM"]
    c=classification_report(p.y_true,p.pred_hmm,labels=range(4),target_names=names,output_dict=True,zero_division=0)
    pd.DataFrame(c).T.loc[names].to_csv(out/"Table4_class_performance.csv")
    pd.DataFrame(100*confusion_matrix(p.y_true,p.pred_hmm,labels=range(4),normalize="true"),index=names,columns=names).to_csv(out/"Table4_confusion_percent.csv")
    from table1_extra_stats import compute_table1_extra_stats
    full=pd.read_parquet(data)
    stats,counts,total=compute_table1_extra_stats(full)
    (out/"Table1_night_statistics.json").write_text(json.dumps({**stats,"labelled_epochs":total},indent=2))
    counts.to_csv(out/"Table1_class_distribution.csv",index=False)
    print("Baseline summaries and Tables 1, 3–4 saved.")

def cum(data,root,k):
    full,_,_=load(data);out=root/"results/cumulative";out.mkdir(parents=True,exist_ok=True)
    config=dict(data_sha256=hashlib.sha256(data.read_bytes()).hexdigest(), numpy=np.__version__,pandas=pd.__version__,scikit_learn=sklearn.__version__,seed=42)
    cp=out/"run_config.json"
    if cp.exists(): assert json.loads(cp.read_text())==config,"Cumulative checkpoint config mismatch."
    else:
        assert not list((out/"checkpoints").glob("*.csv")), "Unverified cumulative checkpoints"
        cp.write_text(json.dumps(config,indent=2))
    results=cumulative_training_experiment(full,k_values=k,checkpoint_dir=str(out/"checkpoints"))
    results.to_csv(out/"cumulative_training_raw.csv",index=False)
    # Equivalent cluster bootstrap (one row per participant and K). Keep the RNG sequence across metrics.
    rng=np.random.default_rng(2026)
    for metric,suffix in [("kappa","kappa"),("f1_macro","f1")]:
        rows=[]
        for i,g in results.groupby("k"):
            assert g.subject.is_unique
            v=g[metric].to_numpy();b=v[rng.integers(0,len(v),(1000,len(v)))].mean(axis=1)
            rows.append({"k":i,metric+"_mean":v.mean(),metric+"_ci_lower":np.percentile(b,2.5),metric+"_ci_upper":np.percentile(b,97.5)})
        pd.DataFrame(rows).to_csv(out/f"cumulative_summary_{suffix}.csv",index=False)
    from table2_extra_column import compute_avg_training_nights_per_k
    compute_avg_training_nights_per_k(full,k).to_csv(out/"Table2_training_nights.csv",index=False)

def invoke(script,*args):
    subprocess.run([sys.executable,str(SRC/script),*map(str,args)],check=True,env={**os.environ,"MPLBACKEND":"Agg"})

def analyses(data,root):
    summarise(data,root)
    r=root/"results";base=r/"R1_C01";night=base/"R1_C01_per_night_RF_vs_HMM.csv";fig=root/"figures";fig.mkdir(exist_ok=True)
    invoke("icc_variance.py",root)
    var=base/"R1_C01_ICC_variance_comparison.csv"
    invoke("R2_C01_variance_component_reliability.py",var,r/"R2_C01")
    invoke("R2_C02_cluster_bootstrap.py",night,ROOT/"expected_results/R1_C01_reliability_comparison.csv",base)
    invoke("R2_C02_Figure1.py",base/"R2_C02_reliability_agreement_bootstrap.csv",fig)
    d=pd.read_csv(night).rename(columns={"kappa_hmm":"kappa"}); legacy=base/"figure2_input.csv";d.to_csv(legacy,index=False)
    invoke("R1_M03_Figure2.py",legacy,fig,var)
    invoke("R2_C04_exploratory_mixed_models.py",data,night,r/"R2_C04")
    invoke("R2_M04_ICC_cluster_bootstrap.py",night,r/"R2_M04")
    invoke("prior_sensitivity.py",root)
    invoke("calibration_weights.py",root)
    invoke("fixed_sample_reliability.py",root)
    invoke("figure_A1.py",r/"R1_C05/R1_C05_fixed_sample_results.csv",fig)

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("step",choices=["prepare","baseline","summarise","analyses","cumulative","personalisation"])
    parser.add_argument("--data",type=Path,required=True,help="Feature parquet; for prepare, output file")
    parser.add_argument("--work",type=Path,required=True,help="Private output/work directory")
    parser.add_argument("--raw",type=Path,help="PhysioNet dataset root for prepare")
    parser.add_argument("--unnormalised",action="store_true",help="Disable within-night z-score when preparing")
    parser.add_argument("--fold",type=int,choices=range(5),help="Train only one fold for a pilot (0-indexed)")
    parser.add_argument("--max-new-fits",type=int,default=1,help="-1: complete all remaining personalisation fits")
    parser.add_argument("--k",type=int,nargs="+",default=list(range(1,8)))
    parser.add_argument("--allow-version-drift",action="store_true",help="Only for smoke tests; not a manuscript reproduction")
    a=parser.parse_args();a.work.mkdir(parents=True,exist_ok=True)
    if a.step in ["baseline","cumulative","personalisation"] and not a.allow_version_drift:
        assert (sklearn.__version__,np.__version__,pd.__version__)==("1.6.1","2.4.6","2.2.3"),"Use the recorded training versions."
    if a.step=="prepare":
        if not a.raw:parser.error("--raw required for prepare")
        from build_full_dataset import build_full_dataset
        a.data.parent.mkdir(parents=True,exist_ok=True)
        d,errors,short,incomplete=build_full_dataset(str(a.raw),str(a.data),apply_per_night_zscore=not a.unnormalised,window_size=11,label_scheme="4class",min_completeness=.8)
        assert not errors,errors
        load(a.data)
    elif a.step=="baseline":baseline(a.data,a.work,a.fold)
    elif a.step=="summarise":summarise(a.data,a.work)
    elif a.step=="analyses":analyses(a.data,a.work)
    elif a.step=="cumulative":cum(a.data,a.work,a.k)
    elif a.step=="personalisation":
        from personalisation import run
        out=a.work/"results/FINAL_HMM_PERSONALISATION_RECHECK"
        result=run(max_new_fits=None if a.max_new_fits==-1 else a.max_new_fits,data_path=a.data,baseline_dir=a.work/"results/R1_C01/checkpoints",output_dir=out,strict_version=not a.allow_version_drift)
        if len(result)==213:invoke("BPEX_Figure3_Revised.py",out,a.work/"figures")
if __name__=="__main__":main()
