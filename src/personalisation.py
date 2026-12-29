"""BPEX-107528: chronological personalisation rerun; no saved RF model objects."""
from pathlib import Path
import os, json, hashlib, time, platform, sys
import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import GroupKFold
from sklearn.metrics import cohen_kappa_score, f1_score

SCHEMA = "BPEX_FINAL_HMM_PERSONALISATION_portable_v1"
SEED = 42
BOOT_SEED = 2026
BASE_FEATURES = [
    "hr_mean", "hr_std", "hr_min", "hr_max", "hr_range", "hr_median", "hr_iqr",
    "hr_rmssd_approx", "hr_mad_approx", "motion_mag_mean", "motion_mag_std",
    "motion_activity_mean", "motion_activity_std", "motion_activity_max",
]

def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()

def atomic_npz(path, **arrays):
    # Temporary file and final file are on the same mounted Drive filesystem.
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "wb") as f:
        np.savez_compressed(f, **arrays)
    os.replace(tmp, path)

def atomic_text(path, s):
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(s, encoding="utf-8")
    os.replace(tmp, path)

def atomic_csv(path, df):
    atomic_text(path, df.to_csv(index=False))

def transition_start_from_counts(train):
    counts = np.full((4, 4), 1.0)
    starts = np.ones(4)
    for _, g in train.groupby(["subject", "night"], sort=True):
        y = g.sort_values("epoch", kind="stable").expert_label.to_numpy(dtype=int)
        assert len(y) > 0
        starts[y[0]] += 1
        np.add.at(counts, (y[:-1], y[1:]), 1)
    return counts / counts.sum(axis=1, keepdims=True), starts / starts.sum()

def viterbi(p, A, pi):
    # Same log-domain equations and tie-breaking as original hmm_smoothing.py.
    assert p.ndim == 2 and p.shape[1] == 4 and len(p) > 0
    log_A, log_pi, log_p = np.log(A + 1e-10), np.log(pi + 1e-10), np.log(p + 1e-10)
    scores = np.empty((len(p), 4))
    back = np.zeros((len(p), 4), dtype=np.int64)
    scores[0] = log_pi + log_p[0]
    for t in range(1, len(p)):
        for s in range(4):
            v = scores[t-1] + log_A[:, s]
            back[t, s] = np.argmax(v)
            scores[t, s] = np.max(v) + log_p[t, s]
    path = np.zeros(len(p), dtype=np.int64)
    path[-1] = np.argmax(scores[-1])
    for t in range(len(p)-2, -1, -1):
        path[t] = back[t+1, path[t+1]]
    return path

def metrics(y, raw, hmm):
    # Preserve original macro-F1 definition (no explicit labels list).
    return dict(
        kappa_raw=cohen_kappa_score(y, raw),
        kappa_hmm=cohen_kappa_score(y, hmm),
        f1_macro_raw=f1_score(y, raw, average="macro", zero_division=0),
        f1_macro_hmm=f1_score(y, hmm, average="macro", zero_division=0),
    )

def check_p(p, n):
    assert p.shape == (n, 4)
    assert np.isfinite(p).all() and (p >= 0).all()
    assert np.allclose(p.sum(axis=1), 1, atol=1e-10, rtol=0)

def validate_checkpoint(path, config_id, subj, fold, k, test, cal_nights):
    with np.load(path, allow_pickle=False) as a:
        assert str(a["config_id"].item()) == config_id, f"Config mismatch: {path}"
        assert str(a["subject"].item()) == subj
        assert int(a["fold"].item()) == fold and int(a["k"].item()) == k
        assert int(a["test_night"].item()) == int(test.night.iloc[0])
        assert np.array_equal(a["calibration_nights"], np.asarray(cal_nights, dtype=int))
        epoch = test.epoch.to_numpy(dtype=int)
        y = test.expert_label.to_numpy(dtype=int)
        assert np.array_equal(a["epoch"], epoch) and np.array_equal(a["y_true"], y)
        assert (np.diff(epoch) > 0).all()
        p = a["probabilities"]; raw = a["pred_rf"]; hmm = a["pred_hmm"]
        check_p(p, len(y))
        assert np.array_equal(raw, p.argmax(axis=1))
        assert hmm.shape == (len(y),) and np.isin(hmm, np.arange(4)).all()
        A, pi = a["transition"], a["start"]
        assert A.shape == (4,4) and pi.shape == (4,)
        assert np.allclose(A.sum(axis=1), 1) and np.isclose(pi.sum(), 1)
        assert np.array_equal(hmm, viterbi(p, A, pi)), f"HMM mismatch: {path}"
        return {"fold": fold, "subject": subj, "k": k, "test_night": int(test.night.iloc[0]),
                "n_calib_nights_used": k, **metrics(y, raw, hmm)}

def bootstrap_summary(df, out, fixed):
    source = df[df.subject.isin(df.loc[df.k.eq(4), "subject"])] if fixed else df
    rng = np.random.default_rng(BOOT_SEED)
    rows = []
    cols = ("kappa_raw", "kappa_hmm", "f1_macro_raw", "f1_macro_hmm")
    for k, g in source.groupby("k", sort=True):
        g = g.sort_values("subject")
        row = {"k": k, "n_subjects": len(g)}
        for c in cols:
            v = g[c].to_numpy()
            B = rng.choice(len(v), size=(1000, len(v)), replace=True)
            ci = np.percentile(v[B].mean(axis=1), [2.5, 97.5])
            row.update({c+"_mean": v.mean(), c+"_ci_lower": ci[0], c+"_ci_upper": ci[1]})
        rows.append(row)
    name = "personalisation_summary_FIXED.csv" if fixed else "personalisation_summary_VARIABLE.csv"
    res = pd.DataFrame(rows)
    atomic_csv(out/name, res)
    return res

def paired_summary(df, out):
    fixed = df[df.subject.isin(df.loc[df.k.eq(4), "subject"])]
    assert len(fixed) == 155 and fixed.subject.nunique() == 31
    assert fixed.groupby("subject").test_night.nunique().eq(1).all()
    rng = np.random.default_rng(BOOT_SEED)
    rows = []
    for model, col, metric in [
        ("Raw RF", "kappa_raw", "Cohen kappa"),
        ("Raw RF", "f1_macro_raw", "Macro-F1"),
        ("RF+HMM", "kappa_hmm", "Cohen kappa"),
        ("RF+HMM", "f1_macro_hmm", "Macro-F1"),
    ]:
        v = fixed.pivot(index="subject", columns="k", values=col)
        assert np.isfinite(v.to_numpy()).all() and list(v.columns) == list(range(5))
        B = rng.choice(len(v), size=(1000, len(v)), replace=True)
        for k in range(1, 5):
            d = (v[k]-v[0]).to_numpy()
            lo, hi = np.percentile(d[B].mean(axis=1), [2.5,97.5])
            rows.append(dict(Model=model,Metric=metric,Participants=31,K=k,Reference_K=0,
                K0_mean=v[0].mean(),K_mean=v[k].mean(),Mean_paired_difference=d.mean(),
                CI_lower=lo,CI_upper=hi,Improved=int((d>0).sum()),Unchanged=int((d==0).sum()),
                Decreased=int((d<0).sum()),Bootstrap_replicates=1000,Seed=BOOT_SEED))
    atomic_csv(out/"personalisation_paired_FIXED.csv", pd.DataFrame(rows))

def run(max_new_fits=1, root=".", data_path=None,
        historical_path=None, baseline_dir=None, output_dir=None, strict_version=True):
    """max_new_fits=1: pilot; None: all remaining; 0: preflight/K=0 only."""
    root = Path(root)
    original = root/"bidsleep_results_v5_normalized_v15"
    revision = root/"BPEX_Revision_2026"
    data_path = Path(data_path or original/"full_feature_table_v15.parquet")
    historical_path = Path(historical_path) if historical_path else None
    baseline_dir = Path(baseline_dir or revision/"results/R1_C01/checkpoints")
    out = Path(output_dir or revision/"results/FINAL_HMM_PERSONALISATION_RECHECK")
    files = [data_path]+[baseline_dir/f"fold_{i}.parquet" for i in range(5)]
    missing = [str(x) for x in files if not x.is_file()]
    if missing:
        raise FileNotFoundError("Eksik dosyalar:\n"+"\n".join(missing))
    print(f"Python {platform.python_version()} | numpy {np.__version__} | pandas {pd.__version__} | sklearn {sklearn.__version__}",flush=True)
    if strict_version and sklearn.__version__ != "1.6.1":
        raise RuntimeError("Orijinal scikit-learn sürümü 1.6.1 gerekli. Kurulum ve runtime restart sonrası tekrar deneyin.")
    assert max_new_fits is None or isinstance(max_new_fits,int) and max_new_fits>=0
    # No historical rows or output directories overwritten.
    out.mkdir(parents=True,exist_ok=True); ckpt=out/"checkpoints"; ckpt.mkdir(exist_ok=True)
    df0 = pd.read_parquet(data_path)
    features = BASE_FEATURES+[c for c in df0.columns if c.endswith("_win_mean") or c.endswith("_win_std")]
    assert len(features)==46 and len(set(features))==46
    df=df0.dropna(subset=features+["expert_label"]).reset_index(drop=True)
    del df0
    assert (df.subject.nunique(),df.groupby(["subject","night"]).ngroups,len(df)) == (47,241,197965)
    assert not df.duplicated(["subject","night","epoch"]).any()
    assert np.array_equal(np.sort(df.expert_label.unique()), np.arange(4))
    assert np.isfinite(df[features].to_numpy()).all()
    historical=pd.read_csv(historical_path) if historical_path else None
    if historical is not None:
        assert len(historical)==213 and not historical.duplicated(["subject","k"]).any()
        assert historical.groupby("k").size().to_dict()=={0:47,1:47,2:46,3:42,4:31}
    subjects=df.subject.unique()
    folds=list(GroupKFold(n_splits=5).split(subjects, groups=subjects))
    fold_sets={i: set(subjects[b]) for i,(_,b) in enumerate(folds)}
    for i,s in fold_sets.items():
        if historical is not None: assert s==set(historical.loc[historical.fold.eq(i),"subject"]), f"Historical fold {i} mismatch"
    pred=pd.concat([pd.read_parquet(p) for p in files[1:]],ignore_index=True)
    assert len(pred)==len(df) and not pred.duplicated(["subject","night","epoch"]).any()
    joined=df[["subject","night","epoch","expert_label"]].merge(pred,on=["subject","night","epoch"],how="outer",indicator=True,validate="1:1")
    assert joined["_merge"].eq("both").all()
    assert np.array_equal(joined.expert_label.to_numpy(),joined.y_true.to_numpy())
    for i,s in fold_sets.items():
        assert s==set(pred.loc[pred.fold.eq(i),"subject"])
    del joined
    config={
        "schema":SCHEMA, "python":platform.python_version(), "numpy":np.__version__,
        "pandas":pd.__version__, "scikit_learn":sklearn.__version__, "seed":SEED,
        "n_estimators":150, "max_depth":10, "class_weight":"balanced", "calibration_weight":3.0,
        "features":features,"subjects":47,"nights":241,"epochs":197965,
        "folds":{str(k): sorted(v) for k,v in fold_sets.items()},
        "data_sha256":sha256_file(data_path),"historical_sha256":sha256_file(historical_path) if historical_path else None,
        "baseline_sha256":{p.name:sha256_file(p) for p in files[1:]},
        "calibration_order":"night,epoch", "test_order":"epoch", "training_pool_order":"original feature-table order",
        "hmm":"Laplace alpha=1; chronological retained epochs; posterior-based Viterbi",
        "bootstrap_seed":BOOT_SEED,
    }
    config_id=hashlib.sha256(json.dumps(config,sort_keys=True).encode()).hexdigest()
    config["config_id"]=config_id
    cfg=out/"run_config.json"
    if cfg.exists():
        assert json.loads(cfg.read_text())==config, "Run config changed. Use same software/data or choose a NEW output folder; do not mix checkpoints."
    else:
        assert not any(ckpt.glob("*.npz")), "Checkpoints without config; refusing to reuse."
        atomic_text(cfg,json.dumps(config,indent=2,sort_keys=True))
    # Fixed dataset and checkpoint checks are performed for all 47 baseline tests before any new model.
    plans=[]; baseline_rows=[]; rows=[]
    for fold,(tr,te) in enumerate(folds):
        pool = df[df.subject.isin(subjects[tr])]
        A0,pi0=transition_start_from_counts(pool)
        for subj in subjects[te]:
            g=df[df.subject.eq(subj)].sort_values(["night","epoch"],kind="stable")
            nights=sorted(g.night.unique()); test_night=nights[-1]
            test=g[g.night.eq(test_night)].sort_values("epoch",kind="stable")
            assert len(nights)>=2 and (np.diff(test.epoch.to_numpy())>0).all()
            q=pred[(pred.subject.eq(subj))&pred.night.eq(test_night)].sort_values("epoch",kind="stable")
            assert np.array_equal(q.epoch.to_numpy(),test.epoch.to_numpy())
            y=test.expert_label.to_numpy(dtype=int)
            assert np.array_equal(q.y_true.to_numpy(),y)
            p=q[[f"prob_{i}" for i in range(4)]].to_numpy()
            check_p(p,len(y))
            raw=q.pred_rf.to_numpy(); hmm=viterbi(p,A0,pi0)
            assert np.array_equal(raw,p.argmax(axis=1))
            assert np.array_equal(hmm,q.pred_hmm.to_numpy()), f"Baseline chronological HMM mismatch: {subj}"
            m=metrics(y,raw,hmm)
            if historical is not None:
                old=historical[(historical.subject.eq(subj))&historical.k.eq(0)].iloc[0]
                assert int(old.test_night)==int(test_night) and abs(m["kappa_raw"]-old.kappa_raw)<1e-12 and abs(m["f1_macro_raw"]-old.f1_macro_raw)<1e-12
            baseline_rows.append({"fold":fold,"subject":subj,"k":0,"test_night":int(test_night),"n_calib_nights_used":0,**m})
            for k in range(1,min(4,len(nights)-1)+1):
                if historical is not None: assert not historical[(historical.subject.eq(subj))&historical.k.eq(k)].empty
                plans.append((fold,subj,k,tuple(nights[:k]),int(test_night)))
    assert len(baseline_rows)==47 and len(plans)==166
    baseline=pd.DataFrame(baseline_rows)
    atomic_csv(out/"K0_chronological_verified.csv",baseline)
    fixed_subjects={subj for _,subj,k,_,_ in plans if k==4}
    print("K=0 validated against the chronological baseline OOF predictions (47 participants).",flush=True)
    print(baseline[baseline.subject.isin(fixed_subjects)][["kappa_raw","kappa_hmm","f1_macro_raw","f1_macro_hmm"]].mean().to_string(),flush=True)
    rows.extend(baseline_rows)
    newly_completed=0; start=time.time()
    # Validate every completed checkpoint on resume before deciding whether to fit.
    for fold,subj,k,cal_nights,test_night in plans:
        path=ckpt/f"fold{fold}_{subj}_K{k}.npz"
        g=df[df.subject.eq(subj)].sort_values(["night","epoch"],kind="stable")
        test=g[g.night.eq(test_night)].sort_values("epoch",kind="stable")
        if historical is not None:
            old=historical[(historical.subject.eq(subj))&historical.k.eq(k)].iloc[0]
            assert int(old.test_night)==test_night
        if path.exists():
            rows.append(validate_checkpoint(path,config_id,subj,fold,k,test,cal_nights))
            continue
        if max_new_fits is not None and newly_completed>=max_new_fits:
            continue
        iter_start=time.time()
        # Preserve original global pool row order; explicitly order calibration epochs.
        pool=df[df.subject.isin(subjects[folds[fold][0]])]
        calib=g[g.night.isin(cal_nights)]
        assert not calib.empty and test_night not in set(calib.night)
        assert not pool.subject.eq(subj).any()
        train=pd.concat([pool,calib],ignore_index=True)
        weights=np.concatenate([np.ones(len(pool)),np.full(len(calib),3.0)])
        scaler=StandardScaler()
        X=scaler.fit_transform(train[features].to_numpy())
        y=train.expert_label.to_numpy(dtype=int)
        Xt=scaler.transform(test[features].to_numpy())
        model=RandomForestClassifier(n_estimators=150,max_depth=10,class_weight="balanced",random_state=SEED,n_jobs=-1)
        print(f"[Eğitim] Fold {fold+1}/5 | {subj} | K={k} | {len(train)} eğitim epoch",flush=True)
        model.fit(X,y,sample_weight=weights)
        assert np.array_equal(model.classes_,np.arange(4))
        p=model.predict_proba(Xt)
        raw=model.predict(Xt).astype(int)
        check_p(p,len(test)); assert np.array_equal(raw,p.argmax(axis=1))
        A,pi=transition_start_from_counts(train)
        hmm=viterbi(p,A,pi)
        yt=test.expert_label.to_numpy(dtype=int)
        atomic_npz(path,config_id=np.array(config_id),subject=np.array(subj),fold=np.int64(fold),
                   k=np.int64(k),test_night=np.int64(test_night),calibration_nights=np.array(cal_nights,dtype=int),
                   epoch=test.epoch.to_numpy(dtype=int),y_true=yt,pred_rf=raw,pred_hmm=hmm,
                   probabilities=p,transition=A,start=pi)
        row=validate_checkpoint(path,config_id,subj,fold,k,test,cal_nights)
        rows.append(row);newly_completed+=1
        print(f"[Kaydedildi] {path.name} | {((time.time()-iter_start)/60):.2f} dk | RF κ={row['kappa_raw']:.6f} | HMM κ={row['kappa_hmm']:.6f}",flush=True)
        del model,X,Xt,y,train,pool,calib,weights
    results=pd.DataFrame(rows).sort_values(["fold","subject","k"]).reset_index(drop=True)
    assert not results.duplicated(["subject","k"]).any()
    atomic_csv(out/"personalisation_chronological_PROGRESS.csv",results)
    if historical is not None:
        compare=results.merge(historical,on=["fold","subject","k","test_night","n_calib_nights_used"],suffixes=("_new","_old"),validate="1:1")
        for col in ["kappa_raw","kappa_hmm","f1_macro_raw","f1_macro_hmm"]:
            compare[col+"_difference"]=compare[col+"_new"]-compare[col+"_old"]
        atomic_csv(out/"historical_comparison_PROGRESS.csv",compare)
    done=len(results)-47
    total_bytes=sum(p.stat().st_size for p in ckpt.glob("*.npz"))
    print(f"\nTamamlanan K=1–4: {done}/166 | Bu çalıştırmada yeni: {newly_completed} | Checkpoint: {total_bytes/1024**2:.2f} MB",flush=True)
    print("Sonuç klasörü:",out,flush=True)
    if done==166:
        assert len(results)==213 and results.groupby("k").size().to_dict()=={0:47,1:47,2:46,3:42,4:31}
        atomic_csv(out/"personalisation_chronological_FINAL.csv",results)
        if historical is not None: atomic_csv(out/"historical_comparison_FINAL.csv",compare)
        var=bootstrap_summary(results,out,False);fixed=bootstrap_summary(results,out,True)
        paired_summary(results,out)
        print("\n=== VARIABLE SAMPLE ===");print(var.round(4).to_string(index=False))
        print("\n=== FIXED SAMPLE ===");print(fixed.round(4).to_string(index=False))
        if historical is not None: print("\n=== HISTORICAL COMPARISON (max absolute differences) ===")
        if historical is not None: print(compare.groupby("k")[[c+"_difference" for c in ["kappa_raw","kappa_hmm","f1_macro_raw","f1_macro_hmm"]]].agg(lambda v:v.abs().max()).to_string())
        print("TÜM ANALİZ TAMAMLANDI.",flush=True)
    else:
        print("Devam etmek için aynı hücreyi yeniden çalıştırın. Sınırsız devam için MAX_NEW_FITS=None.",flush=True)
    return results
