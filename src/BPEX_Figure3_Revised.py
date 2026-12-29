"""Reproduce BPEX Figure 3 from final chronological personalisation summaries.
Usage: python BPEX_Figure3_Revised.py RESULTS_DIR FIGURES_DIR
Shaded intervals: pointwise 95% participant-bootstrap percentile intervals
(1000 replicates, conditional on existing held-out-night predictions).
"""
from pathlib import Path
import sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

src, out = map(Path, sys.argv[1:3])
out.mkdir(parents=True, exist_ok=True)
variable = pd.read_csv(src / "personalisation_summary_VARIABLE.csv").sort_values("k")
fixed = pd.read_csv(src / "personalisation_summary_FIXED.csv").sort_values("k")
assert variable.k.tolist() == fixed.k.tolist() == list(range(5))
assert variable.n_subjects.tolist() == [47,47,46,42,31]
assert fixed.n_subjects.tolist() == [31]*5
assert np.isclose(fixed.kappa_hmm_mean.iloc[0], .38863377397865095)
assert np.isclose(fixed.kappa_raw_mean.iloc[-1], .3387194384931242)
assert np.allclose(variable[["kappa_raw_mean","kappa_hmm_mean"]].iloc[-1], fixed[["kappa_raw_mean","kappa_hmm_mean"]].iloc[-1])
plt.rcParams.update({"font.family":"DejaVu Sans","font.size":9,"axes.labelsize":9,
 "xtick.labelsize":8,"ytick.labelsize":8,"legend.fontsize":8,"pdf.fonttype":42,
 "axes.linewidth":.7,"savefig.facecolor":"white","mathtext.fontset":"dejavusans"})
blue, gray = "#174A75", "#6E747B"
fig, axs=plt.subplots(1,2,figsize=(7.15,3.25),sharey=True)
fig.subplots_adjust(left=.095,right=.985,bottom=.22,top=.83,wspace=.14)
for ax,d,tag in zip(axs,[variable,fixed],["(a)","(b)"]):
    ax.spines[["top","right"]].set_visible(False)
    ax.set_xlim(-.22,4.22); ax.set_ylim(.26,.46)
    ax.set_yticks(np.arange(.26,.461,.04))
    ax.set_xticks(d.k, [f"{k}\nn={n}" for k,n in zip(d.k,d.n_subjects)])
    ax.tick_params(length=3,width=.7)
    ax.yaxis.grid(True,color=".91",linewidth=.55)
    ax.set_axisbelow(True)
    for key,c,ls,marker in [("raw",gray,"--","s"),("hmm",blue,"-","o")]:
        x=d.k.to_numpy()
        y=d[f"kappa_{key}_mean"].to_numpy()
        lo=d[f"kappa_{key}_ci_lower"].to_numpy()
        hi=d[f"kappa_{key}_ci_upper"].to_numpy()
        assert np.all(lo<=y) and np.all(y<=hi)
        ax.fill_between(x,lo,hi,color=c,alpha=.15,lw=0)
        ax.plot(x,y,color=c,ls=ls,marker=marker,lw=1.55,ms=4.5,zorder=3)
    ax.set_xlabel("Calibration nights ($K$)",labelpad=7)
    ax.text(-.02,1.045,tag,transform=ax.transAxes,fontweight="bold",fontsize=10,va="bottom")
axs[0].set_ylabel("Cohen's $\\kappa$")
fig.legend(handles=[
    Line2D([],[],color=gray,ls="--",marker="s",lw=1.55,ms=4.5,label="Raw RF"),
    Line2D([],[],color=blue,ls="-",marker="o",lw=1.55,ms=4.5,label="RF+HMM")],
    loc="upper center",bbox_to_anchor=(.54,.99),ncol=2,frameon=False,columnspacing=2.5)
for ext in ["pdf","tiff","png"]:
    kwargs={} if ext=="pdf" else {"dpi":600}
    if ext=="tiff": kwargs["pil_kwargs"]={"compression":"tiff_lzw"}
    fig.savefig(out/f"BPEX_Figure3_Revised.{ext}",**kwargs)
plt.close(fig)
