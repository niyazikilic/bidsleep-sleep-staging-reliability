"""Revised Figure 2 for BPEX-107528, reviewer 1 minor comment 3.
Input: archived per_night_final_model_v15.csv (RF+HMM, 241 nights).
Panel (a): verified R1_C01 night-order-adjusted mixed-model variance fractions.
Panel (b): observed nightly kappa, range and mean by participant.
No refit, no random resampling. Use python R1_M03_Figure2.py INPUT_CSV OUTPUT_DIR.
"""
from pathlib import Path
import sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

inp = Path(sys.argv[1])
out = Path(sys.argv[2])
out.mkdir(parents=True, exist_ok=True)
df = pd.read_csv(inp)
assert len(df) == 241 and df["subject"].nunique() == 47
assert not df.duplicated(["subject", "night"]).any()
assert np.isfinite(df["kappa"]).all()
assert df.groupby("subject").size().between(2,7).all()
assert np.isclose(df["kappa"].mean(), 0.372048, atol=1e-6)
stats = df.groupby("subject")["kappa"].agg(["mean","min","max"]).sort_values("mean")
# Exact R1_C01 results transcribed from the independently reproduced RF/HMM mixed models.
variance = pd.read_csv(sys.argv[3]).set_index("Model").loc[["Raw RF", "RF+HMM"]]
between = variance["Between_subject_percent"].to_numpy()
within = variance["Within_subject_percent"].to_numpy()

plt.rcParams.update({"font.family":"DejaVu Sans", "font.size":9,
    "axes.labelsize":9, "xtick.labelsize":8, "ytick.labelsize":8,
    "legend.fontsize":8, "pdf.fonttype":42, "axes.linewidth":0.7,
    "savefig.facecolor":"white"})
dark="#174A75"; pale="#BCD6E8"; med="#347AA5"; gray="#778899"
fig, (ax1, ax2) = plt.subplots(2,1,figsize=(7.15,5.65),
                                gridspec_kw={"height_ratios":[1,2.65]})
fig.subplots_adjust(left=.155,right=.975,top=.91,bottom=.10,hspace=.60)
for ax in (ax1,ax2):
    ax.spines[['top','right']].set_visible(False)
    ax.tick_params(length=3,width=.7)
ax1.barh([1,0],between,color=pale,height=.45,edgecolor=dark,linewidth=.6)
ax1.barh([1,0],within,left=between,color=dark,height=.45,edgecolor=dark,linewidth=.6)
for y,b,w in zip([1,0],between,within):
    ax1.text(b/2,y,f"{b:.1f}%",ha="center",va="center",fontsize=9,color=dark,weight="bold")
    ax1.text(b+w/2,y,f"{w:.1f}%",ha="center",va="center",fontsize=9,color="white",weight="bold")
ax1.set(yticks=[1,0],yticklabels=["Raw RF","RF+HMM"],xlim=(0,100),ylim=(-.48,1.48),xlabel="Residual variance (%)")
ax1.set_xticks(np.arange(0,101,20))
ax1.legend(handles=[Patch(facecolor=pale,edgecolor=dark,label="Between participants"),
                    Patch(facecolor=dark,label="Within participants")],
           ncol=2,frameon=False,loc="lower center",bbox_to_anchor=(.5,1.08))
ax1.text(-.14,1.15,"(a)",transform=ax1.transAxes,weight="bold",fontsize=10)

x = np.arange(1,len(stats)+1)
ax2.axhline(0,color=".55",lw=.7,ls="--",zorder=0)
ax2.yaxis.grid(True,color=".9",linewidth=.6)
ax2.set_axisbelow(True)
ax2.vlines(x,stats["min"],stats["max"],colors=gray,lw=.85,alpha=.9,zorder=1)
for i,(subject,row) in enumerate(stats.iterrows(),1):
    values = df.loc[df.subject==subject].sort_values("night")["kappa"].to_numpy()
    jitter = np.linspace(-.19,.19,len(values))
    ax2.scatter(i+jitter,values,s=13,facecolors=med,edgecolors="white",linewidths=.3,alpha=.9,zorder=2)
ax2.scatter(x,stats["mean"],s=29,marker="D",facecolors="white",edgecolors=dark,linewidths=1.05,zorder=3)
ax2.set(xlim=(.3,47.7),ylim=(-.2,.75),ylabel="Night-level Cohen's $\\kappa$",
        xlabel="Participant rank (ordered by mean nightly $\\kappa$)")
ax2.set_xticks([1,5,10,15,20,25,30,35,40,45,47])
ax2.set_yticks(np.arange(-.2,.71,.2))
ax2.legend(handles=[Line2D([],[],marker="o",ls="",mfc=med,mec="white",ms=6,label="Individual night"),
                    Line2D([],[],color=gray,lw=1.0,label="Observed range"),
                    Line2D([],[],marker="D",ls="",mfc="white",mec=dark,ms=5,label="Participant mean")],
           frameon=False,ncol=3,loc="lower center",bbox_to_anchor=(.5,1.035),columnspacing=1.5)
ax2.text(-.14,1.12,"(b)",transform=ax2.transAxes,weight="bold",fontsize=10)

for fmt in ["pdf","tiff","png"]:
    kw={"dpi":600} if fmt != "pdf" else {}
    if fmt=="tiff": kw["pil_kwargs"]={"compression":"tiff_lzw"}
    fig.savefig(out/f"R1_M03_Figure2_Revised.{fmt}",**kw)
plt.close(fig)
print(f"Verified {df.subject.nunique()} participants, {len(df)} nights.")
print(f"Saved revised Figure 2 to {out}.")
