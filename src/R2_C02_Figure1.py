"""Main revised Figure 1. Shading: original night-selection percentiles, NOT participant-bootstrap CIs.
Participant-bootstrap intervals are reported separately in the R2_C02 results table.
Usage: python script.py R2_C02_reliability_agreement_bootstrap.csv OUTPUT_DIR
"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
src=Path(sys.argv[1]); out=Path(sys.argv[2]); out.mkdir(parents=True,exist_ok=True)
d=pd.read_csv(src)
plt.rcParams.update({"font.family":"DejaVu Sans","font.size":9,"axes.labelsize":9,
 "xtick.labelsize":8,"ytick.labelsize":8,"legend.fontsize":8,"pdf.fonttype":42,
 "axes.linewidth":.7,"savefig.facecolor":"white"})
blue="#174A75"; gray="#6E747B"; benchmark="#A55A46"
fig,axs=plt.subplots(2,1,figsize=(7.15,6.30),sharex=True,sharey=True)
fig.subplots_adjust(left=.115,right=.975,bottom=.11,top=.90,hspace=.23)
for a,model,label in zip(axs,["Raw RF","RF+HMM"],["(a)","(b)"]):
    a.spines[["top","right"]].set_visible(False)
    a.tick_params(length=3,width=.7)
    a.set_xlim(.65,7.35); a.set_ylim(-.2,1.12)
    a.set_yticks(np.arange(-.2,1.01,.2)); a.set_xticks(range(1,8))
    a.yaxis.grid(True,linewidth=.55,color=".91"); a.set_axisbelow(True)
    a.axhline(.80,color=benchmark,lw=.9,ls=":",zorder=1)
    for design,c,style,marker in [("naive",gray,"--","s"),("corrected",blue,"-","o")]:
        p=d[(d.Model==model)&(d.Design==design)].sort_values("N")
        n=p.N.to_numpy(); y=p.Pearson_r.to_numpy()
        a.fill_between(n,p.Night_selection_lower.to_numpy(),p.Night_selection_upper.to_numpy(),
                       color=c,alpha=.13,lw=0)
        a.plot(n,y,color=c,ls=style,lw=1.55,marker=marker,ms=4.5,zorder=3)
        for i,r,count in zip(n,y,p.Participants):
            a.annotate(f"n={count}",(i,r),xytext=(0,8 if design=="naive" else -11),
                       textcoords="offset points",ha="center",va="bottom" if design=="naive" else "top",
                       fontsize=7.4,color=c,bbox=dict(boxstyle="square,pad=.10",fc="white",ec="none",alpha=.78),zorder=4)
    a.text(-.105,1.025,label,transform=a.transAxes,fontweight="bold",fontsize=10)
    a.set_ylabel("Pearson's $r$")
axs[1].set_xlabel("Number of estimation nights ($N$)")
fig.legend(handles=[
    Line2D([],[],color=gray,ls="--",marker="s",lw=1.5,ms=4,label="Overlapping reference"),
    Line2D([],[],color=blue,ls="-",marker="o",lw=1.5,ms=4,label="Leave-N-out"),
    Line2D([],[],color=benchmark,ls=":",lw=.9,label="$r=0.80$ comparison benchmark")],
    loc="upper center",bbox_to_anchor=(.52,.985),ncol=3,frameon=False)
for fmt in ["pdf","tiff","png"]:
    kw={} if fmt=="pdf" else {"dpi":600}
    if fmt=="tiff": kw["pil_kwargs"]={"compression":"tiff_lzw"}
    fig.savefig(out/f"R2_C02_Figure1_Revised.{fmt}",**kw)
plt.close(fig)
