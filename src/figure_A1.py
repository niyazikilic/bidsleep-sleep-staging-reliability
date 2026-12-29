import pandas as pd,numpy as np,matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from pathlib import Path
import sys
d=pd.read_csv(sys.argv[1])
src=Path(sys.argv[2]); src.mkdir(parents=True,exist_ok=True)
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':9,'axes.labelsize':9,'xtick.labelsize':8,'ytick.labelsize':8,'legend.fontsize':8,'pdf.fonttype':42,'axes.linewidth':.7})
fig,axs=plt.subplots(1,2,figsize=(7.15,3.2),sharey=True)
fig.subplots_adjust(left=.095,right=.985,bottom=.16,top=.81,wspace=.12)
for a,model,tag in zip(axs,['Raw RF','RF+HMM'],['(a)','(b)']):
 a.spines[['top','right']].set_visible(False);a.set_xlim(.75,5.25);a.set_ylim(-.1,.92);a.set_xticks(range(1,6));a.set_yticks(np.arange(0,.81,.2));a.set_xlabel('Number of estimation nights ($N$)');a.yaxis.grid(True,linewidth=.55,color='.91');a.set_axisbelow(True)
 for des,c,ls,m in [('Fixed sample','#174A75','-','o'),('Fixed sample + single reference','#6E747B','--','s')]:
  x=d[(d.Model==model)&(d.Design==des)].sort_values('N');N=x.N.to_numpy();a.fill_between(N,x.CI_lower.to_numpy(),x.CI_upper.to_numpy(),color=c,alpha=.15,lw=0);a.plot(N,x.Mean_r.to_numpy(),color=c,ls=ls,marker=m,lw=1.55,ms=4.5)
 a.axhline(.8,color='#A55A46',ls=':',lw=.9);a.text(-.02,1.045,tag,transform=a.transAxes,fontweight='bold',fontsize=10,va='bottom')
axs[0].set_ylabel("Pearson's $r$")
fig.legend(handles=[Line2D([],[],color='#174A75',marker='o',ls='-',label='All remaining reference nights'),Line2D([],[],color='#6E747B',marker='s',ls='--',label='Single reference night'),Line2D([],[],color='#A55A46',ls=':',label='$r=0.80$')],ncol=3,loc='upper center',bbox_to_anchor=(.53,.99),frameon=False)
for ext in ['png','pdf','tiff']:
 kw={} if ext=='pdf' else {'dpi':600}
 if ext=='tiff':kw['pil_kwargs']={'compression':'tiff_lzw'}
 fig.savefig(src/f'BPEX_Figure_A1.{ext}',**kw)
