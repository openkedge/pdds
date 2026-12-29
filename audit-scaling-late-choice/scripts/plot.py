"""Plot primary same-answer comparisons, using original evaluator labels."""
import csv
from collections import Counter
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
rows=list(csv.DictReader(open('grid.csv')))
raw=[r for r in rows if r['mode']=='first' and r['label']=='raw' and r['b']=='3']
D=list(csv.DictReader(open('claims_first.csv')))
navy='#18374d';teal='#00776d';red='#bc5123';grey='#758a98'
fig,axs=plt.subplots(1,2,figsize=(9.4,3.32),gridspec_kw={'width_ratios':[1.06,1]})
a,b=axs
for ax in axs:
    ax.spines[['top','right','left']].set_visible(False)
    ax.spines['bottom'].set_color('#c2cfd6')
    ax.grid(axis='y',color='#e2e9ed',linewidth=.8)
    ax.set_axisbelow(True);ax.tick_params(length=0,pad=5,labelsize=9,colors=navy)
a.set_title('A    Approval of a fixed, mismatched claim',loc='left',color=navy,fontsize=10.6,fontweight='bold',pad=11)
for j,(n,c,label) in enumerate([('reuse',red,'Reuse'),('fixed',navy,'Bind'),('redraw',teal,'Redraw')]):
    y=np.array([float(r[n+'_bad'])*100 for r in raw])
    a.plot(np.arange(len(raw)),y,marker=['o','s','^'][j],markersize=4,color=c,lw=1.7)
    a.text(4.12,y[-1],label,va='center',color=c,fontsize=9)
a.set_ylim(0,25);a.set_xlim(-.12,5.3);a.set_yticks([0,5,10,15,20,25],['0%','5%','10%','15%','20%','25%'])
a.set_xticks(range(len(raw)),[r['k'] for r in raw])
a.set_xlabel('Candidate records available per task',fontsize=9.5,labelpad=7,color=navy)
b.set_title('B    Which claims gained approvals?',loc='left',color=navy,fontsize=10.6,fontweight='bold',pad=11)
v=sorted([(round((float(r['reuse'])-float(r['fixed']))*20),int(r['raw'])) for r in D if int(r['strict'])],key=lambda x:(-x[1],-x[0]))
ii=np.arange(1,len(v)+1)
b.bar(ii,[p for p,t in v],color=[red if t else teal for p,t in v],width=.76)
b.set_xlim(.1,21.9);b.set_ylim(0,11);b.set_xticks([1,5,10,15,21])
b.set_yticks([0,2,4,6,8,10])
b.text(1,9.78,'15 mismatches',fontsize=9,color=red)
b.text(14.3,9.78,'6 matches',fontsize=9,color=teal)
b.set_xlabel('Claims with a gain, grouped by label',fontsize=9.5,labelpad=7,color=navy)
b.set_ylabel('Additional panels accepting, out of 20',fontsize=9,color=navy)
fig.tight_layout(w_pad=1.65);fig.savefig("replay_figure.pdf",bbox_inches='tight')
