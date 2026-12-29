"""Plot the saturation diagnostic from replay_review.py. No additional data."""
import csv, json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
from matplotlib.lines import Line2D
data = sorted((float(r['min_bits']),int(r['task']),int(r['raw_mismatch'])) for r in csv.DictReader(open('saturation.csv')) if int(r['extra_panels']))
assert len(data)==21 and data[-1][1]==220
blue,orange,ink,grid='#1D5984','#AB4525','#182E3D','#DFE7EC'
plt.rcParams.update({'text.color':ink, 'axes.labelcolor':ink,'xtick.color':ink, 'ytick.color':ink,
                     'font.family':'DejaVu Sans','font.size':9.5,'pdf.fonttype':42})
fig,(a,b)=plt.subplots(1,2,figsize=(9.1,3.65),gridspec_kw={'width_ratios':[1.02,1.04]})
fig.subplots_adjust(left=.074,bottom=.2,right=.975,top=.83,wspace=.40)
for ax in (a,b):
    ax.spines[['top','right','left']].set_visible(False)
    ax.spines['bottom'].set_color('#ACBEC9')
    ax.tick_params(length=0,pad=5)
    ax.grid(axis='y',color=grid,linewidth=.7)
    ax.set_axisbelow(True)
a.set_title('A    21 claims with an approval gain',loc='left',fontweight='bold',pad=12,fontsize=11)
for j,(x,t,bad) in enumerate(data,1):
    c=orange if bad else blue
    a.vlines(j,0,x,color=c,linewidth=1.25,alpha=.75)
    a.plot(j,x,linestyle='none',marker='o' if bad else 's',ms=5,color=c)
a.axhline(1,color=ink,lw=.8,ls=(0,(3,3)),zorder=0)
a.set_xlim(.2,21.8)
a.set_ylim(0,1.15)
a.set_xticks([1,5,10,15,21])
a.set_ylabel('Minimum information (bits)')
a.set_xlabel('Claim rank by information needed',labelpad=7)
a.legend(handles=[Line2D([],[],marker='o',ls='',color=orange,label='Mismatch'),Line2D([],[],marker='s',ls='',color=blue,label='Match')],loc='upper left',bbox_to_anchor=(0,.86),frameon=False,handlelength=1,fontsize=9)
b.set_title('B    Task 220 at a fixed answer',loc='left',fontweight='bold',pad=12,fontsize=11)
b.set_ylim(0,1.03)
b.yaxis.set_major_formatter(PercentFormatter(xmax=1,decimals=0))
b.set_ylabel('Approval probability')
b.set_xticks(np.arange(4),['Blind','Random role\n1 bit','Best role\n1 bit','Tailored\n1 bit MI'])
b.tick_params(axis='x',labelsize=8.9)
task=json.load(open('task220.json'))
values=[task[key] for key in ('blind','random_role','best_role','tailored_one_bit')]
b.bar(np.arange(4),values,color=['#899EAA',blue,blue,orange],width=.68)
for j,v in enumerate(values):
    t=f'{v:.2%}' if j==3 else f'{v:.0%}'
    b.text(j,v-.037,t,ha='center',va='top',fontsize=9.5,fontweight='bold',color='white')
b.axhline(task['full'],color=ink,lw=.9,ls=(0,(3,3)))
b.text(-.35,.94,f"Full panel    {task['full']:.0%}",fontsize=9)
fig.savefig('replay_diagnostic.pdf')
fig.savefig('replay_diagnostic.png',dpi=145)
