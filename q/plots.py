import numpy as np,pandas as pd,matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
mpl.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.spines.top':False,'axes.spines.right':False,'axes.titleweight':'bold','axes.titlelocation':'left','axes.titlesize':10.5,'axes.labelsize':10,'axes.labelcolor':'#172837','text.color':'#172837','axes.edgecolor':'#66737b','axes.linewidth':.6,'xtick.major.size':2.4,'ytick.major.size':2.4,'legend.frameon':False,'pdf.fonttype':42})
blue,red,green='#254969','#B64B22','#00735F'
def save(fig,i):
 for ext in ['png','pdf']:fig.savefig(f'q/Figure{i}.'+ext,dpi=650,bbox_inches='tight',pad_inches=.06)
 plt.close(fig)
f,axs=plt.subplots(1,3,figsize=(7.6,2.8))
for ax,(tag,title) in zip(axs,[('criteo','A   Advertising'),('email','B   Email'),('donors','C   Fundraising')]):
 if tag=='criteo':d=pd.read_csv('training/m1_13_history.csv')
 else:d=pd.read_csv('q/'+tag+'_loss.csv').query('arm==1 and outcome=="C"')
 for col,color,ls in [('train',blue,'-'),('validation',red,'--')]:
  ax.plot(d['round'],d[col],ls,c=color,lw=1.6,label=col.capitalize())
 ax.set_title(title);ax.set_xticks([1,50,100,150]);ax.grid(axis='y',alpha=.2);ax.locator_params(axis='y',nbins=4)
 ax.tick_params(labelsize=8.7)
axs[0].set_ylabel('Binary log loss');axs[1].set_xlabel('Boosting round')
f.legend(*axs[0].get_legend_handles_labels(),loc='lower center',ncol=2,bbox_to_anchor=(.5,-.11))
f.subplots_adjust(wspace=.52,bottom=.25);save(f,1)
f,axs=plt.subplots(1,2,figsize=(7.5,3.05),sharey=False)
z=pd.read_csv('q/stress.csv')
for ax,(tag,title) in zip(axs,[('large','A   Fixed probability 0.85'),('largeRange','B   Range 0.80–0.90')]):
 for key,name,c,mark in [('Grid','Grid',blue,'o'),('Residual0.25','Residual',red,'s'),('Prefix','Prefix',green,'^')]:
  v=z[(z.setting==tag)&(z.method==key)].groupby('fraction').UC.max()
  ax.plot(range(6),v,marker=mark,c=c,lw=1.2,ms=4.5,label=name)
 ax.axhline(5,color='#222222',lw=1,ls='--',label='Target')
 ax.set_title(title);ax.set_xticks(range(6),['1','2.5','5','10','20','40']);ax.set_ylim(0,None)
 ax.grid(axis='y',alpha=.2)
axs[0].set_ylabel('Maximum upper bound per 100,000')
f.supxlabel('Replacements (% of quota)',y=.06,fontsize=10)
f.subplots_adjust(bottom=.28,wspace=.12)
f.legend(*axs[0].get_legend_handles_labels(),loc='lower center',ncol=4,bbox_to_anchor=(.5,-.11),columnspacing=1.35)
save(f,2)
f,axs=plt.subplots(1,2,figsize=(7.4,2.95))
z=pd.read_csv('q/simulation.csv.gz')
for ax,(tag,title,col) in zip(axs,[('Tradeoff','A   Trade-off','valid_support'),('BothWrong','B   Joint misspecification','false_support')]):
 for i,(key,c) in enumerate([('Grid',blue),('Residual',red),('Prefix',green)]):
  x=z[(z.scenario==tag)&(z.method==key)][col].mean()
  low=(x+.5*1.96**2/2000)/(1+1.96**2/2000);r=1.96*(x*(1-x)/2000+1.96**2/(4*2000**2))**.5/(1+1.96**2/2000)
  ax.bar(i,x*100,color=c,width=.65);ax.vlines(i,(low-r)*100,(low+r)*100,color='#101010',lw=1.15)
  ax.text(i,(low+r)*100+(0.65 if tag=='Tradeoff' else 2),f'{100*x:.1f}',ha='center',fontsize=10)
 ax.set_title(title);ax.set_xticks(range(3),['Grid','Residual','Prefix']);ax.set_ylim(0,25 if tag=='Tradeoff' else 120)
 ax.set_ylabel('Valid support (%)' if tag=='Tradeoff' else 'False support (%)')
f.subplots_adjust(wspace=.44);save(f,3)
