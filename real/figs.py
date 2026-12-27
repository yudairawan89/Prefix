import numpy as np, pandas as pd
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from pathlib import Path
root=Path('real')
mpl.rcParams.update({'font.family':'DejaVu Sans','font.size':8.2,'axes.spines.top':False,'axes.spines.right':False,'axes.titleweight':'bold','axes.titlelocation':'left','axes.titlesize':9.2,'axes.labelsize':8,'axes.labelcolor':'#242d39','text.color':'#192b3a','axes.edgecolor':'#6f7881','axes.linewidth':.5,'xtick.color':'#313d49','ytick.color':'#313d49','xtick.major.size':2.4,'ytick.major.size':2.4,'xtick.labelsize':7.4,'ytick.labelsize':7.4,'legend.frameon':False,'pdf.fonttype':42})
navy,red,green='#184f80','#c05320','#00796d'
cr=pd.read_csv(root/'primary.csv');hr=pd.read_csv(root/'external.csv')
fr=[1,2.5,5,10,20,40];x=np.arange(6)
def save(n):
 for ext in ['.png','.pdf']:plt.savefig(root/('Fig'+str(n)+ext),dpi=370,facecolor='white')
 plt.close()
def axis(a):
 a.set_axisbelow(True);a.grid(axis='y',lw=.45,c='#d8dfe4')
b=pd.read_csv('benchmark.csv').query('cap==.10 and w==0')
fig,axs=plt.subplots(1,2,figsize=(6.5,2.35))
for i,a in enumerate(axs):
 axis(a)
 a.set_xticks(x,fr);a.set_xlabel('Quota replaced (%)')
 if i==0:
  a.set_title('A   Sources of information')
  a.plot(x,2*b.m/4193878*100,'o-',color=navy,ms=3.8)
  a.set_ylabel('Evaluation rows changed (%)')
  a.set_ylim(0,8.5)
 else:
  a.set_title('B   Control conversions')
  a.bar(x-.19,b.E0C,.37,color=green,label='Entrants');a.bar(x+.19,b.D0C,.37,color=red,label='Departures')
  a.set_ylabel('Observed count');a.legend(loc='upper left',fontsize=7.2)
  a.set_ylim(0,325)
fig.subplots_adjust(left=.081,right=.987,bottom=.205,top=.86,wspace=.32)
save(1)
u=cr.query('cap==.2 and pmin==.85 and weight==.05')
fig,axs=plt.subplots(1,2,figsize=(6.5,2.8))
for j,(a,col,target) in enumerate(zip(axs,['C','V'],[5,-50])):
 a.set_title(['A   Conversion gain','B   Visit change'][j])
 a.axvline(target,ls='--',lw=.9,c=red);a.set_yticks(x,fr);a.set_xlabel('Change per 100,000 records')
 if j==0:a.set_ylabel('Quota replaced (%)')
 a.grid(axis='x',lw=.45,c='#d8dfe4');a.set_axisbelow(True)
 for k,(tag,color) in enumerate(zip(['Event','Residual0.25'],[navy,green])):
  d=u[u.method==tag];y=x-.12+.24*k
  a.hlines(y,d['L'+col],d['U'+col],color,lw=1.4)
  for e in ['L','U']:a.plot(d[e+col],y,'|',ms=4.5,c=color)
 a.invert_yaxis()
fig.subplots_adjust(left=.1,right=.983,bottom=.307,top=.865,wspace=.29)
fig.legend(handles=[Line2D([],[],c=c,ls=l,label=m) for c,l,m in [(navy,'-','Event'),(green,'-','Residual'),(red,'--','Required margin')]],loc='lower center',ncol=3)
save(2)
fig,axs=plt.subplots(2,2,figsize=(6.5,4.55))
for j,a in enumerate(axs.flat):
 axis(a);col=['C','V'][j%2]
 d=cr.query('cap==.1 and pmin==.85') if j<2 else hr.query("arm=='Pooled' and cap==.1")
 a.set_title('ABCD'[j]+'   '+('Criteo' if j<2 else 'Hillstrom')+'  /  '+['conversions','visits'][j%2])
 for tag,color,marker,lab in [('Event',navy,'o','Event'),('Grid',red,'^','Direct grid'),('Residual0.25',green,'s','Residual')]:
  v=d[d.method==tag].groupby('fraction')[col].median()
  a.plot(x,v,marker=marker,color=color,ms=3.5,mfc='white',label=lab,lw=1.35)
 a.set_xticks(x,fr)
 if j%2==0:a.set_ylabel('Median width')
 if j>=2:a.set_xlabel('Quota replaced (%)')
 a.set_ylim(bottom=0)
fig.legend(handles=axs[0,0].get_lines(),loc='lower center',ncol=3)
fig.subplots_adjust(left=.12,right=.985,bottom=.17,top=.925,wspace=.27,hspace=.43)
save(7)
z=pd.read_csv(root/'external_loss.csv').query("arm=='Pooled'");r=pd.read_csv(root/'external_models.csv').query("arm=='Pooled'")
fig,axs=plt.subplots(2,2,figsize=(6.5,4.3))
for j,a in enumerate(axs.flat):
 axis(a);col=['C','V'][j//2];arm=j%2
 a.set_title('ABCD'[j]+'   '+['Conversion','Visit'][j//2]+'  /  '+['no email','any email'][arm])
 u=z[(z.outcome==col)&(z.treatment==arm)]
 n=r[(r.outcome==col)&(r.treatment==arm)]['round'].item()
 a.plot(u['round'],u.train,c=navy,label='Training')
 a.plot(u['round'],u.validation,c=red,ls='--',label='Validation')
 a.scatter(n,u.validation.iloc[n-1],s=24,c=green,edgecolors='white',lw=.6,label='Selected round',zorder=5)
 a.set_xticks([1,25,50,75,100,125,150])
 if j%2==0:a.set_ylabel('Binary log loss')
 if j>=2:a.set_xlabel('Boosting round')
 a.yaxis.set_major_locator(mpl.ticker.MaxNLocator(4))
fig.legend(*axs[0,0].get_legend_handles_labels(),loc='lower center',ncol=3)
fig.subplots_adjust(left=.114,right=.99,bottom=.177,top=.928,wspace=.32,hspace=.45)
save(8)
