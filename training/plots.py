"""Recreate the figures solely from saved log values, thresholds and counts."""
from pathlib import Path
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator,FormatStrFormatter
from matplotlib.lines import Line2D
import pandas as pd,numpy as np
root=Path('training')
mpl.rcParams.update({'font.family':'DejaVu Sans','font.size':8,'axes.spines.top':False,'axes.spines.right':False,'axes.titleweight':'bold','axes.titlelocation':'left','axes.titlesize':9,'axes.labelsize':8,'axes.labelcolor':'#242d39','text.color':'#192b3a','axes.edgecolor':'#6f7881','axes.linewidth':.5,'xtick.color':'#313d49','ytick.color':'#313d49','xtick.major.size':2.4,'ytick.major.size':2.4,'xtick.labelsize':7.4,'ytick.labelsize':7.4,'legend.frameon':False,'pdf.fonttype':42,'svg.fonttype':'none','path.simplify':False,'agg.path.chunksize':0})
navy='#184f80';red='#c05320';green='#00796d'
arms=['Control','Treatment']
def save(fig,name):
 for fmt in ['pdf','png']:
  fig.savefig(root/(name+'.'+fmt),dpi=480,facecolor='white')
 plt.close(fig)
def axis(a):
 a.set_axisbelow(True);a.grid(axis='y',lw=.45,c='#d8dfe4')
fig,axs=plt.subplots(2,2,figsize=(6.55,4.55))
for i,a in enumerate(axs.flat):
 y,t=13+i//2,i%2
 h=pd.read_csv(root/f'm{t}_{y}_history.csv',index_col=0)
 axis(a);a.set_title('ABCD'[i]+'   '+('Conversion' if y==13 else 'Visit')+'  /  '+arms[t].lower(),pad=6)
 a.set_xlim(0,152);a.set_xticks([1,25,50,75,100,125,150])
 a.yaxis.set_major_locator(MaxNLocator(4));a.yaxis.set_major_formatter(FormatStrFormatter('%.4f' if y==13 else '%.3f'))
 if i>=2:a.set_xlabel('Boosting round')
 if t==0:a.set_ylabel('Binary log loss')
 inset=a.inset_axes([.54,.54,.43,.35])
 inset.tick_params(labelsize=6,pad=1.3,length=1.5)
 inset.set_xlim(100,151);inset.set_xticks([100,125,150])
 inset.yaxis.set_major_locator(MaxNLocator(nbins=2));inset.yaxis.set_major_formatter(FormatStrFormatter('%.4f' if y==14 else '%.5f'))
 for name,c,style in [('train',navy,'-'),('validation',red,(0,(3.5,2)))]:
  a.plot(h.index,h[name],color=c,ls=style,lw=1.35,label=name.capitalize())
  inset.plot(h.index[99:],h[name].iloc[99:],color=c,ls=style,lw=1)
 a.scatter([50,100,150],h.loc[[50,100,150],'validation'],s=11,marker='o',color=red,edgecolor='white',lw=.45,zorder=6)
fig.subplots_adjust(left=.115,right=.98,top=.926,bottom=.17,wspace=.32,hspace=.43)
fig.legend(handles=axs[0,0].get_lines()+[Line2D([],[],ls='',marker='o',color=red,ms=3.5,label='Validation checkpoints')],ncol=3,loc='lower center',bbox_to_anchor=(.5,0))
save(fig,'Fig03_Learning_curves')
s=pd.read_csv(root/'test_metrics.csv').query('group=="full"').set_index('model')
fig,axs=plt.subplots(2,2,figsize=(6.55,4.62))
for i,a in enumerate(axs.flat):
 y=13+i%2;roc=i<2
 axis(a);a.set_title('ABCD'[i]+'   '+('Conversion' if y==13 else 'Visit')+(' ROC' if roc else ' precision–recall'),pad=6)
 a.set_xlim(-.011,1.012);a.set_ylim(-.02,1.024);a.set_xticks(np.arange(0,1.01,.2));a.set_yticks(np.arange(0,1.01,.25))
 if roc:a.plot([0,1],[0,1],lw=.7,c='#959da6',ls=':')
 a.set_xlabel('False positive rate' if roc else 'Recall',labelpad=1.8)
 if i%2==0:a.set_ylabel('True positive rate' if roc else 'Precision')
 for t,c,st in [(0,navy,'-'),(1,red,(0,(3,2)))]:
  key=f'm{t}_{y}'
  d=pd.read_csv(root/(key+'_curve.csv'));r=s.loc[key]
  tp=d.tp.values;fp=d.fp.values
  recall=np.r_[0,tp/r.positives]
  if roc:
   a.plot(np.r_[0,fp/(r.n-r.positives)],recall,color=c,ls=st,lw=1.35,label=arms[t]+f'   {r.roc_auc:.4f}')
  else:
   a.step(recall,np.r_[1,tp/(tp+fp)],where='pre',color=c,ls=st,lw=.94,label=arms[t]+f'   {r.ap:.4f}')
 a.legend(loc='lower right' if roc else 'upper right',fontsize=7,handlelength=2.1,borderaxespad=.3)
fig.subplots_adjust(left=.096,right=.971,top=.931,bottom=.105,wspace=.25,hspace=.52)
save(fig,'Fig04_ROC_PR')
cal=pd.read_csv(root/'calibration.csv')
fig,axs=plt.subplots(1,2,figsize=(6.55,3))
for i,a in enumerate(axs):
 axis(a);a.set_title('AB'[i]+'   '+('Conversion' if i==0 else 'Visit'))
 z=cal[cal.model.str.endswith(str(13+i))]
 mx=z[['mean_predicted','observed_rate']].values.max()*1.06
 a.plot([0,mx],[0,mx],ls=':',lw=1,c='#6f7881',label='Perfect calibration')
 for t,c,mk in [(0,navy,'o'),(1,red,'^')]:
  u=z[z.model.str.startswith('m'+str(t))]
  a.plot(u.mean_predicted,u.observed_rate,color=c,marker=mk,ms=4,mfc='white',lw=.85,label=arms[t])
 a.set_xlim(-mx*.015,mx);a.set_ylim(-mx*.015,mx);a.set_xlabel('Mean predicted probability')
 if i==0:a.set_ylabel('Observed event fraction')
fig.subplots_adjust(left=.098,right=.98,top=.89,bottom=.28,wspace=.24)
fig.legend(handles=axs[0].get_lines(),ncol=3,loc='lower center')
save(fig,'Calibration')
