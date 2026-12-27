import pandas as pd,numpy as np
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
mpl.rcParams.update({'font.size':9,'axes.spines.top':False,'axes.spines.right':False,'axes.spines.left':False,'axes.spines.bottom':False,'axes.titleweight':'bold','axes.titlelocation':'left','axes.labelcolor':'#263645','text.color':'#162f43','axes.edgecolor':'#b0bbc1','xtick.color':'#263645','ytick.color':'#263645','xtick.major.size':0,'ytick.major.size':0})
teal='#00776e';blue='#264f7a';red='#b74921'
df=pd.read_csv('expanded.csv')
r=pd.read_csv('rank.csv')
fig,axs=plt.subplots(1,2,figsize=(6.65,3.25),sharey=True)
for a,Y,cut,title in zip(axs,['C','V'],[5,-50],['A   Conversions','B   Visits']):
 a.set_title(title,fontsize=10);a.axvline(cut,color=red,ls='--',lw=1)
 a.grid(axis='x',color='#e4e8eb',lw=.65);a.set_axisbelow(True)
 for j,(rule,cl,shape) in enumerate([('0',blue,'o'),('response',teal,'s')]):
  z=df[df.rule==rule];est=r[r.rule==rule]['AIP_'+Y]
  yp=np.arange(6)+.115*(2*j-1)
  a.hlines(yp,z['L'+Y],z['U'+Y],color=cl,lw=1.5)
  a.scatter(est,yp,s=16,c=cl,marker=shape,zorder=3,label=['Conversion uplift','Treated response'][j])
 a.set_yticks(np.arange(6),labels=['1%','2.5%','5%','10%','20%','40%']);a.set_ylim(5.45,-.5)
 a.set_xticks([-40,-20,0,20,40] if Y=='C' else [-200,-150,-100,-50,0,50,100])
axs[0].set_ylabel('Replaced share of quota')
from matplotlib.lines import Line2D
l,lab=axs[0].get_legend_handles_labels()
fig.legend([*l,Line2D([0],[0],ls='--',lw=1.2,color=red)],lab+['Required margin'],ncol=3,loc='lower center',frameon=False,fontsize=8.8,handletextpad=.35)
fig.subplots_adjust(left=.125,right=.97,top=.88,bottom=.255,wspace=.14);fig.text(.55,.138,'Change per 100,000 eligible users',ha='center')
fig.savefig('real/Fig6.png',dpi=420);plt.close()
