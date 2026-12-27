from pathlib import Path
import numpy as np,pandas as pd,subprocess
subprocess.run(['sha256sum','-c','q/protocol.sha256'],check=True)
def check(z):
 assert np.allclose(z.C,z.UC-z.LC) and np.allclose(z.V,z.UV-z.LV)
 assert not ((z.C<0)|(z.V<0)).any()
 assert (((z.LC>=5)&(z.LV>=-50)).astype(int)-((z.UC<5)|(z.UV<-50)).astype(int)==z.decision).all()
frames=[]
for dataset in ['criteo','email','donors']:
 z=pd.read_csv('q/'+dataset+'.csv');check(z);assert len(z)==540
 t=z.query("pmin==pmax");m=t.groupby('method')[['C','V']].median()
 assert (m.loc['Prefix']<m.loc[['Grid','Event','Residual0.25']]).all().all()
 assert not t[t.method=='Prefix'].decision.any()
 for comp in ['Grid','Residual0.25']:
  print(dataset,comp,(100*(1-m.loc['Prefix']/m.loc[comp])).round(4).to_dict())
 frames.append(z.assign(dataset=dataset))
zz=pd.concat(frames)
eb=pd.read_csv('q/bernstein.csv');check(eb)
f=pd.concat([zz,eb.assign(method='EB')])
r=pd.read_csv('q/Table2.csv',thousands=',')
for _,row in r.iterrows():
 key='Residual0.25' if row.iloc[0]=='Residual' else row.iloc[0]
 m=f[(f.method==key)&(f.pmin==f.pmax)].groupby('dataset')[['C','V']].median().loc[['criteo','email','donors']]
 assert np.allclose(row.iloc[1:].astype(float),m.values.ravel(),atol=.00501)
z=pd.read_csv('q/stress.csv');check(z)
assert z[z.method=='Prefix'].groupby('setting').decision.sum().to_dict()=={'large':-30,'largeRange':0,'unshared':0}
ranks=pd.read_csv('q/ranks.csv');check(ranks)
def rank(k):return ranks[ranks.method==k].set_index(['model','seed','weight','fraction'])[['C','V']].sort_index()
assert (rank('Prefix')<rank('Grid')).sum().tolist()==[450,450]
assert (rank('Prefix')<rank('Residual0.25')).sum().tolist()==[450,445]
v=pd.read_csv('q/simulation.csv.gz')
assert v.groupby(['scenario','method']).size().eq(2000).all() and len(v)==42000
res=v.groupby(['scenario','method'])[['joint','mincover','false_support','false_exclusion','valid_support']].mean()
assert np.allclose(res,pd.read_csv('q/coverage.csv').set_index(['scenario','method']).sort_index()[res.columns])
assert v.query('scenario=="Tradeoff"').groupby('method').valid_support.sum().to_dict()==dict(Prefix=398,Grid=64,Residual=328)
a=pd.read_csv('q/citations.csv')
assert len(a)==55 and len(a.query('status=="Active"'))==50 and len(a[a.print_year>=2024])==44
print('Checks passed. 14,000 simulated cohorts, each scored with three methods.')
