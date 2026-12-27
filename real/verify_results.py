"""Offline verification from the distributed candidate-level and training files."""
import numpy as np,pandas as pd
from pathlib import Path
root=Path('real')
r='Residual0.25'
def read(name):return pd.read_csv(root/(name+'.csv'))
def verify(f,keys):
 t=read(f)
 assert np.allclose(t.UC-t.LC,t.C) and np.allclose(t.UV-t.LV,t.V)
 assert (t.C>=0).all() and (t.V>=0).all()
 assert ((t.LC.ge(5)&t.LV.ge(-50)).astype(int)-(t.UC.lt(5)|t.UV.lt(-50)).astype(int)==t.decision).all()
 assert t.groupby(keys+['method']).size().eq(30).all()
 return t
val=verify('validation',['cap'])
med=val.groupby('method')[['C','V']].median()
s=(med/med.loc['Grid']).mean(axis=1)
assert s[[r,'Residual0.5','Residual0.75','Residual1.0']].idxmin()==r
c=verify('primary',['cap','pmin'])
h=verify('external',['arm','cap'])
a=verify('learners',['model','seed'])
assert len(c)==870 and len(h)==510 and len(a)==1350
for tag,t in [('Criteo',c.query('cap==.1 and pmin==.85')),('Hillstrom',h.query('cap==.1 and arm=="Pooled"')),('learner checks',a)]:
 keys=[k for k in ['model','seed','weight','fraction'] if k in t]
 for y in ['C','V']:
  p=t.pivot(index=keys,columns='method',values=y)
  for ref in ['Grid','Event']:
   assert (p[r]<p[ref]).all()
   print(tag,y,ref,len(p),'narrower. Reduction in medians (%)',100*(1-p[r].median()/p[ref].median()))
 if tag!='learner checks':assert t[t.method.isin([r,'Grid','Event'])].decision.eq(0).all()
assert h.decision.eq(0).all()
assert c.query('cap==.20 and pmin==.85').groupby('method').decision.sum().to_dict()=={'Event':0,'Grid':-22,r:-29}
assert c.query('cap==.20 and pmin==.80').decision.eq(0).all()
assert a.groupby('method').decision.sum().to_dict()=={'Event':-32,'Grid':-90,r:-84} and a.decision.max()==0
ct=read('external_counts').query('arm=="Pooled"')
assert ct.groupby('split').records.sum().to_dict()=={'train':32000,'val':12800,'test':19200}
assert ct.query('split=="test"')[['conversions','visits']].sum().tolist()==[176,2792]
m=read('external_models');z=read('external_loss')
for row in m.itertuples():
 sub=z[(z.arm==row.arm)&(z.treatment==row.treatment)&(z.outcome==row.outcome)].set_index('round')
 assert len(sub)==150 and sub.validation.loc[[50,100,150]].idxmin()==row.round
 assert np.isclose(sub.validation.at[row.round],row.validation)
for n in ['quality','external_quality']:
 q=read(n)
 assert np.allclose(q.AUUC-q.full_gain*.5,q.Qini)
print('All paired checks passed, including 1,800 external training and validation rounds.')
