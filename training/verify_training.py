"""Offline numerical checks on training and held-out diagnostics."""
import pandas as pd,numpy as np
from pathlib import Path
p=Path('training')
m=pd.read_csv(p/'test_metrics.csv')
check=pd.read_csv(p/'predictions_check.csv')
assert len(check)==4 and (check.n==4193878).all() and check.max_absolute_difference.max()<1e-12
cal=pd.read_csv(p/'calibration.csv')
for key in check.model:
 h=pd.read_csv(p/(key+'_history.csv'),index_col=0)
 assert np.array_equal(h.index,range(1,151))
 assert np.allclose(h.loc[[50,100,150],'validation'],pd.read_csv(key+'.csv').loss,atol=1e-11,rtol=0)
 r=m.loc[(m.model==key)&(m.group=='full')].iloc[0]
 z=m.loc[(m.model==key)&(m.group!='full')]
 assert z.n.sum()==r.n and z.positives.sum()==r.positives
 u=cal[cal.model==key]
 assert u.n.sum()==r.n and u.positives.sum()==r.positives
 assert np.allclose(u.positives/u.n,u.observed_rate)
 assert np.isclose(np.average(u.mean_predicted,weights=u.n),r.predicted)
 d=pd.read_csv(p/(key+'_curve.csv'))
 tp=d.tp.values;fp=d.fp.values
 assert tp[-1]==r.positives and fp[-1]+tp[-1]==r.n
 fpr=np.r_[0,fp/fp[-1]];tpr=np.r_[0,tp/tp[-1]]
 assert abs(np.trapezoid(tpr,fpr)-r.roc_auc)<1e-10
 assert abs(np.sum(np.diff(tpr)*tp/(tp+fp))-r.ap)<1e-10
 print(key,'ROC AUC',round(r.roc_auc,6),'AP',round(r.ap,6),'lowest validation round',h.validation.idxmin())
a=pd.read_csv(p/'policy_checkpoints.csv')
assert len(a)==180 and a.decision.eq(0).all()
print(a.assign(C=a.UC-a.LC,V=a.UV-a.LV).groupby(['round','rule'])[['C','V']].median())
print('Training and observed test checks passed.')
