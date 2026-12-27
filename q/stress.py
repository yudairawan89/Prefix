from procedure import *
def hashes(part):
 a=np.load(part+'.npy',mmap_mode='r')
 return pd.util.hash_pandas_object(pd.DataFrame(a[:,:12]),index=False).values
t,y,mu=data('test')
a,b,c=[hashes(i) for i in ['train','val','test']]
keep=~np.isin(c,np.r_[a,b])
print('overlap train',np.isin(c,a).sum(),'kept',keep.sum(),flush=True)
r=[]
for tag,T,Y,M,ab,cap in [('unshared',t[keep],y[keep],mu[:,keep],(.85,.85),.10),('large',t,y,mu,(.85,.85),.20),('largeRange',t,y,mu,(.80,.90),.20)]:
 s=evaluate(T,Y,M,.85,ab,cap)
 print(tag,s.groupby('method')[['C','V','decision']].agg({'C':'median','V':'median','decision':'sum'}),flush=True)
 r.append(s.assign(setting=tag,n=len(T)))
pd.concat(r).to_csv('q/stress.csv',index=False)
