"""Recalculate paired estimates from published data. No GPU or network required."""
from pathlib import Path
import csv,json,hashlib
import numpy as np
from scipy.stats import t,norm as normal,binomtest
here=Path(__file__).resolve().parents[1]
d=here/'data'
r=here/'recomputed'
r.mkdir(exist_ok=True)
def require(ok,msg):
    if not ok: raise ValueError(msg)
def read(path):return json.loads(path.read_text(encoding='utf-8-sig'))
def save(path,obj):path.write_text(json.dumps(obj,indent=2),encoding='utf-8')
for line in (here/'SHA256SUMS').read_text(encoding='utf-8').splitlines():
    expected,name=line.split('  ',1)
    require(hashlib.sha256((here/name).read_bytes()).hexdigest()==expected,name)
z=read(here/'records/frozen.json')
cfg=z['config']
L=cfg['lengths']
T=cfg['steps']
rng=np.random.default_rng(cfg['bootstrap_seed'])
a=.05/6
def interval(x,p=a):
    return np.quantile(x,[p,1-p],axis=0).T
def table(name,columns,rows):
    with (r/(name+'.csv')).open('w',newline='') as f:
        w=csv.writer(f)
        w.writerow(columns.split())
        w.writerows(rows)
def sample(s):
    with (d/(s+'.csv')).open() as f: rows=list(csv.DictReader(f))
    _,g,c=np.unique([int(x['cluster']) for x in rows],return_inverse=True,return_counts=True)
    return np.array([int(x['target']) for x in rows]),g.reshape(-1),c

with (here/'results/metrics.csv').open() as f:
    metrics={(int(i['seed']),int(i['step']),int(i['length'])):i for i in csv.DictReader(f)}
def load(seed,step,target):
    if seed==61001:
        with np.load(d/'A-pred.npz') as p:
            y=np.stack([p[str(l)][:,0]==target for l in L],axis=1)
            for l in L:
                require(abs(p[str(l)][:,1].mean(dtype=float)-float(metrics[seed,step,l]['confidence']))<1e-10,'confidence')
    else:
        with np.load(d/f'{seed}.npz') as p:
            y=np.unpackbits(p['hits'][T.index(step)],axis=-1,count=len(target)).T
    for l,m in zip(L,y.mean(0)):
        require(abs(m-float(metrics[seed,step,l]['accuracy']))<1e-10,'accuracy mismatch')
    return y.astype('i1')
def agg(g,v):
    return np.stack([np.bincount(g,weights=x) for x in v.T],axis=1)
def boot(s,c):
    # Collapse identical cluster totals and sizes without changing resampling law.
    keys,freq=np.unique(np.column_stack((s,c)),axis=0,return_counts=True)
    print('cluster profiles',len(keys))
    vals=[]
    for _ in range(100):
        b=rng.multinomial(len(c),freq/freq.sum(),size=200)@keys
        vals.append(b[:,:-1]/b[:,-1:])
    return np.vstack(vals)
target,g,c=sample('A')
y=load(61001,500,target)
n=len(y)
v=np.diff(y,axis=1)
delta=y[:,-1]-y[:,0]
require(np.array_equal(v.sum(1),delta),'telescoping')
cells=np.bincount(2*y[:,0]+y[:,-1],minlength=4)
b,h,j,e=map(int,cells)
require(h-j==delta.sum(),'pairs')
print('A',cells,y.mean(0))
s=agg(g,v)
draw=boot(s,c)
ix=c.argmax()
omit=boot(np.delete(s,ix,axis=0),np.delete(c,ix))
res=dict(cells=cells.tolist(),correction=h/(h+b),harm=j/(j+e),mcnemar=binomtest(h,h+j).pvalue if h+j else 1,
         gain=delta.mean(),ci=interval(draw.sum(1)).tolist(),story_ci=(delta.mean()+np.array([-1,1])*normal.isf(a)*delta.std(ddof=1)/np.sqrt(n)).tolist(),
         largest=int(c[ix]),removed=delta[g!=ix].mean(),removed_ci=interval(omit.sum(1)).tolist())
adj=np.column_stack((draw,np.diff(draw,axis=1)))
est=np.r_[v.mean(0),np.diff(v.mean(0))]
table('adjacent','contrast estimate lower upper',zip(['g'+str(l) for l in L[:-1]]+['diff'+str(l) for l in L[:-2]],est,*interval(adj,.05/18).T))
if res['mcnemar']==0: res['mcnemar']='<1e-300'
print(res)
target,g,c=sample('C')
ds=[]
acc=[]
for seed in z['C']:
    ys=np.stack([load(seed,t0,target) for t0 in T])
    ds.append(ys[:,:,-1]-ys[:,:,0])
    acc.append(ys.mean(axis=1))
    if seed%10==0: print(seed)
ds=np.array(ds)
acc=np.array(acc)
G=ds.mean(2)
require(np.allclose(G,acc[:,:,-1]-acc[:,:,0]),'stage gain')
K=len(ds)
table('seeds','seed g100 g200 g300 g400 g500 change',np.column_stack((z['C'],G,G[:,-1]-G[:,0])))
table('stages','step a4 a8 a16 a32 a64 a128 gain',np.column_stack((T,acc.mean(0),G.mean(0))))
u=np.stack((ds[:,-1],ds[:,-1]-ds[:,0]),axis=2)
m=u.mean(1)
cross=np.stack([agg(g,x) for x in u]).reshape(K,-1)
draw=[]
for _ in range(100):
    w=rng.multinomial(K,np.ones(K)/K,size=100)
    weights=rng.multinomial(len(c),np.ones(len(c))/len(c),size=100)
    sums=(w@cross).reshape(100,len(c),2)
    draw.append(np.einsum('ij,ijk->ik',weights,sums)/(weights@c)[:,None]/K)
lo=(m.sum(0)-m)/(K-1)
res.update(C_mean=m.mean(0).tolist(),C_sd=m.std(0,ddof=1).tolist(),C_ci=(m.mean(0)[:,None]+m.std(0,ddof=1)[:,None]/np.sqrt(K)*t.isf(a,K-1)*np.array([-1,1])).tolist(),cross_ci=interval(np.vstack(draw)).tolist(),positive=(m>0).sum(0).tolist(),loo=[lo.min(0).tolist(),lo.max(0).tolist()],ranges=[m.min(0).tolist(),m.max(0).tolist()])
save(r/'summary.json',res)
if res['mcnemar']==0: res['mcnemar']='<1e-300'
print(res)

expected=read(here/'results/summary.json')
for field,value in expected.items():
    if field=='mcnemar':continue
    require(np.allclose(value,res[field],atol=1e-8),field)
for name in ['seeds','stages','adjacent']:
    def data(folder):
        with (folder/(name+'.csv')).open() as f:return list(csv.reader(f))[1:]
    got,source=data(r),data(here/'results')
    require(len(got)==len(source),name)
    for a1,a2 in zip(got,source):
        require(a1[0]==a2[0] and np.allclose(np.array(a1[1:],float),np.array(a2[1:],float),atol=1e-8),name)
print('PASS: 1,926 accuracy cells, A confidence, paired counts, intervals and training contrasts')
import sys,subprocess
target,group,count=sample('pilot')
k=len(count)
n=len(target)
diffs=[]
for seed in cfg['pilot_seeds']:
    with np.load(d/f'{seed}.npz') as f:
        y=np.unpackbits(f['hits'],axis=-1,count=n).astype('i1')
        diffs.append((y[:,-1]-y[:,0])[[0,-1]])
early,late=np.array(diffs).transpose(1,0,2)
var=late.var(axis=1,ddof=1)/n
sums=np.stack([np.bincount(group,weights=row,minlength=k) for row in late],axis=1)
rng=np.random.default_rng(cfg['bootstrap_seed'])
draws=[]
for i in range(200):
    idx=rng.integers(k,size=(100,k))
    draws.append(sums[idx].sum(axis=1)/count[idx].sum(axis=1)[:,None])
effects=np.concatenate(draws).var(axis=0,ddof=1)/var
q=(late!=0).mean(1).max()
sd=max(late.mean(1).std(ddof=1),(late-early).mean(1).std(ddof=1))
plan=json.loads(subprocess.check_output([sys.executable,str(here/'scripts/budget.py'),'--q',str(q),'--deff',str(max(1,effects.max())),'--sd',str(sd)]))
require(plan['n']==z['plan']['n'] and plan['k']==z['plan']['k'],'pilot')
print('PASS: pilot budget',plan['n'],plan['k'])
