import os,contextlib,time,json,glob,math,random,numpy as np,pandas as pd,torch,torch.nn as nn,torch.nn.functional as F,torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from vgmodel import Guard; from vgaug import splice,channel
C=dict(kind='w2vbert',layers=16,bs=12,acc=2,hours=7.0,lr=1.5e-5,decay=0.92,head_lr=4e-4,warm=1000,val_every=2700,name='teacher',kd=0,init='',teacher='',tlayers=16,smoke=0); C.update(json.loads(os.environ.get('CFG','{}')))
RANK=int(os.environ.get('RANK',0)); WS=int(os.environ.get('WORLD_SIZE',1)); dev=torch.device('cuda',RANK); torch.cuda.set_device(dev)
if WS>1: dist.init_process_group('nccl')
torch.manual_seed(7+RANK); torch.backends.cuda.matmul.allow_tf32=True; torch.backends.cudnn.benchmark=True
def log(*a):
    if RANK==0: print('[%6.0f]'%(time.time()-T0),*a,flush=True)
T0=tl=time.time(); N=64000; HOP=320; T=199; D=json.load(open('/tmp/data.json'))
M=pd.concat([pd.read_parquet(d+'/meta.parquet').assign(bin=b) for d,b in D],ignore_index=True)
SEG={}
for d,_ in D:
    if os.path.exists(d+'/seg.npz'):
        z=np.load(d+'/seg.npz'); SEG.update({k:z[k] for k in z.files})
MM={b:np.memmap(b,dtype=np.int16,mode='r') for _,b in D}
AUG=M[M.split=='aug']; tr=M[M.split=='train'].reset_index(drop=True); va=M[M.split=='val'].reset_index(drop=True)
WR={'asvspoof5':.30,'la19':.12,'fleurs':.18,'peoples_speech':.18,'ami':.07,'add23':.10}; WF={'asvspoof5':.30,'la19':.13,'partialspoof':.08,'mlaad':.23,'dfadd':.05,'diffssd':.08,'vocoded':.13,'add23':.08}
fam=lambda s: next((k for k in ['asvspoof5','la19','partialspoof','mlaad','dfadd','diffssd','vocoded','fleurs','peoples_speech','ami','add23'] if s.startswith(k)),s)
tr['fam']=tr.src.map(fam); va['fam']=va.src.map(fam)
def trim(x):
    n=1+(len(x)-400)//160
    if n<20: return x
    c=np.cumsum(np.r_[0.,x.astype(np.float64)**2]); s=np.arange(n)*160; e=10*np.log10((c[s+400]-c[s])/400+1e-10); v=np.where(e>e.max()-random.uniform(30,45))[0]
    return x[v[0]*160:v[-1]*160+400]
def raw(r): return np.asarray(MM[r['bin']][r['off']:r['off']+r['n']],dtype=np.float32)/32768
class Train(torch.utils.data.IterableDataset):
    def __init__(s):
        s.rows=tr[['bin','off','n','label','id']].to_dict('list'); s.G={0:{},1:{}}
        for (f,l),g in tr.groupby(['fam','label']): s.G[l][f]=(g.index.to_numpy(),[h.index.to_numpy() for _,h in g.groupby('attack')])
        s.W={}
        for l,W in ((1,WR),(0,WF)):
            k=[f for f in s.G[l]]; w=np.array([W.get(f,.02) for f in k]); s.W[l]=(k,w/w.sum())
    def __iter__(s):
        wi=torch.utils.data.get_worker_info(); rng=np.random.default_rng([int(time.time()),RANK,wi.id]); random.seed(int(rng.integers(1<<30)))
        while True:
            l=int(rng.random()<0.5); k,w=s.W[l]; allx,byatt=s.G[l][k[rng.choice(len(k),p=w)]]
            i=int(rng.choice(allx)) if (l==1 or rng.random()<0.5) else int(rng.choice(byatt[int(rng.integers(len(byatt)))]))
            r={c:v[i] for c,v in s.rows.items()}; x=raw(r); seg=SEG.get(r['id'])
            if seg is None:
                if rng.random()<0.35: x=trim(x)
                if rng.random()<0.12: L=int(rng.integers(16000,48000)); o=int(rng.integers(max(1,len(x)-L))); x=x[o:o+L]
                f=np.full(T,l,np.float32)
            if len(x)>=N:
                o=int(rng.integers((len(x)-N)//HOP+1))*HOP; x=x[o:o+N]
                if seg is not None: f=seg[o//HOP:o//HOP+T].astype(np.float32)
            else:
                if seg is not None: q=len(x)//HOP; x=x[:q*HOP]; f=np.tile(seg[:q],T//max(q,1)+1)[:T].astype(np.float32)
                x=np.tile(x,N//max(len(x),1)+1)[:N]
            if len(f)<T: f=np.r_[f,np.full(T-len(f),-1,np.float32)]
            y=float(l) if seg is None else float((f[f>=0]>0).all())
            yield torch.from_numpy(x.copy()),torch.tensor(y,dtype=torch.float32),torch.from_numpy(f)
def eer(b,s):
    a=np.r_[b,s]; y=np.r_[np.ones(len(b)),np.zeros(len(s))][np.argsort(a,kind='mergesort')]; fr=np.r_[0,np.cumsum(y)/len(b)]; fa=np.r_[1,1-np.cumsum(1-y)/len(s)]; i=np.argmin(abs(fr-fa)); return 50*(fr[i]+fa[i])
VI=pd.concat([g.sample(min(len(g),900),random_state=0) for _,g in va.groupby(['src','label'])])
def validate(m,tag):
    m.eval(); I=VI.iloc[RANK::WS]; out=np.zeros(len(VI))
    for a in range(0,len(I),64):
        X=np.stack([np.tile(x,N//len(x)+1)[:N] for x in (raw(r) for r in I.iloc[a:a+64].to_dict('records'))])
        with torch.inference_mode(),torch.autocast('cuda',torch.float16): out[np.arange(RANK+a*WS,min(len(VI),RANK+(a+64)*WS),WS)[:len(X)]]=m(torch.from_numpy(X).to(dev))[0].float().cpu().numpy()
    o=torch.from_numpy(out).to(dev)
    if WS>1: dist.all_reduce(o)
    o=o.cpu().numpy(); v=VI.assign(s=o); R={}; B=v[v.label==1].s.values; S=v[v.label==0].s.values
    for k in ('asvspoof5_dev','la19_dev'): 
        g=v[v.src==k]
        if g.label.nunique()==2: R[k]=eer(g[g.label==1].s.values,g[g.label==0].s.values)
    for k,g in v[v.label==0].groupby('src'): R['F:'+k]=eer(B,g.s.values)
    for k,g in v[v.label==1].groupby('src'): R['R:'+k]=eer(g.s.values,S)
    R['pooled']=eer(B,S); log('VAL',tag,json.dumps({k:round(float(x),2) for k,x in R.items()})); m.train(); return R['pooled'],v
log(tr.groupby(['fam','label']).size().to_dict(),'val',len(VI),'seg',len(SEG))
def bank(I,L): return torch.from_numpy(np.stack([np.resize(raw(r),L) for r in I.to_dict('records')])).to(dev)
noise=bank(AUG[AUG.src!='rir'].iloc[RANK::WS][:3500],80000); rir=bank(AUG[AUG.src=='rir'],16000); log('noise',noise.shape,'rir',rir.shape)
model=Guard(C['kind'],C['layers']).to(dev)
if C['init']: log(model.load_state_dict(torch.load(glob.glob(C['init'],recursive=True)[0],map_location='cpu'),strict=False))
E=None
if C['kd']:
    E=Guard('w2vbert',C['tlayers']); E.load_state_dict({k:v.float() for k,v in torch.load(glob.glob(C['teacher'],recursive=True)[0],map_location='cpu').items()}); E=E.to(dev).half().eval().requires_grad_(False); from vgmodel import Fbank; E.fe=Fbank().to(dev)
    def tea(x):
        with torch.no_grad(),torch.autocast('cuda',torch.float16): a,b,_,_=E(x); return a,b
G=[]; seen=set(); Lr=lambda i:C['lr']*C['decay']**(C['layers']-i)
for i,l in enumerate(model.enc.encoder.layers): p=list(l.parameters()); seen|={id(q) for q in p}; G.append(dict(params=p,lr=Lr(i+1),weight_decay=0.01))
hp=list(model.head.parameters()); seen|={id(q) for q in hp}; G.append(dict(params=hp,lr=C['head_lr'],weight_decay=0.01)); rest=[p for p in model.parameters() if id(p) not in seen]; G.append(dict(params=rest,lr=Lr(0),weight_decay=0.01))
opt=torch.optim.AdamW(G,betas=(0.9,0.98),eps=1e-6,fused=True); base=[g['lr'] for g in G]; sc=torch.amp.GradScaler('cuda',init_scale=2**12)
net=DDP(model,device_ids=[RANK],gradient_as_bucket_view=True,find_unused_parameters=False) if WS>1 else model
ema={k:v.detach().float().cpu().clone() for k,v in model.state_dict().items() if v.is_floating_point()} if RANK==0 else None
DL=iter(torch.utils.data.DataLoader(Train(),batch_size=C['bs'],num_workers=2,pin_memory=True,prefetch_factor=6,persistent_workers=True))
def save(tag):
    if RANK==0: torch.save({k:v.half() for k,v in ema.items()},f'/kaggle/working/{C["name"]}{tag}.pt')
def with_ema(f):
    bak={k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
    sd=model.state_dict()
    if RANK==0: 
        for k,v in ema.items(): sd[k].copy_(v)
    if WS>1:
        for k in sd: dist.broadcast(sd[k],0)
    r=f(); 
    for k in sd: sd[k].copy_(bak[k])
    return r
bw=F.binary_cross_entropy_with_logits
step=0; H=C['hours']*3600; run=[0,0,0]; lastv=time.time(); ts=time.time(); model.train(); stop=False
while not stop:
    pr=torch.tensor([(time.time()-ts)/H],device=dev)
    if WS>1: dist.broadcast(pr,0)
    pr=float(pr); lrf=min(1,(step+1)/C['warm'])*(0.02+0.98*0.5*(1+math.cos(math.pi*min(1,pr))))
    for g,b in zip(opt.param_groups,base): g['lr']=b*lrf
    opt.zero_grad(set_to_none=True)
    for a in range(C['acc']):
        x,y,f=[t.to(dev,non_blocking=True) for t in next(DL)]
        with torch.no_grad(): x,y,f=splice(x,y,f); x=channel(x,noise,rir,min(1,0.5+step/2000))
        with (net.no_sync() if WS>1 and a<C['acc']-1 else contextlib.nullcontext()):
            with torch.autocast('cuda',torch.float16): o,fr,_,_=net(x)
            ys=y*0.98+0.01; m=(f>=0).float(); L1=bw(o,ys); L2=(F.binary_cross_entropy_with_logits(fr[:,:T],f.clamp_min(0),reduction='none')*m).sum()/m.sum().clamp_min(1); loss=L1+0.3*L2
            if E is not None:
                to,tf=tea(x); L3=bw(o/2,torch.sigmoid(to.float()/2))*2+F.mse_loss(o,to.float().clamp(-12,12))*0.02+bw(fr[:,:T]/2,torch.sigmoid(tf[:,:T].float()/2)); loss=loss*0.5+L3*0.5
            sc.scale(loss/C['acc']).backward()
        run[0]+=float(L1.detach())/C['acc']; run[1]+=float(L2.detach())/C['acc']; run[2]+=float(((o.detach()>0)==(y>0.5)).float().mean())/C['acc']
    sc.unscale_(opt); gn=nn.utils.clip_grad_norm_(model.parameters(),5.0); sc.step(opt); sc.update(); step+=1
    if step==1: log('unused',[n for n,p in model.named_parameters() if p.grad is None][:8])
    if RANK==0 and step%20==0:
        dcy=min(0.98,step/(step+200)); sd=model.state_dict()
        for k,v in ema.items(): v.mul_(dcy).add_(sd[k].float().cpu(),alpha=1-dcy)
    if step%200==0: log(f'step {step} pr {pr:.3f} L {run[0]/200:.4f} fr {run[1]/200:.4f} acc {run[2]/200:.4f} gn {float(gn):.2f} clips/s {200*C["bs"]*C["acc"]*WS/(time.time()-(tl if step>200 else ts)):.0f} mem {torch.cuda.max_memory_allocated()/1e9:.1f}'); run=[0,0,0]; tl=time.time()
    fl=torch.tensor([float(time.time()-lastv>C['val_every']),float(pr>=1 or (C['smoke'] and step>=C['smoke']))],device=dev)
    if WS>1: dist.broadcast(fl,0)
    if fl[0]>0 and not fl[1]: with_ema(lambda:validate(model,f'ema@{step}')); save(''); lastv=time.time(); tl=time.time()
    stop=fl[1]>0
validate(model,'raw-final'); _,v=with_ema(lambda:validate(model,'ema-final')); save('')
if RANK==0: v.drop(columns=['bin']).to_parquet(f'/kaggle/working/{C["name"]}_val.parquet'); log('FINISHED',step)
if WS>1: dist.destroy_process_group()
