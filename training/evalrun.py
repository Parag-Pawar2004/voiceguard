"""Score full benchmark test sets. One row per clip: scores of every system, plus label and metadata."""
import os,sys,io,json,glob,time,threading,queue,traceback,re,tarfile,zipfile,subprocess
import numpy as np,torch,soundfile as sf,pyarrow.parquet as pq,pandas as pd
from concurrent.futures import ProcessPoolExecutor
C=dict(sets=[],W=3,limit=0,hours=10.5,frames=[]); C.update(json.loads(os.environ.get('CFG','{}'))); N=64000; T0=time.time(); OUT='/kaggle/working/scores/'; os.makedirs(OUT,exist_ok=True); TMP='/tmp/ev/'; os.makedirs(TMP,exist_ok=True)
def log(*a): print('[%6.0f]'%(time.time()-T0),*a,flush=True)
def dec(t):
    src,W=t
    try:
        x,sr=sf.read(io.BytesIO(src) if isinstance(src,(bytes,bytearray)) else src,dtype='float32',always_2d=True); x=x.mean(1) if x.shape[1]>1 else x[:,0]
        if sr!=16000: import soxr; x=soxr.resample(x,sr,16000)
        n=len(x)
        if n==0: return np.zeros((1,N),np.int16),0
        if n<N: X=np.tile(x,N//n+1)[:N][None]
        else:
            k=min(W,-(-n//N)); X=np.stack([x[int(o):int(o)+N] for o in (np.linspace(0,n-N,k) if k>1 else [0])])
        return (np.clip(X,-1,1)*32767).astype(np.int16),n
    except Exception: return None,0
# ---------------------------------------------------------------- systems
def load_guard(path,kind,layers,dev):
    from vgmodel import Guard,Fbank
    m=Guard(kind,layers); m.load_state_dict({k:v.float() for k,v in torch.load(path,map_location='cpu').items()}); m=m.to(dev).half().eval()
    if kind=='w2vbert': m.fe=Fbank().to(dev)
    return m
class V3(torch.nn.Module):
    def __init__(s,dev):
        super().__init__(); sys.path.insert(0,'/tmp/vg'); from voiceguard.torch_pipeline import build_v3; from pathlib import Path
        s.m=build_v3([Path(f'/tmp/vg/models/v3/head_{i}.pt') for i in range(3)]).to(dev)
    def forward(s,x): return s.m(x)[0].float()
def systems(dev):
    S={}
    for name,g,kind,layers in C['models']:
        p=glob.glob(g,recursive=True)
        if p: S[name]=load_guard(p[0],kind,layers,dev); log(name,p[0])
    if C.get('v3',1): S['v3']=V3(dev)
    return S
class Worker(threading.Thread):
    def __init__(s,i,q): super().__init__(daemon=True); s.i,s.q=i,q; s.dev=torch.device('cuda',i); s.S=systems(s.dev); s.out={}; s.fr={}; s.err=None
    @torch.inference_mode()
    def run(s):
        while True:
            b=s.q.get()
            if b is None: s.q.task_done(); return
            try:
                key,X,keep=b; x=torch.from_numpy(X).to(s.dev).float()/32768
                R={}
                for n,m in s.S.items():
                    with torch.autocast('cuda',torch.float16):
                        if n=='v3': R[n]=m(x).cpu().numpy()
                        else:
                            a,f,_,_=m(x); f=f.float(); R[n]=a.float().cpu().numpy(); R[n+'_fmin']=torch.nn.functional.avg_pool1d(f[:,None],16,4)[:,0].amin(1).cpu().numpy(); R[n+'_fmean']=f.mean(1).cpu().numpy()
                            if keep: s.fr.setdefault(n,[]).append((key,f.half().cpu().numpy()))
                s.out.setdefault('w',[]).append((key,R))
            except Exception as e: s.err=e; traceback.print_exc()
            s.q.task_done()
# ---------------------------------------------------------------- data sources: yield (bytes|path, row dict)
def arena(name,org='SpeechAntiSpoofingBenchmarks'):
    from huggingface_hub import HfApi,hf_hub_download
    fs=sorted(f.rfilename for f in HfApi().dataset_info(f'{org}/{name}').siblings if f.rfilename.startswith('data/test-') and f.rfilename.endswith('.parquet'))
    pq_=queue.Queue(3)
    def dl():
        for f in fs:
            for a in range(6):
                try: pq_.put(hf_hub_download(f'{org}/{name}',f,repo_type='dataset',local_dir=TMP+name)); break
                except Exception as e: log('retry',f,repr(e)[:100]); time.sleep(20*(a+1))
        pq_.put(None)
    threading.Thread(target=dl,daemon=True).start()
    while (p:=pq_.get()) is not None:
        for b in pq.ParquetFile(p).iter_batches(512):
            for r in b.to_pylist(): yield r['audio']['bytes'],dict(id=r['path'],label=1-int(r['label']),notes=r.get('notes') or '')
        os.remove(p)
def zdl(rec,f):
    g=glob.glob('/kaggle/input/**/'+f,recursive=True)
    if g: return g[0]
    p=TMP+f
    if not os.path.exists(p):
        r=subprocess.run(['curl','-sSL','--retry','8','-C','-','-o',p,f'https://zenodo.org/api/records/{rec}/files/{f}/content']); log(f,os.path.getsize(p)//10**6,r.returncode)
    return p
def _add(rnd,rec):
    from huggingface_hub import hf_hub_download
    L=pq.read_table(hf_hub_download(f'SpeechAntiSpoofingBenchmarks/ADD2023_track12_test_r{rnd}','data/labels.parquet',repo_type='dataset')).to_pandas()
    lab={os.path.splitext(str(u))[0]:1-int(y) for u,y in zip(L.utterance_id,L.label)}
    ps=[zdl(rec,f'track1_2-testR{rnd}.tar.gz.{i:02d}') for i in range(8)]; pr=subprocess.Popen(['cat']+ps,stdout=subprocess.PIPE)
    with tarfile.open(fileobj=pr.stdout,mode='r|gz') as tf:
        for m in tf:
            u=os.path.splitext(os.path.basename(m.name))[0]
            if m.isfile() and u in lab: yield tf.extractfile(m).read(),dict(id=u,label=lab[u],notes='')
def ADD2023_R1(): return _add(1,'12175884')
def ADD2023_R2(): return _add(2,'12176326')
def PartialSpoof():
    tarfile.open(zdl('5766198','database_segment_labels_v1.2.tar.gz')).extractall(TMP+'ps'); S=np.load(glob.glob(TMP+'ps/**/eval_seglab_0.02.npy',recursive=True)[0],allow_pickle=True).item()
    k=list(S); np.savez_compressed('/kaggle/working/ps_eval_seg.npz',ids=np.array(k),off=np.cumsum([0]+[len(S[u]) for u in k]),lab=np.concatenate([np.asarray(S[u]).astype(np.uint8) for u in k]))
    with tarfile.open(zdl('5766198','database_eval.tar.gz')) as tf:
        for m in tf:
            u=os.path.splitext(os.path.basename(m.name))[0]
            if m.isfile() and u in S and m.name.endswith('.wav'): yield tf.extractfile(m).read(),dict(id=u,label=int(np.asarray(S[u]).astype(int).all()),notes='')
def WaveFake():
    R=glob.glob('/kaggle/input/**/generated_audio',recursive=True)[0]
    for d in sorted(os.listdir(R)):
        for f in sorted(glob.glob(f'{R}/{d}/**/*.wav',recursive=True)): yield f,dict(id=d+'/'+os.path.basename(f),label=0,notes=d)
    lj=[f for f in glob.glob('/kaggle/input/**/LJ0*-*.wav',recursive=True) if 'generated_audio' not in f]; log('LJ real',len(lj))
    for f in sorted(lj): yield f,dict(id=os.path.basename(f),label=1,notes='ljspeech')
    try:
        p=TMP+'jsut.zip'; subprocess.run(['curl','-sSL','--retry','5','-o',p,'http://ss-takashi.sakura.ne.jp/corpus/jsut_ver1.1.zip']); z=zipfile.ZipFile(p)
        for n in z.namelist():
            if 'basic5000' in n and n.endswith('.wav'): yield z.read(n),dict(id=os.path.basename(n),label=1,notes='jsut')
    except Exception as e: log('jsut',repr(e))
def MLAAD_unseen():
    p=TMP+'ml'; os.makedirs(p,exist_ok=True); subprocess.run(['tar','xf',glob.glob('/kaggle/input/**/mlaad_tiny.tar',recursive=True)[0],'-C',p],check=True)
    for f in sorted(glob.glob(p+'/fake/*/*/*')):
        l,g=f.split('/')[-3:-1]
        if f.endswith(('.wav','.flac','.mp3')): yield f,dict(id='/'.join(f.split('/')[-4:]),label=0,notes=f'{l}|{g}')
    for f in sorted(glob.glob(p+'/original/**/*.*',recursive=True)):
        if f.endswith(('.wav','.flac','.mp3')): yield f,dict(id='/'.join(f.split('/')[-4:]),label=1,notes=f.split('/original/')[1].split('/')[0]+'|original')
LOCAL={f.__name__:f for f in (ADD2023_R1,ADD2023_R2,PartialSpoof,WaveFake,MLAAD_unseen)}
def main():
    ex=ProcessPoolExecutor(max(2,os.cpu_count()))          # fork before CUDA starts
    list(ex.map(int,range(8)))
    q=queue.Queue(12); W=[Worker(i,q) for i in range(torch.cuda.device_count())]; [w.start() for w in W]; done={os.path.basename(p)[:-8] for p in glob.glob('/kaggle/input/**/scores/*.parquet',recursive=True)}
    from collections import deque
    for name in C['sets']:
        if name in done or time.time()-T0>C['hours']*3600: log('skip',name); continue
        t=time.time()
        try:
            rows=[]; bk,bx=[],[]; keep=name in C['frames']; pend=deque(); src=iter(LOCAL[name]() if name in LOCAL else arena(name)); buf=[]; live=True; nw=0
            def drain(f,ms):
                nonlocal bk,bx,nw
                for (x,n),m in zip(f,ms):
                    i=len(rows); m['n']=n; rows.append(m)
                    if x is None: continue
                    for j in range(len(x)): bk.append((i,j)); bx.append(x[j])
                    if len(bx)>=96: q.put((np.array(bk),np.stack(bx),keep)); nw+=len(bx); bk,bx=[],[]
            while live or pend:
                if live:
                    for _ in range(256):
                        r=next(src,None)
                        if r is None or (C['limit'] and len(rows)+len(buf)+256*len(pend)>=C['limit']): live=False; break
                        buf.append(r)
                    if buf: pend.append((ex.map(dec,[(b,C['W']) for b,_ in buf],chunksize=16),[m for _,m in buf])); buf=[]
                while pend and (len(pend)>8 or not live): drain(*pend.popleft())
                if len(rows) and (len(rows)//25600)!=((len(rows)-256)//25600): log(name,len(rows),'%.0f clips/s'%(len(rows)/(time.time()-t)))
            if bx: q.put((np.array(bk),np.stack(bx),keep)); nw+=len(bx)
            q.join()
            for w in W:
                if w.err: raise w.err
            d=pd.DataFrame(rows); K=np.concatenate([k for w in W for k,_ in w.out['w']]); cols=W[0].out['w'][0][1] if W[0].out.get('w') else W[1].out['w'][0][1]
            for c in cols:
                v=np.concatenate([r[c] for w in W for _,r in w.out['w']]).astype(np.float64); g=pd.Series(v).groupby(K[:,0]); d[c]=(g.min() if c.endswith('fmin') else g.mean()).reindex(range(len(d))).astype('float32')
            if keep:
                for n in W[0].fr:
                    kk=np.concatenate([k for w in W for k,_ in w.fr.get(n,[])]); ff=np.concatenate([f for w in W for _,f in w.fr.get(n,[])]); np.savez(f'/kaggle/working/frames_{name}_{n}.npz',k=kk,f=ff)
            for w in W: w.out={}; w.fr={}
            d.to_parquet(OUT+name+'.parquet')
            from train_eer import eer
            log('DONE',name,len(d),'windows',nw,'%.0fs'%(time.time()-t),'nan',int(d[list(cols)[0]].isna().sum()),{c:round(eer(d[c][(d.label==1)&d[c].notna()].values,d[c][(d.label==0)&d[c].notna()].values),3) for c in cols if d.label.nunique()==2})
        except Exception: traceback.print_exc(); q.join(); [w.out.clear() or w.fr.clear() for w in W]
main()
