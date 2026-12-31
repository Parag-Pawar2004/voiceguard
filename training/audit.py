# VoiceGuard v4 contamination audit: is any test audio already inside the 397,572-clip training set?
# (1) audio fingerprints (Haitsma-Kalker) that survive cropping, resampling and codecs; (2) id matches; (3) dataset cards.
import os,io,re,sys,glob,json,time,shutil,tarfile,subprocess,traceback,random
import numpy as np,pandas as pd,soundfile as sf,pyarrow.parquet as pq
from concurrent.futures import ProcessPoolExecutor
SR=16000; W='/kaggle/working/'; T0=time.time(); NF=4096; HOP=256
def log(*a): print('[%6.0f]'%(time.time()-T0),*a,flush=True)
f=np.fft.rfftfreq(NF,1/SR); ed=np.geomspace(300,3000,34); BI=[np.where((f>=ed[i])&(f<max(ed[i+1],ed[i]+4)))[0] for i in range(33)]
lo=np.array([b[0] for b in BI]); hi=np.array([b[-1]+1 for b in BI]); win=np.hanning(NF).astype(np.float32); P2=(1<<np.arange(32,dtype=np.uint64))
def fp(x):
    """32-bit hash every 16 ms; quiet frames are dropped (hash 0)."""
    if len(x)<NF+HOP*4: return np.zeros(0,np.uint32)
    F=np.lib.stride_tricks.sliding_window_view(x,NF)[::HOP]*win
    p=np.abs(np.fft.rfft(F,axis=1))**2; c=np.concatenate([np.zeros((len(p),1)),np.cumsum(p,1)],1); E=c[:,hi]-c[:,lo]
    d=E[:,:-1]-E[:,1:]; b=(d[1:]-d[:-1])>0; h=(b.astype(np.uint64)@P2).astype(np.uint32); e=E.sum(1)[1:]; h[e<e.max()*1e-4]=0
    return h
def job(t):
    b,o,n=t; MM=np.memmap(b,dtype=np.int16,mode='r'); return [fp(np.asarray(MM[a:a+k],dtype=np.float32)) for a,k in zip(o,n)]
def dec(src):
    try:
        x,sr=sf.read(io.BytesIO(src) if isinstance(src,bytes) else src,dtype='float32',always_2d=True); x=x.mean(1)
        if sr!=SR: import soxr; x=soxr.resample(x,sr,SR)
        return fp(x[:25*SR]*32768)
    except Exception: return np.zeros(0,np.uint32)
def mp3(t):
    x,g=t; r=np.random.default_rng(g); s=int(r.integers(0,max(1,len(x)-3*SR))); x=x[s:s+3*SR].astype(np.float32)/32768
    e=subprocess.run('ffmpeg -loglevel error -f f32le -ar 16000 -ac 1 -i pipe:0 -b:a 32k -f mp3 pipe:1'.split(),input=x.tobytes(),capture_output=True).stdout
    d=subprocess.run('ffmpeg -loglevel error -i pipe:0 -ar 16000 -ac 1 -f f32le pipe:1'.split(),input=e,capture_output=True).stdout
    return fp(np.frombuffer(d,np.float32)*32768)
EX=ProcessPoolExecutor(4)
M=[]
for p in sorted(glob.glob('/kaggle/input/**/meta.parquet',recursive=True)):
    d=pd.read_parquet(p); d['bin']=os.path.dirname(p)+'/audio.bin'; M.append(d)
M=pd.concat(M,ignore_index=True); A=M[M.split.isin(['train','val'])].reset_index(drop=True); log('clips',len(A),A.split.value_counts().to_dict())
A[[c for c in ['id','label','attack','speaker','src','split','codec','n'] if c in A]].to_parquet(W+'train_manifest.parquet')
print(A[A.label==0].groupby('src').attack.unique().map(lambda v:sorted(map(str,v))[:140]).to_dict())
# calibration pack = the held-out dev clips the teacher was validated on
VP=glob.glob('/kaggle/input/**/teacher_val.parquet',recursive=True)[0]; V=pd.read_parquet(VP); print(V.columns.tolist(),len(V))
X=[];off=0;rows=[]
B0={(r.id,r.src):(r.bin,r.off,r.n) for r in A[A.split=='val'].itertuples()}
with open(W+'calib.bin','wb') as g:
    for r in V.itertuples():
        b,o,n=B0[(r.id,r.src)]; x=np.memmap(b,dtype=np.int16,mode='r')[o:o+n]; g.write(x.tobytes()); rows.append(dict(id=r.id,src=r.src,label=int(r.label),speaker=r.speaker,attack=r.attack,off=off,n=int(n))); off+=int(n)
pd.DataFrame(rows).to_parquet(W+'calib.parquet'); shutil.copy(glob.glob('/kaggle/input/**/teacher.pt',recursive=True)[0],W+'teacher.pt'); shutil.copy(VP,W); log('assets saved')
# index
J=[(b,g.off.values[i:i+400],g.n.values[i:i+400]) for b,g in A.groupby('bin',sort=False) for i in range(0,len(g),400)]; order=np.concatenate([g.index.values for _,g in A.groupby('bin',sort=False)])
H=[];C=[];O=[];k=0
for i,R in enumerate(EX.map(job,J)):
    for h in R:
        z=np.nonzero(h)[0]; H.append(h[z]); C.append(np.full(len(z),order[k],np.int32)); O.append(z.astype(np.int16)); k+=1
    if i%200==0: log('fp',k)
H=np.concatenate(H);C=np.concatenate(C);O=np.concatenate(O); s=np.argsort(H,kind='stable'); H=H[s];C=C[s];O=O[s]; log('index',len(H))
def match(h):
    z=np.nonzero(h)[0]
    if len(z)==0: return 0,-1
    a=np.searchsorted(H,h[z],'left'); b=np.searchsorted(H,h[z],'right'); n=b-a; g=(n>0)&(n<=300); a,n,z=a[g],n[g],z[g]
    if len(a)==0: return 0,-1
    j=np.repeat(a-np.r_[0,np.cumsum(n)[:-1]],n)+np.arange(n.sum()); q=np.repeat(z,n)
    key=C[j].astype(np.int64)*8192+((q-O[j]+2048)//2); u,c=np.unique(key,return_counts=True); m=int(c.argmax()); return int(c[m]),int(u[m]//8192)
# controls
r=A.sample(1500,random_state=3); XX=[np.array(np.memmap(b,dtype=np.int16,mode='r')[o:o+n]) for b,o,n in zip(r.bin,r.off,r.n)]; r=r[[len(x)>3.2*SR for x in XX]]; XX=[x for x in XX if len(x)>3.2*SR]
R=[match(h) for h in EX.map(mp3,[(x,i) for i,x in enumerate(XX)],chunksize=16)]; v=np.array([a for a,_ in R]); ok=np.array([b for _,b in R])==r.index.values
print('CONTROL recall (3 s crop, MP3 32k): correct clip found, by votes >=',{t:round(float(((v>=t)&ok).mean()),3) for t in (4,6,8,10,15)},'wrong clip',{t:round(float(((v>=t)&~ok).mean()),4) for t in (4,6,8,10,15)},flush=True)
from huggingface_hub import HfApi,hf_hub_download
api=HfApi(); ORG='SpeechAntiSpoofingBenchmarks/'; Q=[]
def flush(name,src,meta):
    for m,h in zip(meta,EX.map(dec,src,chunksize=8)):
        c,i=match(h); Q.append(dict(set=name,**m,votes=c,hit=A.id[i] if i>=0 else '',hit_src=A.src[i] if i>=0 else '',hit_label=int(A.label[i]) if i>=0 else -1,frames=len(h)))
def rep(name):
    d=pd.DataFrame([q for q in Q if q['set']==name]); 
    if len(d)==0: return
    print('AUDIT',json.dumps(dict(set=name,checked=len(d),real=int((d.label==1).sum()),hits8=int((d.votes>=8).sum()),hits12=int((d.votes>=12).sum()),hits20=int((d.votes>=20).sum()),src=d[d.votes>=12].hit_src.value_counts().to_dict(),real_hits12=int(((d.votes>=12)&(d.label==1)).sum()))),flush=True)
    for q in d.sort_values('votes',ascending=False).head(3).itertuples(): print('   ',q.id[:70],q.label,q.votes,'->',q.hit[:70],q.hit_label)
    pd.DataFrame(Q).to_parquet(W+'audit_hits.parquet')
try:
    L=sorted(glob.glob('/kaggle/input/**/mlaad_tiny.tar',recursive=True)); os.makedirs('/tmp/ml',exist_ok=True); tarfile.open(L[0]).extractall('/tmp/ml')
    G=[g for g in sorted(glob.glob('/tmp/ml/**/*.*',recursive=True)) if g.endswith(('.wav','.flac','.mp3'))]; ids=set(A.id[A.src=='mlaad_v5']); gens={(i.split('/')[1],i.split('/')[2]) for i in ids}
    flush('MLAAD_tiny',G,[dict(id='/'.join(g.split('/')[3:]),label=int('/original/' in g)) for g in G]); fk=[g.split('/')[-3:] for g in G if '/fake/' in g]
    print('MLAAD id overlap',sum('mlaad/'+'/'.join(x) in ids for x in fk),'of',len(fk),'| new (lang,gen)',sorted({(a,b) for a,b,_ in fk if (a,b) not in gens})[:400]); print('new generators',sorted({b for _,b,_ in fk}-{b for _,b in gens})); rep('MLAAD_tiny')
except Exception: traceback.print_exc()
SETS='InTheWild ASVspoof2021_LA ASVspoof2021_DF SONAR CD-ADD CVoiceFake_small DeepVoice EmoFake_test EmoSpoofTTS HABLA J-SPAW_LA LibriSeVoc ODSS DECRO CFAD ArAD ArA-DF-2026_Track1 ArA-DF-2026_Track2 PyAra RuASD-Hard SCDF VoiceWukong_Std VoiceWukong_Hard XMAD DFADD ASVspoof5 ASVspoof2019_LA ADD2023_track12_test_r1 ADD2023_track12_test_r2 ADD2022_test ADD22_eval_31 ADD22_eval_32'.split()
for name in SETS:
    try:
        S=[(x.rfilename,x.size or 0) for x in api.dataset_info(ORG+name,files_metadata=True).siblings]; 
        try: print('CARD',name,re.sub(r'\n+','\n',open(hf_hub_download(ORG+name,'README.md',repo_type='dataset')).read())[:3500].replace('\n',' | '),flush=True)
        except Exception as e: print('no card',name,repr(e)[:80])
        try: l=pq.read_table(hf_hub_download(ORG+name,'data/labels.parquet',repo_type='dataset')).to_pandas(); print('SIZE',name,len(l),l.label.value_counts().to_dict(),l.columns.tolist())
        except Exception: pass
        fs=[x for x in S if x[0].startswith('data/test-')]; print('SHARDS',name,len(fs),round(sum(b for _,b in fs)/1e9,2),'GB')
        rng=random.Random(1); pick=sorted(rng.sample(fs,min(len(fs),{'InTheWild':8,'ASVspoof2021_DF':5,'LibriSeVoc':4}.get(name,3)))); per=3000//max(1,len(pick)) if name!='InTheWild' else 800
        for fn,_ in pick:
            p=hf_hub_download(ORG+name,fn,repo_type='dataset',local_dir='/tmp/q'); pf=pq.ParquetFile(p); N=pf.metadata.num_rows; keep=set(np.random.default_rng(0).choice(N,min(N,per),replace=False).tolist()); i=0; src=[];meta=[]
            for b in pf.iter_batches(256):
                for r in b.to_pylist():
                    if i in keep: src.append(r['audio']['bytes']); meta.append(dict(id=str(r['path']),label=1-int(r['label']),notes=str(r.get('notes') or '')[:300]))
                    i+=1
                if len(src)>=512: flush(name,src,meta); src=[];meta=[]
            flush(name,src,meta); os.remove(p)
        rep(name); print('NOTES',name,[q['notes'] for q in Q if q['set']==name][:3])
    except Exception as e: print('FAIL',name,repr(e)[:300],flush=True)
    log('done',name)
