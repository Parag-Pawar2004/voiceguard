# VoiceGuard v4 data preparation (runs on Kaggle CPU). Only official TRAIN/DEV splits; no arena test audio.
import os,io,re,sys,time,json,glob,tarfile,zipfile,random,subprocess,traceback,hashlib
import numpy as np, soundfile as sf, requests
from concurrent.futures import ProcessPoolExecutor
SR=16000; CAP=int(4.6*SR); OUT='/kaggle/working/'; TMP='/tmp/dl/'; os.makedirs(TMP,exist_ok=True)
BYTES=0; META=[]; T0=time.time()
def log(*a): print('[%5ds]'%(time.time()-T0),*a,flush=True)
def rs(x,sr):
    if sr==SR: return x
    import soxr; return soxr.resample(x,sr,SR)
CODECS=[('mp3','libmp3lame','mp3',None,[16,24,32,48,64,96]),('ogg','libopus','ogg',None,[8,12,16,24,32]),('adts','aac','aac',None,[16,24,32,64]),
        ('gsm','libgsm','gsm',8000,[0]),('mulaw','pcm_mulaw','mulaw',8000,[0]),('alaw','pcm_alaw','alaw',8000,[0]),('ogg','libvorbis','ogg',None,[32,48,64])]
def codec(x,rng):
    fmt,enc,dfmt,sr,brs=CODECS[int(rng.integers(len(CODECS)))]; br=int(rng.choice(brs))
    a=['ffmpeg','-loglevel','error','-f','f32le','-ar','16000','-ac','1','-i','pipe:0']
    if sr: a+=['-ar',str(sr)]
    a+=['-c:a',enc]+(['-b:a',f'{br}k'] if br else [])+['-f',fmt,'pipe:1']
    e=subprocess.run(a,input=x.astype(np.float32).tobytes(),capture_output=True).stdout
    b=['ffmpeg','-loglevel','error']+(['-f',dfmt,'-ar','8000'] if sr else [])+['-i','pipe:0','-ar','16000','-ac','1','-f','f32le','pipe:1']
    d=np.frombuffer(subprocess.run(b,input=e,capture_output=True).stdout,np.float32)
    if len(d)<0.6*len(x): return x,'none'
    lag=0
    return d[:len(x)].copy(),f'{enc}{br}'
def job(t):
    """(bytes-or-path, meta, p_codec, seglab) -> int16 crop"""
    src,meta,pc,seg=t
    try:
        rng=np.random.default_rng(int(hashlib.md5(meta['id'].encode()).hexdigest()[:8],16))
        x,sr=sf.read(io.BytesIO(src) if isinstance(src,(bytes,bytearray)) else src,dtype='float32',always_2d=True); x=x.mean(1)
        if len(x)>30*sr: s=int(rng.integers(len(x)-20*sr)); x=x[s:s+20*sr]
        x=rs(x,sr)
        if len(x)<0.5*SR or np.abs(x).max()<1e-4: return None
        o=0
        if len(x)>CAP: o=int(rng.integers(len(x)-CAP)); 
        if seg is not None: o-=o%320
        x=x[o:o+CAP]; meta['codec']='none'
        if rng.random()<pc and seg is None: x,meta['codec']=codec(x,rng)
        s=None
        if seg is not None: s=seg[o//320:(o+len(x)+319)//320].astype(np.uint8)   # 20 ms labels, 1 = bona fide
        return (np.clip(x,-1,1)*32767).astype(np.int16),meta,s
    except Exception as e: return None
F=open(OUT+'audio.bin','wb'); SEG={}
def sink(r):
    global BYTES
    if r is None: return
    x,m,s=r
    m['off']=BYTES//2; m['n']=len(x); F.write(x.tobytes()); BYTES+=x.nbytes
    if s is not None: SEG[m['id']]=s
    META.append(m)
EX=ProcessPoolExecutor(4)
def run(it,limit_gb=19.0):
    buf=[]
    def flush():
        for r in EX.map(job,buf,chunksize=16): sink(r)
        buf.clear()
    for t in it:
        buf.append(t)
        if len(buf)>=1024:
            flush()
            if BYTES>limit_gb*1e9: log('LIMIT'); return False
    flush(); return True
def finish():
    import pandas as pd
    F.close(); d=pd.DataFrame(META); d.to_parquet(OUT+'meta.parquet'); np.savez_compressed(OUT+'seg.npz',**SEG)
    log('DONE',len(d),'%.1f GB'%(BYTES/1e9)); print(d.groupby(['src','split','label']).size().to_string()); print(d.codec.value_counts().to_string())
def stage(f):
    try: n=len(META); log('start',f.__name__); f(); log('end',f.__name__,len(META)-n,'%.2fGB'%(BYTES/1e9))
    except Exception: traceback.print_exc()
def hf(repo,f,typ='dataset'):
    from huggingface_hub import hf_hub_download
    return hf_hub_download(repo,f,repo_type=typ,local_dir=TMP+repo.replace('/','_'))
def h(s): return int(hashlib.md5(s.encode()).hexdigest()[:8],16)/2**32
def stream_tar(url,mode='r|gz'):
    r=requests.get(url,stream=True,timeout=120); r.raise_for_status(); r.raw.decode_content=False
    return tarfile.open(fileobj=r.raw,mode=mode)
