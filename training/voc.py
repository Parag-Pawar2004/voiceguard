# Re-synthesise real clips through neural vocoders -> paired fake clips. Breaks "corpus = label" shortcuts.
import subprocess,sys,os,glob,time,json
subprocess.run([sys.executable,'-m','pip','install','-q','vocos','--no-deps'],check=False)
subprocess.run([sys.executable,'-m','pip','install','-q','encodec','einops','--no-deps'],check=False)
import numpy as np,torch,torchaudio,pandas as pd,torch.nn.functional as F,traceback
print(torch.__version__,torch.cuda.device_count(),torch.cuda.get_device_name(0)); dev='cuda'; T0=time.time()
M=[]
for p in sorted(glob.glob('/kaggle/input/**/meta.parquet',recursive=True)):
    d=pd.read_parquet(p); d['bin']=os.path.dirname(p)+'/audio.bin'; M.append(d); print(p,len(d))
d=pd.concat(M,ignore_index=True); d=d[(d.label==1)&(d.codec=='none')&(d.n>=48000)&(d.split=='train')]
print(d.src.value_counts())
Q={'fleurs':9000,'peoples_speech':7000,'ami':2000,'aishell3':3000,'asvspoof5_train':3500,'asvspoof5_dev':3500}
d=pd.concat([g.sample(min(len(g),Q.get(s,0)),random_state=0) for s,g in d.groupby('src') if s in Q]).sample(frac=1,random_state=1).reset_index(drop=True)
MM={b:np.memmap(b,dtype=np.int16,mode='r') for b in d.bin.unique()}
L=72000
def load(rows):
    X=np.zeros((len(rows),L),np.float32); n=[]
    for i,r in enumerate(rows.itertuples()):
        x=MM[r.bin][r.off:r.off+min(r.n,L)].astype(np.float32)/32768; X[i,:len(x)]=x; n.append(len(x))
    return torch.from_numpy(X).to(dev),n
R=torchaudio.functional.resample
def mk_speecht5():
    from transformers import SpeechT5HifiGan
    v=SpeechT5HifiGan.from_pretrained('microsoft/speecht5_hifigan').to(dev).eval()
    mel=torchaudio.transforms.MelSpectrogram(16000,1024,1024,256,80,7600,0,80,power=1.0,norm='slaney',mel_scale='slaney').to(dev)
    return lambda x: v(torch.log10(mel(x).clamp_min(1e-10)).transpose(1,2))
def mk_univnet():
    from transformers import UnivNetModel,UnivNetFeatureExtractor
    v=UnivNetModel.from_pretrained('dg845/univnet-dev').to(dev).eval(); fe=UnivNetFeatureExtractor.from_pretrained('dg845/univnet-dev')
    def f(x):
        y=R(x,16000,24000).cpu().numpy(); i=fe(list(y),sampling_rate=24000,return_tensors='pt',pad_end=False)
        o=v(input_features=i['input_features'].to(dev)); w=o.waveforms; return R(w,24000,16000)
    return f
def mk_vocos():
    from vocos import Vocos
    v=Vocos.from_pretrained('charactr/vocos-mel-24khz').to(dev).eval(); return lambda x: R(v(R(x,16000,24000)),24000,16000)
def mk_bigvgan(rid='nvidia/bigvgan_v2_24khz_100band_256x'):
    from huggingface_hub import snapshot_download
    p=snapshot_download(rid,allow_patterns=['*.py','*.json','alias_free*/**','bigvgan_generator.pt']); sys.path.insert(0,p)
    import bigvgan; from meldataset import get_mel_spectrogram
    cfg=json.load(open(p+'/config.json')); from env import AttrDict
    v=bigvgan.BigVGAN(AttrDict(cfg),use_cuda_kernel=False); v.load_state_dict(torch.load(p+'/bigvgan_generator.pt',map_location='cpu')['generator']); v.remove_weight_norm(); v=v.to(dev).eval(); sr=cfg['sampling_rate']
    return lambda x: R(v(get_mel_spectrogram(R(x,16000,sr),v.h)).squeeze(1),sr,16000)
def mk_gl():
    S=torchaudio.transforms.Spectrogram(1024,hop_length=256,power=1).to(dev); m=torchaudio.transforms.MelScale(80,16000,0,8000,513).to(dev); g=torchaudio.transforms.GriffinLim(1024,n_iter=32,hop_length=256,power=1).to(dev)
    P=torch.linalg.pinv(m.fb.T)
    return lambda x: g((P@m(S(x))).clamp_min(1e-5))
V={'hifigan16k':(mk_speecht5,.27),'univnet':(mk_univnet,.2),'vocos':(mk_vocos,.25),'bigvgan2':(mk_bigvgan,.23),'griffinlim':(mk_gl,.05)}
out=open('/kaggle/working/audio.bin','wb'); off=0; meta=[]; a=0
for name,(mk,fr) in V.items():
    k=int(fr*len(d)); part=d.iloc[a:a+k]; a+=k; t=time.time()
    try:
        f=mk()
        for i in range(0,len(part),16):
            rows=part.iloc[i:i+16]; x,n=load(rows)
            with torch.inference_mode(): y=f(x)
            y=y.reshape(len(rows),-1).float().cpu().numpy()
            for r,z,m in zip(rows.itertuples(),y,n):
                z=z[:m]; pk=np.abs(z).max()
                if not np.isfinite(pk) or pk<1e-3 or len(z)<16000: continue
                if pk>1: z=z/pk*.98
                out.write((z*32767).astype(np.int16).tobytes()); meta.append(dict(id=f'voc/{name}/{r.id}',label=0,attack='voc_'+name,speaker=r.speaker,src='vocoded',split='train' if (len(meta)%40) else 'val',codec='none',off=off,n=len(z))); off+=len(z)
        x0,y0=x[0].cpu().numpy(),y[0]; q=min(len(x0),len(y0)); 
        sp=lambda s: np.log(np.abs(np.fft.rfft(s[:q//512*512].reshape(-1,512)*np.hanning(512)))+1e-3)
        print(name,len(part),'%.0fs'%(time.time()-t),'spec corr',np.corrcoef(sp(x0).ravel(),sp(y0).ravel())[0,1],flush=True)
    except Exception: traceback.print_exc()
out.close(); m=pd.DataFrame(meta); m.to_parquet('/kaggle/working/meta.parquet'); np.savez('/kaggle/working/seg.npz'); print(m.groupby(['attack','split']).size(),off*2/1e9)
