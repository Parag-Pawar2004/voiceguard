# VG-Modern: a small paired test set from voice generators that are NOT in v4's training data.
# Real speech: OpenSLR 83 (UK/Ireland dialects, CC BY-SA 4.0), a corpus v4 never saw. Every fake speaks a sentence from that corpus.
# Generators already in training (F5-TTS, E2-TTS, XTTS v1/v2, OpenVoice v2, Bark, Parler, MeloTTS...) are left out on purpose.
import os,sys,io,re,csv,glob,json,time,random,zipfile,subprocess,traceback,shutil,tarfile
import numpy as np,soundfile as sf,pandas as pd,requests
T0=time.time(); W='/kaggle/working/'; D='/tmp/mod/'; [os.makedirs(D+x,exist_ok=True) for x in('real','ref','fake')]
def log(*a): print('[%6.0f]'%(time.time()-T0),*a,flush=True)
def sh(c,t=3600):
    r=subprocess.run(c,shell=True,capture_output=True,text=True,timeout=t); 
    if r.returncode: log('sh fail',c[:90],(r.stdout+r.stderr)[-700:])
    return r.returncode
rows=[]
for z in 'irish_english_male midlands_english_female midlands_english_male northern_english_female scottish_english_female scottish_english_male northern_english_male welsh_english_female'.split():
    for host in('https://openslr.trmal.net','https://openslr.elda.org','https://www.openslr.org'):
        try:
            p=f'/tmp/{z}.zip'
            with requests.get(f'{host}/resources/83/{z}.zip',stream=True,timeout=90) as r:
                r.raise_for_status()
                with open(p,'wb') as g: [g.write(c) for c in r.iter_content(1<<22)]
            Z=zipfile.ZipFile(p); N={os.path.splitext(os.path.basename(n))[0]:n for n in Z.namelist() if n.endswith('.wav')}; ix=[n for n in Z.namelist() if n.endswith('.csv')][0]
            by={}
            for l in csv.reader(io.TextIOWrapper(Z.open(ix),'utf8')):
                c=[x.strip() for x in l]; u=next((x for x in c if x in N),None)
                if u: by.setdefault('_'.join(u.split('_')[:2]),[]).append((u,c[-1]))
            rng=random.Random(z)
            for spk,v in sorted(by.items()):
                rng.shuffle(v); k=0; ref=None
                for u,t in v:
                    x,sr=sf.read(io.BytesIO(Z.read(N[u])),dtype='float32'); s=len(x)/sr
                    if not 3.2<s<11: continue
                    if ref is None: ref=(u,t); sf.write(f'{D}ref/{spk}.wav',x,sr); continue
                    sf.write(f'{D}real/{u}.flac',x,sr); rows.append(dict(id=u,speaker=spk,dialect=z,text=t,ref=f'{D}ref/{spk}.wav',ref_text=ref[1])); k+=1
                    if k>=12: break
            log(z,len(by),'speakers',len(rows)); os.remove(p); break
        except Exception as e: log(z,host,repr(e)[:200])
R=pd.DataFrame(rows).sample(frac=1,random_state=0).reset_index(drop=True); R.to_parquet('/tmp/mod/real.parquet'); R.to_json('/tmp/mod/real.json',orient='records'); log('real',len(R),R.speaker.nunique())
sh('pip install -q uv; apt-get install -y -q espeak-ng ffmpeg')
COMMON='''
import os,sys,time,json,numpy as np,soundfile as sf,traceback
import pandas as pd
name,n,cap,off=sys.argv[1],int(sys.argv[2]),float(sys.argv[3]),int(sys.argv[4]); T0=time.time(); R=pd.DataFrame(json.load(open('/tmp/mod/real.json'))); R=pd.concat([R,R]).iloc[off:off+n]; os.makedirs('/tmp/mod/fake/'+name,exist_ok=True); done=0
try:
    import torch; torch.set_num_threads(int(os.environ.get('NT','4'))); dev='cuda' if torch.cuda.is_available() else 'cpu'
except ImportError: dev='cpu'
def go(f):
    global done
    err=0
    for i,r in enumerate(R.itertuples()):
        if time.time()-T0>cap: break
        try:
            x,sr,voice=f(r,i); x=np.asarray(x,dtype=np.float32).reshape(-1); assert len(x)>sr*0.8 and np.abs(x).max()>1e-3
            sf.write(f'/tmp/mod/fake/{name}/{r.id}.flac',x/np.abs(x).max()*.8,sr); done+=1
        except Exception as e:
            err+=1
            if err<4: traceback.print_exc()
            if err>15 and done==0: break
    print('GEN',name,'made',done,'errors',err,'%.0fs'%(time.time()-T0),flush=True)
'''
G={}
G['kokoro']=('3.12','torch<2.9 kokoro>=0.9.4 soundfile pandas pyarrow pip','''
from kokoro import KPipeline
P={k:KPipeline(lang_code=k,repo_id='hexgrad/Kokoro-82M') for k in 'ab'}; V=['bf_emma','bf_isabella','bm_george','bm_fable','bm_lewis','af_heart','af_bella','am_michael','am_fenrir','bf_alice']
def f(r,i): v=V[i%len(V)]; return np.concatenate([np.asarray(a) for _,_,a in P[v[0]](r.text,voice=v)]),24000,v
go(f)''')
G['pocket_tts']=('3.12','pocket-tts tokenizers<1 soundfile pandas pyarrow','''
from pocket_tts import TTSModel
m=TTSModel.load_model(); V=['alba','marius','javert','jean','fantine','cosette','eponine','azelma']; S={}
def f(r,i):
    v=V[i%len(V)]
    if v not in S: S[v]=m.get_state_for_audio_prompt(v)
    return m.generate_audio(S[v],r.text).cpu().numpy(),m.sample_rate,v
go(f)''')
G['supertonic']=('3.12','supertonic soundfile pandas pyarrow','''
from supertonic import TTS
t=TTS(auto_download=True); V=list(getattr(t,'voice_style_names',['M1','M2','F1','F2']))
def f(r,i):
    v=V[i%len(V)]; s=t.get_voice_style(voice_name=v)
    try: w=t.synthesize(r.text,voice_style=s,lang='en')
    except TypeError: w=t.synthesize(r.text,voice_style=s)
    return w[0],getattr(t,'sample_rate',44100),v
go(f)''')
G['kitten_tts']=('3.12','https://github.com/KittenML/KittenTTS/releases/download/0.1/kittentts-0.1.0-py3-none-any.whl soundfile pandas pyarrow','''
from kittentts import KittenTTS
m=KittenTTS('KittenML/kitten-tts-nano-0.1'); V=['expr-voice-2-m','expr-voice-2-f','expr-voice-3-m','expr-voice-3-f','expr-voice-4-m','expr-voice-4-f','expr-voice-5-m','expr-voice-5-f']
def f(r,i): v=V[i%len(V)]; return m.generate(r.text,voice=v),24000,v
go(f)''')
G['chatterbox']=('3.11','chatterbox-tts setuptools<81 soundfile pandas pyarrow','''
from chatterbox.tts import ChatterboxTTS
m=ChatterboxTTS.from_pretrained(device=dev)
def f(r,i): return m.generate(r.text,audio_prompt_path=r.ref).cpu().numpy(),m.sr,r.speaker
go(f)''')
G['qwen3_tts']=('3.12','qwen-tts soundfile pandas pyarrow','''
from qwen_tts import Qwen3TTSModel
m=Qwen3TTSModel.from_pretrained('Qwen/Qwen3-TTS-12Hz-0.6B-Base',device_map=dev,dtype=torch.float32 if dev=='cpu' else torch.float16)
def f(r,i): w,sr=m.generate_voice_clone(text=r.text,language='English',ref_audio=r.ref,ref_text=r.ref_text); return w[0],sr,r.speaker
go(f)''')
def start(g,n,cap,off,nt):
    py,pk,code=G[g]; v=f'/tmp/venv_{g}'
    if sh(f'uv venv -q --python {py} {v} && uv pip install -q --python {v}/bin/python '+' '.join(f"'{x}'" for x in pk.split()),2400): return None
    open(f'/tmp/g_{g}.py','w').write(COMMON+code); log('start',g); L=open(f'/tmp/g_{g}.log','w'); return subprocess.Popen([v+'/bin/python',f'/tmp/g_{g}.py',g,str(n),str(cap),str(off)],stdout=L,stderr=subprocess.STDOUT,env=dict(os.environ,NT=str(nt),OMP_NUM_THREADS=str(nt),HF_HUB_DISABLE_PROGRESS_BARS='1'))
def end(g,p):
    if p is None: return
    p.wait(); t=open(f'/tmp/g_{g}.log').read(); log(g,'exit',p.returncode,t[-1500:]); shutil.rmtree(f'/tmp/venv_{g}',ignore_errors=True)
# keep the clips the first run made
tarfile.open(sorted(glob.glob('/kaggle/input/**/vg_modern.tar',recursive=True))[0]).extractall(D)
log('kept',{os.path.basename(d):len(os.listdir(d)) for d in glob.glob(D+'fake/*')})
for i,g in enumerate(['kokoro','pocket_tts']):
    try: end(g,start(g,300,2700,60*i,4))
    except Exception: traceback.print_exc()
try: end('chatterbox',start('chatterbox',300,4.3*3600,300,4))
except Exception: traceback.print_exc()
ix=[dict(file='real/'+r.id+'.flac',id=r.id,label=1,system='real',speaker=r.speaker) for r in R.itertuples()]
for p in sorted(glob.glob(D+'fake/*/*.flac')): g,u=p.split('/')[-2:]; ix.append(dict(file=f'fake/{g}/{u}',id=g+'/'+u[:-5],label=0,system=g,speaker='_'.join(u.split('_')[:2])))
I=pd.DataFrame(ix); I.to_parquet(D+'index.parquet'); print(I.system.value_counts()); shutil.rmtree(D+'ref',ignore_errors=True); sh(f'tar cf {W}vg_modern.tar -C {D} real fake index.parquet real.parquet'); log('END',os.path.getsize(W+'vg_modern.tar')/1e6,'MB')
