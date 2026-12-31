import pyarrow.parquet as pq
from huggingface_hub import HfApi
api=HfApi()
def files(repo): return [s.rfilename for s in api.dataset_info(repo).siblings]
def bona(id,src,lang): return dict(id=id,label=1,attack='bonafide',speaker=lang,src=src,split='train' if h(id)>0.04 else 'val')
LANGS='hi_in mr_in bn_in ta_in te_in gu_in kn_in ml_in pa_in ur_pk ne_np en_us es_419 fr_fr de_de it_it pt_br ru_ru pl_pl uk_ua cs_cz nl_nl sv_se fi_fi el_gr ro_ro hu_hu bg_bg tr_tr ar_eg he_il fa_ir cmn_hans_cn yue_hant_hk ja_jp ko_kr vi_vn th_th id_id ms_my sw_ke am_et ha_ng kk_kz'.split()
def fleurs():
    def it():
        for l in LANGS:
            k=0
            try:
                for m in (tf:=stream_tar(f'https://huggingface.co/datasets/google/fleurs/resolve/main/data/{l}/audio/train.tar.gz')):
                    if m.name.endswith('.wav'):
                        yield tf.extractfile(m).read(),bona(f'fleurs/{l}/{os.path.basename(m.name)}','fleurs',l),0.35,None
                        k+=1
                        if k>=(700 if l in('hi_in','mr_in','cmn_hans_cn') else 420): break
            except Exception as e: log(l,repr(e)[:150])
            log(l,k)
    run(it())
def parquet_src(repo,pick,src,per,pc=0.3):
    def it():
        fs=files(repo)
        for f in pick(fs):
            p=hf(repo,f); pf=pq.ParquetFile(p); N=pf.metadata.num_rows; keep=per/max(N,1); i=0
            for b in pf.iter_batches(256,columns=['audio']):
                for a in b.column('audio').to_pylist():
                    i+=1; id=f'{src}/{f}/{i}'
                    if h(id)<keep and a and a.get('bytes'): yield a['bytes'],bona(id,src,'x'),pc,None
            os.remove(p); log(f,N)
    run(it())
def peoples():
    def pick(fs):
        o=[]
        for sub in ['clean/','dirty/','clean_sa/','dirty_sa/']:
            g=[f for f in fs if f.startswith(sub) and 'train' in f and f.endswith('.parquet')]; g=sorted(g); print(sub,len(g))
            o+=g[::max(1,len(g)//5)][:5]
        return o
    parquet_src('MLCommons/peoples_speech',pick,'peoples_speech',1100)
def ami():
    def pick(fs):
        o=[]
        for sub in ['ihm','sdm']:
            g=sorted(f for f in fs if sub in f and 'train' in f and f.endswith('.parquet')); print(sub,len(g)); o+=g[::max(1,len(g)//3)][:3]
        return o
    parquet_src('edinburghcstr/ami',pick,'ami',1000,0.2)
def aishell3():
    def it():
        k=0; tf=stream_tar('https://openslr.trmal.net/resources/93/data_aishell3.tgz')
        for m in tf:
            if m.name.endswith('.wav') and '/train/' in m.name and h(m.name)<0.3:
                yield tf.extractfile(m).read(),bona('aishell3/'+os.path.basename(m.name),'aishell3','zh'),0.35,None
                k+=1
                if k>=8000: break
    run(it())
def dfadd():
    def it():
        fs=sorted(f for f in files('isjwdu/DFADD') if '/train-' in f); k=0
        for f in fs[::3]:
            p=hf('isjwdu/DFADD',f); pf=pq.ParquetFile(p)
            if k==0: print(pf.schema_arrow.names, {c:v[:2] for c,v in pf.read_row_group(0).slice(0,2).to_pydict().items() if c!='audio'})
            for b in pf.iter_batches(256):
                for r in b.to_pylist():
                    k+=1; u=r['audio'].get('path') or str(k); lab=str(r.get('label','')).lower(); s=json.dumps({a:str(v)[:60] for a,v in r.items() if a!='audio'})
                    isb=lab=='real' or 'bona' in s.lower() or 'bona' in str(u).lower()   # DFADD labels real VCTK clips 'real'
                    if isb: continue                     # VCTK bona fide is left out: ASVspoof eval bona fide is VCTK too
                    if h(f+str(k))<0.27: yield r['audio']['bytes'],dict(id=f'dfadd/{f}/{k}/{u}',label=0,attack='dfadd_'+re.sub(r'[^A-Za-z0-9]','',s)[:40],speaker='vctk',src='dfadd_train',split='train' if h(str(k))>0.03 else 'val'),0.35,None
            os.remove(p); log(f)
    run(it())
def diffssd():
    c=open(hf('purdueviperlab/diffssd','train_val_test_splits.csv')); H=[next(c) for _ in range(4)]; print(H); c.seek(0)
    test={os.path.basename(l.split(',')[0].strip('"')) for l in c if 'test' in l.lower()}
    print('test names',len(test),list(test)[:3]); p=hf('purdueviperlab/diffssd','generated_speech.tar'); log('dl'); cnt={}
    def it():
        with tarfile.open(p) as tf:
            for m in tf:
                if not m.isfile() or not m.name.lower().endswith(('.wav','.mp3','.flac')): continue
                g='/'.join(m.name.split('/')[1:3]) if m.name.count('/')>2 else m.name.split('/')[-2]
                cnt[g]=cnt.get(g,0)+1
                if h(m.name)<0.33: yield tf.extractfile(m).read(),dict(id='diffssd/'+m.name,label=0,attack='diffssd_'+g,speaker='x',src='diffssd',split='train' if h(m.name+'v')>0.03 else 'val'),0.35,None
    run(it()); print(cnt); os.remove(p)
def add23():
    for q in ['ADD 2023 Challenge Track 1.2','Audio Deepfake Detection Challenge ADD 2023 training','ADD 2022 challenge']:
        r=requests.get('https://zenodo.org/api/records',params={'q':q,'size':15},timeout=60).json()
        for z in r['hits']['hits']: print(z['id'],z['metadata']['title'][:120],[(f['key'],f['size']//10**6) for f in z.get('files',[])][:12])
for f in [add23,fleurs,peoples,ami,aishell3,dfadd,diffssd]: stage(f)
finish()
