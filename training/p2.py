LA=glob.glob('/kaggle/input/**/ASVspoof2019_LA_train',recursive=True)[0].rsplit('/',1)[0]; log(LA)
def la19():
    def it():
        for part,pf in [('train','train.trn'),('dev','dev.trl')]:
            for l in open(f'{LA}/ASVspoof2019_LA_cm_protocols/ASVspoof2019.LA.cm.{pf}.txt'):
                s,u,_,a,y=l.split(); lab=int(y=='bonafide'); sp='train'
                if part=='dev':
                    sp='val' if h(s)<0.5 else 'train'
                    if h(u)>(1 if lab else (0.25 if sp=='val' else 0.1)): continue
                yield f'{LA}/ASVspoof2019_LA_{part}/flac/{u}.flac',dict(id=u,label=lab,attack=a if a!='-' else 'bonafide',speaker=s,src='la19_'+part,split=sp),0.35 if sp=='train' else 0.0,None
    run(it())
def partial():
    for f in ['database_segment_labels_v1.2.tar.gz','database_train.tar.gz']:
        with requests.get(f'https://zenodo.org/api/records/5766198/files/{f}/content',stream=True,timeout=120) as r:
            r.raise_for_status()
            with open(TMP+f,'wb') as g:
                for c in r.iter_content(1<<22): g.write(c)
        log('got',f); tarfile.open(TMP+f).extractall(TMP+'ps')
    segs=glob.glob(TMP+'ps/**/train_seglab_0.02.npy',recursive=True); print(segs)
    S=np.load(segs[0],allow_pickle=True).item(); k=next(iter(S)); print(k,np.asarray(S[k])[:20])
    wav={os.path.basename(f)[:-4]:f for f in glob.glob(TMP+'ps/**/train/**/*.wav',recursive=True)}; log('ps',len(S),len(wav))
    def it():
        for u,s in S.items():
            if u not in wav: continue
            s=np.asarray(s).astype(int)
            if s.all(): continue      # bona fide files already come from LA train
            yield wav[u],dict(id='ps_'+u,label=0,attack='partial',speaker='ps',src='partialspoof_train',split='train' if h(u)>0.05 else 'val'),0,s
    run(it())
def mlaad():
    R=[d for d in glob.glob('/kaggle/input/**/fake',recursive=True) if os.path.isdir(d)][0]; log(R)
    n={}
    def it():
        for lang in sorted(os.listdir(R)):
            for m in sorted(os.listdir(f'{R}/{lang}')):
                fs=sorted(f for f in os.listdir(f'{R}/{lang}/{m}') if f.endswith('.wav')); random.Random(0).shuffle(fs)
                n[(lang,m)]=len(fs)
                for f in fs[:450]:
                    yield f'{R}/{lang}/{m}/{f}',dict(id=f'mlaad/{lang}/{m}/{f}',label=0,attack=m,speaker=lang,src='mlaad_v5',split='train' if h(f)>0.03 else 'val'),0.35,None
    run(it()); json.dump(sorted({m for _,m in n}),open(OUT+'mlaad_v5_generators.json','w')); print(sorted({m for _,m in n}))
stage(la19); stage(partial); stage(mlaad); finish()
