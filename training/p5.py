def add_train():
    for part in ['train','dev']:
        f=f'track1_2-{part}.tar.gz'; p=TMP+f
        subprocess.run(['curl','-sSL','--retry','8','-C','-','-o',p,f'https://zenodo.org/api/records/12151404/files/{f}/content'],check=True); log(f,os.path.getsize(p))
        tarfile.open(p).extractall(TMP+part); fs=[g for g in glob.glob(TMP+part+'/**/*',recursive=True) if os.path.isfile(g)]
        txt=[g for g in fs if g.endswith(('.txt','.csv','.lst'))]; print(len(fs),txt)
        L={}
        for t in txt:
            R=[l.split() for l in open(t,errors='ignore') if l.strip()]; print(t,len(R),R[:3])
            for r in R:
                if len(r)>=2 and r[-1].lower() in('genuine','fake','bonafide','spoof','real'): L[os.path.splitext(os.path.basename(r[0]))[0]]=int(r[-1].lower() in('genuine','bonafide','real'))
        W=[g for g in fs if g.endswith(('.wav','.flac'))]; print('wav',len(W),'lab',len(L),sum(L.values()))
        def it():
            for g in W:
                u=os.path.splitext(os.path.basename(g))[0]
                if u in L: yield g,dict(id=f'add23_{part}/{u}',label=L[u],attack='bonafide' if L[u] else 'add23_fake',speaker='zh',src='add23_'+part,split='train' if h(u)>0.05 else 'val'),0.35,None
        run(it())
stage(add_train); finish()
