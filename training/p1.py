def asv5():
    p=hf('jungjee/asvspoof5','ASVspoof5_protocols.tar'); tarfile.open(p).extractall(TMP+'prot')
    fs=glob.glob(TMP+'prot/**/*',recursive=True); print([f for f in fs if os.path.isfile(f)])
    P={}
    for part in ['train','dev']:
        f=[f for f in fs if part in os.path.basename(f) and 'track_1' in f or os.path.basename(f)==f'ASVspoof5.{part}.tsv'][0]
        L=[l.split() for l in open(f)]; print(f,L[0],len(L))
        for t in L:
            lab=1 if 'bonafide' in t else 0; att=next((a for a in t if re.fullmatch(r'A\d\d',a)),'bonafide')
            spk,u=t[0],t[1]
            if part=='train': keep,sp=(lab or h(u)<0.27),'train'
            else:
                val=h(spk)<0.10
                if val: keep,sp=(h(u)<(0.7 if lab else 0.25)),'val'
                else: keep,sp=(lab or h(u)<0.31),'train'
            if keep: P[u]=dict(id=u,label=lab,attack=att,speaker=spk,src='asvspoof5_'+part,split=sp)
    log('selected',len(P))
    for t in ['T_aa','T_ab','T_ac','T_ad','T_ae','D_aa','D_ab','D_ac']:
        p=hf('jungjee/asvspoof5',f'flac_{t}.tar'); log('downloaded',t)
        def it():
            with tarfile.open(p) as tf:
                for m in tf:
                    u=os.path.basename(m.name)[:-5]
                    if u in P and m.isfile(): yield tf.extractfile(m).read(),P[u],0.35 if P[u]['split']=='train' else 0.5,None
        run(it()); os.remove(p); log(t,len(META),BYTES/1e9)
stage(asv5); finish()
