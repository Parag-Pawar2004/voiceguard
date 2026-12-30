# MUSAN noise+music and real room impulse responses, compact form
def noises():
    k={}
    tf=stream_tar('https://openslr.trmal.net/resources/17/musan.tar.gz')
    for m in tf:
        if not m.name.endswith('.wav'): continue
        t=m.name.split('/')[1]
        if t=='speech': continue
        x,sr=sf.read(io.BytesIO(tf.extractfile(m).read()),dtype='float32'); x=rs(x if x.ndim==1 else x.mean(1),sr)
        L=int(5*SR); n=max(1,min(len(x)//L,6 if t=='music' else 4))
        for i in range(n):
            s=x[i*len(x)//n:][:L]
            if len(s)<L: s=np.tile(s,L//max(len(s),1)+1)[:L]
            if np.abs(s).max()<1e-3: continue
            s=s/np.abs(s).max()*0.9
            sink(((s*32767).astype(np.int16),dict(id=f'{m.name}#{i}',src='musan_'+t,label=-1,attack='',speaker='',split='aug',codec='none'),None)); k[t]=k.get(t,0)+1
    print(k)
def rirs():
    p=TMP+'rirs.zip'
    with requests.get('https://openslr.trmal.net/resources/28/rirs_noises.zip',stream=True,timeout=120) as r:
        with open(p,'wb') as g:
            for c in r.iter_content(1<<22): g.write(c)
    z=zipfile.ZipFile(p); N=[n for n in z.namelist() if n.endswith('.wav') and ('real_rirs' in n or ('simulated_rirs' in n and h(n)<0.05))]; print(len(N))
    for n in N:
        if 'noise' in os.path.basename(n).lower(): continue
        x,sr=sf.read(io.BytesIO(z.read(n)),dtype='float32',always_2d=True); x=rs(x[:,0],sr); a=int(np.abs(x).argmax()); x=x[max(0,a-16):][:SR]
        x=np.pad(x,(0,SR-len(x))); x=x/(np.abs(x).max()+1e-9)*0.95
        sink(((x*32767).astype(np.int16),dict(id=n,src='rir',label=-1,attack='',speaker='',split='aug',codec='none'),None))
stage(noises); stage(rirs); finish()
