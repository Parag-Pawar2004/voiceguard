"""Batched GPU augmentation. x [B,N] float; f [B,T] frame labels (20 ms, 1 real, 0 fake, -1 unknown); y [B]."""
import torch, math
def _r(B,lo,hi,d): return torch.rand(B,1,device=d)*(hi-lo)+lo
def _fftconv(x,h):
    n=x.shape[1]+h.shape[1]; return torch.fft.irfft(torch.fft.rfft(x,n)*torch.fft.rfft(h,n),n)[:,:x.shape[1]]
def rms(x): return x.pow(2).mean(1,keepdim=True).clamp_min(1e-10).sqrt()
def splice(x,y,f,p=0.16):
    """Paste a stretch of another clip into this one: fake-in-real or real-in-fake. Clip label becomes fake."""
    B,N=x.shape; d=x.device; j=torch.randperm(B,device=d); T=f.shape[1]; hop=320
    ok=(torch.rand(B,device=d)<p)&(y!=y[j])&(f>=0).all(1)&(f[j]>=0).all(1)&((f==f[:,:1]).all(1))&((f[j]==f[j][:,:1]).all(1))
    x2,y2,f2=x.clone(),y.clone(),f.clone(); t=torch.arange(N,device=d)[None]
    ln=(_r(B,0.25,2.2,d)*16000/hop).long()*hop; st=(torch.rand(B,1,device=d)*(N-ln)/hop).long()*hop
    m=((t-st)/160).clamp(0,1)*((st+ln-t)/160).clamp(0,1); g=rms(x)/rms(x[j])
    x2=torch.where(ok[:,None],x*(1-m)+x[j]*g.clamp(0.1,10)*m,x); tf=torch.arange(T,device=d)[None]*hop+160
    inside=(tf>=st)&(tf<st+ln); f2=torch.where(ok[:,None]&inside,f[j],f); y2=torch.where(ok,torch.zeros_like(y),y)
    return x2,y2,f2
def channel(x,noise,rir,strength=1.0):
    """noise [M,L], rir [K,16000] on the same device."""
    B,N=x.shape; d=x.device; s=strength; U=lambda p:(torch.rand(B,1,device=d)<p*s)
    pk=lambda z: z.abs().amax(1,keepdim=True).clamp_min(1e-5)
    # real room impulse responses
    h=rir[torch.randint(len(rir),(B,),device=d)]; w=_fftconv(x,h); w=w*rms(x)/rms(w); x=torch.where(U(.18),w,x)
    # smooth random EQ (+-12 dB) and band limits
    n=N; X=torch.fft.rfft(x); K=X.shape[1]; g=torch.nn.functional.interpolate((torch.randn(B,1,10,device=d)*5).clamp(-12,12),size=K,mode='linear',align_corners=True)[:,0]
    G=torch.where(U(.3),10**(g/20),torch.ones_like(g)); fr=torch.linspace(0,8000,K,device=d)[None]
    lp=_r(B,3000,7900,d); hp=_r(B,40,350,d)
    G=G*torch.where(U(.22),1/(1+(fr/lp)**24),torch.ones_like(G))*torch.where(U(.15),1/(1+(hp/fr.clamp_min(1))**8),torch.ones_like(G))
    z=torch.fft.irfft(X*G,n); x=z*(rms(x)/rms(z))
    # saturation / impulsive noise
    a=_r(B,1,8,d); q=torch.tanh(a*x/pk(x))/torch.tanh(a)*pk(x); x=torch.where(U(.1),q,x)
    imp=(torch.rand_like(x)<0.05)*x*(2*torch.rand_like(x)-1)*2; x=torch.where(U(.08),x+imp,x)
    # coloured noise, recorded noise, music
    W=torch.fft.rfft(torch.randn_like(x)); W=W*(fr.clamp_min(30)/1000)**(-_r(B,0,1,d)); c=torch.fft.irfft(W,n)
    c=c*rms(x)/rms(c)*10**(-_r(B,8,40,d)/20); x=torch.where(U(.2),x+c,x)
    k=noise[torch.randint(len(noise),(B,),device=d)][:,:N]; k=k*rms(x)/rms(k)*10**(-_r(B,3,30,d)/20); x=torch.where(U(.28),x+k,x)
    # dropped packets
    s0=(_r(B,0,.95,d)*N); ln=_r(B,.02,.12,d)*16000; t=torch.arange(N,device=d)[None]; x=torch.where(U(.06),x*~((t>=s0)&(t<s0+ln)),x)
    x=x/pk(x)*10**(_r(B,-26,0,d)/20)
    return x
