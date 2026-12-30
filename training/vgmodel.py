"""VoiceGuard v4 networks: speech encoder + factorised attention pooling (clip score) + frame head (localisation).

wav [B, N] at 16 kHz -> clip logit [B], frame logits [B, T] at 20 ms, attention [B, T]. Higher = more likely real speech.
"""
import math
import torch, torch.nn as nn, torch.nn.functional as F

class Fbank(nn.Module):
    """Kaldi-compatible 80-mel log filterbank, utterance-normalised, stacked x2 -> [B, T, 160] at 50 Hz (W2V-BERT input).

    Written with a plain gather + matmul so that it exports to ONNX and runs in the browser."""
    def __init__(self):
        super().__init__()
        n=torch.arange(400,dtype=torch.float64); win=(0.5-0.5*torch.cos(2*math.pi*n/399))**0.85
        k=torch.arange(257,dtype=torch.float64)[:,None]; ang=2*math.pi*k*n/512
        self.register_buffer('C',(torch.cos(ang)*win).T.float(),persistent=False); self.register_buffer('S',(torch.sin(ang)*win).T.float(),persistent=False)
        mel=lambda f:1127*torch.log(1+f/700); lo,hi=mel(torch.tensor(20.,dtype=torch.float64)),mel(torch.tensor(8000.,dtype=torch.float64)); d=(hi-lo)/81
        c=lo+d*torch.arange(82,dtype=torch.float64); m=mel(torch.arange(256,dtype=torch.float64)*16000/512)
        fb=torch.maximum(torch.zeros(1,dtype=torch.float64),torch.minimum((m[None]-c[:-2,None])/d,(c[2:,None]-m[None])/d))
        self.register_buffer('fb',F.pad(fb,(0,1)).T.float(),persistent=False)
    def forward(self,wav):
        with torch.autocast(wav.device.type,enabled=False): return self._fb(wav.float())
    def _fb(self,wav):
        x=(wav*32768.0).unfold(1,400,160)
        x=x-x.mean(-1,keepdim=True)
        x=torch.cat([x[...,:1]*(1-0.97),x[...,1:]-0.97*x[...,:-1]],-1)
        p=(x@self.C)**2+(x@self.S)**2
        m=torch.log((p@self.fb).clamp_min(1.192092955078125e-07))
        mu=m.mean(1,keepdim=True); n=m.shape[1]
        m=(m-mu)/torch.sqrt(((m-mu)**2).sum(1,keepdim=True)/(n-1)+1e-7)
        T=m.shape[1]//2
        return m[:,:2*T].reshape(m.shape[0],T,160)

class Head(nn.Module):
    """Multi-head factorised attentive pooling over a learned mix of all layers, plus a per-frame classifier."""
    def __init__(self,n_layers,dim,d=128,heads=32,emb=256,drop=0.1):
        super().__init__()
        self.wk=nn.Parameter(torch.zeros(n_layers)); self.wv=nn.Parameter(torch.zeros(n_layers)); self.wf=nn.Parameter(torch.zeros(n_layers))
        self.norm=nn.ModuleList([nn.LayerNorm(dim) for _ in range(3)])
        self.k=nn.Linear(dim,d); self.v=nn.Linear(dim,d); self.f=nn.Linear(dim,d); self.att=nn.Linear(d,heads)
        self.emb=nn.Sequential(nn.Linear(2*heads*d,emb),nn.LayerNorm(emb),nn.GELU(),nn.Dropout(drop)); self.out=nn.Linear(emb,1)
        self.fc=nn.Sequential(nn.Conv1d(d,d,7,padding=3),nn.GELU(),nn.Dropout(drop),nn.Conv1d(d,d,7,padding=3),nn.GELU(),nn.Conv1d(d,1,1))
    def mix(self,hs,w,norm): return norm((torch.softmax(w.float(),0)[:,None,None,None]*hs).sum(0))
    def forward(self,hs):                                   # hs [L, B, T, D]
        k=self.k(self.mix(hs,self.wk,self.norm[0])); v=self.v(self.mix(hs,self.wv,self.norm[1]))
        a=torch.softmax(self.att(torch.tanh(k)).float(),1)   # [B, T, H]
        mu=torch.einsum('bth,btd->bhd',a,v.float()); m2=torch.einsum('bth,btd->bhd',a,v.float()**2); sd=(m2-mu**2).clamp_min(1e-5).sqrt()
        e=self.emb(torch.cat([mu,sd],-1).flatten(1))
        fr=self.fc(self.f(self.mix(hs,self.wf,self.norm[2])).transpose(1,2)).squeeze(1)
        return self.out(e).squeeze(1).float(),fr.float(),a.mean(-1),e

class Guard(nn.Module):
    def __init__(self,kind='w2vbert',layers=16,pretrained=True):
        super().__init__(); self.kind,self.layers=kind,layers
        if kind=='w2vbert':
            from transformers import Wav2Vec2BertModel,Wav2Vec2BertConfig
            kw=dict(layerdrop=0.0,apply_spec_augment=False,attention_dropout=0.0,hidden_dropout=0.0,activation_dropout=0.0,feat_proj_dropout=0.0,conformer_conv_dropout=0.0)
            if pretrained: self.enc=Wav2Vec2BertModel.from_pretrained('facebook/w2v-bert-2.0',**kw,dtype=torch.float32)
            else: self.enc=Wav2Vec2BertModel(Wav2Vec2BertConfig(**{**CFG_W2VB,**kw}))
            self.enc.encoder.layers=self.enc.encoder.layers[:layers]; self.fe=Fbank(); dim=1024
        else:
            from transformers import WavLMModel,WavLMConfig
            kw=dict(layerdrop=0.0,apply_spec_augment=False,attention_dropout=0.0,hidden_dropout=0.0,activation_dropout=0.0,feat_proj_dropout=0.0)
            if pretrained: self.enc=WavLMModel.from_pretrained('microsoft/wavlm-base-plus',**kw,dtype=torch.float32)
            else: self.enc=WavLMModel(WavLMConfig(**kw))
            self.enc.encoder.layers=self.enc.encoder.layers[:layers]; dim=768
        if hasattr(self.enc,'masked_spec_embed'): del self.enc.masked_spec_embed
        self.head=Head(layers+1,dim)
    def forward(self,wav):
        x=self.fe(wav) if self.kind=='w2vbert' else wav
        hs=torch.stack(self.enc(x,output_hidden_states=True).hidden_states[:self.layers+1])
        return self.head(hs)
CFG_W2VB=dict(hidden_size=1024,num_hidden_layers=24,num_attention_heads=16,intermediate_size=4096,feature_projection_input_dim=160,hidden_act='swish',position_embeddings_type='relative_key',left_max_position_embeddings=64,right_max_position_embeddings=8,conv_depthwise_kernel_size=31,add_adapter=False)
