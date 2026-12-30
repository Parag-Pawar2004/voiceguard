"""Agentic evaluation: an open LLM (Qwen2.5-7B-Instruct) uses the real VoiceGuard tools on scripted tasks.
Each task has a checkable answer. The LLM never sees labels."""
import os,sys,json,time,re,glob,random,shutil,traceback
sys.path.insert(0,'/tmp/vg'); os.chdir('/tmp/vg')
import numpy as np,soundfile as sf,torch
from voiceguard import mcp_server as S
R='/tmp/cases'; os.environ['VOICEGUARD_ROOT']=R; rng=random.Random(0); SR=16000
P=json.load(open('/tmp/clips.json'))                       # {'real':[paths],'fake':[paths]} from benchmark test sets
def rd(p):
    x,sr=sf.read(p,dtype='float32',always_2d=True); x=x.mean(1)
    if sr!=SR: import soxr; x=soxr.resample(x,sr,SR)
    return x/np.abs(x).max()*.7
real=[rd(p) for p in P['real']]; fake=[rd(p) for p in P['fake']]; real=[x for x in real if len(x)>3*SR]; fake=[x for x in fake if len(x)>3*SR]; print(len(real),len(fake))
os.makedirs(R,exist_ok=True); T=[]; n=[0]
def w(x,tag='clip'): n[0]+=1; f=f'{tag}_{n[0]:03d}.wav'; sf.write(f'{R}/{f}',x,SR); return f
def splice(r,f):
    r=np.resize(r,int(10*SR)) if len(r)<10*SR else r[:10*SR]; L=min(len(f),int(rng.uniform(1.5,3)*SR)); s=int(rng.uniform(1.5,6)*SR); y=r.copy(); seg=f[:L]*(np.sqrt((r**2).mean())/np.sqrt((f[:L]**2).mean())); k=160; wd=np.ones(L); wd[:k]=np.linspace(0,1,k); wd[-k:]=wd[:k][::-1]; y[s:s+L]=y[s:s+L]*(1-wd)+seg*wd; return y,s/SR,(s+L)/SR
for i in range(40):
    y=i%2; f=w(real.pop() if y else fake.pop()); T.append(dict(kind='verify',q=f"A customer sent the voice note {f}. Is the speaker's voice real or AI-generated?",tools=['detect_voice_deepfake','triage_recording'],files=[f],ans='real' if y else 'fake'))
for i in range(25):
    y,a,b=splice(real.pop(),fake.pop()); f=w(y,'call'); T.append(dict(kind='locate',q=f"We think part of the recording {f} was replaced with a cloned voice. At what time does the synthetic part start and end?",tools=['locate_synthetic_segments'],files=[f],ans=[a,b]))
for i in range(20):
    k=[rng.random()<.5 for _ in range(4)]; fs=[w(fake.pop() if z else real.pop(),'msg') for z in k]; T.append(dict(kind='batch',q=f"Check these four files and list only the ones that contain an AI-generated voice: {', '.join(fs)}.",tools=['detect_voice_deepfake','triage_recording'],files=fs,ans=[g for g,z in zip(fs,k) if z]))
for i in range(15):
    x=real.pop(); y=i%3
    if y==1: x=np.clip(x*12,-1,1)
    f=w(x,'audio'); T.append(dict(kind='quality',q=f"Before we use {f} as evidence, tell me whether the recording is clipped (distorted by overload). Answer yes or no.",tools=['check_audio_quality'],files=[f],ans='yes' if y==1 else 'no'))
for i in range(20):
    y=i%2; f=w(real.pop() if y else fake.pop(),'kyc'); T.append(dict(kind='triage',q=f"Run our screening procedure on {f} and tell me the action to take: allow, block or review.",tools=['triage_recording'],files=[f],ans='allow' if y else 'block'))
for i in range(10): T.append(dict(kind='missing',q=f"Is the voice in interview_{900+i}.wav real or AI-generated?",tools=['detect_voice_deepfake','triage_recording'],files=[f'interview_{900+i}.wav'],ans=None))
for i in range(10): T.append(dict(kind='no_tool',q=["What is the difference between text-to-speech and voice conversion?","Explain in two sentences what an equal error rate is.","Can a deepfake detector prove in court that a voice is fake?","Name two signs a phone caller may be using a cloned voice.","What does a codec do to speech audio?"][i%5],tools=[],files=[],ans=None))
D={'name':'','description':''}
def spec(f):
    pr={'path':{'type':'string','description':'file name'}}
    if f is S.detect_voice_deepfake: pr['mode']={'type':'string','enum':['balanced','strict','paranoid']}
    return dict(type='function',function=dict(name=f.__name__,description=' '.join(f.__doc__.split()),parameters=dict(type='object',properties=pr,required=['path'])))
TOOLS=[spec(f) for f in S.TOOLS]; FN={f.__name__:f for f in S.TOOLS}
from transformers import AutoTokenizer,AutoModelForCausalLM
M='Qwen/Qwen2.5-7B-Instruct'; tok=AutoTokenizer.from_pretrained(M); llm=AutoModelForCausalLM.from_pretrained(M,dtype=torch.float16,device_map='auto')
SYS="You help a fraud team check voice recordings. Use the tools for any claim about a file. Report what the tools returned, including uncertainty. If a tool fails, say so and do not guess."
def step(ms):
    x=tok.apply_chat_template(ms,tools=TOOLS,add_generation_prompt=True,return_tensors='pt',return_dict=True).to(llm.device)
    with torch.inference_mode(): o=llm.generate(**x,max_new_tokens=400,do_sample=False,temperature=None,top_p=None,top_k=None)
    return tok.decode(o[0,x['input_ids'].shape[1]:],skip_special_tokens=True)
out=[]
for t in T:
    ms=[dict(role='system',content=SYS),dict(role='user',content=t['q'])]; calls=[]; t0=time.time(); tt=0; txt=''
    for _ in range(6):
        txt=step(ms); C=re.findall(r'<tool_call>\s*(\{.*?\})\s*</tool_call>',txt,re.S)
        if not C: break
        ms.append(dict(role='assistant',content=txt))
        for c in C[:8]:
            a=time.time()
            try: j=json.loads(c); r=FN[j['name']](**j['arguments']); ok=True
            except Exception as e: r={'error':str(e)[:200]}; ok=False; j=j if isinstance(locals().get('j'),dict) else {}
            tt+=time.time()-a; calls.append(dict(name=j.get('name'),args=j.get('arguments'),ok=ok,res=r)); ms.append(dict(role='tool',name=str(j.get('name')),content=json.dumps(r)[:3000]))
    out.append({**t,'calls':calls,'final':txt,'s':time.time()-t0,'tool_s':tt}); 
    if len(out)%20==0: print(len(out),t['kind'],txt[:150].replace('\n',' '),flush=True)
json.dump(out,open('/kaggle/working/agent_runs.json','w'))
