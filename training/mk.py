import sys,json
def build(out,files,main,cfg=None):
    s='import os,sys,subprocess,json,glob,time\nos.makedirs("/tmp/w",exist_ok=True); os.chdir("/tmp/w")\n'
    for f in files:
        t=open(f).read(); assert "\'\'\'" not in t and not t.endswith("\\")
        s+=f"open('{f}','w').write(r\'\'\'{t}\'\'\')\n"
    open(out,'w').write(s+main)
LAUNCH='''
print(subprocess.run("nvidia-smi --query-gpu=name,memory.total --format=csv; nproc; df -h /tmp /kaggle/working",shell=True,capture_output=True,text=True).stdout,flush=True)
D=[]; t=time.time()
for p in sorted(glob.glob("/kaggle/input/**/meta.parquet",recursive=True)):
    d=os.path.dirname(p); b="/tmp/"+str(len(D))+".bin"
    if subprocess.run(["cp",d+"/audio.bin",b]).returncode: b=d+"/audio.bin"
    D.append((d,b)); print(d,os.path.getsize(b)/1e9,"%.0fs"%(time.time()-t),flush=True)
json.dump(D,open("/tmp/data.json","w"))
import torch
def go(cfg,script="train.py"):
    e=dict(os.environ,CFG=json.dumps(cfg),OMP_NUM_THREADS="1",TOKENIZERS_PARALLELISM="false",PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True")
    r=subprocess.run([sys.executable,"-m","torch.distributed.run","--standalone","--nproc_per_node",str(torch.cuda.device_count()),script],env=e); print("exit",r.returncode,flush=True); return r.returncode
'''
if __name__=='__main__':
    F=['vgmodel.py','vgaug.py','train.py']
    build('k_teacher.py',F,LAUNCH+'\nr=go(dict(name="teacher",hours=float(%s)))\nif r: sys.exit(r)\n'%sys.argv[1])
