import sys,json
from mk import build
cfg=json.loads(sys.argv[2])
M='''
print(subprocess.run("nvidia-smi --query-gpu=name --format=csv; git clone -q --depth 1 https://github.com/Parag-Pawar2004/voiceguard /tmp/vg; ls /tmp/vg | head -3; df -h /tmp",shell=True,capture_output=True,text=True).stdout,flush=True)
r=subprocess.run([sys.executable,"evalrun.py"],env=dict(os.environ,CFG=json.dumps(@@),OMP_NUM_THREADS="2",TOKENIZERS_PARALLELISM="false")); print("exit",r.returncode)
'''.replace('@@',repr(cfg))
build(sys.argv[1],['vgmodel.py','train_eer.py','evalrun.py'],M)
