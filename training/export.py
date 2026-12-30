"""Export a trained Guard to one ONNX graph (wav -> score, frames, attention) and INT8, then check parity."""
import sys,json,numpy as np,torch,onnx,time
from vgmodel import Guard
class W(torch.nn.Module):
    def __init__(s,m): super().__init__(); s.m=m
    def forward(s,wav): a,f,w,_=s.m(wav); return a,f,w
def export(sd,kind,layers,out,quant=True):
    m=Guard(kind,layers,pretrained=False)
    if sd is not None: print(m.load_state_dict({k:v.float() for k,v in sd.items()},strict=False))
    m=W(m.eval()); x=torch.randn(1,64000)*.05
    with torch.no_grad(): torch.onnx.export(m,(x,),out,input_names=['wav'],output_names=['score','frames','attention'],opset_version=17,do_constant_folding=True,dynamo=False)
    import onnxruntime as ort; from onnxruntime.quantization import quantize_dynamic,QuantType
    f=onnx.load(out); print('nodes',len(f.graph.node),'MB',f.ByteSize()/1e6)
    if quant: quantize_dynamic(out,out.replace('.onnx','_int8.onnx'),weight_type=QuantType.QInt8,op_types_to_quantize=['MatMul','Gemm'],extra_options=dict(MatMulConstBOnly=True))
    with torch.no_grad(): r=[t.numpy() for t in m(x)]
    import os
    for p in [out]+([out.replace('.onnx','_int8.onnx')] if quant else []):
        so=ort.SessionOptions(); so.intra_op_num_threads=2; s=ort.InferenceSession(p,so); o=s.run(None,{'wav':x.numpy()}); t=time.time()
        for _ in range(5): s.run(None,{'wav':x.numpy()})
        print(p,'%.0f MB'%(os.path.getsize(p)/1e6),'diff',[float(np.abs(a-b).max()) for a,b in zip(o,r)],'%.0f ms'%(200*(time.time()-t)))
if __name__=='__main__': export(torch.load(sys.argv[1]) if sys.argv[1]!='-' else None,sys.argv[2],int(sys.argv[3]),sys.argv[4])
