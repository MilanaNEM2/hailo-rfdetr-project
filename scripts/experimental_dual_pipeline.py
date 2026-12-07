"""Experimental two-HEF runner; the frozen final-evaluation runner is unchanged."""
from contextlib import ExitStack
import time
import numpy as np
import onnxruntime as ort
from run_rfdetr_hybrid import ROOT


class Pipeline:
    def __init__(self,backs,profile_dir=None):
        import hailo_platform as hp
        self.stack=ExitStack();self.sessions={};self.profile_dir=profile_dir
        def options(profile=False):
            o=ort.SessionOptions();o.intra_op_num_threads=4;o.inter_op_num_threads=1
            for k in ['session.intra_op.allow_spinning','session.inter_op.allow_spinning']:o.add_session_config_entry(k,'0')
            if profile:o.enable_profiling=True;o.profile_file_prefix=str(profile_dir/'ort-back')
            return o
        self.paths={'pre':'models/rfdetr-noqkvfusion/pre-cut/front.onnx','bridge':'models/rfdetr-dual-mlp/bridge.onnx',**backs}
        for key,path in self.paths.items():
            self.sessions[key]=ort.InferenceSession(str(ROOT/path),options(profile_dir is not None and key=='float'),providers=['CPUExecutionProvider'])
        params=hp.VDevice.create_params();params.scheduling_algorithm=hp.HailoSchedulingAlgorithm.NONE
        self.device=self.stack.enter_context(hp.VDevice(params));self.endpoints=[]
        for i in [0,1]:
            hef=hp.HEF(str(ROOT/f'models/rfdetr-mlp{i}.hef'))
            iv=hef.get_input_vstream_infos()[0];ov=hef.get_output_vstream_infos()[0]
            if tuple(iv.shape)!=(4,145,384):raise ValueError('Unexpected MLP input layout')
            group=self.device.configure(hef,hp.ConfigureParams.create_from_hef(hef,interface=hp.HailoStreamInterface.PCIe))[0]
            ip=hp.InputVStreamParams.make(group,quantized=False,format_type=hp.FormatType.FLOAT32)
            op=hp.OutputVStreamParams.make(group,quantized=False,format_type=hp.FormatType.FLOAT32)
            for v in op.values():v.user_buffer_format.order=hp.FormatOrder.NHWC
            pipe=self.stack.enter_context(hp.InferVStreams(group,ip,op))
            self.endpoints.append((group,pipe,iv.name,ov.name))

    def npu(self,index,tokens):
        group,pipe,input_name,output_name=self.endpoints[index]
        with group.activate(group.create_params()):
            result=pipe.infer({input_name:np.ascontiguousarray(tokens.reshape(1,4,145,384))})[output_name]
        return np.ascontiguousarray(result.reshape(4,145,384))

    def cpu(self,key,x):
        s=self.sessions[key];return s.run(None,{s.get_inputs()[0].name:x})

    def run(self,key,x):
        z=self.cpu('pre',x)[0];z=self.npu(0,z);z=self.cpu('bridge',z)[0];z=self.npu(1,z)
        start=time.perf_counter();raw=self.cpu(key,z)
        return raw,(time.perf_counter()-start)*1000

    def close(self):self.stack.close()
    def __enter__(self):return self
    def __exit__(self,*args):self.close()
