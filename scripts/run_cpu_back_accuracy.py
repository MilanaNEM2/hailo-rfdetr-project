"""Validate the CPU INT8 candidate against the unchanged two-HEF baseline on dev100."""
import json
import subprocess
import sys
from run_rfdetr_hybrid import ROOT


def main():
    root=ROOT/'artifacts/cpu-int8-accuracy';root.mkdir(exist_ok=True)
    hashes=None
    for start in range(0,100,10):
        directory=root/f'chunk{start:03d}'
        if directory.exists():raise ValueError(f'Preserve/review existing results: {directory}')
        command=[sys.executable,str(ROOT/'scripts/guarded_run.py'),'--output-dir',str(directory/'guard'),'--',
            sys.executable,str(ROOT/'scripts/experiment_cpu_back.py'),'--phase','accuracy','--start',str(start),
            '--limit','10','--output-dir',str(directory/'workload')]
        subprocess.run(command,check=True)
        report=json.loads((directory/'workload/summary.json').read_text())
        if hashes is None:hashes=(report['model_sha256'],report['hefs_sha256'],report['manifest_sha256'])
        if hashes!=(report['model_sha256'],report['hefs_sha256'],report['manifest_sha256']):
            raise ValueError('Models or dataset changed during accuracy run')
        print(f'Completed {start+10}/100 development images',flush=True)


if __name__=='__main__':main()
