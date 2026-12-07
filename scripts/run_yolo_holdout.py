"""Run the frozen YOLO HEF on the same 200 holdout images in guarded batches."""
import json
import subprocess
import sys
from run_hailo_yolo import ROOT,sha


def main():
    manifest='datasets/coco2017/holdout200.json'
    expected=json.loads((ROOT/manifest).read_text())
    root=ROOT/'artifacts/yolov8n-holdout200';root.mkdir(exist_ok=True)
    for start in range(0,200,50):
        directory=root/f'chunk{start:03d}'
        if directory.exists():raise ValueError(f'Preserve/review existing evidence: {directory}')
        command=[sys.executable,str(ROOT/'scripts/guarded_run.py'),'--output-dir',str(directory/'guard'),'--',
            sys.executable,str(ROOT/'scripts/run_hailo_yolo.py'),'--manifest',manifest,'--start',str(start),
            '--limit','50','--skip-render','--skip-metrics','--output-dir',str(directory/'workload')]
        subprocess.run(command,check=True)
        r=json.loads((directory/'workload/summary.json').read_text())
        if r['image_ids']!=[i['image_id'] for i in expected['images'][start:start+50]]:
            raise ValueError('Wrong YOLO images')
        if r['manifest_sha256']!=sha(ROOT/manifest):raise ValueError('Manifest changed')
        print(f'Completed {start+50}/200',flush=True)


if __name__=='__main__':main()
