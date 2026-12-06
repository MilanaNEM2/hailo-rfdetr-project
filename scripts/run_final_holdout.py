"""Evaluate a frozen final configuration in cooled time-limited guarded chunks.

Stops the whole series on any guard/workload error. Completed chunks are checked
before resumption. This does not tune the configuration using holdout results.
"""
import argparse
import json
from pathlib import Path
import subprocess
import sys
from run_rfdetr_hybrid import ROOT,sha


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--config',default='experiments/final-evaluation/frozen-config.json')
    p.add_argument('--max-chunks',type=int,default=None,help='Optional staged execution limit')
    args=p.parse_args()
    config_path=ROOT/args.config;config=json.loads(config_path.read_text())
    if sha(ROOT/'scripts/run_dual_mlp.py')!=config['runner_sha256']:
        raise ValueError('Frozen inference script changed')
    manifest_path=ROOT/config['manifest'];manifest=json.loads(manifest_path.read_text())
    assert sha(manifest_path)==config['manifest_sha256']
    assert sha(ROOT/config['inputs'])==config['inputs_sha256']
    for path,digest in config['model_hashes'].items():
        if sha(ROOT/path)!=digest:raise ValueError(f'Frozen model changed: {path}')
    root=ROOT/'artifacts/rfdetr-final-holdout';root.mkdir(exist_ok=True)
    config_hash=sha(config_path)
    run_record=root/'frozen-config-sha256.txt'
    if run_record.exists() and run_record.read_text().strip()!=config_hash:
        raise ValueError('Cannot mix configurations in the final series')
    run_record.write_text(config_hash+'\n')
    count=len(manifest['images']);executed=0;size=config['chunk_size']
    if not 1<=size<=10:raise ValueError('Chunk size must be 1..10')
    for start in range(0,count,size):
        chunk=root/f'chunk{start:03d}';guard=chunk/'guard/guard-summary.json';report=chunk/'workload/summary.json'
        expected=[x['image_id'] for x in manifest['images'][start:start+size]]
        if guard.exists() and report.exists():
            g=json.loads(guard.read_text());r=json.loads(report.read_text())
            if g['status']!='COMPLETE' or r['status']!='COMPLETE' or r['image_ids']!=expected:
                raise ValueError(f'Existing stopped/mismatched chunk requires review: {chunk}')
            print('Verified existing chunk',start,flush=True);continue
        if chunk.exists():raise ValueError(f'Partial chunk requires review, not automatic retry: {chunk}')
        command=[sys.executable,str(ROOT/'scripts/guarded_run.py'),'--output-dir',str(chunk/'guard'),'--',
            sys.executable,str(ROOT/'scripts/run_dual_mlp.py'),'--scheduler',config['scheduler'],
            '--manifest',config['manifest'],'--inputs',config['inputs'],'--start',str(start),
            '--limit',str(min(size,count-start)),'--skip-metrics','--output-dir',str(chunk/'workload')]
        subprocess.run(command,check=True)
        r=json.loads(report.read_text())
        if r['image_ids']!=expected:raise ValueError('Wrong chunk images')
        print(f'Completed {start+len(expected)}/{count}; guarded and cooled',flush=True)
        executed+=1
        if args.max_chunks is not None and executed>=args.max_chunks:break


if __name__=='__main__':main()
