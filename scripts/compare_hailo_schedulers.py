"""Run one guarded ABBA chunk, or collect four completed guarded chunks.

This entry point never starts a long unguarded batch.
"""
import argparse
import json
from pathlib import Path
import subprocess
import sys
import re
import numpy as np

ROOT=Path(__file__).resolve().parents[1]


def main():
    p=argparse.ArgumentParser(description=__doc__)
    action=p.add_mutually_exclusive_group(required=True)
    action.add_argument('--block',type=int,choices=range(4))
    action.add_argument('--collect',action='store_true')
    p.add_argument('--images',type=int,choices=range(1,6),default=3)
    p.add_argument('--series',default='')
    args=p.parse_args()
    if args.series and not re.fullmatch(r'[a-z0-9-]+',args.series):p.error('Invalid series name')
    if args.block is not None:
        subprocess.run([sys.executable,str(ROOT/'scripts/safe_scheduler_chunk.py'),
                        '--block',str(args.block),'--images',str(args.images),'--series',args.series],check=True)
        return
    suffix=f'-{args.series}' if args.series else ''
    out=ROOT/f'artifacts/rfdetr-safe-scheduler{suffix}';blocks=[]
    for i,scheduler in enumerate(['manual','round-robin','round-robin','manual']):
        directory=out/f'block{i}-{scheduler}'
        guard=directory/'guard/guard-summary.json';summary=directory/'workload/summary.json'
        if not guard.exists() or not summary.exists():p.error(f'Incomplete chunk {i}; no final comparison produced')
        if json.loads(guard.read_text())['status']!='COMPLETE':p.error(f'Chunk {i} was stopped; do not aggregate it')
        blocks.append(dict(index=i,scheduler=scheduler,summary=json.loads(summary.read_text())))
    count=blocks[0]['summary']['image_count']
    for block in blocks:
        r=block['summary']
        if r['image_count']!=count or r['hashes']!=blocks[0]['summary']['hashes']:
            p.error('Chunk models/counts differ; cannot aggregate')
    samples={};means={}
    for scheduler in ['manual','round-robin']:
        rows=[r for b in blocks if b['scheduler']==scheduler for r in b['summary']['raw_rows']]
        means[scheduler]={m:float(np.mean([r['total_ms'] for r in rows if r['mode']==m]))
                          for m in ['original','dual']}
        samples[scheduler]=np.array([np.mean([r['total_ms'] for r in rows if r['index']==i and r['mode']=='dual'])
                           -np.mean([r['total_ms'] for r in rows if r['index']==i and r['mode']=='original'])
                           for i in range(count)])
    delta=samples['round-robin']-samples['manual']
    result=dict(status='COMPLETE',images=count,mean_total_ms=means,
        cpu_adjusted_round_robin_minus_manual_ms=float(delta.mean()),blocks=blocks,
        limitations='Short guarded diagnostic chunks with cooling and telemetry overhead; not equivalent to historical unguarded benchmarks. Small sample; no strong performance claim.')
    (out/'summary.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps({k:v for k,v in result.items() if k!='blocks'},indent=2))


if __name__=='__main__':main()
