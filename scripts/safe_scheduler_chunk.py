"""Run ONE small guarded scheduler block. Invoke the next block only after review."""
import argparse
from pathlib import Path
import subprocess
import sys

ROOT=Path(__file__).resolve().parents[1]


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--block',type=int,choices=range(4),required=True)
    p.add_argument('--images',type=int,choices=range(1,6),default=3)
    args=p.parse_args()
    scheduler=['manual','round-robin','round-robin','manual'][args.block]
    directory=ROOT/f'artifacts/rfdetr-safe-scheduler/block{args.block}-{scheduler}'
    if directory.exists():p.error(f'Existing evidence must be preserved: {directory}')
    command=[sys.executable,str(ROOT/'scripts/guarded_run.py'),'--output-dir',str(directory/'guard'),
             '--',sys.executable,str(ROOT/'scripts/run_dual_mlp.py'),'--profile','--dual-only',
             '--repeats','1','--limit',str(args.images),'--scheduler',scheduler,
             '--output-dir',str(directory/'workload')]
    subprocess.run(command,check=True)
    print('One chunk finished. Review guard-summary and telemetry before the next block.',flush=True)


if __name__=='__main__':main()
