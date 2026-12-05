"""Offline Phase 5A-7; no train, propose, Development or evaluate command."""
from joint_research.offline import enforce
enforce()

import os
# Set before NumPy/Torch imports so a single worker cannot oversubscribe BLAS.
for variable in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','VECLIB_MAXIMUM_THREADS','BLIS_NUM_THREADS'):
    os.environ[variable] = '1'

import argparse
import json
from pathlib import Path

from data_pipeline.sources.common import read_json
from . import evidence


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command',required=True)
    freeze = commands.add_parser('freeze')
    freeze.add_argument('--anatomy',required=True,help='Approved Phase 5A-6 protocol.json')
    freeze.add_argument('--config',required=True)
    freeze.add_argument('--output',required=True)
    for name in ('select','report','inspect'):
        commands.add_parser(name).add_argument('--protocol',required=True)
    benchmark = commands.add_parser('benchmark')
    benchmark.add_argument('--protocol',help='Explicitly opt into a real frozen-candidate performance-only benchmark')
    benchmark.add_argument('--output',required=True)
    args = parser.parse_args()
    if args.command == 'freeze':
        p = evidence.freeze(args.anatomy,args.output,read_json(args.config))
        result = {'protocol_id':p['protocol_id'],'frozen_cells':len(p['cells']),'numerical_evaluations':0}
    elif args.command == 'select':
        from .runner import run
        p = run(args.protocol)
        result = {'protocol_id':p['protocol_id'],'committed_cells':len(p['files'])}
    elif args.command == 'report':
        from .report import build
        p = build(args.protocol)
        result = {'protocol_id':p['protocol_id'],'completed_cells':p['completed_cells'],
                  'shareable':str(Path(args.protocol).expanduser().resolve().parent/'shareable')}
    elif args.command == 'inspect':
        from .runner import inspect
        result = inspect(args.protocol)
    else:
        from .benchmark import benchmark
        result = benchmark(args.output,args.protocol)
    print(json.dumps(result))


if __name__ == '__main__':
    main()
