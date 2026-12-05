"""Offline standalone entry point; intentionally offers no train or sample command."""
from joint_research.offline import enforce
enforce()

import argparse
import json
from pathlib import Path

from data_pipeline.sources.common import read_json, save_json
from . import evidence


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command',required=True)
    for name in ('preflight','freeze'):
        cmd = commands.add_parser(name)
        cmd.add_argument('--sources',nargs='+',required=True,help='Both completed 5A-5 protocol.json; frozen upstream studies included')
        cmd.add_argument('--output',required=True)
        if name == 'preflight':
            cmd.add_argument('--load-training',action='store_true',help='Read approved Training panels only; zero formula scoring')
        else:
            cmd.add_argument('--config',required=True)
    for name in ('select','diagnose','evaluate','report','inspect'):
        commands.add_parser(name).add_argument('--protocol',required=True)
    cmd = commands.add_parser('profile')
    cmd.add_argument('--output',required=True)
    cmd.add_argument('--threads',type=int,default=4)
    cmd.add_argument('--repeats',type=int,default=3)
    args = parser.parse_args()
    if args.command == 'preflight':
        root = evidence.output_dir(args.output,evidence.sources(args.sources))
        result = evidence.audit(args.sources,load_training=args.load_training)
        save_json(root/'preflight.json',result)
        print(json.dumps({k:v for k,v in result.items() if k not in ('files','studies')},ensure_ascii=False))
    elif args.command == 'freeze':
        p = evidence.freeze(args.sources,args.output,read_json(args.config))
        print(json.dumps({'protocol_id':p['protocol_id'],'sources':len(p['sources']),'output':args.output}))
    elif args.command == 'profile':
        from .performance import profile
        target = Path(args.output).expanduser().resolve()
        evidence.output_dir(target.parent)
        result = profile(target,threads=args.threads,repeats=args.repeats)
        print(json.dumps({'output':str(target),'optimizer_steps':result['optimizer_steps'],'candidate_generations':0}))
    elif args.command in ('select','diagnose','evaluate'):
        from .runner import run_stage
        result = run_stage(args.protocol,args.command)
        print(json.dumps({'stage':args.command,'cells':len(result['files'])}))
    elif args.command == 'report':
        from .report import build
        result = build(args.protocol)
        print(json.dumps({'protocol_id':result['protocol_id'],'primary_contrasts':len(result['primary_hypotheses']),
                          'delivery_row_counts':result['delivery_row_counts']}))
    else:
        from .runner import cells, checked_result
        p = evidence.checked(args.protocol)
        root = Path(args.protocol).expanduser().resolve().parent
        counts = {}
        for stage in ('select','diagnose','evaluate'):
            done = 0
            for source,_,_,arm,seed in cells(p):
                path = root/stage/source/f'{arm}-seed{seed}'/'result.json'
                if path.exists():
                    checked_result(path,p)
                    done += 1
            counts[stage] = done
        print(json.dumps({'protocol_id':p['protocol_id'],'completed_cells':counts,'expected_cells':sum(1 for _ in cells(p))}))


if __name__ == '__main__':
    main()
