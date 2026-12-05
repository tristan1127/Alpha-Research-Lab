"""Offline synthetic V1.0 entry point."""
import argparse
import json

from .demo import run_demo


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    demo = commands.add_parser("demo", help="Synthetic research → portfolio → local simulated execution")
    demo.add_argument("--output", required=True)
    demo.add_argument("--resume", action="store_true")
    demo.add_argument("--stop-after", choices=["data", "research", "portfolio", "execution"])
    args = parser.parse_args()
    try:
        result = run_demo(args.output, resume=args.resume, stop_after=args.stop_after)
    except (ValueError, OSError) as exc:
        parser.exit(1, f"Demo stopped: {exc}\n")
    print(json.dumps({"status": result["status"], "output": args.output,
                      "scope": result.get("scope", "synthetic_only"),
                      "stage": result.get("stage"), "execution": result.get("execution")}, allow_nan=False))


if __name__ == "__main__":
    main()
