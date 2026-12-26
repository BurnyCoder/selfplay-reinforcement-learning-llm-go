"""Single entry point. Expensive inference dependencies are local to the commands that need them."""
import argparse
import json

from .registry import overview


def main():
    """Dispatch a complete phase from the pinned working tree."""
    parser = argparse.ArgumentParser(prog="go-study", description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("plan", help="Verify preregistered assignments without model calls")
    args = parser.parse_args()
    if args.command == "plan":
        print(json.dumps(overview(), indent=2))
