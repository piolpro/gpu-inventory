import argparse
import json
import sys
from .core import build_report


def main(argv=None):
    parser = argparse.ArgumentParser(prog="gpu-inventory")
    sub = parser.add_subparsers(dest="command", required=True)
    report = sub.add_parser("report")
    report.add_argument("--json", dest="json_out")
    args = parser.parse_args(argv)
    result = build_report()
    text = json.dumps(result, indent=2)
    if args.json_out:
        open(args.json_out, "w", encoding="utf-8").write(text + "\n")
    print(text)
    return 0

if __name__ == "__main__":
    sys.exit(main())
