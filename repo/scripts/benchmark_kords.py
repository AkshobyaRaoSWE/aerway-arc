"""Run a participant-held-out KORDS clip benchmark, separate from UCL frame labels."""
import argparse
import json
from arc.kords import benchmark


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive")
    parser.add_argument("manifest")
    parser.add_argument("output")
    args = parser.parse_args()
    print(json.dumps(benchmark(args.archive, args.manifest, args.output), indent=2))


if __name__ == "__main__":
    main()
