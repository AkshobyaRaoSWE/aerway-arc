"""Import downloaded official UCL raw CSV archive; no participant data is published."""
import argparse
from arc.public_emg import import_ucl_archive


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive")
    parser.add_argument("output")
    args = parser.parse_args()
    print(import_ucl_archive(args.archive, args.output))


if __name__ == "__main__":
    main()
