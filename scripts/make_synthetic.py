import argparse
from trustcarc.data.synthetic import write_fixture

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default="data/synthetic/")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    print(write_fixture(args.out, args.seed))
