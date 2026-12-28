"""Writes FROZEN.txt: the checksums of weights, settings, limits and code. Afterwards nothing may change before the final test.

    python freeze.py            writes the list
    python freeze.py --check    compares the files with the list
"""
import argparse
import glob
import hashlib
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
LIST = os.path.join(HERE, "FROZEN.txt")
WHAT = ("final/*", "*.py", "configs/*.json", "folds.json")


def checksum(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while block := f.read(1 << 20):
            h.update(block)
    return h.hexdigest()


def files(root=HERE):
    return sorted(os.path.relpath(f, root) for w in WHAT for f in glob.glob(os.path.join(root, w)) if os.path.isfile(f))


def write(root=HERE, path=LIST):
    with open(path, "w") as f:
        f.writelines(f"{checksum(os.path.join(root, n))}  {n}\n" for n in files(root))


def compare(root=HERE, path=LIST):
    """What is different from the list, in words. An empty answer means: nothing."""
    if not os.path.exists(path):
        return ["FROZEN.txt is missing"]
    with open(path) as f:
        listed = {n: c for c, n in (line.rstrip("\n").split("  ", 1) for line in f if line.strip())}
    now = files(root)
    return ([f"{n} is missing" for n in listed if n not in now] + [f"{n} is new" for n in now if n not in listed] +
            [f"{n} was changed" for n in now if n in listed and checksum(os.path.join(root, n)) != listed[n]])


if __name__ == "__main__":
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("--check", action="store_true")
    if a.parse_args().check:
        wrong = compare()
        print("\n".join(wrong) or "everything is as frozen")
        sys.exit(bool(wrong))
    write()
    print(open(LIST).read(), end="")
