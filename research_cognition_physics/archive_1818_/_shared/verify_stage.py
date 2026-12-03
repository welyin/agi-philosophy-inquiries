"""Verify accepted rounds, or rerun their primary and independent checks with --replay."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

STAGE = Path(__file__).resolve().parents[1]
ROOT = STAGE.parents[1]


def verify(replay):
    receipts = sorted(STAGE.glob("[0-9]*/acceptance.json"), key=lambda p: int(p.parent.name))
    if not receipts:
        raise ValueError("No accepted research rounds")
    executed = 0
    checked_files = 0
    digests = {}
    for expected, receipt in enumerate(receipts, 1818):
        item = json.loads(receipt.read_bytes())
        if expected != item["round"] or expected != int(receipt.parent.name):
            raise ValueError("Missing or inconsistent round number")
        if not {"check.py", "independent_check.py"}.issubset(item["checks"]):
            raise ValueError("Missing scientific check")
        for name, digest in item["sha256"].items():
            if name not in digests:
                file = (ROOT / name).resolve()
                if not file.is_relative_to(ROOT):
                    raise ValueError("Evidence outside workspace: " + name)
                digests[name] = hashlib.sha256(file.read_bytes()).hexdigest()
            if digests[name] != digest:
                raise ValueError("Evidence changed: " + name)
            checked_files += 1
        for name, line in item["checks"].items():
            script = (receipt.parent / name).resolve()
            if not script.is_relative_to(receipt.parent) or script.relative_to(ROOT).as_posix() not in item["sha256"]:
                raise ValueError("Unbound replay script: " + name)
            if replay:
                actual = subprocess.check_output([sys.executable, "-B", str(script), "--check"], cwd=ROOT,
                      env={**os.environ, "PYTHONIOENCODING":"utf-8", "PYTHONOPTIMIZE":"0"})
                if actual.decode("utf8").strip() != line:
                    raise ValueError("Changed replay output: " + name)
                executed += 1
    return {"accepted_through":expected,"rounds":len(receipts),"bound_file_references":checked_files,
            "replayed_checks":executed}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--replay", action="store_true")
    print(json.dumps(verify(parser.parse_args().replay)))
