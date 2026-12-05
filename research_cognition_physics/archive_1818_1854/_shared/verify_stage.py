"""Verify the original consecutive receipts across the split archives; --replay reruns the recorded checks."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT = next(path for path in Path(__file__).resolve().parents
            if (path / "scripts" / "verify_archive_1818_split.py").is_file())
sys.path.insert(0, str(ROOT / "scripts"))
from verify_archive_1818_split import physical_path, verify as verify_split

OLD_ARCHIVE = "research_cognition_physics/archive_1818_"


def verify(replay):
    manifest_dir = ROOT / "research_cognition_physics" / "_migration" / "split_1818_2776"
    phases = json.loads((manifest_dir / "phases.json").read_bytes())["phases"]
    first = phases[0]["start"]
    last = phases[-1]["end"]
    evidence = verify_split()
    executed = 0
    for number in range(first, last + 1):
        old_round = f"{OLD_ARCHIVE}/{number}"
        receipt = physical_path(old_round + "/acceptance.json")
        item = json.loads(receipt.read_bytes())
        if item["round"] != number or not {"check.py", "independent_check.py"} <= item["checks"].keys():
            raise ValueError(f"Incomplete research receipt for round {number}")
        for name, expected in item["checks"].items():
            old_script = old_round + "/" + name
            current = physical_path(old_script).resolve()
            if (not current.is_relative_to(receipt.parent.resolve())
                    or old_script not in item["sha256"]):
                raise ValueError("Unbound replay script: " + name)
            if replay:
                actual = subprocess.check_output(
                    [sys.executable, "-B", "-X", "utf8", str(current), "--check"],
                    cwd=ROOT, encoding="utf8",
                    env={**os.environ, "PYTHONIOENCODING": "utf-8", "PYTHONOPTIMIZE": "0"})
                if actual.strip() != expected:
                    raise ValueError(f"Changed replay output: {current}")
                executed += 1
    return {"accepted_through": last, "rounds": last - first + 1,
            "bound_file_references": evidence["bound_file_references"], "replayed_checks": executed}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--replay", action="store_true")
    print(json.dumps(verify(parser.parse_args().replay)))

