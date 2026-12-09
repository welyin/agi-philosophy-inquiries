"""Verify the 2897–2914 witnesses and optionally recompute their original baseline."""
import argparse
from pathlib import Path
import subprocess
import sys

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--hashes-only", action="store_true")
    args = parser.parse_args()
    project = Path(__file__).resolve().parents[2]
    verifier = project / "_migration" / "split_2897_3669" / "verify_archive.py"
    command = [sys.executable, "-B", "-X", "utf8", str(verifier), "--stage", "archive_2897_2914"]
    if not args.hashes_only:
        command.extend(["--replay", "--with-baseline"])
    subprocess.run(command, check=True)
