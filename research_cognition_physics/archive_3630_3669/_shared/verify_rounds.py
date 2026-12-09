"""Run all archived scientific checks, retaining the former stage command line."""
import argparse
from pathlib import Path
import subprocess
import sys

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--with-baseline", action="store_true")
    args = parser.parse_args()
    project = Path(__file__).resolve().parents[2]
    verifier = project / "_migration" / "split_2897_3669" / "verify_archive.py"
    command = [sys.executable, "-B", "-X", "utf8", str(verifier), "--replay"]
    if args.with_baseline:
        command.append("--with-baseline")
    subprocess.run(command, check=True)
