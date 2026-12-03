"""Trusted polarimeter holdout for the controlled Cs spin-wave readout."""
import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent


def calculate():
    p = json.loads((HERE / "inputs.json").read_text(encoding="utf8"))
    x = np.array([[0, 1], [1, 0]])
    y = np.array([[0, -1j], [1j, 0]])
    z = np.diag([1, -1])
    unit = np.eye(4)
    def analyzer(angle):
        a = math.radians(2 * angle)
        return math.cos(a)*z + math.sin(a)*x
    a, ap, b, bp = map(analyzer, p["analyzer_degrees"])
    bell = np.kron(a, b+bp) + np.kron(ap, b-bp)
    aligned = (unit + np.kron(y, y))/2
    assert np.allclose(bell, math.sqrt(2)*(np.kron(z, z)-np.kron(x, x)))
    target = np.array([1, 0, 0, -1])/math.sqrt(2)
    zero = np.array([1, 0, 0, 1])/math.sqrt(2)
    norm = 2*math.sqrt(2)
    assert np.linalg.eigvalsh(aligned-bell/norm).min() > -1e-12
    central = p["long_delay_chsh"]
    rows = []
    for n in range(3):
        s = central - n*p["quoted_chsh_error"]
        f = s/norm
        rho = f*np.outer(target, target) + (1-f)*np.outer(zero, zero)
        assert np.isclose(np.trace(rho @ bell), s)
        assert np.isclose(np.trace(rho @ aligned), f)
        rows.append({"printed_errors_subtracted": n, "S": round(s, 10),
                     "accepted_matching_Y_lower": round(f, 10),
                     "accepted_Y_product_lower": round(2*f-1, 10),
                     "matching_events_per_10000_first_clicks_if_efficiency_transfers":
                         round(f*p["conditional_detect_field2_long"]*p["illustrative_first_clicks"], 10)})
    epsilon = p["illustrative_contamination"]
    return {"round": p["round"], "long_delay_us": p["long_delay_us"],
            "bell_eigenvalues": np.linalg.eigvalsh(bell).round(10).tolist(),
            "long_over_short_conditional_detection": round(p["conditional_detect_field2_long"] /
                                                          p["conditional_detect_field2_short"], 10),
            "conditional_holdout": rows,
            "common_5pct_arbitrary_contamination_matching_Y_subset_lower":
                round((central-4*epsilon)/norm, 10),
            "maximum_contamination_for_positive_Y_product_central":
                round((central-math.sqrt(2))/4, 10)}


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--check", action="store_true")
    args = cli.parse_args()
    payload = (json.dumps(calculate(), indent=2, allow_nan=False) + "\n").encode()
    dest = HERE / "results.json"
    if args.check:
        if dest.read_bytes() != payload:
            raise SystemExit("2360 result mismatch")
    else:
        with dest.open("xb") as handle:
            handle.write(payload)
    print("2360", hashlib.sha256(payload).hexdigest()[:12])
