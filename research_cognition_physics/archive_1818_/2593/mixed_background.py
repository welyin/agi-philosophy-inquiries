"""Certify a calibration from ensemble-averaged A data without identifying the seed mixture."""
import argparse
import itertools
import json
from pathlib import Path

import check as apparatus

HERE = Path(__file__).resolve().parent
DEN = 100_000_000
DEADLINES = (12, 20, 32, 48)


def tables():
    rows, returns = [], []
    for bits in itertools.product((0, 1), repeat=5):
        unitary = apparatus.step_matrix(apparatus.matrix4(bits))
        rows.append([apparatus.SCALE**2] + apparatus.sample(unitary, 0, 0, False))
        _, bins = apparatus.echo(bits)
        returns.append([sum(bins[:k]) for k in DEADLINES])
    return rows, returns


def design(rows, returns):
    import numpy as np
    mat = np.array([[v / apparatus.SCALE**2 for v in row] for row in rows])
    target = np.array([[v / apparatus.SCALE**4 for v in row] for row in returns])
    weights = np.linalg.lstsq(mat, target, rcond=1e-11)[0]
    return [[int(round(DEN * float(v))) for v in column] for column in weights.T]


def certificate(rows, returns, weights):
    reports = {}
    if len(weights) != len(DEADLINES):
        raise ValueError("Wrong number of deadlines.")
    for j, (k, ws) in enumerate(zip(DEADLINES, weights)):
        if len(ws) != len(rows[0]) or not all(isinstance(x, int) for x in ws):
            raise ValueError("Expected an integer affine certificate.")
        deviations = [abs(sum(x*w for x,w in zip(row, ws))*apparatus.SCALE**2-DEN*res[j])
                      for row, res in zip(rows, returns)]
        largest = max(deviations)
        assert largest * 10_000_000 < DEN * apparatus.SCALE**4
        norm = sum(abs(w) for w in ws[1:])
        assert norm < 5 * DEN
        reports[str(k)] = {"worst_abs_residual":round(largest/(DEN*apparatus.SCALE**4), 11),
                           "sum_absolute_data_coefficients":norm / DEN, "integer_weights":ws}
    return reports


if __name__ == "__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args=parser.parse_args()
    path=HERE / "mixed_background.json"
    rows, returns = tables()
    if args.check:
        stored=json.loads(path.read_text(encoding="utf-8"))
        weights=[stored["deadlines"][str(k)]["integer_weights"] for k in DEADLINES]
    else:
        weights=design(rows, returns)
    data={"denominator":DEN,"deadlines":certificate(rows,returns,weights)}
    if args.check:
        if stored != data:
            raise SystemExit("2593 mixed-background certificate changed")
    else:
        path.write_text(json.dumps(data,indent=2)+"\n",encoding="utf-8")
    print("2593 certified from 32 integer inequalities per deadline",
          [data["deadlines"][str(k)]["sum_absolute_data_coefficients"] for k in DEADLINES])
