"""Finite causal experiment with a late port choice and exact rational light-cone arithmetic."""
import json
import sys
from fractions import Fraction as F
from pathlib import Path


HERE = Path(__file__).resolve().parent


def boost(event, axis, k):
    # In null components a boost scales the pair reciprocally.
    ct, x = event[0], event[axis]
    plus, minus = (ct + x) / k, (ct - x) * k
    result = list(event)
    result[0], result[axis] = (plus + minus) / 2, (plus - minus) / 2
    return tuple(result)


def interval(event):
    return event[0]**2 - sum(x*x for x in event[1:])


def transform(event):
    return boost(boost(event, 1, F(3, 2)), 2, F(5, 4))


def run():
    # Length units ct,x,y,z. At rest a local wait lasts 2/c after the late invitation.
    start = tuple(map(F, (0, 0, 0, 0)))
    invitation = tuple(map(F, (5, 3, 4, 0)))
    commit = tuple(map(F, (7, 3, 4, 0)))
    endpoints = [tuple(map(F, e)) for e in ((12, 0, 0, 0), (12, 6, 8, 0))]
    differences = [(start, invitation), (invitation, commit)] + [(commit, e) for e in endpoints]
    for left, right in differences:
        before = tuple(b-a for a,b in zip(left,right))
        after = tuple(b-a for a,b in zip(transform(left), transform(right)))
        assert interval(before) == interval(after) >= 0
        assert after[0] > 0
        assert boost(boost(transform(right), 2, F(4, 5)), 1, F(2, 3)) == right
    dwell_ct = transform(commit)[0] - transform(invitation)[0]
    assert dwell_ct != 2
    # A controller hardwired to use the base-frame time difference 2 fails the clock contract.
    # Pre-shared entanglement permits no outside-cone signalling (the analytic argument is in the proof).
    outside = tuple(map(F, (4, 1, 4, 0)))
    assert interval(outside) < 0 and interval(transform(outside)) < 0
    return {"two_transported_branches": [list(map(str, transform(e))) for e in endpoints],
            "required_coordinate_dwell_ct": str(dwell_ct),
            "coordinate_wait_error_ct": str(dwell_ct-2),
            "unreachable_square_interval": str(interval(outside))}


if __name__ == "__main__":
    data = run()
    file = HERE / "independent_results.json"
    if "--write" in sys.argv:
        file.write_text(json.dumps(data, indent=2) + "\n", encoding="utf8")
    else:
        assert json.loads(file.read_text(encoding="utf8")) == data
    print("2780 exact two-boost branch, costed dwell and inverse checks passed")
