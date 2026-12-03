"""Replay the original thermal transaction with two material binary readers."""
import argparse
import hashlib
import importlib.util
import json
import math
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent


def load_source(data):
    path = HERE/data["prior_program"]
    if hashlib.sha256(path.read_bytes()).hexdigest() != data["prior_sha256"]:
        raise ValueError("Frozen source changed")
    spec = importlib.util.spec_from_file_location("archived_thermal_delivery", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def vectors(error, d_n, d_j):
    def probabilities(d):
        if not 0 <= d <= 2*error or not 0 <= error <= 0.5:
            raise ValueError("Inconsistent binary calibration")
        return np.array([1-error-d/2, d/2, d/2, error-d/2])
    return np.sqrt(np.vstack((probabilities(d_n), probabilities(d_j)[::-1])))


def verify_paid_shells(source, data, pointers, u, gamma, c, s):
    angle = math.asin(np.clip((1-2*u)*s/(2*c*gamma*math.sqrt(u*(1-u))), -1, 1))
    phase = np.exp(-1j*angle)
    measurement = np.array([[math.sqrt(1-u), -phase*math.sqrt(u)],
                            [math.sqrt(u), phase*math.sqrt(1-u)]])
    probabilities = np.zeros((2, 3))
    aggregate = 0.
    feedback_phase = {}
    weights = source.H.gibbs(source.H.ACTIVE-1, source.H.RATIO)
    for h, weight in enumerate(weights):
        orientation, transaction = source.histories(h, data["stock"])
        rows = measurement if orientation > 0 else measurement.conj() @ np.diag([1., -1.])
        np.testing.assert_allclose(rows @ rows.conj().T, np.eye(2), atol=1e-12)
        # Indices are output shell, input logical branch, and two-reader record.
        joint = np.einsum("yt,tr,tk->yrk", rows, transaction, pointers)
        rates = np.sum(abs(joint)**2, axis=2)
        np.testing.assert_allclose(rates, [[1-u, 1-u], [u, u]], atol=1e-12)
        cross = np.sum(joint[:, 0, :]*joint[:, 1, :].conj(), axis=1)
        for final_flag, value in enumerate(cross):
            if abs(value) > 1e-10:
                feedback_phase.setdefault(final_flag, value/abs(value))
                assert abs(feedback_phase[final_flag]-value/abs(value)) < 1e-8
        probabilities[:, 1] += float(weight)*rates[0]
        probabilities[:, 0 if orientation > 0 else 2] += float(weight)*rates[1]
        aggregate += float(weight)*(1+sum(abs(cross)))/2
    np.testing.assert_allclose(probabilities, np.tile([125/504,315/504,64/504], (2,1)), atol=1e-10)
    return float(aggregate)


def calculate(data):
    source = load_source(data)
    _, columns = source.histories(0, data["stock"])
    c, s = abs(columns[:, 0])
    u = s*s/2
    threshold = c/math.sqrt(1+c*c)
    e = data["local_error_on_each_true_intermediate_branch"]
    critical = (4*e*(1-e)-threshold**2)/(2*(1-threshold))
    rows = []
    disagreements = sorted(data["symmetric_disagreements"]+[critical])
    for d in disagreements:
        ptr = vectors(e, d, d)
        overlap = float(ptr[0] @ ptr[1])
        assert abs(overlap-(d+2*math.sqrt((1-e-d/2)*max(e-d/2, 0)))) < 1e-12
        # No omitted observer or apparatus label in the extremizer.
        feasible = overlap >= threshold-1e-12
        recovered = None
        if feasible:
            recovered = verify_paid_shells(source, data, ptr, u, overlap, c, s)
            loss = s*s*(1-overlap**2)
            terms = [u*(u-(1-u)*loss), (1-u)*((1-u)-u*loss)]
            assert min(terms) >= -1e-14  # The first term vanishes at the exact boundary.
            predicted = (1+sum(math.sqrt(max(0., term)) for term in terms))/2
            assert abs(predicted-recovered) < 1e-10
        rows.append(dict(disagreement=round(d, 10), maximum_overlap=round(overlap, 10),
                         old_heat_law_possible=bool(feasible),
                         joint_Bell_ceiling=round(recovered, 10) if feasible else None))
    assert all(row["old_heat_law_possible"] == (row["disagreement"] <= round(critical, 10))
               for row in rows)
    asymmetric = vectors(e, 0.02, 0.16)
    unrestricted = (1+math.sqrt(c*c+s*s*(4*e*(1-e))**2))/2
    return dict(round=2307, active_shells=source.H.ACTIVE, alphabet_per_reader=2,
                old_per_shell_rate=round(u, 10), threshold_overlap=round(threshold, 10),
                critical_disagreement=round(critical, 10), calibrated_local_accuracy=1-e,
                fresh_independent_disagreement=round(2*e*(1-e), 10),
                independent_Bell_without_preserving_old_heat=round(unrestricted, 10),
                unequal_disagreement_example=dict(d_n=0.02, d_j=0.16,
                    maximum_overlap=round(float(asymmetric[0]@asymmetric[1]),10)),
                results=rows, base_active_fraction_before_readers=0.0127127838,
                material_implementation_observed=False)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--check", action="store_true")
    args = cli.parse_args()
    payload = (json.dumps(calculate(json.loads((HERE/"inputs.json").read_bytes())),
                          indent=2, allow_nan=False)+"\n").encode()
    target = HERE / "results.json"
    if args.check:
        if target.read_bytes() != payload:
            raise SystemExit("2307 result mismatch")
    else:
        with target.open("xb") as handle:
            handle.write(payload)
    print("2307", hashlib.sha256(payload).hexdigest()[:12])
