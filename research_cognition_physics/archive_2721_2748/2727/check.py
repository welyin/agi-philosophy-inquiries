"""A common-rate native link, endpoint clock sampling, and late-choice Bell verification."""
import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
SPEC = json.loads((HERE / "inputs.json").read_text(encoding="utf8"))
BELL = np.array([1, 0, 0, 1], dtype=complex) / math.sqrt(2)


def delivered_bell_score(action, replace=False):
    # Sender and destination each have two rails. Sum over the passive reference last.
    psi = np.zeros((4, 2), dtype=complex)
    psi[:2] = BELL.reshape(2, 2)
    c, s = math.cos(action), -1j*math.sin(action)
    for i, j in ((0, 3), (1, 2)):
        left, right = psi[i].copy(), psi[j].copy()
        psi[i], psi[j] = c*left+s*right, s*left+c*right
    # Receiving encoding is physically reversed by the crossed link.
    received = psi[[3, 2], :].ravel()
    if replace:
        return 0.25  # A local ready output is issued. The original can remain in memory.
    vacancy = np.vdot(psi[:2],psi[:2]).real
    score = abs(np.vdot(BELL, received))**2 + vacancy/4
    assert np.isclose(score, 0.25+0.75*math.sin(action)**2)
    return float(score)


def wall_time_for_phase(s, rates, phase_fractions):
    assert abs(sum(phase_fractions)-1) < 1e-14
    durations = np.array(phase_fractions)*s/(2*np.array(rates))
    assert np.isclose(np.dot(rates, durations), s/2)
    return round(float(durations.sum()), 8)


def sample_joint(samples, per_quadrature, offset, rate_bounds):
    rng = np.random.default_rng(SPEC["seed"]+offset)
    phases = np.asarray(SPEC["phases"])
    late = rng.integers(0, 2, size=samples)
    real_phase = phases[late]
    counts_cos = rng.binomial(per_quadrature, (1+np.cos(real_phase))/2)
    counts_sin = rng.binomial(per_quadrature, (1+np.sin(real_phase))/2)
    phi = np.arctan2(2*counts_sin-per_quadrature, 2*counts_cos-per_quadrature)
    center = sum(SPEC["window"])/2
    est = phi+math.tau*np.rint((center-phi)/math.tau)
    narrow = est <= SPEC["z"]
    wide = est <= SPEC["z"]+2*SPEC["u"]
    passed = rng.random(samples) < np.asarray(rate_bounds)[late]
    score = (passed & narrow).astype(float) - wide.astype(float)/4
    return {"individual_pairs_per_run":2*per_quadrature, "cargo_runs":samples,
            "early_clock_fraction":round(float(narrow.mean()), 8),
            "overall_bell_fraction":round(float(passed.mean()), 8),
            "joint_score":round(float(np.mean(score)),8)}


def evaluate():
    u, delta, z = (SPEC[k] for k in ("u", "delta", "z"))
    nclock = math.ceil(4*math.log(4/delta)/math.sin(u)**2)
    lo, hi = SPEC["window"]
    assert (hi-lo)/2+u < math.pi
    e, l = SPEC["phases"]
    assert lo<=e<z-u and z+3*u<l<=hi
    legal = [delivered_bell_score(0,True), delivered_bell_score(math.pi/2)]
    missing = [delivered_bell_score(math.pi/2), delivered_bell_score(math.pi/2,True)]
    assert np.allclose(legal,missing[::-1])
    assert np.isclose(sum(legal)/2, 5/8)
    cut_cost_ratio = SPEC["max_parallel_edges_per_cut"]/2
    d = SPEC["distance"]
    bound = min(1, (2*cut_cost_ratio*(z+u))**d / math.factorial(d))
    joint_upper = 0.75*(bound+delta)
    samples = SPEC["independent_cargo_trials"]
    margin = math.sqrt(math.log(1/SPEC["alpha"])/(2*samples))
    legal_sample = sample_joint(samples,nclock,0,legal)
    hidden_sample = sample_joint(samples,nclock,1,missing)
    assert legal_sample["joint_score"] < joint_upper+margin < hidden_sample["joint_score"]
    assert (missing[0]-0.25)/2-delta > joint_upper+margin
    assert np.allclose(np.exp(1j*e),np.exp(1j*(e+math.tau)))
    return {"round":2727,"registered_cut_bound":round(joint_upper,8),
            "finite_cargo_sample_margin":round(margin,8),
            "common_exact_bell_marginal":0.625, "common_exact_early_schedule_marginal":0.5,
            "ideal_legal_joint_score":round((legal[0]-0.25)/2,8),
            "ideal_omitted_link_joint_score":round((missing[0]-0.25)/2,8),
            "omitted_link_minimum_score_with_bad_clock_calls":round(3/8-delta,8),
            "omitted_link_rate_multiplier_for_early_transfer":round(math.pi/e,8),
            "samples":{"legal":legal_sample,"omitted_link":hidden_sample},
            "same_exchange_phase_late_duration":{"constant":wall_time_for_phase(l,[1],[1]),
                "common_drift":wall_time_for_phase(l,[0.5,1.5],[0.4,0.6])}}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    args = parser.parse_args()
    raw = (json.dumps(evaluate(),ensure_ascii=False,indent=2)+"\n").encode()
    path = HERE/"results.json"
    if args.check:
        assert path.read_bytes()==raw
    else:
        path.write_bytes(raw)
    print("2727 verified",hashlib.sha256(raw).hexdigest()[:12])


if __name__ == "__main__":
    main()
