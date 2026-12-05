"""Independent stopping time on the physical three-panel spin instrument."""
import argparse
import json
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parent
OMEGA = np.sqrt(7)
D = np.diag(np.sqrt([16/3, 5/3]), 1)
D += D.T.copy()
Z = np.diag([-2., -1., 1.])
ANGULAR = np.array([.1, -.05, .01])
TARGET = np.array([1/3, 0, 2/3])


def averaged(rate, durations):
    state = np.array([1,0,0], dtype=complex)
    result = np.zeros(3)
    elapsed = 0.
    for ham, duration in zip([D,Z,D], durations):
        e, v = np.linalg.eigh(ham)
        amplitudes = v.T @ state
        decay = rate+1j*(e[:,None]-e)
        integral = rate*(-np.expm1(-decay*duration))/decay
        rho = np.outer(amplitudes, amplitudes.conj()) * integral
        result += np.exp(-rate*elapsed)*np.diag(v@rho@v.T).real
        state = v @ (np.exp(-1j*e*duration)*amplitudes)
        elapsed += duration
    assert np.max(abs(abs(state)**2-TARGET)) < 1e-8
    result += np.exp(-rate*elapsed)*abs(state)**2
    bound = (8/21)*(-np.expm1(-rate*np.pi/OMEGA))*28/(rate**2+28)
    assert result[1] >= bound-1e-14 and abs(result.sum()-1) < 1e-12
    return result, bound


def compact(x):
    return float(f"{float(x):.10g}")


def predictions():
    inputs = json.loads((ROOT/"inputs.json").read_text(encoding="utf8"))
    old = json.loads((ROOT/inputs["source"]).read_text(encoding="utf8"))
    times = old["pulse_times_Jt_over_hbar"]
    rows = []
    for rate in inputs["rates_over_exchange"]:
        probs, lower = averaged(rate, times)
        rows.append({"Gamma_over_g": rate, "W": compact(probs@ANGULAR),
                     "spin_one": compact(probs[1]), "first_segment_lower_bound": compact(lower)})
    lo, hi = 2., 3.
    for _ in range(46):
        mid = (lo+hi)/2
        if averaged(mid, times)[0] @ ANGULAR < .04:
            lo = mid
        else:
            hi = mid
    r = (lo+hi)/2
    p = averaged(r, times)[0]
    assert abs(p@ANGULAR-.04) < 1e-12
    life = inputs["optical_lifetime_ns_for_scale"]
    threshold = [compact(sum(times)/(life*(-np.log(f))*2*np.pi))
                 for f in inputs["required_late_sample_fraction"]]
    return {"round":2358, "time_in_inverse_exchange_rates":compact(sum(times)), "unconditioned":rows,
            "one_wrong_channel_with_target_angular_law":{"Gamma_over_g":compact(r),
                "sectors":[compact(x) for x in p],"trace_distance_on_scalar_probe":compact(abs(p-TARGET).sum()/2),
                "late_fraction":compact(np.exp(-r*sum(times)))},
            "minimum_exchange_g_over_2pi_GHz_for_late_fractions":threshold}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    dest = ROOT / "results.json"
    raw = (json.dumps(predictions(), indent=2)+"\n").encode()
    if parser.parse_args().check:
        if raw != dest.read_bytes():
            raise SystemExit("2358 mismatch")
    else:
        with dest.open("xb") as f:
            f.write(raw)
    print("2358 stochastic emission and same-probe holdout verified")
