"""Compute flux response with reversible mixing and with an individually stored sign."""
from pathlib import Path
import argparse
import json
import math
import numpy as np

HERE = Path(__file__).resolve().parent
FLUX_QUANTUM = 6.62607015e-34 / (2*1.602176634e-19)
KB = 1.380649e-23


def sign_statistics(s, beta, bias, points):
    # Midpoints avoid counting half the x=0 cell differently in the two signs.
    x = 16*((np.arange(points) + 0.5)/points - 0.5)
    u = s*(0.5*(x-bias)**2 + beta*np.cos(x))
    weights = np.exp(-u+u.min())
    weights /= weights.sum()
    pos = x > 0
    pplus = weights[pos].sum()
    mean = np.dot(weights, x)
    mean_positive = np.dot(weights[pos]/pplus, x[pos])
    var = np.dot(weights, (x-mean)**2)
    var_positive = np.dot(weights[pos]/pplus, (x[pos]-mean_positive)**2)
    return mean, mean_positive, var, var_positive, pplus


def solve(points):
    inductance, critical_current, temp = 23e-12, 27e-6, 2.0
    b_period = 37.5  # microtesla
    s = (FLUX_QUANTUM/(2*np.pi))**2/(inductance*KB*temp)
    beta = 2*np.pi*inductance*critical_current/FLUX_QUANTUM
    _, mean_positive, var, var_positive, half = sign_statistics(s, beta, 0, points)
    assert abs(half-.5) < 1e-12
    assert abs(var - var_positive - mean_positive**2) < 1e-12
    delta = 1e-7
    left = sign_statistics(s, beta, -delta, points)
    right = sign_statistics(s, beta, delta, points)
    for i, predicted in [(0, s*var), (1, s*var_positive)]:
        assert abs((right[i]-left[i])/(2*delta) - predicted) < 1e-5
    lo, hi = 0., 0.1
    for _ in range(44):
        mid = (lo+hi)/2
        if sign_statistics(s, beta, mid, points)[-1] < .9:
            lo = mid
        else:
            hi = mid
    b90 = (lo+hi)/2 * b_period/(2*np.pi)
    # Energy barrier at zero bias, using the stable positive stationary point.
    lo, hi = 0.01, np.pi
    for _ in range(60):
        x = (lo+hi)/2
        if beta*math.sin(x) > x:
            lo = x
        else:
            hi = x
    x = (lo+hi)/2
    barrier = s*(beta*(1-math.cos(x))-0.5*x*x)
    return {"input_temperature_K":temp,"L_pH":23,"Ic_microamp_at_2K":27,
            "period_microtesla":b_period,"barrier_over_kBT":round(barrier,7),
            "rms_flux_zero_bias_over_phi0":round(math.sqrt(var)/(2*np.pi),7),
            "mean_positive_flux_over_phi0":round(mean_positive/(2*np.pi),7),
            "total_flux_susceptibility_ergodic":round(s*var,7),
            "total_flux_susceptibility_fixed_sign":round(s*var_positive,7),
            "field_for_90pct_positive_nT":round(1000*b90,7)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    data = solve(8192)
    assert data == solve(16384)
    if args.check:
        assert data == json.loads((HERE/"independent_results.json").read_bytes())
        print("3166 finite-temperature flux signs and response verified")
    else:
        print(json.dumps(data, indent=2))
