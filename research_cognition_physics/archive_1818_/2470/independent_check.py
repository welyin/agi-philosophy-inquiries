"""Exact stationary moments of the same switching force through two different readers."""
import argparse
from fractions import Fraction as Fr
import hashlib
import json
import math
from pathlib import Path

HERE = Path(__file__).resolve().parent


def solve(matrix, right):
    """Gaussian elimination over rationals for the stationary moment equations."""
    n = len(right)
    rows = [list(a) + [b] for a, b in zip(matrix, right)]
    for col in range(n):
        pivot = next(i for i in range(col, n) if rows[i][col])
        rows[col], rows[pivot] = rows[pivot], rows[col]
        denom = rows[col][col]
        rows[col] = [a / denom for a in rows[col]]
        for i in range(n):
            if i != col:
                factor = rows[i][col]
                rows[i] = [x - factor*y for x, y in zip(rows[i], rows[col])]
    return [row[-1] for row in rows]


def displacement(Q, r):
    """u'=v, v'=-u-v/Q+s. r is the sign autocorrelation rate / omega0."""
    g = 1/Fr(Q)
    moment = {(0, 0, 0):Fr(1), (0, 0, 1):Fr(0)}
    for degree in range(1,5):
        for c in (0,1):
            mat = [[Fr(0) for _ in range(degree+1)] for _ in range(degree+1)]
            rhs = [Fr(0) for _ in mat]
            for b in range(degree+1):
                a = degree-b
                mat[b][b] = -b*g-c*r
                if a:
                    mat[b][b+1] = Fr(a)
                if b:
                    mat[b][b-1] = Fr(-b)
                    rhs[b] = -b*moment[a,b-1,1-c]
            for b, val in enumerate(solve(mat, rhs)):
                moment[degree-b,b,c] = val
    variance = moment[2,0,0]
    # Analytic second moment from the transfer of the Lorentzian force PSD.
    assert variance == (g+r)/(g*(1+g*r+r*r))
    return moment[4,0,0]/variance**2-3


def run():
    omega0_over_2pi_kHz = 166
    # First peak estimate; transfer to the half-occupancy point is conditional.
    gamma_over_2pi_kHz = 70
    r = Fr(4*gamma_over_2pi_kHz,3*omega0_over_2pi_kHz)
    tau_us = 1000/omega0_over_2pi_kHz
    x = 2*math.pi*float(r)
    rows = {str(Q):round(float(displacement(Q, r)),13) for Q in (5,100,1000,100000,200000)}
    assert rows["5"] < 0 < rows["100000"]
    variance = 1/(1+x)
    fourth = 3*variance/(3+x)
    projected = fourth/variance**2-3
    assert abs(projected + 6/(3+x)) < 1e-13
    return {
        "materials":"Cockins et al. PNAS 2010 Fig.2 and Methods; first-peak bare rate continued to the nearby calibrated midpoint.",
        "symmetric_charge_rate_over_2pi_kHz":round(float(r*omega0_over_2pi_kHz),6),
        "mechanical_frequency_kHz":omega0_over_2pi_kHz,
        "first_order_detector_time_us":round(tau_us,7),
        "kurtosis_excess_first_order":round(projected,10),
        "matched_two_independent_channels_first_order":round(projected/2,10),
        "matched_Gaussian_overdamped_mode":0.,
        "normalized_displacement_excess_by_assumed_loaded_Q":rows,
        "first_order_excess_when_independent_Gaussian_background_has_equal_variance":round(projected/4,10),
        "independent_source":"https://doi.org/10.1073/pnas.0912716107",
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    result = run()
    blob = (json.dumps(result, indent=2)+"\n").encode()
    path = HERE/"independent_results.json"
    if parser.parse_args().check:
        assert result == json.loads(path.read_text(encoding="utf8"))
    else:
        path.write_bytes(blob)
    print(hashlib.sha256(blob).hexdigest()[:12])
