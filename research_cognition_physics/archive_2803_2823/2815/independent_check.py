"""Enclose both ADM masses using cumulative shell mass as quadrature variable."""
import json
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
KAPPA = 1/18000
B = 1/16
R_NEAR, R_FAR = 1/8, 1/4
N = 32768


def shell_radius(fraction):
    # Invert logit(F)=(2x-1)/(x(1-x)) with x=2r/b-1.
    interior = fraction[1:-1]
    logit = np.log(interior)-np.log1p(-interior)
    x = .5 + .5*logit/(2 + np.hypot(2, logit))
    return B*(1 + np.r_[0, x, 1])/2


def adm_bounds(length_scale, energy):
    f = np.linspace(0, 1, N+1)
    r = shell_radius(f)
    # Each bound holds even if F/r is nonmonotone in an endpoint layer.
    q_lo, q_hi = f[:-1]/r[1:], f[1:]/r[:-1]
    coeff = KAPPA/(4*np.pi*length_scale)

    def solve(q):
        lo, hi = .99*energy, energy
        for _ in range(56):
            m = (lo+hi)/2
            value = m*np.mean(1/np.sqrt(1-coeff*m*q))
            if value < energy:
                lo = m
            else:
                hi = m
        return (lo+hi)/2

    # Midpoint bisection & roundoff margins below the certified enclosure width.
    return solve(q_hi)-1e-12, solve(q_lo)+1e-12


def exterior(length_scale, mass):
    mu = KAPPA*mass/(8*np.pi*length_scale)
    close = 1-2*mu/R_NEAR
    far = 1-2*mu/R_FAR
    return {
        "mu": mu,
        "far_over_near_lapse_minus_one": np.expm1((np.log(far)-np.log(close))/2),
        "outgoing_photon_frequency_ratio_minus_one": np.expm1((np.log(close)-np.log(far))/2),
        "radial_tidal_magnitude_scaled": 2*mu/R_FAR**3,
        "bound_pt_over_rho": mu/(2*(B/2-2*mu)),
        # Exact Schwarzschild outgoing radial coordinate flight, not a flat proxy.
        "null_near_to_far_scaled_time": R_FAR-R_NEAR+2*mu*np.log((R_FAR-2*mu)/(R_NEAR-2*mu))
    }


def main():
    rows = []
    for length_scale in (512, 4096):
        splits = []
        for flag in (0, 1):
            proper = 100+.8*(1+flag)
            lo, hi = adm_bounds(length_scale, proper)
            x, y = exterior(length_scale, lo), exterior(length_scale, hi)
            assert 0 < hi-lo < 1e-6 and hi < proper
            assert y["bound_pt_over_rho"] < .00001
            assert x["null_near_to_far_scaled_time"] > R_FAR-R_NEAR
            assert y["far_over_near_lapse_minus_one"] > x["outgoing_photon_frequency_ratio_minus_one"]
            rows.append({"L": length_scale, "flag": flag, "proper": proper,
                         "ADM_enclosure": [lo, hi], "at_lower_mass": x, "at_upper_mass": y})
            splits.append((x,y))
        for name in ("far_over_near_lapse_minus_one","radial_tidal_magnitude_scaled"):
            assert splits[1][0][name] > splits[0][1][name]
    result = {"subintervals": N, "radius_from_inverse_cumulative_shell": True, "branches": rows}
    (HERE/"independent_results.json").write_text(json.dumps(result, indent=2)+"\n", encoding="utf-8")
    for row in rows:
        print(row["L"], row["flag"], row["ADM_enclosure"], row["at_lower_mass"]["radial_tidal_magnitude_scaled"])


if __name__ == "__main__":
    main()
