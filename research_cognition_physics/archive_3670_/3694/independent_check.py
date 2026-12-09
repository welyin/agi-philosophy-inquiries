"""Dual weighted Cauchy estimate for a difference of two redshift secants."""
import argparse
import json
import math
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def calculate():
    cfg = read(HERE/"inputs.json")
    p = read(HERE/cfg["dispersion_bounds"])
    event = read(HERE/cfg["source_and_pole"])
    bg = read(HERE/cfg["background"])["flat_FLRW"]
    examples = read(HERE/"../3691/independent_results.json")
    H0 = bg["H0_km_s_Mpc"]/bg["Mpc_km"]
    m = p["light_mass_MeV"]
    q0, q1 = p["momentum_bracket_MeV"]
    pmin, pmax = p["stability_momentum_window_MeV"]
    b0, b1 = p["bandwidth_MeV"]
    s = event["trial_s_MeV"]
    zlo, zhi = event["redshift_range"]
    E, L = cfg["early_redshift_interval"], cfg["late_redshift_interval"]
    assert pmin <= q0 and q1*(1+zhi) <= pmax and L[-1] <= zlo
    def h(z):
        return np.sqrt(bg["omega_m"]*(1+z)**3 + bg["omega_lambda"])
    def c(p):
        return p*(1-(p/b0)**2/24)
    mass = .5*m*m*(1/c(pmin-s)+2/c(s))/q0
    t = s/q0
    a = 1-((pmax+s)/b0)**2/30
    b = 1/(1-((pmax+s)/b0)**2/48)
    # Four actual endpoint signs; same positive k4 q0^2/(24 B^2) in all terms.
    e, l = E[1]-E[0], L[1]-L[0]
    lower = a*((1+L[1]-t)**3/l+(1+E[0]-t)**3/e)
    upper = b*((1+L[0]+t)**3/l+(1+E[1]+t)**3/e)
    assert lower > upper
    gap = (lower-upper)*(q0/b1)**2/72 - mass*(1/l+1/e)
    # Upper bound of squared dual norm with a monotone right sum.
    dual = 0.
    for start, end in (E, L):
        z = np.linspace(start, end, 1025)
        dual += np.dot(np.diff(z),h(z[1:]))/(end-start)**2
    variance = gap**2/dual
    z = np.linspace(0,zhi,4097)
    duration_max = np.dot(np.diff(z), 1/h(z[:-1]))
    time = p["arrival_window_s"]*(1+1e-12)
    excess = (variance-2*H0*time)/duration_max
    assert variance>0 and excess>0
    # Reconstruct the exact matched-path example from the previous audit.
    nodes, weights = np.polynomial.legendre.leggauss(64)
    z = zlo*(1+nodes)/2
    w = weights*zlo/2/h(z)
    q = examples["example_axis_q0_MeV"]
    B = examples["example_B_MeV"]
    v = np.cos(q*(1+z)/(2*B))
    mean = np.average(v,weights=w)
    vy2 = (1-mean)*(1+mean)
    t0 = w.sum()
    np.testing.assert_allclose(math.sqrt(vy2),examples["example_transverse_group_speed_over_c"],rtol=1e-10)
    assert np.all(v<1)
    matched_mean_excess = np.average((v-mean)**2,weights=w)
    sample = np.average((v**2+vy2)-1,weights=w)
    np.testing.assert_allclose(matched_mean_excess,sample,atol=1e-15,rtol=0)
    peak_squared_excess = vy2-math.sin(q/(2*B))**2
    peak = peak_squared_excess/(1+math.sqrt(1+peak_squared_excess))
    capped_shortfall = np.dot(w,2*np.sin(q*(1+z)/(4*B))**2)/H0
    assert capped_shortfall >= variance/(2*H0) and matched_mean_excess >= excess 
    return {"secant_min":gap, "dual_norm_squared_upper":dual,
            "H0_integrated_variance_min":variance,
            "capped_shortfall_min_lightseconds":variance/(2*H0),
            "mean_square_excess_min":excess, "peak_excess_min":excess/(1+math.sqrt(1+excess)),
            "capped_example_lightseconds":capped_shortfall,
            "timely_example_mean_squared_speed_excess":matched_mean_excess,
            "timely_example_max_speed_minus_one":peak,
            "timely_example_H0_chord_length":t0*math.hypot(mean,math.sqrt(vy2))}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    args = parser.parse_args()
    result = calculate()
    if args.check:
        frozen = read(HERE/"independent_results.json")
        assert result.keys() == frozen.keys()
        for key in frozen:
            np.testing.assert_allclose(result[key],frozen[key],atol=0,rtol=1e-10)
        print("3694 dual variance estimate and both group-speed examples verified")
    else:
        print(json.dumps(result,indent=2))
