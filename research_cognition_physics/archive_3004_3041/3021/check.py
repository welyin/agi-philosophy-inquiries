"""Mass-ratio feasibility and fixed-charge dilute thermal cross-check."""
import argparse
import itertools
import json
import math
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
LOW, HIGH = math.sqrt(3), 2.0


def ratio(p, pair):
    first = math.sqrt(max(0.0, 4 - p*p))
    values = {(2, 1): p, (3, 1): p*p - 1, (3, 2): p - 1/p,
              (1, 0): first, (2, 0): p*first, (3, 0): (p*p-1)*first}
    return values[pair]


def crossing(func, level):
    lo, hi = LOW, HIGH
    for _ in range(60):
        mid = (lo + hi) / 2
        if func(mid) < level:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2


def feasible(points, widths):
    lo, hi = LOW, HIGH
    for j, i in itertools.combinations(sorted(points), 2):
        lower = (points[i]-widths[i]) / (points[j]+widths[j])
        upper = (points[i]+widths[i]) / (points[j]-widths[j])
        sign = -1 if j == 0 else 1
        def curve(p):
            return sign * ratio(p, (i, j))
        a, b = sorted([sign * lower, sign * upper])
        if curve(HIGH) < a or curve(LOW) > b:
            return None
        lo = max(lo, crossing(curve, a))
        hi = min(hi, crossing(curve, b))
    return [lo, hi] if lo <= hi + 5e-15 else None


def minimum_width(points):
    lo, hi = 0.0, min(points.values()) * 0.9
    assert feasible(points, dict.fromkeys(points, hi)) is not None
    for _ in range(60):
        mid = (lo+hi)/2
        if feasible(points, dict.fromkeys(points, mid)) is None:
            lo = mid
        else:
            hi = mid
    ps = feasible(points, dict.fromkeys(points, hi+1e-11))
    p = sum(ps)/2
    if 0 in points and 3 in points and abs(hi-(points[3]-2*points[0])/3)<1e-12:
        # Equality M3=2 Ms on this branch forces x=pi/6 exactly.
        p = LOW
    factors = {0: 1, **{i: ratio(p, (i, 0)) for i in [1, 2, 3]}}
    witness = max((y-hi)/factors[i] for i, y in points.items())
    errors = {str(i): factors[i]*witness-y for i, y in points.items()}
    assert max(map(abs, errors.values())) <= hi + 1e-8
    return dict(width_meV=hi, p_on_closure=p, mass_meV=witness, errors_meV=errors)


def neutral_heat(sites, cfg, soliton, breather):
    temp = cfg["temperature_energy_meV"]
    speed = cfg["velocity_meV_per_site_wave_number"]
    nmax = int(cfg["wave_energy_cut_meV"]*sites/(2*math.pi*speed))
    vk = (2*math.pi*speed/sites)*np.arange(-nmax, nmax+1, dtype=float)
    def moments(m):
        energy = np.hypot(m, vk)
        w = np.exp(-energy/temp)
        return [float(w.sum()), float(w@energy), float(w@(energy**2))]
    z, u, u2 = moments(soliton)
    _, _, b2 = moments(breather)
    # Opposite topological charges occur in equal numbers of each sign.
    w = [1.0]
    for j in range(1, 250):
        w.append(w[-1]*(z/j)**2)
        if j > z and w[-1] < 1e-18*max(w):
            break
    assert j < 249
    probs = np.array(w)/sum(w)
    pairs = np.arange(len(w))
    mean = float(probs @ pairs)
    var = float(probs @ ((pairs-mean)**2))
    e = u/z
    charged_heat = (2*mean*(u2/z-e*e)+4*var*e*e)/temp**2
    return dict(sites=sites, single_sign_activity=z, mean_number_charged=2*mean,
                unrestricted_number_charged=2*z, charged_heat_over_kB=charged_heat,
                breather_heat_over_kB=b2/temp**2, ratio=charged_heat*temp**2/b2)


def compute(cfg):
    m1,m2,m3 = cfg["ESR_breathers_meV"]
    ms = cfg["neutron_soliton_meV"]
    esr = {1:m1, 2:m2, 3:m3}
    joint = {0:ms, **esr}
    p = m2/m1
    w = dict.fromkeys(esr, cfg["sensitivity_ESR_halfwidth_meV"])
    w[0] = cfg["instrument_resolution_meV"]
    both = minimum_width(joint)
    esr_result = minimum_width(esr)
    threshold = (m3-2*ms)/3
    assert p < LOW and math.isclose(threshold,both["width_meV"],abs_tol=1e-9)
    assert feasible(joint,w) is None
    thermal = cfg["thermal_model"]
    heat = [neutral_heat(n,thermal,ms,cfg["neutron_breather_meV"]) for n in thermal["sites"]]
    assert heat[0]["ratio"] < 1 < heat[-1]["ratio"]
    return dict(esr_first_two_ratio=p, formal_third_meV=m2*m2/m1-m1,
                formal_soliton_meV=m1/math.sqrt(4-p*p),
                soliton_from_resonance_approx_meV=math.sqrt(cfg["ESR_soliton_resonance_meV"]**2-
                        (cfg["field_T"]*cfg["g"]*cfg["mu_B_meV_T"])**2),
                esr_minimax=esr_result, joint_minimax=both, threshold_lower_bound_meV=threshold,
                mixed_window_gap_meV=m3-w[3]-2*(ms+w[0]), thermal=heat)


def verify(a,b):
    if isinstance(a,dict):
        assert a.keys()==b.keys()
        for k in a:
            verify(a[k],b[k])
    elif isinstance(a,list):
        assert len(a)==len(b)
        for x,y in zip(a,b):
            verify(x,y)
    else:
        np.testing.assert_allclose(a,b,rtol=2e-9,atol=1e-10)


if __name__=="__main__":
    flags=argparse.ArgumentParser()
    mode=flags.add_mutually_exclusive_group(required=True)
    mode.add_argument("--check",action="store_true")
    mode.add_argument("--write",action="store_true")
    args=flags.parse_args()
    values=compute(json.loads((HERE/"inputs.json").read_bytes()))
    path=HERE/"results.json"
    if args.write:
        with path.open("x", encoding="utf8") as file:
            file.write(json.dumps(values,indent=2,allow_nan=False)+"\n")
    else:
        verify(values,json.loads(path.read_bytes()))
        print("3021: mass ratios, feasibility, thermal charge projection verified")
