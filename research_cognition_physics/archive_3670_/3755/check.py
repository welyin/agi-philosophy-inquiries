"""Equilibrium spring and force spectrum of a finite gauge-coupled charge bridge."""

import argparse
import cmath
import itertools
import json
import math
from pathlib import Path

HERE = Path(__file__).resolve().parent


def read(path):
    return json.loads((HERE / path).read_text(encoding="utf-8-sig"))


def dot(a, b):
    return sum(x*y for x, y in zip(a, b))


def cross(a, b):
    x, y, z = a
    u, v, w = b
    return (y*w-z*v, z*u-x*w, x*v-y*u)


def unit(a):
    norm = math.sqrt(dot(a, a))
    return [v/norm for v in a]


def spectrum(dev, z, loop):
    n = dev["cells_per_axis"]
    f0 = dev["f0_Hz"] * 1e-9
    grouped = {}
    transverse = 0.
    modes = 0
    for m in itertools.product(range(n), repeat=3):
        if not any(m):
            continue
        k = [2*math.pi*i/n for i in m]
        d = [2*math.sin(x/2) for x in k]
        axis = unit(d)
        seed = (1,0,0) if abs(axis[0]) < 0.8 else (0,1,0)
        e1 = unit(cross(axis, seed))
        e2 = cross(axis, e1)
        c1, c2 = cross(d, e1), cross(d, e2)
        diagonal = [1 + dev["lambda"]*v*v for v in d]
        def bilinear(a, b):
            return sum(w*x*y for w, x, y in zip(diagonal, a, b))
        a, b, c = bilinear(c1,c1), bilinear(c1,c2), bilinear(c2,c2)
        mid, split = (a+c)/2, math.hypot((a-c)/2, b)
        yz = 1j*loop*cmath.exp(0.5j*(k[1]+k[2]))
        v = (cmath.exp(0.5j*k[0]), -yz*d[2], yz*d[1])
        s, t = dot(e1, v), dot(e2, v)
        total = abs(s)**2 + abs(t)**2
        projection = ((a-c)*(abs(s)**2-abs(t)**2)/2 + 2*b*(s.conjugate()*t).real)
        weights = [(mid, total)]
        if split > 1e-11:
            plus = (total + projection/split)/2
            weights = [(mid + split, plus), (mid - split, total - plus)]
        for value, weight in weights:
            assert weight > -1e-12
            ratio = math.sqrt(value)
            nu = round(f0*ratio, 11)
            grouped[nu] = grouped.get(nu, 0) + z*max(0.,weight)/(2*n**3*ratio)
        transverse += total/n**3
        modes += 2
    assert modes == 430
    # One link minus longitudinal and spatially constant parts; closed face has
    # squared length 4 and is orthogonal to the link, to gradients and to constants.
    bare = 1 - ((n**3-1)/(3*n**3) + 1/n**3)
    assert math.isclose(transverse, bare + 4*loop**2)
    return sorted(grouped.items()), transverse


def thermal(dev, d, modes, temperature):
    h, kb, ell = dev["Planck_Js"], dev["Boltzmann_J_per_K"], dev["length_unit_m"]
    beta = h*1e9/(kb*temperature)
    gap = d["total_pinned_gap_Hz"]*1e-9
    cutoff = d["force_noise_band_GHz"]
    A = sum(nu*u for nu, u in modes)
    B = sum(nu**2*u/math.tanh(beta*nu/2) for nu, u in modes)
    m2 = gap**2 + 2*gap*A*math.tanh(beta*gap/2) + A**2 + B
    m1 = A + gap*math.tanh(beta*gap/2)
    pieces = [(nu, u/(-math.expm1(-beta*nu))) for nu, u in modes]
    def correlation(tau):
        logphi = -sum(v*math.expm1(-tau*nu)*math.expm1(-(beta-tau)*nu)
                      for nu, v in pieces)
        charge = (math.exp(-tau*gap)+math.exp(-(beta-tau)*gap))/(1+math.exp(-beta*gap))
        return math.exp(logphi)*charge
    count = 1024
    integral = beta*(1 + sum(correlation(i*beta/count) for i in range(1,count)))/count
    error = beta**3*m2/(12*count**2)
    assert 0 < integral <= beta + error
    force_rms, stiffness = [], []
    for slope in d["g_Hz_per_dimensionless_x"]:
        force_rms.append(h*slope/ell*1e18)
        stiffness.append(h*slope**2/ell**2 * 1e-9 * 1e12 * integral)
    return {
        "T_K": temperature, "beta_per_GHz": beta, "upper_island_probability": 1/(1+math.exp(beta*gap)),
        "midpoint_Wilson_correlator_with_charge": correlation(beta/2),
        "spectral_second_moment_GHz2": m2, "fraction_of_FORCE_VARIANCE_above_band_at_most": m2/cutoff**2,
        "signed_first_moment_GHz": m1,
        "inband_normalized_signed_centroid_GHz": [max(0.,m1-m2/cutoff),m1/(1-m2/cutoff**2)],
        "susceptibility_per_GHz": integral, "absolute_quadrature_error_per_GHz_at_most": error,
        "susceptibility_from_out_of_band_per_GHz_at_most": 2*m2/cutoff**3,
        "added_force_RMS_aN": force_rms, "spring_softening_magnitude_pN_per_m": stiffness
    }


def calculate(d):
    dev = read(d["network"])
    pinned, clamp = read(d["pinned_charge"]), read(d["clamp"])
    assert d["z"] in pinned["z_examples"] and d["z"] == clamp["z0"]
    rows = []
    for loop in d["cycle_windings_yz"]:
        modes, norm = spectrum(dev, d["z"], loop)
        thermal_rows = [thermal(dev, d, modes, T) for T in dev["temperatures_K"]]
        rows.append({"oriented_yz_loops": loop, "transverse_path_norm_squared": norm,
                     "sum_Wilson_displacement_squared": sum(u for _, u in modes),
                     "single_hop_mean_transverse_energy_over_h_GHz": sum(v*u for v,u in modes),
                     "thermal": thermal_rows})
    band_intervals = []
    # Normalize to the same measured cold in-band variance. The true variance
    # lies between this reading and this reading divided by (1 - omitted fraction).
    for row in rows:
        cold, hot = row["thermal"]
        loss_bound = cold["fraction_of_FORCE_VARIANCE_above_band_at_most"]
        row_intervals = []
        for value in hot["spring_softening_magnitude_pN_per_m"]:
            qerr = value * hot["absolute_quadrature_error_per_GHz_at_most"]/hot["susceptibility_per_GHz"]
            eps = d["elastic_sensitivity_design_pN_per_m"]
            row_intervals.append([value-qerr-eps,(value+qerr)/(1-loss_bound)+eps])
        band_intervals.append(row_intervals)
    assert band_intervals[0][0][0] < band_intervals[1][0][1]
    assert band_intervals[0][1][0] > band_intervals[1][1][1]
    assert rows[0]["thermal"][0]["inband_normalized_signed_centroid_GHz"][1] < rows[1]["thermal"][0]["inband_normalized_signed_centroid_GHz"][0]
    return {"mode_count": 430, "cold_reference_equivalent_g_Hz": d["g_Hz_per_dimensionless_x"],
            "rows": rows, "hot_spring_intervals_path_by_g_for_same_cold_inband_variance_pN_per_m": band_intervals}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    def rounded(x):
        if isinstance(x, dict):
            return {k: rounded(v) for k,v in x.items()}
        if isinstance(x, list):
            return [rounded(v) for v in x]
        return float(format(x, ".10g")) if isinstance(x, float) else x
    out = rounded(calculate(read("inputs.json")))
    path = HERE / "results.json"
    if args.check:
        if json.loads(path.read_text(encoding="utf-8")) != out:
            raise SystemExit("saved result differs")
        print("3755: both thermal force susceptibilities, path norms and tail bounds verified")
    else:
        path.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
