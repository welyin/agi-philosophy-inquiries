"""Finite periodic scalar vacuum, partial trace, and shape work in mass units."""
import argparse
import json
import math
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent

def load(path):
    return json.loads((HERE / path).read_text(encoding="utf-8"))

def wave_squares(count, spacing, half=False):
    j = np.arange(count // 2 + 1 if half else count)
    return (2 * np.sin(np.pi * j / count) / spacing) ** 2

def multiplicities(count):
    weights = np.full(count // 2 + 1, 2, dtype=int)
    weights[0] = 1
    if count % 2 == 0:
        weights[-1] = 1
    return weights

def cosine_readout(omega, distance):
    sub = np.fft.ifft(omega).real[distance]
    inverse_sub = np.fft.ifft(1 / omega).real[distance]
    root = np.linalg.cholesky(inverse_sub)
    sym = root.T @ sub @ root
    lam = np.linalg.eigvalsh((sym + sym.T) / 2)
    assert min(lam) > 1 - 1e-12
    populations = (np.sqrt(np.maximum(lam, 1)) - 1) / 2
    def moment(k):
        return math.exp(-sum(np.log((1+populations)**k - populations**k)))
    p,t = moment(2),moment(3)
    return {"largest_occupations": populations[-4:][::-1].tolist(),
            "purity": p, "third_moment": t, "antisym_probability": (1-3*p+2*t)/6}

def rectangle(lengths, spacing, half_length, probe, compute_replica_strain):
    nx,ny = (round(x / spacing) for x in lengths)
    n = round(half_length / spacing)
    x = wave_squares(nx, spacing, True)
    y = wave_squares(ny, spacing, True)
    qx,qy = (arr.ravel() for arr in np.meshgrid(x,y,indexing="ij"))
    multis = np.outer(multiplicities(nx), multiplicities(ny)).ravel()
    kz = wave_squares(2*n, spacing)
    distance = np.abs(np.subtract.outer(np.arange(n), np.arange(n)))
    totals = []
    min_p = 1.
    replica_gradients = []
    for i in range(0, len(qx), 64):
        ax,ay = qx[i:i+64],qy[i:i+64]
        gap = np.sqrt(1+ax+ay)
        omega = np.sqrt(gap[:,None]**2 + kz)
        weight = multis[i:i+64]
        # Scale out the full-chain geometric mean to avoid extensive cancellation.
        avg = np.mean(np.log(omega), axis=1)
        normalized = omega * np.exp(-avg[:,None])
        kernel = np.fft.ifft(normalized, axis=1).real[:,distance]
        cholesky = np.linalg.cholesky(kernel)
        per_mode = 2*np.log(np.diagonal(cholesky, axis1=1, axis2=2)).sum(axis=1)
        if compute_replica_strain:
            log_gradient = (ay-ax)[:,None] / omega**2
            derivative = normalized*(log_gradient-log_gradient.mean(axis=1)[:,None])
            dkernel = np.fft.ifft(derivative, axis=1).real[:,distance]
            gradient = np.trace(np.linalg.solve(kernel, dkernel), axis1=1, axis2=2)
            replica_gradients.append(math.fsum(weight*gradient))
        min_p = min(min_p, math.exp(-max(per_mode)))
        r2 = np.exp(-4 * np.arcsinh(spacing * gap / 2))
        limit = -np.log1p(-r2) / 8
        strain = ((ay-ax)[:,None] / (2*omega)).sum(axis=1)
        occupancy = ((omega + 1/omega - 2)/4).sum(axis=1)
        totals.append([math.fsum(weight*v) for v in (per_mode/2,limit,strain,occupancy)])
    finite,limit,strain,occ = (math.fsum(v) for v in zip(*totals))
    read = cosine_readout(np.sqrt(1+x[probe[0]]+y[probe[1]]+kz), distance)
    result = {"shape_sites":[nx,ny,2*n], "finite_s2_per_cut":finite,
            "log_full_region_purity":-2*finite, "long_chain_s2_per_cut":limit,
            "strain_energy_derivative_over_m":strain, "minimum_sector_purity":min_p,
            "reference_oscillator_mean_total_occupation":occ, "cosine":read}
    if compute_replica_strain:
        result["full_region_s2_strain_derivative"] = math.fsum(replica_gradients)
    return result

def exact_long_box_entropy(lengths, a):
    nx,ny = (round(x / a) for x in lengths)
    x,y = (wave_squares(n, a, True) for n in (nx,ny))
    wx,wy = (multiplicities(n) for n in (nx,ny))
    def stripe(qx):
        exponent = -4 * np.arcsinh(a * np.sqrt(1 + qx + y) / 2)
        return math.fsum(wy * (-np.log(-np.expm1(exponent)) / 8))
    return math.fsum(w * stripe(qx) for w,qx in zip(wx,x))

def calculate():
    cfg = load("inputs.json")
    base = load(cfg["model"])
    mass = load(cfg["higgs"])["higgs_mass_GeV"]
    old = load(cfg["continuum"])
    cone = old["longer_finite_band_same_area_interval"]
    tails = [s["infinite_gaussian_extension_image_tail_bound"] for s in old["surfaces"].values()]
    cone_interval = [.75*(cone[0]-sum(tails)),.75*(cone[1]+sum(tails))]
    rows = []
    for a in cfg["grid_spacings_in_inverse_mass"]:
        row = {s:rectangle(v, a, cfg["half_normal_length_in_inverse_mass"], cfg["readable_cosine_indices"],
                           a == cfg["strain_replica_grid_spacing"])
               for s,v in base["rectangles_in_inverse_higgs_mass"].items()}
        wide, thin = row["square"], row["narrow"]
        diff = thin["finite_s2_per_cut"] - wide["finite_s2_per_cut"]
        assert wide["minimum_sector_purity"]>.6 and thin["minimum_sector_purity"]>.6
        assert abs(wide["strain_energy_derivative_over_m"])<2e-7
        # Each real transverse mode can use the same source/hold data; assume independence of copy preparations.
        modes = math.prod(wide["shape_sites"][:2])
        eps = cfg["entropy_difference_accuracy"]
        atomic_error = .59 * eps / modes
        nshots = math.ceil((2/atomic_error**2) * math.log(4*modes/cfg["total_sampling_failure"]))
        row.update({"a_m":a, "difference_per_cut":diff,
                    "difference_long_chain":thin["long_chain_s2_per_cut"]-wide["long_chain_s2_per_cut"],
                    "per_sector_swap_accuracy":atomic_error, "pair_repetitions_per_shape_sufficient":nshots})
        rows.append(row)
    assert rows[-1]["difference_per_cut"] > .5
    shapes = base["rectangles_in_inverse_higgs_mass"]
    finer = [{"a_m":a,"long_box_shape_difference":exact_long_box_entropy(shapes["narrow"], a)
              -exact_long_box_entropy(shapes["square"], a)} for a in cfg["long_chain_finer_spacings"]]
    close_value = finer[-1]["long_box_shape_difference"]
    assert max(abs(close_value-x) for x in cone_interval) < .009
    return {"mass_GeV":mass,"gaussian_continuum_single_cut_s2_shape_interval":cone_interval,
            "finer_infinite_length_predictions":finer,
            "old_isolated_band_cone_s2_shape_interval":[.75*t for t in old["same_area_statistical_difference_interval"]],
            "prepared_lattices":rows}

def close(a,b):
    if isinstance(a,dict):
        return a.keys()==b.keys() and all(close(v,b[k]) for k,v in a.items())
    if isinstance(a,list):
        return len(a)==len(b) and all(close(x,y) for x,y in zip(a,b))
    if isinstance(a,int):
        return a==b
    return math.isclose(a,b,abs_tol=2e-7,rel_tol=2e-10)

if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    result = calculate()
    if args.check:
        assert close(result, load("results.json"))
    else:
        (HERE/"results.json").write_text(json.dumps(result,indent=2,allow_nan=False)+"\n",encoding="utf-8")
    print("finite entropy differences", [r["difference_per_cut"] for r in result["prepared_lattices"]])
