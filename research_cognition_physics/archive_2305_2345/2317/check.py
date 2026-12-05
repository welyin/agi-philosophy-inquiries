"""Thermal marginal and inverse spectral test of the same daughter dwell."""
import argparse
from hashlib import sha256
from itertools import combinations
import json
from math import comb, exp, log
from pathlib import Path
import runpy
from types import SimpleNamespace

import numpy as np


HERE = Path(__file__).resolve().parent
STAGE = HERE.parent


def read(path):
    return json.loads((HERE / path).read_bytes())


def cubic_coefficients(sums):
    a, b, c = sums
    return np.array([1., -a, (a*a-b)/2, -(a**3-3*a*b+2*c)/6])


def coefficients_error(sums, errors):
    a, b, _ = np.abs(sums)
    da, db, dc = errors
    return np.array([0., da, a*da+da**2/2+db/2,
                     ((3*a*a+3*a*da+da**2)*da+3*(a*db+b*da+da*db)+2*dc)/6])


def infer_weights(eig, x, g, b):
    shift = (sum(eig)-g-x*sum(b))/3
    levels = eig-shift
    weights = [-np.prod(x*bi-levels)/(g*np.prod([x*(bi-bj) for j,bj in enumerate(b) if i!=j]))
               for i,bi in enumerate(b)]
    return shift, np.array(weights)


def numeric(v):
    return round(float(v), 9)


def compute():
    cfg = read("inputs.json")
    material = read(cfg["material"])
    reference = read(cfg["prior_receiver_reference"])
    old_result = read(cfg["computed_dwell"])
    old = SimpleNamespace(**runpy.run_path(str(STAGE / "../archive_2268_2304/2283/check.py")))
    previous = runpy.run_path(str(STAGE / "2316/check.py"))
    pairs = [tuple(x-1 for x in pair) for pair in read("../../archive_2268_2304/2283/inputs.json")["active_pairs"]]
    _, v, P, projections = previous["physical_spin_generators"](old, pairs)
    b = np.array(material["singlet_shifts"], dtype=float)
    B = sum(s*proj for s,proj in zip(b, projections))
    delta = cfg["energy_in_clock_units"]
    g = material["rank_one_frequency_in_clock_units"]/delta
    chi = material["count_slope_in_clock_units"]/delta
    rbase = material["baseline"]
    received = material["daughter_stock_levels"]
    assert [min(received), max(received)] == [10,14] and rbase == 14
    K = cfg["fixed_receiver_sum"]
    assert K == rbase and read("../2310/results.json")["initial_measured_state"][-3:] == [2,14,0]
    numerator, denominator = reference["gibbs_ratio_radiation"]
    beta = log(denominator/numerator)
    levels = np.array(cfg["window"])
    full_r = range(K+1)
    spectra = np.array([np.linalg.eigvalsh(g*P+chi*(r-rbase)*B) for r in full_r])
    def logz(t):
        return np.log(np.exp(-t*spectra).sum(axis=1))
    base_log = logz(beta)
    offset = (base_log-base_log[rbase])/beta
    trial = []
    for factor in cfg["temperature_multiples"]:
        t = factor*beta
        raw = logz(t)
        corrected = raw-t*offset
        curvature = np.dot([1,-2,1],raw[levels])
        post = np.dot([1,-2,1],corrected[levels])
        if factor == 1:
            assert max(corrected) - min(corrected) < 1e-12
        else:
            assert abs(post) > 1e-3
        trial.append({"inverse_temperature_times_Delta": numeric(t),
                      "raw_ratio_r10_over_r14": numeric(exp(raw[10]-raw[14])),
                      "raw_three_bin_ratio": numeric(exp(curvature)),
                      "with_first_temperature_compensation_three_bin_ratio": numeric(exp(post))})
    x = chi*(10-rbase)
    shift_example = cfg["spectrum_demo_scalar_shift_at_10"]
    t_values = beta * np.array(cfg["temperature_multiples"])
    base_sums = 2+np.exp(-t_values*g)
    observed_ratios = np.array([exp(logz(t)[10]-logz(t)[rbase]-t*shift_example) for t in t_values])
    measured_sums = base_sums*observed_ratios
    coeffs = cubic_coefficients(measured_sums)
    roots = np.sort(np.roots(coeffs))
    assert np.isrealobj(roots) and all(roots > 0)
    energies = -np.log(roots)/beta
    recovered_shift, weights = infer_weights(energies, x, g, b)
    np.testing.assert_allclose(weights, abs(v)**2, atol=4e-12)
    assert abs(recovered_shift-shift_example)<1e-12
    det = float(np.prod(weights)*np.prod([(bb-aa)**2 for aa,bb in combinations(b,2)]))
    assert abs(det-old_result["squared_krylov_determinant"]) < 1e-9
    coeff_bound = coefficients_error(measured_sums, cfg["ratio_absolute_tolerance"]*base_sums)
    halfwidth = cfg["root_bracket_halfwidth"]
    assert min(np.diff(roots))>2*halfwidth and min(roots)>halfwidth
    for root in roots:
        lo, hi = root-halfwidth, root+halfwidth
        ends = [np.polyval(coeffs,y) for y in (lo,hi)]
        assert ends[0]*ends[1]<0
        assert all(abs(value)>np.polyval(coeff_bound,y) for y,value in zip((lo,hi),ends))
    energy_err = max(-np.log(1-halfwidth/roots)/beta)
    distance = min(abs(e-recovered_shift-x*bi) for e in energies for bi in b)
    assert distance>2*energy_err
    return {"round": 2317, "calibration_batches": trial,
            "balanced_loading_probabilities_10_12_14": [numeric(comb(K,int(r))/2**K) for r in levels],
            "compensator_in_Delta_10_12_14_relative_to_14": list(map(numeric,offset[levels])),
            "high_temperature_logcurvature_quadratic_coefficient": numeric(4*chi**2*np.var(b)),
            "one_loaded_bin_spectral_inversion": {
                "observed_r10_r14_odds_with_unannounced_offset":list(map(numeric,observed_ratios)),
                "offset_in_Delta":numeric(recovered_shift), "overlap_probabilities":list(map(numeric,weights)),
                "recovered_squared_krylov_determinant":numeric(det),
                "max_each_energy_error_for_declared_odds_tolerance":numeric(energy_err),
                "min_corrected_spectral_distance_to_a_bare_pole":numeric(distance)},
            "assumes_equilibrium_of_the_full_restricted_Hamiltonian":True,
            "observed_experiment":False}


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--check", action="store_true")
    data = (json.dumps(compute(),indent=2,allow_nan=False)+"\n").encode()
    target = HERE/"results.json"
    if cli.parse_args().check:
        if target.read_bytes()!=data:
            raise SystemExit("2317 result mismatch")
    else:
        with target.open("xb") as out:
            out.write(data)
    print("2317",sha256(data).hexdigest()[:12])
