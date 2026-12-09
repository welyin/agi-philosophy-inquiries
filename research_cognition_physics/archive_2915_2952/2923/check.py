"""Yb+ two-anchor isotope-shift prediction. Units in the solve: MHz and 10^-6/u."""
from fractions import Fraction
from itertools import product
import argparse
import json
from pathlib import Path

import numpy as np


FOLDER = Path(__file__).resolve().parent
Q = Fraction
MHZ = 10**6


def coefficients(a, c):
    x, m, y = a
    z, n, v = c
    det = x*n - z*m
    return (y*n-v*m)/det, (x*v-z*y)/det, det


def prediction(a, c, t):
    f, k, det = coefficients(a, c)
    return f*t[0] + k*t[1], det


def corner_bounds(centers, widths):
    """Positive determinant throughout. Ratio of multi-affine forms attains extremes at corners."""
    lo = hi = None
    for bits in product((-1, 1), repeat=9):
        v = [[q + bits[3*i+j]*widths[i][j] for j, q in enumerate(row)]
             for i, row in enumerate(centers)]
        pred, det = prediction(*v)
        assert det > 0
        residual_hz = (v[2][2]-pred)*MHZ
        lo = residual_hz if lo is None else min(lo, residual_hz)
        hi = residual_hz if hi is None else max(hi, residual_hz)
    return [float(lo), float(hi)]


def run(p):
    x, m, y = [[Q(t) for t in p[key]] for key in
               ("alpha_MHz","mu_in_1e_minus6_per_u","gamma_MHz")]
    centers = list(zip(x, m, y))
    am = np.array([float(Q(t)) for t in p["masses_as_printed_S2_u"]])
    sigma_am = np.array([float(Q(t)) for t in p["sigma_mass_u"]])
    single = am - float(p["electron_mass_u_for_convention_check"]) + (
        float(p["ionization_energy_eV"])/float(p["u_c2_eV_for_convention_check"]))
    B = np.diff(np.eye(len(am)),axis=0)
    # mu_i = 1/M_i - 1/M_(i+1); derivative against each mass.
    j_mass = B*(MHZ/single**2)
    from_atoms = (j_mass*sigma_am) @ (j_mass*sigma_am).T
    sm = np.array(p["sigma_mu_in_same_units"],dtype=float)
    printed = np.array(p["mu_corr_as_printed_S3"])*np.outer(sm,sm)
    sx = np.array(p["sigma_alpha_Hz"])
    sy = np.array(p["sigma_gamma_Hz"])
    a,c = p["training_rows_zero_based"]
    f,k,det = coefficients(centers[a],centers[c])
    summaries = {}
    row_weights = []
    for t in p["test_rows_zero_based"]:
        pred, _ = prediction(centers[a],centers[c],centers[t])
        residual = float((y[t]-pred)*MHZ)
        w = np.zeros(4)
        w[t] = 1
        w[a] = -float((x[t]*m[c]-x[c]*m[t])/det)
        w[c] = -float((x[a]*m[t]-x[t]*m[a])/det)
        row_weights.append(w)
        intervals = {}
        budgets = [(1,0),(3,0)] + [(3,bias) for bias in
                    p["extra_differential_bias_Hz_per_optical_shift_stress_tests"]]
        for n, systematic in budgets:
            rows = [a,c,t]
            widths = [(Q(int(n*sx[i])+systematic,MHZ), n*Q(p["sigma_mu_in_same_units"][i]),
                       Q(int(n*sy[i])+systematic,MHZ)) for i in rows]
            intervals[f"{n}_stat_halfwidths_plus_{systematic}_Hz_per_line"] = corner_bounds(
                [centers[i] for i in rows],widths)
        mass_only = {}
        for name, covariance in [("printed_S3",printed),("independent_S2_masses",from_atoms)]:
            mass_only[name] = abs(float(k))*MHZ*float(np.sqrt(w@covariance@w))
        variance_optical = sum(w*w*(sy**2 + float(f)**2*sx**2))
        summaries[str(p["data_order"][t])]={
            "predicted_gamma_MHz":float(pred), "measured_gamma_MHz":float(y[t]),
            "observed_minus_predicted_Hz":residual, "signed_coefficients_observed_minus_predicted":w.tolist(),
            "conditional_first_order_mass_only_sigma_Hz":mass_only,
            "conditional_optical_independence_and_printed_S3_total_sigma_Hz":
                float(np.sqrt(variance_optical+mass_only["printed_S3"]**2)),
            "finite_residual_intervals_Hz":intervals}
    full = np.diag(sy**2+float(f)**2*sx**2) + float(k*MHZ)**2*printed
    cov = np.array(row_weights) @ full @ np.array(row_weights).T
    corr = cov[0,1]/np.sqrt(cov[0,0]*cov[1,1])
    results = {
       "f_gamma_over_alpha":float(f),"K_combination_GHz_u":float(k)*1000,
       "anchor_determinant_MHz_times_1e_minus6_per_u":float(det),
       "tests":summaries, "conditional_residual_correlation":float(corr),
       "inverse_mass_units_from_S2_as_printed":(-MHZ*np.diff(1/am)).tolist(),
       "inverse_mass_units_after_one_electron_correction":(-MHZ*np.diff(1/single)).tolist(),
       "conditional_covariance_note":"Diagonal optical statistics only, not a full systematic likelihood. Shared anchor rows retained; no multiplication of tests."}
    main,outer=summaries.values()
    assert main["finite_residual_intervals_Hz"]["1_stat_halfwidths_plus_0_Hz_per_line"][1] < 0
    assert outer["finite_residual_intervals_Hz"]["3_stat_halfwidths_plus_1000_Hz_per_line"][0] > 0
    assert outer["finite_residual_intervals_Hz"]["3_stat_halfwidths_plus_5000_Hz_per_line"][0] > 0
    assert outer["finite_residual_intervals_Hz"]["3_stat_halfwidths_plus_6000_Hz_per_line"][0] < 0
    assert np.max(np.abs(-MHZ*np.diff(1/single)-np.array(m,dtype=float))) < 2e-6
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--write", action="store_true")
    modes.add_argument("--check", action="store_true")
    args=parser.parse_args()
    result=run(json.loads((FOLDER/"inputs.json").read_text(encoding="utf-8")))
    output=json.dumps(result,ensure_ascii=False,indent=2,allow_nan=False)+"\n"
    if args.write:
        (FOLDER/"results.json").write_text(output,encoding="utf-8")
    elif args.check:
        saved = json.loads((FOLDER/"results.json").read_text(encoding="utf-8"))
        # BLAS reductions may differ at the last bit between NumPy builds.
        def compare(calc, old):
            if isinstance(calc, dict):
                assert calc.keys() == old.keys()
                for key in calc:
                    compare(calc[key], old[key])
            elif isinstance(calc, list):
                assert len(calc) == len(old)
                for entry, reference in zip(calc,old):
                    compare(entry,reference)
            elif isinstance(calc, (float,int)):
                assert np.isclose(calc,old,rtol=2e-13,atol=1e-12), (calc,old)
            else:
                assert calc == old
        compare(result,saved)
        print("2923 main check passed")
    else:
        print(output,end="")
