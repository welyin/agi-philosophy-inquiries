"""Recover the inclusive one-Higgs neutral strength from three total mass-square sums."""
import argparse
import json
import math
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent


def read(path):
    return path.read_text(encoding="utf-8-sig")


def norm_squared(matrix):
    return float(np.vdot(matrix, matrix).real)


def phase_space_loss(coupling, masses, higgs_mass):
    """Accumulate 1 minus each scalar/pseudoscalar weight without subtractive loss."""
    a = ((masses[:, None] + masses) / higgs_mass) ** 2
    d = ((masses[:, None] - masses) / higgs_mass) ** 2
    z = a + d - a * d
    root = np.sqrt(1 - z)
    root_loss = z / (1 + root)
    pair_loss = (root_loss + root * a) * coupling.real ** 2
    pair_loss += (root_loss + root * d) * coupling.imag ** 2
    return float(pair_loss.sum())


def compute():
    config = json.loads(read(HERE / "inputs.json"))
    previous_input_path = HERE / config["previous_round_inputs"]
    previous = json.loads(read(previous_input_path))
    legacy = json.loads(read(HERE / config["previous_round_results"]))["cases"]

    def old_input(key):
        return json.loads(read(previous_input_path.parent / previous[key]))

    masses = np.array(old_input("masses")["light_neutral_masses_eV"])
    r = old_input("material")["minimum_worst_majorana_fraction"]
    v = old_input("old_width")["vev_from_same_weak_scale_GeV"]
    mh = previous["higgs_mass_GeV"]
    h = config["t_half_step"]
    margin = config["width_interval_relative_arithmetic_margin"]
    factor = mh * 1e-18 / (16 * math.pi * v ** 2)
    # Majorana indices ordered as three active, then three sterile modes.
    left = np.diag(r * masses)
    dirac = np.diag(math.sqrt(1-r*r) * masses)
    sterile = -left
    vacuum = np.block([[left, dirac], [dirac.T, sterile]])
    vals, vecs = np.linalg.eigh(vacuum)
    takagi = vecs * np.where(vals < 0, 1j, 1.0)
    assert np.allclose(takagi.T @ vacuum @ takagi, np.diag(abs(vals)), atol=1e-15)
    q0 = norm_squared(vacuum)
    epsilon = q0 * config["q_absolute_error_over_q_at_one"]
    f_error = 8 * epsilon / h ** 2
    # Bernoulli: 1 - (1-4 mu_max^2)^(3/2) <= 6 mu_max^2.
    phase_loss_bound = 6 * (max(masses) * 1e-9 / mh) ** 2
    cross = complex(*config["mixed_sterile_slope_12_eV"])
    k_values = np.array([complex(*row) for row in previous["sterile_response_witness"]])
    c_complex = np.diag(-r * masses * k_values / 2)
    c_mixed = c_complex.copy()
    c_mixed[0,1] = c_mixed[1,0] = cross

    def model(t, slope):
        return np.block([[t * left, np.sqrt(t) * dirac],
                         [np.sqrt(t) * dirac.T, sterile + (t-1) * slope]])

    def evaluate(slope):
        totals = [float(np.sum(np.linalg.svd(model(t, slope), compute_uv=False)**2))
                  for t in (1-h, 1.0, 1+h)]
        curvature = (totals[0] - 2 * totals[1] + totals[2]) / h**2
        inferred = 2 * curvature + 2 * norm_squared(dirac)
        derivative = np.block([[2 * left, dirac], [dirac.T, 2 * slope]])
        known = norm_squared(derivative)
        assert abs(inferred-known) < 1e-13
        yukawa_mass_units = takagi.T @ derivative @ takagi
        assert abs(norm_squared(yukawa_mass_units)-known) < 1e-15
        frac_loss = phase_space_loss(yukawa_mass_units, abs(vals), mh * 1e9) / known
        assert 0 <= frac_loss <= phase_loss_bound
        # Lower endpoint includes a margin much larger than finite-mass loss or arithmetic drift.
        width_lo = factor * max(0.0, inferred-f_error) * (1-phase_loss_bound) * (1-margin)
        width_hi = factor * (inferred+f_error) * (1+margin)
        assert width_lo < factor * known * (1-frac_loss) < width_hi
        return dict(total_mass_squared_eV2=totals, curvature_eV2=curvature,
                    inferred_radial_strength_eV2=inferred, direct_strength_eV2=known,
                    zero_mass_width_GeV=factor*known, finite_mass_fractional_loss=frac_loss,
                    width_interval_GeV=[width_lo,width_hi])

    slopes = dict(A=np.zeros_like(c_complex), B=sterile, complex=c_complex, mixed_12=c_mixed)
    rows = {key:evaluate(value) for key,value in slopes.items()}
    for key in ("A","B","complex"):
        assert math.isclose(rows[key]["zero_mass_width_GeV"], legacy[key]["neutral_width_GeV"],
                            rel_tol=1e-13)
    # The added off-diagonal pair has zero projection on each original degenerate pair.
    delta = np.block([[np.zeros_like(left),np.zeros_like(dirac)],
                      [np.zeros_like(dirac.T),2*(c_mixed-c_complex)]])
    hprime_delta = delta.conj().T @ vacuum + vacuum.conj().T @ delta
    for j in range(3):
        pair = np.ix_([j, j+3], [j, j+3])
        assert np.max(np.abs(hprime_delta[pair])) == 0
    gain = rows["mixed_12"]["direct_strength_eV2"]-rows["complex"]["direct_strength_eV2"]
    assert math.isclose(gain, 8*abs(cross)**2, rel_tol=1e-12)
    assert rows["mixed_12"]["width_interval_GeV"][0] > rows["complex"]["width_interval_GeV"][1]
    assert rows["B"]["width_interval_GeV"][0] > rows["A"]["width_interval_GeV"][1]
    # Same measured total function for every t; a different resolved mass-cluster pair couples.
    alternative = c_complex.copy()
    alternative[0,2] = alternative[2,0] = cross
    alt = evaluate(alternative)
    assert np.allclose(alt["total_mass_squared_eV2"],rows["mixed_12"]["total_mass_squared_eV2"],
                       rtol=0,atol=3e-16)
    assert math.isclose(alt["direct_strength_eV2"],rows["mixed_12"]["direct_strength_eV2"],
                        rel_tol=1e-13)
    # A cubic response outside the affine class agrees at the three calibration points.
    for u in (-h,0.0,h):
        assert u*(h*h-u*u)/h**2 == 0
    return dict(t_half_step=h, endpoint_absolute_error_eV2=epsilon,
                radial_strength_error_eV2=f_error, phase_loss_upper=phase_loss_bound, cases=rows,
                mixed_minus_complex_strength_eV2=gain, alternate_13_phase_loss=alt["finite_mass_fractional_loss"],
                unseen_non_affine_strength_gain_eV2=8*abs(cross)**2)


def matches(a,b):
    if isinstance(a,dict):
        return a.keys()==b.keys() and all(matches(a[k],b[k]) for k in a)
    if isinstance(a,list):
        return len(a)==len(b) and all(matches(x,y) for x,y in zip(a,b))
    return math.isclose(a,b,rel_tol=2e-10,abs_tol=1e-55)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    args=parser.parse_args()
    result=compute()
    path=HERE/"results.json"
    if args.check:
        assert matches(result,json.loads(read(path)))
    else:
        path.write_text(json.dumps(result,indent=2)+"\n",encoding="utf-8")
    print("2899 three total spectral moments and mixed-family two-body width passed")
