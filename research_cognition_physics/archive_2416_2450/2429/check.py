"""Check angular weights, real-photon spin predictions, and finite-precision ambiguity."""
import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent


def on_shell(r):
    matrix = np.array([[r, 1], [-1, r]], dtype=complex)
    matrix /= np.linalg.norm(matrix)
    reduced = matrix @ matrix.conj().T
    singular = np.linalg.svd(matrix, compute_uv=False)
    concurrence = 2 * np.prod(singular)
    circular = abs(2 * reduced[0, 1].imag)
    assert np.allclose(reduced.diagonal(), [.5, .5]) and abs(reduced[0,1].real) < 1e-12
    assert np.isclose(concurrence, abs(1+r*r)/(1+abs(r)**2))
    assert np.isclose(concurrence**2 + circular**2, 1)
    return float(concurrence), float(circular)


def direct_harmonics(r, integrals):
    i1, i2, i3, i4, i5, i6 = integrals
    p, s = i1 / 2 + i4, i2 / 2 + i5 + i6
    denom = 2 * (p + s * abs(r)**2)
    return (i2 * abs(r)**2 - i1) / denom, i3 * r.real / denom


def rounded(x):
    if isinstance(x, dict):
        return {k: rounded(v) for k, v in x.items()}
    if isinstance(x, (tuple, list)):
        return [rounded(v) for v in x]
    if isinstance(x, int):
        return x
    return round(float(x), 12)


def compute():
    cfg = json.loads((HERE/"inputs.json").read_bytes())
    experiment = cfg["ktev"]
    limit = np.deg2rad(experiment["zeta_90_deg_CPT_and_free"])
    c_limit, v_limit = on_shell(1j * np.tan(limit[1]))
    for r in np.linspace(0, 1, 17) * np.tan(limit[1]):
        for phase in np.linspace(0, 2*np.pi, 31):
            conc, circ = on_shell(r*np.exp(1j*phase))
            assert conc >= c_limit - 1e-12 and circ <= v_limit + 1e-12
        assert np.isclose(on_shell(r)[0], 1)
    k = experiment["fit_kappa_stat_syst"][0]
    h = experiment["fit_eta_stat_syst"][0]
    integrals = cfg["barker"]["integrals"]
    i1,i2,i3,i4,i5,i6 = integrals
    p, s = i1/2+i4, i2/2+i5+i6
    angle_prediction = direct_harmonics(k+1j*h, integrals)
    assert np.allclose(angle_prediction,direct_harmonics(k-1j*h,integrals))
    phi = 2*np.pi*np.arange(2048)/2048
    angular_shape = (i1*np.sin(phi)**2 + i2*(k*k+h*h)*np.cos(phi)**2 +
                     i3*k*np.cos(phi)*np.sin(phi) + i4 + (i5+i6)*(k*k+h*h))
    assert np.allclose([2*np.average(np.cos(2*phi),weights=angular_shape),
                        2*np.average(np.sin(2*phi),weights=angular_shape)],angle_prediction)
    mass = cfg["rounded_masses_MeV"]
    edge = 4 * (mass["electron"] / mass["pi0"])**2
    tol = cfg["form_factor_tolerance"]
    stretch = math.acosh((1 + edge)/(1 - edge))
    degree = math.ceil(math.acosh(1/tol)/stretch)
    bound = 1/math.cosh(degree*stretch)
    assert bound <= tol < 1/math.cosh((degree-1)*stretch)
    # z(t) = (1+a-2t)/(1-a). All real Dalitz samples have |z|<=1.
    theta = np.linspace(0,np.pi,10001)
    sample = np.cos(degree*theta)*bound
    assert np.max(np.abs(sample)) <= bound * (1+1e-12)
    norm_factor = 1 / np.sqrt(2)
    assert np.isclose(abs(norm_factor)**2 + abs(1j*norm_factor)**2,1)
    assert np.allclose(on_shell(1j),[0,1]) and np.allclose(on_shell(0),[1,0])
    return rounded({
        "round":2429,
        "double_Dalitz_branching_cut_and_extrapolated":
          [ratio * experiment["B_single_Dalitz"]**2 / experiment["B_gamma_gamma"]
           for ratio in experiment["double_ratio_cut_and_inclusive"]],
        "tan_zeta_limits_CPT_then_free":list(np.tan(limit)),
        "flat_direct_tree_scalar_to_pseudoscalar_width":s/p,
        "flat_direct_tree_cos_harmonic_pseudoscalar_and_scalar":[-i1/(2*p),i2/(2*s)],
        "flat_direct_tree_cos_sin_using_experimental_central_couplings":angle_prediction,
        "on_shell_conditional_min_C_max_abs_V_free_phase":[c_limit,v_limit],
        "on_shell_conditional_min_pseudoscalar_projection":np.cos(limit[1])**2,
        "electron_pair_threshold_x":edge, "degree_for_example":degree,
        "uniform_shape_bound_on_all_Dalitz":bound,
        "zero_virtuality_reference_and_alternative_C":[on_shell(0)[0],on_shell(1j)[0]]
    })


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    result = compute()
    path = HERE/"results.json"
    if args.check or path.exists():
        if result != json.loads(path.read_bytes()):
            raise SystemExit("saved results differ")
    else:
        path.write_bytes((json.dumps(result,indent=2)+"\n").encode())
    print("PASS", hashlib.sha256(path.read_bytes()).hexdigest()[:12])
