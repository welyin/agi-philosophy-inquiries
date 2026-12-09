"""Same-source equal-time trace/shear projection and separated-region test."""
import argparse
import importlib.util
import json
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
CFG = json.loads((HERE / "inputs.json").read_text(encoding="utf8"))


def coefficients(offset):
    """Return T, scalar-descendant shear, and scalar r^-8 kernels."""
    x = np.array(offset, dtype=float)
    length2 = x @ x
    u, v = x[:2] ** 2 / length2
    return np.array([0.5 - (u + v) + 4*u*v,
                     24 - 192*(u + v) + 1920*u*v, 1.0]) / length2**4


def canonical_wick(offset):
    """One scalar, direct derivatives of the field propagator, in pi^4 units."""
    x = np.array(offset, dtype=float)
    length2 = x @ x
    n = x / np.sqrt(length2)
    grad_corr = (np.eye(3) - 4*np.outer(n, n)) / (2*length2**2)
    return grad_corr[0, 0]*grad_corr[1, 1] + grad_corr[0, 1]**2


def pair_signals(kernel, shear, norm):
    primary, derivative, scalar = kernel
    trace = 1728*scalar*norm
    mixing = derivative/(1728*scalar)
    expected = primary*(2/3) + derivative*norm
    assert np.isclose(expected, shear, atol=1e-13, rtol=0)
    out = {"raw_shear": shear, "raw_trace": trace, "geometric_trace_weight": mixing,
           "geometric_primary_weight": primary, "projected_shear": shear - mixing*trace}
    if abs(primary) > 1e-10:
        out["pi4_times_CT"] = (shear - mixing*trace)/primary
        out["pi4_times_CT_if_trace_ignored"] = shear/primary
    return out


def response():
    # Two canonical scalars have L = -(phi_1^2 + phi_2^2)/6.
    norm = 2/(8*36)
    axial = [0, 0, 1]
    diagonal = np.array([1.0, 0, 1.0])/np.sqrt(2)
    width = CFG["two_point_pickup_width_over_axial_separation"]
    taps = [[j*width/2, 0, 1] for j in (-1, 1)]
    lower = [[j*width/2, 0, 0] for j in (-1, 1)]
    offsets = [np.subtract(a, b) for a in taps for b in lower]
    checks = {}
    for label, samples in (("axial", [axial]), ("heldout_45deg", [diagonal]),
                           ("four_pairs_finite_pickup", offsets),
                           ("heldout_all_distinct_components", [[1/3, 2/3, 2/3]])):
        shear = 2*np.mean([canonical_wick(x) for x in samples])
        kern = np.mean([coefficients(x) for x in samples], axis=0)
        checks[label] = pair_signals(kern, shear, norm)
    assert abs(checks["heldout_45deg"]["projected_shear"]) < 1e-13
    assert np.isclose(checks["heldout_45deg"]["geometric_trace_weight"], -1/24)
    return checks


def multi_scalar():
    g = np.array([[1., 1, 0], [1, 2, 0], [0, 0, .5]])/8
    ell = np.array(CFG["multi_scalar_example_lambda_basis_phi1_squared_sum_squares_phi1phi2"])
    b = np.array([[1., 2, 0], [0, 1, 1], [1, 0, 1]])
    ell_prime = np.linalg.solve(b.T, ell)
    norm = ell @ g @ ell
    assert np.isclose(ell_prime @ (b @ g @ b.T) @ ell_prime, norm)
    raw = 1/3 + 24*norm
    projected = 2*(raw - (1728*norm)/72)
    assert np.isclose(projected, 2/3)
    return {"pi4_times_Gram_norm": norm, "raw_axial_shear": raw,
            "raw_axial_trace": 1728*norm, "pi4_times_CT": projected}


def disks(physical_ct, axial, zeta):
    spec = importlib.util.spec_from_file_location("disk_3229", HERE.parent/"3229"/"check.py")
    previous = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(previous)
    out = {}
    for s in CFG["disk_separations_over_radius"]:
        factor, tail = previous.disk_pair(s, CFG["disk_profile_exponent"], CFG["disk_moment_order"])
        scale = float(factor)/(40*s**6)
        out[str(s)] = {"physical_prediction": scale*physical_ct,
                       "if_raw_canonical_shear_used": scale*axial["pi4_times_CT_if_trace_ignored"],
                       "if_sector_misweighted": scale*physical_ct*(1+zeta**2),
                       "disk_series_absolute_error": physical_ct*float(tail)/(40*s**6)}
    return out


def compute():
    read = response()
    axis = read["axial"]
    physical_ct = axis["pi4_times_CT"]
    zeta = CFG["wrong_sector_weight_zeta"]
    factors = np.array([1+zeta, 1-zeta])
    assert np.isclose(np.mean(factors), 1)
    assert np.isclose(np.mean(factors**2), 1+zeta**2)
    shear_error, trace_error = CFG["illustrative_relative_error_bounds_shear_trace"]
    bound = (abs(axis["raw_shear"])*shear_error +
             abs(axis["geometric_trace_weight"]*axis["raw_trace"])*trace_error)
    return {"dimensionless_covariances": read, "mixed_dimension_two_scalars": multi_scalar(),
            "worst_relative_CT_error_illustrative_exact_geometry": bound/axis["projected_shear"],
            "equal_energy_calibration_ratio": float(np.mean(factors)),
            "wrong_individual_sector_energy_ratios": factors.tolist(),
            "wrong_projected_CT_ratio": float(np.mean(factors**2)),
            "heldout_disk_mixed_derivatives": disks(physical_ct, axis, zeta)}


def rounded(x):
    if isinstance(x, dict):
        return {k: rounded(v) for k, v in x.items()}
    if isinstance(x, list):
        return [rounded(v) for v in x]
    return float(f"{x:.12g}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--check", action="store_true")
    result = rounded(compute())
    dest = HERE / "results.json"
    if p.parse_args().check:
        assert json.loads(dest.read_text(encoding="utf8")) == result
    else:
        dest.write_text(json.dumps(result, indent=2) + "\n", encoding="utf8")
    print("3230: canonical Wick correlator, trace projection, finite pickups and disk holdouts verified")
