"""Direct charge, Takagi, wall and initial-constraint checks for round 2840."""

import json
import math
from pathlib import Path

import numpy as np
from numpy.polynomial.legendre import leggauss


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]


def integral_axis(order, z_obs):
    # Newton integral on rays about the observation point; r dr absorbs the pole.
    nodes, weights = leggauss(order)
    r_max = 6 + abs(z_obs)
    radius = 0.5 * r_max * (nodes[:, None] + 1)
    cosine = nodes[None, :]
    z = z_obs + radius * cosine
    dist = np.sqrt(z_obs**2 + radius**2 + 2 * z_obs * radius * cosine)
    radial_cosine = np.divide(z, dist, out=np.zeros_like(z), where=dist != 0)
    f = 1 / np.sqrt(1 + np.exp(-2 * z))
    f_prime = f * (1 - f**2)
    t = np.clip((dist - 3) / 3, 0, 1)
    cutoff = 1 - 10 * t**3 + 15 * t**4 - 6 * t**5
    cutoff_prime = -10 * t**2 * (1 - t)**2
    amplitude = cutoff * f
    grad_square = ((cutoff * f_prime)**2 + (cutoff_prime * f)**2
                   + 2 * cutoff * cutoff_prime * f * f_prime * radial_cosine)
    density = grad_square + amplitude**2 * (1 - amplitude**2)**2
    jacobian = math.pi / 2 * radius * (r_max / 2)
    return float(np.sum(weights[:, None] * weights[None, :] * jacobian * density))


def unitary(rng):
    raw = rng.normal(size=(3, 3)) + 1j * rng.normal(size=(3, 3))
    return np.linalg.qr(raw)[0]


def report():
    # X is the original Z4^F; the centre of weak SU(2) flips doublets.
    x = {"L": 1, "N": 1, "H": 2, "Phi": 2}
    residual = {key: (val + 2 * (key in ["H", "L"])) % 4 for key, val in x.items()}
    for charge in (x, residual):
        bare = [2 * charge["N"], 2 * (charge["H"] + charge["L"])]
        assert [n % 4 for n in bare] == [2, 2]
        assert [(n + charge["Phi"]) % 4 for n in bare] == [0, 0]
        assert (charge["N"] + charge["H"] + charge["L"]) % 4 == 0
    assert residual["H"] == 0

    point = ROOT / "archive_1798_1815" / "1799" / "results.json"
    old = json.loads(point.read_text(encoding="utf-8"))
    masses = np.array(old["same_two_tensor_mixed_type_I_and_II"]["delta_minus70"]["low"]["masses_eV"])
    config = json.loads((HERE / "inputs.json").read_text(encoding="utf-8"))
    paired_material = json.loads((HERE / config["fit"]).read_text(encoding="utf-8"))
    r = paired_material["minimum_worst_majorana_fraction"]
    s = math.sqrt(1 - r**2)
    rng = np.random.default_rng(284004)
    left = unitary(rng)
    right = unitary(rng)
    basis = np.block([[left, np.zeros_like(left)], [np.zeros_like(right), right]])
    diag = np.diag(masses)
    anomalous = np.diag(np.exp(1j * np.array([0.83, -0.26, 2.35])) * r * masses)
    reference_ee = (left.conj() @ anomalous @ left.conj().T)[0, 0]
    algebra_rows = []
    for f in (0.0, 0.18, 0.5, math.sqrt(0.75), 1.0):
        source = np.block([[f * anomalous, s * diag], [s * diag, -f * anomalous.conj()]])
        matrix = basis.conj() @ source @ basis.conj().T
        eigen = np.linalg.eigvalsh(matrix.conj().T @ matrix)
        scale = s**2 + (r * f)**2
        assert np.max(np.abs(eigen - np.sort(np.repeat(masses**2 * scale, 2)))) < 2e-17
        assert abs(matrix[0, 0] - f * reference_ee) < 2e-17
        algebra_rows.append({"relative_scalar": f, "ratio_spectral_mass_squared": scale})
    # Evaluate the wall energy and the static equation using independent variables.
    n, w = leggauss(96)
    u = (n + 1) / 2
    f = np.sqrt(u)
    dz_du = 1 / (2 * u * (1 - u))
    energy_density = u * (1 - u)**2
    tension = float((w / 2) @ (energy_density * dz_du))
    assert abs(tension - 0.25) < 5e-15
    z = np.linspace(-4, 4, 81)
    h = 0.0002
    profile = lambda zz: 1 / np.sqrt(1 + np.exp(-2 * zz))
    val = profile(z)
    residual_wall = (profile(z + h) - 2 * val + profile(z - h)) / h**2 - val*(1-val**2)*(1-3*val**2)
    assert np.max(abs(residual_wall)) < 3e-8

    # Natural-unit numbers for w=1 GeV; k cancels in the conformal bound.
    assert config["scalar_radial_vev_GeV"] == 1
    gravity = 1 / config["planck_energy_GeV"]**2
    max_grad_sq = (2 / (3 * math.sqrt(3)) + 2 / 3)**2
    max_v = 2 / 27
    green = 18 * math.pi * gravity
    size = green * (2 * max_grad_sq + 64 * max_v)
    lipschitz = green * (max_grad_sq + 160 * max_v)
    factor_loss = -math.expm1(-4 * math.log1p(size)) / 2
    assert size < 1 and lipschitz < 1
    samples = []
    for fraction in (0.25, 0.75):
        z_obs = math.log(fraction / (1 - fraction)) / 2
        assert abs(z_obs) < 3
        value = integral_axis(96, z_obs)
        alternate = integral_axis(160, z_obs)
        assert value > 0 and abs(value - alternate) < 0.0003
        samples.append({"mass_readout_squared_fraction": fraction, "k_z": z_obs,
                        "linear_conformal_response_per_Gw2": alternate,
                        "alternate_quadrature_difference": abs(value - alternate)})
    flat_ratio = ((0.25 * 0.75**2) / (0.75 * 0.25**2))
    assert flat_ratio == 3
    return {"original_charges": x, "unbroken_generator_after_higgs": residual,
            "named_spectrum_eV": masses.tolist(), "mass_checks": algebra_rows,
            "wall_tension_in_kw2": tension, "dimensionless_wall_equation_max_error": float(np.max(abs(residual_wall))),
            "w_GeV": 1, "G_GeV_minus2": gravity, "rigorous_psi_minus_one_max": size,
            "rigorous_contraction_factor": lipschitz, "central_intrinsic_curvature_ratio_at_zero_backreaction": flat_ratio,
            "rigorous_fractional_ratio_error": factor_loss / (1 - factor_loss),
            "independent_compact_quintic_cutoff_linearized_diagnostics": samples}


if __name__ == "__main__":
    result = report()
    target = HERE / "independent_results.json"
    target.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False))
