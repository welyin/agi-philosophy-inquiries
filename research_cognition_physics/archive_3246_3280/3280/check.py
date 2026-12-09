"""Finite periodic Gauss-constrained link and two-pulse interferometer."""
import argparse
import json
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
CFG = json.loads((HERE / "inputs.json").read_text(encoding="utf-8"))
U = CFG["electric_U"]
K = CFG["magnetic_K"]
Q = CFG["charge_q"]


def momenta(size):
    k = 2 * np.pi * np.arange(size) / size
    component = (2 * np.sin(k / 2)) ** 2
    h2 = component[:, None, None] + component[None, :, None] + component[None, None, :]
    return k, component, h2


def static_forces(size):
    k, _, h2 = momenta(size)
    h2[0, 0, 0] = np.inf
    kernel = np.mean(1 / h2, axis=(1, 2))
    rows = {}
    for r in CFG["static_holdout_left_endpoints"]:
        work = U * Q**2 * np.mean((np.cos(k*r) - np.cos(k*(r+1))) * kernel)
        reference = U * Q**2 / (4 * np.pi * r * (r+1))
        assert work > 0
        rows[str(r)] = {"unlike_signed_force": -work, "like_signed_force": work,
                        "continuum_work_magnitude": reference, "ratio_to_continuum": work / reference}
    return rows


def history(gradient_electric, size, times):
    vol = size**3
    k, component, h2 = momenta(size)
    nonzero = h2 > 0
    inv_h2 = np.divide(1., h2, where=nonzero, out=np.zeros_like(h2))
    electric = U * h2 if gradient_electric else np.full_like(h2, U)
    omega = np.sqrt(K * h2 * electric)
    inv_omega = np.divide(1., omega, where=nonzero, out=np.zeros_like(omega))
    ptx = np.where(nonzero, 1 - component[:, None, None] * inv_h2, 0.)
    n = Q**2 * electric * inv_omega * ptx / (2 * vol)
    r = CFG["initial_opposite_source_separation"]
    kx = k[:, None, None]
    work = Q**2 * np.mean(electric * inv_h2 * (np.cos(r*kx) - np.cos((r+1)*kx)))
    transverse_energy = np.sum(omega*n)
    uniform_u = electric[0, 0, 0]
    uniform_energy = uniform_u * Q**2 / (2*vol)
    # Initial E=grad G rho, with +Q at zero and -Q at -r*x.
    d_x = np.exp(1j*kx) - 1
    rho = Q * (1 - np.exp(1j*r*kx))
    initial_voltage = np.mean(electric * inv_h2 * (d_x*rho).real)
    local_work = Q * initial_voltage + .5 * Q**2 * np.mean(electric)
    np.testing.assert_allclose(local_work, work + transverse_energy + uniform_energy, atol=2e-15)
    theta = np.pi * CFG["pulse_angle_in_pi_units"]
    p = np.sin(theta)**2
    rows = {}
    for time in times:
        # Overlap of field states for an early vs late hop reaching the same detector.
        sigma = CFG["rms_uniform_momentum_per_axis"]
        smear = .5 * (uniform_u * Q * sigma * time)**2 / vol
        log_g = np.sum(n * np.expm1(-1j*omega*time)) - smear - 1j*(work+uniform_energy)*time
        g = np.exp(log_g)
        magnetic = {}
        face_kernel = electric * (1 - np.cos(k))[None, :, None] * np.sin(omega*time) * inv_omega
        for z in CFG["flux_face_z_offsets"]:
            signal = Q * np.mean(face_kernel * np.cos(z*k)[None, None, :])
            magnetic[str(z)] = {"conditional_hop_flux": signal, "connected_occupation_flux": p*(1-p)*signal}
        rows[str(time)] = {"flux_by_z": magnetic, "ramsey_visibility": abs(g), "overlap_real": g.real,
                           "overlap_imag": g.imag, "two_equal_pulses_right_probability": 2*p*(1-p)*(1+g.real)}
    if "0.0" in rows:
        np.testing.assert_allclose(rows["0.0"]["two_equal_pulses_right_probability"], np.sin(2*theta)**2)
    if gradient_electric:
        assert abs(work) < 2e-15
        work = 0.  # Exact Fourier orthogonality at the specified distinct separations.
    return {"single_pulse_right_probability": p, "mean_transverse_photons_given_hop": np.sum(n),
            "probability_of_no_transverse_quantum_given_hop": np.exp(-np.sum(n)),
            "static_outward_work": work, "transverse_excitation_energy": transverse_energy,
            "uniform_excitation_energy": uniform_energy, "conditional_total_energy_injected": local_work,
            "two_pulses_with_path_dephasing_right_probability": 2*p*(1-p), "time_series": rows}


def calculate():
    assert CFG["dimension"] == 3
    grids = {str(size): static_forces(size) for size in CFG["static_sizes"]}
    assert max(abs(row["ratio_to_continuum"] - 1) for row in grids["144"].values()) < .03
    size, times = CFG["dimer_size_L"], CFG["read_times"]
    common_size = CFG["common_box_size_for_joint_and_force"]
    assert str(common_size) in grids
    return {"maxwell": history(False, size, times), "electric_gradient_control": history(True, size, times),
            "common_box_maxwell": history(False, common_size, [CFG["common_box_time"]]), "static_holdouts": grids}


def rounded(value):
    if isinstance(value, dict):
        return {key: rounded(entry) for key, entry in value.items()}
    return float(f"{value:.10g}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    results = rounded(calculate())
    target = HERE / "results.json"
    if args.check:
        assert results == json.loads(target.read_text(encoding="utf-8"))
        print("3280 joint charge, flux, force and retained-link interference passed")
    else:
        target.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
