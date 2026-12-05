"""Local gauge port, its phase contrast and its extra matter source, m_h=1."""
import argparse
import json
import math
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent


def read(name):
    return json.loads((HERE / name).read_text(encoding="utf-8"))


def spectrum(lengths, a):
    sizes = [round(x / a) for x in lengths]
    momenta = [
        (2 * np.sin(np.pi * np.fft.fftfreq(n)) / a) ** 2 for n in sizes
    ]
    dx, dy, dz = np.ix_(*momenta)
    omega = np.sqrt(dx + dy + dz)
    safe = omega.copy()
    safe[0, 0, 0] = 1
    volume = math.prod(lengths)
    energy = omega.sum() / volume
    pressures = [float((v / safe).sum() / volume) for v in (dx, dy, dz)]
    variance = (energy + pressures[0]) / 2
    work_sum = (omega ** 2 + dx).sum() / (2 * volume)
    assert abs(sum(pressures) - energy) < 1e-10
    return sizes, float(energy), pressures, variance, float(work_sum)


def regional_port(sizes, a, q, k, volume, span, pair_overlap):
    nx, ny, nz = sizes
    nr = nx * (ny // 2) * nz
    x = np.arange(nx)[:, None] * a
    y = np.arange(ny)[None, :] * a
    weights = np.broadcast_to(
        (2 / nr * (np.cos(q * x) + np.cos(q * y))
         * (y < ny * a / 2))[:, :, None], (nx, ny, nz))
    amplitudes = np.fft.fftn(weights)
    for axis, size in enumerate([nx, ny]):
        index = round(q * a * size / (2 * math.pi))
        for sign in [1, -1]:
            loc = [0, 0, 0]
            loc[axis] = sign * index
            assert abs(amplitudes[tuple(loc)] - 1) < 1e-12
    dx, dy, dz = np.ix_(*[(2 * np.sin(np.pi * np.fft.fftfreq(n)) / a) ** 2
                          for n in sizes])
    omega = np.sqrt(dx + dy + dz)
    safe = omega.copy()
    safe[0, 0, 0] = 1
    form = abs(amplitudes) ** 2 * np.sinc(omega * span / (2 * math.pi)) ** 2
    density = form * (omega ** 2 + dx) / (2 * volume * safe)
    variance = density.sum()
    lam = 2 / math.sqrt(variance)
    gap = (2 * abs(pair_overlap.imag) * lam ** 4 * math.exp(-2)
           * np.sinc(k * span / (2 * math.pi)) ** 4)
    return {
        "registration_sites": nr, "relay_depth_one_way": nx + ny // 2 + nz - 3,
        "variance_with_finite_window": float(variance), "optimal_lambda": lam,
        "max_abs_local_pulse_area": float(lam * abs(weights).max()),
        "local_ramsey_parity_gap": float(gap),
        "ramsey_field_work": float(lam ** 2 * (omega * density).sum() / 2),
        "imaginary_axis_coherence_response": float(gap) / 2,
    }


def calculate():
    cfg = read("inputs.json")
    old = read(cfg["previous_window"])["histories"]
    meter = read(cfg["previous_meter"])
    params = read(cfg["geometry"])
    light = read(cfg["light"])
    a = params["initial_spacing_times_mass"]
    k = meter["dimensionless_lattice_wavenumber"]
    q = light["axial_continuum_wavenumber_over_mass_in_pi"] * math.pi
    assert abs(k - 2 * math.sin(q * a / 2) / a) < 1e-12
    out = {}
    for name, axes in read(cfg["shapes"])["rectangles_in_inverse_higgs_mass"].items():
        lengths = [*axes, params["normal_length_in_inverse_mass"]]
        volume = math.prod(lengths)
        sizes, density, pressures, var, work_sum = spectrum(lengths, a)
        lam = 2 / math.sqrt(var)
        norm = math.sqrt(2 * k * volume)
        cx = [(-1j * k - np.expm1(sign * 1j * q * a) / a) / norm
              for sign in [1, -1]]
        cy = -1j * k / norm
        xy = np.conj(cx[0] * cx[1]) * cy ** 2
        gap = float(2 * abs(xy.imag) * lam ** 4 * math.exp(-2))
        assert abs(xy.real) < 1e-14 * abs(xy.imag)
        comm = 2 * (math.cos(q * a) - 1) / (a * volume)
        extra_density = density - 2 * k / volume
        original_density = (cfg["work_units_per_site"] / a ** 3
                            + meter["histories"][name]["added_energy_over_m"] / volume)
        out[name] = {
            "grid": sizes, "volume": volume,
            "truncated_remote_commutator_over_i": comm,
            "full_remote_commutator_over_i": 0,
            "full_near_commutator_over_i": -1 / a ** 4,
            "extra_rms_uncertainty_product_lower": abs(comm) / 2,
            "maxwell_vacuum_density": density,
            "maxwell_vacuum_pressures": pressures,
            "extra_vacuum_density": extra_density,
            "extra_vacuum_dp_xy": pressures[0] - pressures[1],
            "new_initial_H_without_additional_ramsey_load":
                old[name]["initial_H_over_m"] * math.sqrt(1 + extra_density / original_density),
            "single_port_vacuum_variance": var,
            "optimal_lambda": lam, "local_phase_contrast": gap,
            "per_mean_allowance_for_half_gap": gap / 4,
            "ramsey_field_mean_work": lam ** 2 * work_sum / 2,
            "old_terminal_allowance_over_gap": light["terminal_mean_read_error_per_menu"] / gap,
            "regional_flat_pulse": regional_port(
                sizes, a, q, k, volume, cfg["regional_ramsey_window_over_inverse_mass"], xy),
        }
    return out


def close(got, want):
    if isinstance(got, dict):
        return got.keys() == want.keys() and all(close(v, want[k]) for k, v in got.items())
    return np.allclose(got, want, rtol=5e-12, atol=1e-22)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    got = calculate()
    if args.check:
        assert close(got, read("results.json"))
        print("2871 local Maxwell port and complete source OK")
    else:
        (HERE / "results.json").write_text(json.dumps(got, indent=2) + "\n", encoding="utf-8")
