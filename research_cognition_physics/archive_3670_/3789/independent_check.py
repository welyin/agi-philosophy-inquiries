"""Independent electronic work readout for a return pulse on the 7-flux sample."""
import argparse
import importlib.util
import json
import math
import os
import sys
from pathlib import Path

for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[key] = "1"
import numpy as np

HERE = Path(__file__).resolve().parent
sys.dont_write_bytecode = True
spec = importlib.util.spec_from_file_location("seven_flux", HERE / "../3787/check.py")
seven = importlib.util.module_from_spec(spec)
spec.loader.exec_module(seven)


def read(path):
    return json.loads((HERE / path).read_text(encoding="utf8"))


def thermal(energy, beta):
    w = np.exp(-beta * (energy - energy.min()))
    return w / w.sum()


def susceptibility(energy, p, beta, force, tol):
    gap = energy[None, :] - energy[:, None]
    frozen = abs(gap) < tol
    diagonal_mean = p @ np.diag(force).real
    variance = (np.sum(p[:, None] * abs(force)**2 * frozen)
                - diagonal_mean**2)
    upper = gap > tol
    virtual = 2 * np.sum((p[:, None] - p[None, :])[upper]
                          * abs(force[upper])**2 / gap[upper])
    return float(virtual), float(beta * variance)


def spectrum(energy, vectors, p, slope, freq, times, rises):
    # Each entry (n,m) has m above n. freq is V/h in cycles per ns.
    n, m = np.triu_indices(len(p), 1)
    gap = energy[m] - energy[n]
    matrix = vectors.conj().T @ slope @ vectors
    weight = (p[n] - p[m]) * gap * abs(matrix[n, m])**2
    output = {}
    for t in times:
        for r in rises:
            transfer = 2 * np.pi * freq * t * np.sinc(freq * gap * t) * np.sinc(freq * gap * r)
            output[f"{t},{r}"] = float(weight @ (transfer**2))
    return output


def pulse_probabilities(energy, vectors, h, observable, phase, q, t, freq):
    # The exponential of the alternative at fixed q is available by conjugation.
    levels, basis = np.linalg.eigh(h + np.diag(q * observable))
    phase_vector = np.exp(-1j * q * phase)
    overlap = vectors.conj().T @ (phase_vector[:, None] * basis)
    unitary = (overlap * np.exp(-2j * np.pi * freq * t * (levels-levels[0]))) @ overlap.conj().T
    transition = abs(unitary)**2
    assert np.max(abs(transition.sum(axis=0) - 1)) < 2e-11
    delta = energy[:, None] - energy[None, :]
    return transition, delta


def compute(cfg):
    old = read(cfg["sheet"])
    f = old["interaction_over_h_GHz"]
    sample = seven.Sample(cfg["flux_sector"], old, read(cfg["electrode"]))
    _, _, bare = sample.matrices(*cfg["fixed_twists_rad"])

    def site(xy):
        x, y = xy
        return sample.occ[:, x + sample.nx*y]

    a, b = site(cfg["A"]), site(cfg["B"])
    h = bare + np.diag(sample.u * a)
    source = b - a
    s = site(cfg["hidden_phase_site"])
    energy, vectors = np.linalg.eigh(h)
    ev_slope = vectors.conj().T @ (source[:, None] * vectors)
    slope_commutator = -1j * (s[:, None] - s[None, :]) * h
    q = cfg["amplitude_q"]
    rows = {}
    for scale in cfg["phase_slope_rad"]:
        deriv = np.diag(source) + scale * slope_commutator
        results = {}
        for t in cfg["hold_parameters_ns"]:
            results[t] = pulse_probabilities(energy, vectors, h, source, scale * s, q, t, f)
        for temp in cfg["temperature_K"]:
            beta = seven.HK * f * 1e9 / temp
            p = thermal(energy, beta)
            virtual, diagonal = susceptibility(energy, p, beta, ev_slope, cfg["energy_degeneracy_guard_V"])
            slopes = []
            for step in [-cfg["static_difference_step_q"], cfg["static_difference_step_q"]]:
                e, v = np.linalg.eigh(h + np.diag(step * source))
                slopes.append(float(thermal(e, beta) @ (abs(v)**2).T @ source))
            static = -(slopes[1]-slopes[0]) / (2*cfg["static_difference_step_q"])
            assert abs(static-virtual-diagonal) < 2e-5
            linear = spectrum(energy, vectors, p, deriv, f, cfg["hold_parameters_ns"], cfg["rise_times_ns"])
            records = {}
            for t, (transition, delta) in results.items():
                joint = transition * p
                mean = float(np.sum(joint * delta))
                variance = float(np.sum(joint * delta**2) - mean**2)
                half = cfg["energy_halfwidth_over_h_Hz"] / (f * 1e9)
                repetitions = variance / (half**2 * cfg["per_point_chebyshev_failure"])
                records[str(t)] = {"mean_over_h_Hz": mean * f * 1e9,
                                   "sd_over_h_Hz": math.sqrt(variance) * f * 1e9,
                                   "sufficient_starts_chebyshev": math.ceil(repetitions),
                                   "ratio_to_quadratic_pulse": mean/(q**2*linear[f"{t},0"])}
            rows[f"{scale},{temp}"] = {
                "nominal_isothermal_slope_minus_dD_dq": static,
                "nominal_virtual_slope": virtual,
                "nominal_population_slope": diagonal,
                "quadratic_work_V_over_peak_q_squared": linear,
                "rectangular_exact_at_registered_peak": records}
    return rows


def agrees(a, b):
    if isinstance(a, dict):
        return a.keys() == b.keys() and all(agrees(a[k], b[k]) for k in a)
    return math.isclose(a, b, rel_tol=5e-6, abs_tol=1e-7)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    result = compute(read("independent_inputs.json"))
    path = HERE / "independent_results.json"
    if parser.parse_args().check:
        assert agrees(result, read(path))
        print("3789 independent static response and cyclic source work reproduced")
    else:
        path.write_text(json.dumps(result, indent=2) + "\n", encoding="utf8")
