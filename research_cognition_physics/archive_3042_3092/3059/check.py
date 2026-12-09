"""Three-site conditional readout; --psd reproduces the frozen sufficient statistics."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent


def spectrum(source, path):
    stored = np.asarray(source["band_integrals_scaled_1e_minus45"])
    if path is None:
        return stored
    if hashlib.sha256(path.read_bytes()).hexdigest() != source["sha256"]:
        raise ValueError("GWTC-1 PSD checksum mismatch")
    data = np.loadtxt(path)
    f = data[:, 0]
    assert data.shape == (source["rows"], 4)
    assert (f[0], f[-1]) == (source["low_hz"], source["high_hz"])
    assert np.all(np.diff(f) > 0) and np.all(data[:, 1:] > 0)
    density = f[:, None] ** (-7 / 3) / data[:, 1:] * 1e-45
    cells = 0.5 * np.diff(f)[:, None] * (density[:-1] + density[1:])
    edges = source["band_edges_hz"]
    integral = np.array([cells[(lo <= f[:-1]) & (f[:-1] < hi)].sum(axis=0)
                         for lo, hi in zip(edges, edges[1:])])
    np.testing.assert_allclose(integral, stored, rtol=5e-12, atol=0)
    return integral


def ellipse(factors, ratio, angle_deg):
    angle = np.deg2rad(2 * (90 - angle_deg))
    plus, cross = factors.T
    major = plus * np.cos(angle) + cross * np.sin(angle)
    minor = -plus * np.sin(angle) + cross * np.cos(angle)
    return major + 1j * ratio * minor


def quadrature_ratio(inclination):
    c = np.cos(np.deg2rad(inclination))
    return 2 * c / (1 + c**2)


def run(psd_path):
    cfg = json.loads((HERE / "inputs.json").read_text(encoding="utf8"))
    folder = HERE / cfg["archive2329"]
    old = json.loads((folder / "results.json").read_text(encoding="utf8"))
    prior_inputs = json.loads((folder / "inputs.json").read_text(encoding="utf8"))
    responses = np.asarray(old["antenna_H_L_V_columns_plus_cross_vector_p_vector_q_breathing_longitudinal"])
    antenna = responses[:, :2]
    breathing = abs(responses[:, 4])
    obs = np.asarray(prior_inputs["published_detection_snr_2017"])
    bands = spectrum(cfg["spectrum"], psd_path)
    gains = np.sqrt(bands.sum(axis=0) / bands.sum(axis=0)[0])
    inclinations = cfg["radio"]["inclination_deg"]
    q_low, q_high = sorted(quadrature_ratio(i) for i in inclinations)
    q_center = quadrature_ratio(cfg["radio"]["illustrative_center_deg"])
    z = ellipse(antenna, q_center, cfg["radio"]["position_angle_east_of_north_deg"][0])
    circular = ellipse(antenna, 1, 90)
    base_ratio = abs(circular[1:] / circular[0])
    phase = abs(np.angle(circular[1:] / circular[0], deg=True))
    phase_tolerance = 2 * np.degrees(np.arcsin((1 - q_low) / (1 + q_low)))
    ratios = abs(z[1:] / z[0])
    center_snr = obs[0] * gains[1:] * ratios
    bounds_snr = obs[0] * gains[1:, None] * base_ratio[:, None] * [q_low, 1 / q_low]
    scalar = obs[0] * gains[1:] * breathing[1:] / breathing[0]
    for q in (q_low, q_high):
        for pa in np.linspace(0, 180, 121):
            sample = ellipse(antenna, q, pa)
            transfer = sample[1:] / sample[0]
            assert np.all(abs(transfer) >= q_low * base_ratio - 1e-12)
            assert np.all(abs(transfer) <= base_ratio / q_low + 1e-12)
            assert np.all(abs(abs(np.angle(transfer, deg=True)) - phase) <= phase_tolerance + 1e-10)
    assert np.all(abs(center_snr - obs[1:]) < 1)
    return {"ellipticity_min_max": [q_low, q_high], "noise_sensitivity_H_L_V": gains.tolist(),
            "ratio_abs_strain_LH_VH_center": ratios.tolist(),
            "absolute_phase_difference_LH_VH_center_deg": abs(np.angle(z[1:] / z[0], deg=True)).tolist(),
            "absolute_phase_all_PA_box_deg": np.column_stack((phase-phase_tolerance, phase+phase_tolerance)).tolist(),
            "H_calibrated_tensor_snr_L_V": center_snr.tolist(),
            "H_calibrated_tensor_snr_all_PA_box": bounds_snr.tolist(),
            "H_calibrated_single_breathing_snr_L_V": scalar.tolist(),
            "reported_snr_H_L_V": obs.tolist(), "reported_minus_tensor_L_V": (obs[1:]-center_snr).tolist(),
            "sensitivity_LH_VH_at_1024Hz_cutoff": np.sqrt(bands[:3].sum(axis=0)[1:] / bands[:3].sum(axis=0)[0]).tolist(),
            "reduced_source_and_phase_assumptions": "quadrupolar nonprecessing aligned jet, one fixed handedness up to conjugation"}


def check_saved(actual, saved):
    for key, value in actual.items():
        if isinstance(value, list):
            np.testing.assert_allclose(value, saved[key], rtol=2e-12, atol=1e-12)
        else:
            assert value == saved[key]
    assert actual.keys() == saved.keys()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--psd", type=Path)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    result = run(args.psd)
    if args.check:
        check_saved(result, json.loads((HERE / "results.json").read_text(encoding="utf8")))
        print("3059 checks passed")
    else:
        print(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False))
