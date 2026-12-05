"""Local reaction blindness, a cross-height isotope-work assay and a complete seed work store."""
import argparse
import hashlib
import importlib
import json
from pathlib import Path
import sys

import numpy as np


HERE = Path(__file__).resolve().parent


def seed_isometry():
    source = json.loads((HERE.parent / "../archive_1893_1929/1918" / "inputs.json").read_bytes())["seed"]
    seed_dir = HERE.parents[2] / "猜想" / "知行闭环的分化与物质生成猜想" / "闭环分化验证"
    sys.path.insert(0, str(seed_dir))
    try:
        seed = importlib.import_module(Path(source).stem).ENCODE
    finally:
        sys.path.pop(0)
    frame = np.array([[1, 1], [1j, -1j]]) / np.sqrt(2)
    birth = np.kron(frame, frame).conj().T @ seed @ frame
    assert np.allclose(birth, np.eye(4)[:, [1, 2]])
    return birth


def store_roundtrip(config, step):
    birth = seed_isometry()
    levels, start = config["levels"], config["initial"]
    gap, reference = config["gap"], config["reference_energy"]
    dwell, phase = config["dwell_time"], config["paid_extra_phase"]
    # Joint basis (home/away, first child's sign, finite store balance).
    size = 4 * levels
    indices = np.arange(size).reshape(2, 2, levels)
    label = np.tile(np.arange(levels), 4)
    energy = np.empty(size)
    move = np.eye(size)
    for branch, sign in enumerate((1, -1)):
        for balance in range(levels):
            home, away = indices[:, branch, balance]
            energy[home] = reference + balance*gap
            energy[away] = reference + (balance+sign*step)*gap
            after = balance-sign*step
            if 0 <= after < levels:
                partner = indices[1, branch, after]
                move[[home, partner]] = move[[partner, home]]
    assert np.array_equal(move @ move, np.eye(size))
    assert np.allclose(energy[:, None]*move, move*energy[None, :])
    embed = np.zeros((size, 2), complex)
    embed[indices[0, :, start]] = birth[[1, 2]]
    held = move @ embed
    assert np.allclose(held.conj().T @ held, np.eye(2))
    paid = np.array([start - np.average(label, weights=abs(held[:, k])**2) for k in (0, 1)])
    drift = np.exp(-1j*energy*dwell)
    returned = embed.conj().T @ move @ (drift[:, None]*held)
    normalized = np.exp(1j*(reference+start*gap)*dwell)*returned
    assert np.allclose(normalized, np.eye(2))
    marked = np.exp(-1j*phase*label)
    with_kick = embed.conj().T @ move @ ((drift*marked)[:, None]*held)
    eigenvalues = np.diag(with_kick)
    observed = np.angle(eigenvalues[0]*eigenvalues[1].conj())
    assert np.isclose(observed, 2*step*phase)
    return {"store_quanta_paid_at_separation_by_sign": paid,
            "return_fidelity_for_Bell_partner": abs(np.trace(normalized)/2)**2,
            "relative_phase_complete_free_dwell": np.angle(normalized[0, 0]*normalized[1, 1].conj()),
            "relative_phase_with_calibrated_store_kick": observed,
            "ignoring_store_would_predict_relative_phase": -2*step*gap*dwell}


def calculate(spec):
    species = spec["species"]
    rows = np.zeros((len(spec["captures"]), len(species)), dtype=int)
    for row, (neutron, target, product) in zip(rows, spec["captures"]):
        row[species.index(neutron)] -= 1
        row[species.index(target)] -= 1
        row[species.index(product)] += 1
    # Constant columns pick the neutron increment and the three target baselines.
    basis = np.array([[1, 0, 1, 0, 1, 0, 1], [0, 1, 1, 0, 0, 0, 0],
                      [0, 0, 0, 1, 1, 0, 0], [0, 0, 0, 0, 0, 1, 1]]).T
    rank = np.linalg.matrix_rank(rows)
    assert np.array_equal(rows @ basis, np.zeros((3, 4), int))
    assert np.linalg.matrix_rank(basis) == len(species) - rank == 4
    for charge in ("neutron_counts", "atomic_numbers"):
        assert not np.any(rows @ np.array(spec[charge]))
    capture = json.loads((HERE / spec["capture_calibration"]).read_bytes())
    wl = {name: values[0] for name, values in capture["binding_wavelength_pm"].items()}
    h, c, joule = spec["h_J_s"], spec["c_m_s"], spec["J_per_eV"]
    q_diff = (h*c/joule)*1e12*(1/wl["S"] - 1/wl["Si"])
    clock = spec["illustrative_clock_difference"]
    delta_lapse = clock["height_m"]*clock["g_m_s-2"]/c**2
    return {"capture_rows": rows, "number_independent_local_constraints": rank,
            "remaining_cross_height_offsets": int(len(species)-rank), "exact_kernel_basis": basis,
            "Q_S_minus_Q_Si_eV": q_diff, "illustrative_lapse_difference": delta_lapse,
            "predicted_S_minus_Si_differential_lift_work_eV": -delta_lapse*q_diff,
            "seed_closed_and_split": {str(step): store_roundtrip(spec["store"], step) for step in (0, 1)}}


def portable(value):
    if isinstance(value, dict):
        return {key: portable(item) for key, item in value.items()}
    if isinstance(value, np.ndarray):
        return value.tolist() if value.dtype.kind == "i" else [portable(v) for v in value]
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, (float, np.floating)):
        return float(f"{value:.11g}") if abs(value) > 1e-24 else 0.0
    return value


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    result = portable(calculate(json.loads((HERE / "inputs.json").read_bytes())))
    wire = json.dumps(result, indent=2, sort_keys=True) + "\n"
    if args.check:
        assert result == json.loads((HERE / "results.json").read_bytes())
        print("1940 reaction offsets and closed birth", hashlib.sha256(wire.encode()).hexdigest()[:12])
    else:
        print(wire, end="")
