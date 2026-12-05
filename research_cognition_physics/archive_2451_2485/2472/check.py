"""Finite conserved records, their classical evidence and the partner that returns."""
import argparse
import hashlib
import importlib.util
import json
import math
from pathlib import Path
import sys

import numpy as np


HERE = Path(__file__).resolve().parent
SEED_DIR = HERE.parents[2] / "猜想/知行闭环的分化与物质生成猜想/闭环分化验证"
sys.path.insert(0, str(SEED_DIR))
import quantum_recursive_ports as original


def ready_pair():
    output, clock = original.tick(original.seed(0, 0), 0, 7)
    state = output[1, 0, 0, :2, :2, 0, 0, 0]
    y_axes = np.array([[1, 1], [1j, -1j]]) / np.sqrt(2)
    opposite_axes = y_axes[:, ::-1]
    amplitudes = y_axes.conj().T @ state @ opposite_axes.conj()
    np.testing.assert_allclose(amplitudes, np.eye(2) / np.sqrt(2), atol=2e-14)
    return clock, amplitudes


def paid_projection(factor, column_totals, opportunities):
    """The compact QR factor carries the real experiment's weighted scalar products."""
    normalized = np.asarray(factor)[:, :4]  # background columns first, signal last
    backgrounds, signal = normalized[:, :3], normalized[:, 3]
    beta = np.linalg.lstsq(backgrounds, signal, rcond=1e-12)[0]
    rem = signal - backgrounds @ beta
    info = rem @ rem
    empty_count = opportunities - sum(column_totals)
    assert empty_count > 0
    idle_row = -np.array([*column_totals[1:], column_totals[0]]) / math.sqrt(empty_count)
    fixed = np.vstack([normalized, idle_row])
    measured_beta = np.linalg.lstsq(fixed[:, :3], fixed[:, 3], rcond=1e-12)[0]
    closed_residual = fixed[:, 3] - fixed[:, :3] @ measured_beta
    predicted_beta = beta + (1 + beta) * info / (opportunities - info)
    closed_info = opportunities * info / (opportunities - info)
    np.testing.assert_allclose(measured_beta, predicted_beta, atol=2e-8)
    np.testing.assert_allclose(closed_residual @ closed_residual, closed_info, atol=1e-8)
    return info, closed_info, predicted_beta


def time_templates():
    path = HERE.parent / "2471/independent_check.py"
    spec = importlib.util.spec_from_file_location("frozen_argon_time_checks", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return np.column_stack([module.DATA[name][1] for name in
                            ("cevnspdf.txt", "brnpdf.txt", "delbrnpdf.txt", "bkgpdf.txt")])


def overlap_bounds(info, beta, opportunities, eta):
    # In a marked slot the relative direction is a convex combination of
    # 1 and the negative compensation coefficients. Include the return mark.
    bound = max(1, *np.abs(beta), info / opportunities)
    assert eta * bound < 1
    minimum_loss = eta ** 2 * info / (2 * opportunities)
    maximum_loss = (2 * minimum_loss) / (1 + math.sqrt(1 - (eta * bound) ** 2))
    return [math.exp(opportunities * math.log1p(-loss)) for loss in (maximum_loss, minimum_loss)]


def explicit_readout(templates, beta, opportunities, eta, amplitudes, width):
    occupied = templates.sum(axis=1)
    baseline = np.r_[occupied, opportunities - sum(occupied)]
    route_change = templates[:, 0] - templates[:, 1:] @ beta
    direction = np.r_[route_change, -sum(route_change)]
    high = (baseline + eta * direction) / opportunities
    low = (baseline - eta * direction) / opportunities
    assert min(*high, *low) > 0 and np.all(1 - eta * np.abs(beta) > 0)
    np.testing.assert_allclose([sum(high), sum(low)], [1, 1], atol=2e-14)
    # One explicit controlled routing, keeping the actual original Bell partner.
    pointer = np.stack([np.sqrt(high), np.sqrt(low)])
    wavefunction = amplitudes[:, :, None] * pointer[:, None, :]
    reduced = np.einsum("abi,cdi->abcd", wavefunction, wavefunction.conj())
    overlap = math.fsum(np.sqrt(high * low))
    np.testing.assert_allclose(2 * reduced[0, 0, 1, 1], overlap, atol=2e-14)
    final = math.exp(opportunities * math.log(overlap))
    log_ratio = np.log(high / low)
    span = opportunities * (max(log_ratio) - min(log_ratio))
    bins = math.ceil(span / width) + 1
    increment = width / (4 * opportunities)
    integers = np.rint((log_ratio - min(log_ratio)) / increment).astype(int)
    max_sum = opportunities * int(max(integers))
    public_max = max_sum // (2 * opportunities)
    return {"fixed_direction_information": float(sum(direction ** 2 / baseline)),
            "full_history_overlap": final, "balanced_pair_return": (1 + final) / 2,
            "ideal_final_likelihood_register_bits": (bins - 1).bit_length(),
            "integer_accumulator_bits": max_sum.bit_length(),
            "finite_rounded_public_register_bits": public_max.bit_length(),
            "finite_loglikelihood_range_width": float(span)}


def run():
    config = json.loads((HERE / "inputs.json").read_bytes())
    L = config["opportunities"]
    eta = config["branch_contrast"]
    width = config["log_likelihood_bin_width"]
    clock, amplitudes = ready_pair()
    previous = json.loads((HERE / config["parent_public_calibration"]).read_bytes())
    projections = {}
    for name in ("energy+F90+time", "time"):
        qr = previous["moments"][name]["whitened_qr_backgrounds_signal_and_candidates"]
        info, closed, beta = paid_projection(qr, previous["template_totals"], L)
        bounds = overlap_bounds(closed, beta, L, eta)
        projections[name] = {"open_information": info, "fixed_inventory_information": closed,
                             "background_compensation": beta.tolist(),
                             "visibility_bracket_from_moments": bounds,
                             "bell_fidelity_bracket": [(1 + x) / 2 for x in bounds],
                             "same_settings_time_record": explicit_readout(time_templates(), beta, L,
                                                                          eta, amplitudes, width)}
    coarse = projections["time"]
    time_record = coarse["same_settings_time_record"]
    np.testing.assert_allclose(time_record["fixed_direction_information"],
                               coarse["fixed_inventory_information"], atol=2e-8)
    assert coarse["visibility_bracket_from_moments"][0] < time_record["full_history_overlap"] < coarse["visibility_bracket_from_moments"][1]
    fine = projections["energy+F90+time"]
    assert fine["visibility_bracket_from_moments"][1] < fine["same_settings_time_record"]["full_history_overlap"]
    return {"round": 2472, "seed_tick": clock, "branch_contrast": eta, "slots": L,
            "registered_return_center": L - sum(previous["template_totals"]),
            "likelihood_overlap_ratio_upper": math.cosh(width / 4), "designs": projections}


def rounded(value):
    if isinstance(value, dict):
        return {key: rounded(item) for key, item in value.items()}
    if isinstance(value, list):
        return [rounded(item) for item in value]
    if isinstance(value, (float, np.floating)):
        return round(float(value), 8)
    return value


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    result = rounded(run())
    payload = (json.dumps(result, indent=2) + "\n").encode()
    saved = HERE / "results.json"
    if args.check:
        if result != json.loads(saved.read_bytes()):
            raise SystemExit("Finite inventory or coherence comparison differs from the saved result")
    else:
        saved.write_bytes(payload)
    print(hashlib.sha256(payload).hexdigest()[:12])
