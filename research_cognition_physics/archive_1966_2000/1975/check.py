"""Use the same physical one-to-two matrix on two stored rails; test complete amplitudes."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import runpy

import numpy as np


HERE = Path(__file__).resolve().parent
H, A, B = np.eye(3, dtype=complex)
D = (A + B) / math.sqrt(2)
D_MINUS = (A - B) / math.sqrt(2)
X = np.array([[0, 1], [1, 0]], complex)
Y = np.array([[0, -1j], [1j, 0]], complex)
Z = np.diag([1., -1.])


def projector(vector):
    return np.outer(vector, vector.conj())


def pulse(rail, area, phase):
    forward = np.exp(1j * phase) * np.outer(rail, H.conj())
    coupled = projector(H) + projector(rail)
    return (np.eye(3) + (math.cos(area) - 1) * coupled
            - 1j * math.sin(area) * (forward + forward.conj().T))


def route(phase, shift=0.):
    first = pulse(A, math.pi/2, phase)
    second = pulse(B, math.pi/4, phase + shift)
    return first @ second @ first


def rounded(value):
    return round(float(value), 10) or 0.0


def records(phase, visibility):
    # Bell state between the stock coupled to the predecessor and an untouched partner.
    low = np.kron(D, [1., 0.])
    high = np.kron(H, [0., 1.])
    cross = np.outer(low, high.conj())
    initial = (projector(low) + projector(high) + visibility*(cross+cross.conj().T))/2
    operator = np.kron(pulse(A, math.pi/4, phase) @ route(phase), np.eye(2))
    final = operator @ initial @ operator.conj().T
    readout = projector(H) - projector(A)
    xy = [np.trace(np.kron(readout, p) @ final).real for p in (X, Y)]
    assert abs(math.hypot(*xy) - visibility) < 1.e-12
    return [rounded(value) for value in xy]


def calculate(cfg):
    old = runpy.run_path(str(HERE / cfg["predecessor"]))["calculate"]()
    assert old["whole_map_max_residual_rounded_12_places"] == 0
    expected = -(np.outer(H, H) + np.outer(A, D) + np.outer(B, D_MINUS))
    square = np.eye(3)
    rows = []
    for phase in cfg["stable_phase_test_rad"]:
        mix = route(phase)
        assert np.allclose(mix, expected, atol=2e-13, rtol=0)
        assert np.allclose(mix @ mix, square, atol=2e-13, rtol=0)
        full = mix @ pulse(A, math.pi/2, phase) @ mix
        assert abs(np.vdot(D, full @ H) + 1j*np.exp(1j*phase)) < 1e-12
        assert abs(np.vdot(H, full @ D) + 1j*np.exp(-1j*phase)) < 1e-12
        rows.append({"phase":phase, "full_forward_and_reverse_probability":1.,
                     "returns":{str(vis):records(phase, vis) for vis in cfg["coherence_tests"]}})
    # A joint challenge on the actual ancestor and stock, each having its own partner.
    # V maps orthogonal physical child strings to orthogonal strings; restrict observables to that code.
    phi = np.array([1., 0., 0., 1.])/math.sqrt(2)
    phase_error = np.kron(Z, np.eye(2)) @ phi
    stock_in = np.column_stack((D, H))
    stock_out = route(0.) @ stock_in
    stock_ideal = -np.column_stack((A, H))
    assert np.allclose(stock_out, stock_ideal)
    combined = np.kron(phi, np.kron(stock_out, np.eye(2)) @ phi)
    wanted = np.kron(phi, np.kron(stock_ideal, np.eye(2)) @ phi)
    leaked = np.kron(phase_error, np.kron(stock_ideal, np.eye(2)) @ phi)
    full_ideal = abs(np.vdot(wanted, combined))**2
    full_leak = (abs(np.vdot(wanted, combined))**2 + abs(np.vdot(wanted, leaked))**2)/2
    assert abs(full_ideal-1)<1e-12 and abs(full_leak-.5)<1e-12
    split = cfg["source"]["half_minimum_separation_MHz"]
    gap = 2*split
    angular_per_ns = math.pi*gap/1000
    drift = []
    for delta in cfg["relative_route_phase_test_rad"]:
        probability = abs(np.vdot(A, route(.37, delta) @ D))**2
        assert abs(probability-math.cos(delta/2)**2)<1e-12
        drift.append([rounded(delta), rounded(probability)])
    err = cfg["error_example_only"]
    eps = err["per_pulse_area_error_rad"]
    axis = err["per_pulse_axis_error_rad"]
    times = {"one_quarter_turn":.25, "one_full_transfer":.5,
             "three_visits_routing":1.25, "routing_and_analysis":1.5,
             "logical_full_swap_seven_visits":3.}
    return {"predecessor_amplitude_columns_checked":old["old_material_two_reference_signs_two_target_signs_two_stock_signs"],
            "fitted_gap_MHz":gap,
            "ideal_resonant_dwell_ns":{key:rounded(turn*math.pi/angular_per_ns) for key,turn in times.items()},
            "relative_route_shift_and_even_collection":drift, "same_axis_tests":rows,
            "two_independent_Bell_inputs_joint_return_ideal_and_ancestor_leak":[rounded(full_ideal),rounded(full_leak)],
            "example_four_pulse_upper_probability_error":rounded(4*eps+2*(2+math.sqrt(2))*math.sin(axis/2)),
            "loss_over_fit_half_gap":rounded((cfg["source"]["port_loss_over_2pi_MHz"]+
                                               cfg["source"]["internal_loss_over_2pi_MHz"])/split)}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--check", action="store_true")
    opts = p.parse_args()
    output = calculate(json.loads((HERE/"inputs.json").read_bytes()))
    encoded = json.dumps(output, sort_keys=True, indent=2)+"\n"
    target = HERE/"results.json"
    if opts.check:
        if json.loads(target.read_bytes()) != output:
            raise SystemExit("1975 stored results differ")
    else:
        target.write_text(encoded, encoding="utf8")
    print("1975", hashlib.sha256(encoded.encode()).hexdigest()[:12])


if __name__ == "__main__":
    main()
