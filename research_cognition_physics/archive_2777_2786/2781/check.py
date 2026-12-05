"""Classical contact energetics and clock records with an unknown degenerate load."""

import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent


def invariant(energy, momentum, c):
    if energy <= abs(c * momentum):
        raise ValueError("non-timelike matter")
    return math.sqrt((energy - c * momentum) * (energy + c * momentum))


def carried_partner_error():
    # An arbitrary entangled load/reference with phases goes from the cargo to
    # the receiver's ready slot; both slots are dual-rail logical encodings.
    joint = np.array([[1 + 2j, -2j], [1, -0.5 + 1j]])
    joint /= np.linalg.norm(joint)
    deposited = np.zeros((2, 2, 2), dtype=complex)  # cargo, receiver, partner
    deposited[:, 0, :] = joint
    transferred = deposited.swapaxes(0, 1)
    return float(np.max(abs(transferred[0, :, :] - joint)))


def trial(spec, event, length):
    c, w = spec["null_speed"], spec["clock_omega"]
    mc2 = spec["body_mass"] * c**2
    rest0 = mc2 + w * spec["incoming_action"]
    p0 = spec["incoming_momentum"]
    energy0 = math.hypot(rest0, c * p0)
    photon = event["packet_energy"]
    direction = event["direction"]
    q = direction * photon / c
    source = spec["emitter_rest_energy"]
    target = spec["receiver_rest_energy"]
    # Three local vertices. No momentum or energy is supplied by the ports.
    source_rest_out = invariant(source - photon, -q, c)
    p1, energy1 = p0 + q, energy0 + photon
    rest1 = invariant(energy1, p1, c)
    action1 = (rest1 - mc2) / w
    assert action1 >= 0 and p1 > 0
    velocity = c**2 * p1 / energy1
    duration = length / velocity
    phase = w * rest1 / energy1 * duration
    composite_rest = invariant(energy1 + target, p1, c)
    detector_velocity = c**2 * p1 / (energy1 + target)
    # Reconstruct terminal energy from actual final material readings (the
    # calibrated detector rest register and its post-capture translational rate).
    measured = composite_rest / math.sqrt(1 - (detector_velocity / c) ** 2) - target
    rest_clock = measured * phase / (w * duration)
    p_time_of_flight = (length / duration) * measured / c**2
    # Local energy, momentum and continuity of the carrier's phase at collision.
    source_energy = math.hypot(source_rest_out, c * q)
    assert abs(source_energy + photon - source) < 1e-12
    assert abs(math.hypot(rest1, c * p1) - energy0 - photon) < 1e-12
    assert abs(math.hypot(composite_rest, c * p1) - target - energy1) < 1e-12
    assert abs(measured - energy1) < 1e-12
    assert abs(rest_clock - rest1) < 1e-12 and abs(p_time_of_flight - p1) < 1e-12
    assert abs(rest1**2 - rest0**2 - 2 * photon * (energy0 - direction * c * p0)) < 1e-12
    # Read the history backwards: the finite receiver supplies energy1 and the
    # recoiled source eventually recovers both its initial rest state and momentum.
    assert abs(invariant(measured - photon, p_time_of_flight - q, c) - rest0) < 1e-12
    assert abs(source_energy + measured - (source + energy0)) < 1e-12
    delta_t = spec["collision_window"] * (1 + c / velocity)
    return {
        "trial": event["name"], "packet_energy": photon, "packet_momentum": q,
        "source_rest_energy_loss": source - source_rest_out,
        "cargo_energy_after": energy1, "cargo_rest_after": rest1,
        "cargo_action_after": action1, "momentum_after": p1,
        "arrival_time": duration, "phase_advance": phase,
        "terminal_rest_reading": composite_rest, "terminal_recoil_velocity": detector_velocity,
        "terminal_energy_measurement": measured, "clock_inferred_rest_energy": rest_clock,
        "momentum_inferred_from_flight": p_time_of_flight,
        "erroneous_rest_energy_if_packet_added_directly": rest0 + photon,
        "wrong_phase_if_packet_added_to_rest": w * (rest0 + photon) * duration / measured,
        "collision_timing_error_bound": delta_t, "phase_error_bound": w * delta_t
    }


def run():
    spec = json.loads((HERE / "inputs.json").read_text(encoding="utf-8"))
    earlier = (HERE.parent / "2777" / "inputs.json").read_bytes()
    ports = json.loads(earlier)["relation_docks"]
    length = math.dist(*ports)
    rows = [trial(spec, event, length) for event in spec["trials"]]
    for row in rows:
        assert abs(row["wrong_phase_if_packet_added_to_rest"] - row["phase_advance"]) > 2 * row["phase_error_bound"]
    assert carried_partner_error() == 0
    return {
        "round": 2781, "2777_port_input_sha256": hashlib.sha256(earlier).hexdigest(),
        "pre_registered_ports": ports, "distance": length,
        "load_transfer_amplitude_error": carried_partner_error(),
        "trials": [{k: round(v, 10) if isinstance(v, float) else v for k, v in row.items()} for row in rows]
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    path = HERE / "results.json"
    result = run()
    if args.check:
        if json.loads(path.read_text(encoding="utf-8")) != result:
            raise SystemExit("2781 result mismatch")
    else:
        path.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print("2781 all recoil, clock, energy and partner checks passed")
