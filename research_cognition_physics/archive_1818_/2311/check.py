"""Labelled-carrier routing and a finite three-store exchange at one fixed dock."""
import argparse
from collections import deque
import hashlib
import json
import math
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
DOCK = 0
R, H = 0, 1
HOME = (0, 2)
STOPS = (H, R, H)


def shortest_route(edges):
    """One edge hop into a vacancy per step. A dock visit costs no rail hop."""
    start = (HOME, 0)
    parent = {start: None}
    todo = deque([start])
    while todo:
        key = todo.popleft()
        positions, stage = key
        if stage == len(STOPS) and positions == HOME:
            path = []
            while key is not None:
                path.append(key)
                key = parent[key]
            return path[::-1]
        for a, b in edges:
            for source, dest in ((a, b), (b, a)):
                if source not in positions or dest in positions:
                    continue
                moved = tuple(dest if site == source else site for site in positions)
                visit = stage < len(STOPS) and moved[STOPS[stage]] == DOCK
                next_key = moved, stage + int(visit)
                if next_key not in parent:
                    todo.append(next_key)
                    parent[next_key] = key
    return None


def contact(fock, index, amplitudes, pair, angle):
    """Exponentiate each fixed spectator-number block at the physical dock."""
    first, second = pair
    spectator = 3 - first - second
    total = sum(fock[0])
    updated = np.zeros_like(amplitudes)
    for spare in range(total + 1):
        count = total - spare
        rows = []
        for k in range(count + 1):
            occupation = [0, 0, 0]
            occupation[spectator] = spare
            occupation[first] = count-k
            occupation[second] = k
            rows.append(index[tuple(occupation)])
        offdiag = np.sqrt(np.arange(1, count+1) * np.arange(count, 0, -1))
        generator = np.diag(offdiag, 1) + np.diag(offdiag, -1)
        eig, vec = np.linalg.eigh(generator)
        updated[rows] = vec @ (np.exp(-1j*angle*eig) * (vec.T @ amplitudes[rows]))
    return updated


def dock_sequence(path, initial, angle):
    total = sum(initial)
    fock = [(w, r, total-w-r) for w in range(total+1) for r in range(total-w+1)]
    index = {state: i for i, state in enumerate(fock)}
    amp = np.zeros(len(fock), dtype=complex)
    amp[index[tuple(initial)]] = 1
    previous_stage = 0
    for pos, stage in path:
        if previous_stage == stage:
            continue
        carrier = pos.index(DOCK)
        assert carrier == STOPS[previous_stage]
        pair = (0, carrier+1)
        if stage == 1 or stage == 3:
            amp = contact(fock, index, amp, pair, (1 if stage==1 else -1)*math.pi/2)
        else:
            amp = contact(fock, index, amp, pair, math.pi/4)
            amp *= np.exp(2j*angle*np.array([v[1] for v in fock]))
            amp = contact(fock, index, amp, pair, -math.pi/4)
        previous_stage = stage
    np.testing.assert_allclose(np.vdot(amp, amp), 1, atol=2e-13)
    return dict(zip(fock, amp))


def calculate(cfg):
    previous = (HERE / cfg["file_source"]).read_bytes()
    assert hashlib.sha256(previous).hexdigest() == cfg["source_sha256"]
    old = json.loads(previous)
    initial = cfg["work_radiation_heat"]
    assert old["initial_measured_state"][2:] == initial
    line = [tuple(edge) for edge in cfg["main_track"]]
    assert shortest_route(line) is None
    path = shortest_route(line + [tuple(cfg["side_track"])])
    steps = len(path)-1
    assert steps == 16
    # Each hop of a nonempty carrier moves exactly one edge into a vacancy.
    for (before, _), (after, _) in zip(path, path[1:]):
        assert len(set(after)) == len(after) and sum(x!=y for x,y in zip(before,after)) == 1
    theta = math.asin(1/math.sqrt(initial[1]))
    amplitudes = dock_sequence(path, initial, theta)
    target = (2, 13, 1)
    probability = abs(amplitudes[target])**2
    assert abs(probability-old["extra_exchange"]["p_one_quantum"]) < 1e-9
    # Check the whole count distribution and rule out leakage to the mediator.
    for (work, rad, heat), value in amplitudes.items():
        expected = 0 if work != initial[0] else math.comb(14,heat)*(1/14)**heat*(13/14)**rad
        assert abs(abs(value)**2-expected) < 2e-13
    # Identity on a genuinely unknown W, including its phase relative to vacuum.
    for n in (0, 1, 2, 16):
        sector = dock_sequence(path, [n, 0, 0], theta)
        assert abs(sector[n,0,0]-1) < 2e-13
    return dict(round=2311, start_w_r_h=initial, fixed_line_visits_possible=False,
                shortest_one_siding_moves=steps, visited=[list(pos)+[stage] for pos,stage in path],
                designated_contact_moves=[i for i in range(1,len(path)) if path[i][1]!=path[i-1][1]],
                rail_counter_initial=[steps,0], rail_counter_final=[0,steps],
                one_transfer_given_ready_siding_and_socket=round(float(probability),10),
                old_heat_battery_change=0, work_store_change=0,
                claim_is_conditional=True, new_axioms=0)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    payload = (json.dumps(calculate(json.loads((HERE/"inputs.json").read_bytes())),
                          indent=2, allow_nan=False)+"\n").encode()
    path = HERE/"results.json"
    if args.check:
        if path.read_bytes() != payload:
            raise SystemExit("2311 result mismatch")
    else:
        with path.open("xb") as stream:
            stream.write(payload)
    print("2311", hashlib.sha256(payload).hexdigest()[:12])
