"""Native occupancy rail relay, ownership-gated echoes and material separation."""
import argparse
import json
from pathlib import Path

import numpy as np


def give_gate(state, pair, angle):
    """XY exchange: occupations equal are spectators; each pair is mixed once."""
    i, j = pair
    ids = np.arange(state.shape[0])
    take = ids[((ids >> i) & 1 != 0) & ((ids >> j) & 1 == 0)]
    other = take ^ ((1 << i) | (1 << j))
    out = state.copy()
    c, s = np.cos(angle), -1j * np.sin(angle)
    out[take] = c * state[take] + s * state[other]
    out[other] = s * state[take] + c * state[other]
    return out


def crossed(state, left, right, sign=1):
    for p in (0, 1):
        state = give_gate(state, (left[p], right[1-p]), sign * np.pi/2)
    return state


def arm(state, neighbor, angle):
    # Product S_(a,j) U_(j,b) S_(a,j)^dagger; operations applied right to left.
    for edge, time in [((2, neighbor), -np.pi/2),
                       ((neighbor, 3), angle), ((2, neighbor), np.pi/2)]:
        state = give_gate(state, edge, time)
    return state


def disable_flip(state, sign):
    # Product uses both b-neighbours. V_l and V_r commute.
    state = arm(state, 1, sign * np.pi/4)
    return arm(state, 5, sign * np.pi/4)


def signed_exposure(state, angle):
    state = disable_flip(state, -1)
    state = give_gate(state, (2, 3), angle / 2)
    state = disable_flip(state, 1)
    return give_gate(state, (2, 3), angle / 2)


def check_close(a, b, tol=2e-12):
    error = float(np.max(np.abs(a-b)))
    assert error < tol, error
    return error


def exp_x(t):
    return np.array([[np.cos(t), -1j*np.sin(t)],
                     [-1j*np.sin(t), np.cos(t)]])


def trial(initial, angle, owner_flip=False):
    # 8 rails, input 0:2, station 2:4, output 4:6, office ticket 6:8.
    # The office on the left connects via two crossed known edges to 0:2.
    if owner_flip:
        initial = give_gate(initial, (6, 7), np.pi/2)
    state = crossed(initial, (0, 1), (2, 3))
    # Physical credential temporarily moves to the cleared input pair.
    # Rail 6 is the initial holder. b_left receives occupation of rail 6.
    state = crossed(state, (6, 7), (0, 1))
    state = signed_exposure(state, angle)
    state = crossed(state, (6, 7), (0, 1), -1)
    state = crossed(state, (2, 3), (4, 5))
    return state


def word_columns(angle, handover):
    initial = np.zeros((256, 4), complex)
    final = np.zeros_like(initial)
    for bit in (0, 1):
        for address in (0, 1):
            col = 2*bit + address
            initial[(1 << (6+bit)) | (1 << address), col] = 1
            eventual = bit ^ int(handover)
            factor = 1j if handover else -1
            target = exp_x(angle) if eventual == 0 else np.eye(2)
            for result in (0, 1):
                final[(1 << (6+eventual)) | (1 << (4+result)), col] = (
                    factor * target[result, address])
    actual = trial(initial, angle, handover)
    return actual, final


def programs(angle, width):
    # Digital bits remain intact. The same known echoes produce each enabled gate.
    terms = []
    for z in range(2**width):
        matrix = np.eye(2, dtype=complex)
        for position in range(width):
            bit = (z >> (width-position-1)) & 1
            columns, _ = word_columns(angle / (2**(position+1)), False)
            rows = [(1 << (6+1-bit)) | (1 << (4+j)) for j in (0, 1)]
            picked = columns[np.ix_(rows, [2*(1-bit), 2*(1-bit)+1])]
            matrix = -picked @ matrix
        terms.append(matrix)
    return terms


def pair_receipt(b1, b2, rate, uses):
    delta = abs(b1-b2)
    gain = min(1, np.pi/(2*rate*delta*uses))
    phi = np.pi/2 - uses*rate*gain*(b1+b2)
    plus = np.array([1, 1]) / np.sqrt(2)
    out = []
    for b in (b1, b2):
        state = plus.astype(complex)
        pulse = np.diag(np.exp(1j*np.array([1, -1])*gain*rate*b))
        for _ in range(uses):
            state = pulse @ state
        state = np.diag([np.exp(1j*phi), 1]) @ state
        out.append(abs(plus @ state)**2)
    observed = abs(out[0]-out[1])
    bound = np.sin(min(uses*rate*delta, np.pi/2))
    check_close(observed, bound)
    return [uses, round(gain, 9), round(float(observed), 9)]


def run():
    errors = []
    for t in (-1.74, -0.23, 0, 0.29, 1.27):
        for transfer in (False, True):
            actual, target = word_columns(t, transfer)
            errors.append(check_close(actual, target))
            errors.append(check_close(actual.conj().T @ actual, np.eye(4)))
    # A coherent program with qubit partner: the exact block law preserves phases.
    rng = np.random.default_rng(2718)
    pair = rng.normal(size=(16,2)) + 1j*rng.normal(size=(16,2))
    pair /= np.linalg.norm(pair)
    direct, predicted = [], []
    width, exposure = 3, 0.63
    for z, block in enumerate(programs(exposure, width)):
        want = exp_x(exposure*z/(2**width))
        errors.append(check_close(block, want))
        direct.extend(block @ pair[2*z:2*z+2])
        predicted.extend(want @ pair[2*z:2*z+2])
    errors.append(check_close(np.array(direct), np.array(predicted)))
    rows = [pair_receipt(-0.13, 0.24, 0.73, n) for n in (1, 2, 4, 6, 9)]
    grid = [1 + int(np.floor(2*0.73*n*1.6/np.pi)) for n in (1, 4, 9, 27)]
    return {"round":2718, "rail_occupation_basis_size":256,
            "coherent_ticket_and_address_columns":4,
            "station_and_input_cleared_in_every_column":True,
            "secret_binary_settings_tested":8,
            "complete_matrix_checks":len(errors),
            "all_max_entry_errors_under_2e_minus_12": bool(max(errors) < 2e-12),
            "uses_common_gain_max_receipt_contrast":rows,
            "material_dimension_lower_bounds_for_B_1p6":dict(zip(["1","4","9","27"],grid)),
            "scope":"native exact matrix identities checked on holdouts; general bounds are analytic"}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    dest = Path(__file__).with_name("results.json")
    data = json.dumps(run(), ensure_ascii=False, indent=2)+"\n"
    if args.check:
        if dest.read_text(encoding="utf-8") != data:
            raise SystemExit("saved results differ")
    else:
        dest.write_text(data, encoding="utf-8", newline="\n")
    print("2718 results verified" if args.check else "2718 results written")
