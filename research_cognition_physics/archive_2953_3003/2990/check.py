"""Exchange-pulse implementation of one quantum-link hopping cell and a triangular return."""
import argparse
import itertools
import json
import math
import subprocess
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
PI = math.pi


def read(path):
    return json.loads((HERE / path).read_bytes())


def ex(i, angle):
    return ("exchange", i, angle % (2*PI))


def z(i, angle):
    return ("z", i, math.remainder(angle, 2*PI))


def inverse(word):
    return [(kind, i, (-angle) % (2*PI) if kind == "exchange" else -angle)
            for kind, i, angle in reversed(word)]


def interleave(offset):
    order = list(range(8))
    goal = [i for j in range(4) for i in (j, j+4)]
    moves = []
    for position, label in enumerate(goal):
        k = order.index(label)
        while k > position:
            moves.append(ex(offset+k-1, PI))
            order[k-1:k+1] = order[k-1:k+1][::-1]
            k -= 1
    return moves


def rail_x(endpoint):
    offset = 8*endpoint
    moves = interleave(offset)
    return moves + [ex(offset+2*i, PI/2) for i in range(4)] + inverse(moves)


def half_phase(endpoint, phi):
    offset = 4 if endpoint == 0 else 8
    return [z(offset+i, phi) for i in range(4)]


def basis_change(axis):
    seq = []
    for site in (0, 1):
        if axis == "x":
            seq += half_phase(site, -PI/2) + rail_x(site) + half_phase(site, PI/2)
        else:
            seq += rail_x(site)
    return seq


def zz_word(theta):
    # Move every spin of the right endpoint through the entire left endpoint.
    # A left matter/half labels 0..3/4..7. B right half/matter labels 8..11/12..15.
    order = list(range(16))
    out, moves = [], []
    def sign(j):
        return 1 if j < 4 or j >= 12 else -1
    for k in range(8):
        for left in range(7+k, k-1, -1):
            a, b = order[left:left+2]
            assert a < 8 <= b
            alpha = theta/4 if sign(a)*sign(b) > 0 else PI-theta/4
            out += [ex(left, alpha), z(left, PI), ex(left, alpha), z(left, -PI)]
            moves.append(ex(left, PI))
            out.append(moves[-1])
            order[left:left+2] = [b, a]
    assert order == list(range(8, 16)) + list(range(8))
    return out + inverse(moves)


def cell(theta):
    out = []
    for coordinate in ("x", "y"):
        basis = basis_change(coordinate)
        out += inverse(basis) + zz_word(theta) + basis
    return out


class SpinSpace:
    def __init__(self, n_down):
        masks = np.array([sum(1 << j for j in js)
                          for js in itertools.combinations(range(16), n_down)])
        self.masks = masks
        self.index = {int(m): k for k, m in enumerate(masks)}
        self.down = [(masks & (1 << j)) != 0 for j in range(16)]
        self.pairs = []
        for j in range(15):
            a = np.flatnonzero(self.down[j] & ~self.down[j+1])
            b = np.array([self.index[int(masks[k]) ^ (3 << j)] for k in a], dtype=int)
            self.pairs.append((a, b))

    def run(self, word, initial):
        psi = initial.copy()
        for kind, j, angle in word:
            if kind == "z":
                psi[self.down[j]] *= np.exp(1j*angle)
            else:
                a, b = self.pairs[j]
                d = .5*np.expm1(1j*angle)*(psi[a]-psi[b])
                psi[a] += d
                psi[b] -= d
        return psi


def cell_check(word, theta):
    space = SpinSpace(2)
    # All endpoint colors, including the unused symmetric spin channel.
    rows = []
    for a, b, x, y in itertools.product(range(4), range(4), range(2), range(2)):
        ai = a + 4*x
        bi = b + 12 - 4*y
        rows.append(space.index[(1 << ai) | (1 << bi)])
    initial = np.zeros((len(space.masks), 64), complex)
    initial[rows, np.arange(64)] = 1
    target = initial.copy()
    for j in range(64):
        if j % 4 in (1, 2):
            k = j + (1 if j % 4 == 1 else -1)
            target[:, j] = math.cos(theta)*initial[:, j]-1j*math.sin(theta)*initial[:, k]
    actual = space.run(word, initial)
    residual = float(np.max(np.abs(actual-target)))
    assert residual < 2e-12
    # Critical for the triangular off branch: two occupied registers at A, B empty.
    idle_rows = np.flatnonzero((space.masks < 256) | ((space.masks & 255) == 0))
    idle = np.eye(len(space.masks), dtype=complex)[:, idle_rows]
    assert np.max(np.abs(space.run(word, idle)-idle)) < 2e-12
    return residual


def hop_matrix(theta, edge):
    h = np.eye(4, dtype=complex)
    h[edge:edge+2, edge:edge+2] = [
        [math.cos(theta), -1j*math.sin(theta)], [-1j*math.sin(theta), math.cos(theta)]]
    return h


def solve():
    cfg = read("inputs.json")
    u = read(cfg["old_carrier"])["finite_onsite_U"]
    tmax = read(cfg["old_ring"])["reference_hopping"]
    angles = [a*PI for a in cfg["hops_in_pi"]]
    words = [cell(theta) for theta in angles]
    residual = max(cell_check(w, t) for w, t in zip(words, angles))
    # Prefix length stores how many real oriented links have transferred.
    joint = np.eye(4, dtype=complex)
    for j, angle in enumerate(angles):
        joint = hop_matrix(angle, j)@joint
    weights = abs(joint[:, 0])**2
    forward = list(itertools.chain.from_iterable(words))
    times, cycles, ex_count, z_count = 0., 0, 0, 0
    max_angle = PI*(1-u/math.hypot(u, 4*tmax))
    for kind, _, value in forward + inverse(forward):
        if kind == "exchange":
            n = math.ceil(value / max_angle)
            tau = 2*PI*(1-value/(n*PI))/u
            cycles += n
            times += n*tau
            ex_count += 1
        else:
            z_count += 1
    # In the experiment at most four down spins, thus at most four double occupancies.
    dh = 4*cfg["onsite_error"]+2*cfg["hopping_error"]+cfg["per_compiled_rabi_hamiltonian_residual"]
    err = (times*dh + cycles*(4*u+2*tmax+dh)*cfg["per_rabi_clock_error"]
           + z_count*cfg["onsite_z_pulse_error"] + cfg["total_unmodelled_idle_routing_and_source_error"]
           + cfg["steered_phase_angle_error"])
    shot = math.sqrt(math.log(2*len(cfg["phase_settings_in_pi"])/cfg["family_alpha"])/(2*cfg["trials"]))
    margin = err+cfg["prep_and_read_probability_bias"]+shot
    rows = {}
    p = float(weights[3])
    for frac in cfg["phase_settings_in_pi"]:
        phase = np.exp(1j*frac*PI)
        op = np.diag([1, 1, 1, phase])
        echo = joint.conj().T @ op @ joint
        prob = float(abs(echo[0, 0])**2)
        expected = abs(1-p+p*phase)**2
        assert abs(prob-expected) < 1e-12
        rows[str(frac)] = prob
    mixed = p*p + (1-p)**2
    assert mixed-rows["1"] > 2*margin
    return dict(full_cell_residual=residual, path_probabilities=weights.tolist(),
                mean_energy_in_links=cfg["flux_gap"]*sum(j*w for j,w in enumerate(weights)),
                pulse_counts={"exchange": ex_count, "local_z": z_count, "rabi_cycles": cycles},
                exchange_time=times, local_z_time=z_count*cfg["onsite_z_duration"],
                coherent_return=rows, persistent_final_link_record_return=mixed,
                total_state_error=err, probability_halfwidth=margin,
                lower_separation_at_pi=mixed-rows["1"]-2*margin)


def compare(actual, saved):
    if isinstance(actual, dict):
        assert actual.keys() == saved.keys()
        for k in actual:
            compare(actual[k], saved[k])
    else:
        np.testing.assert_allclose(actual, saved, rtol=1e-10, atol=1e-12)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--check", action="store_true")
    g.add_argument("--write", action="store_true")
    args = p.parse_args()
    d = solve()
    target = HERE / "results.json"
    if args.write:
        with target.open("x", encoding="utf8") as out:
            out.write(json.dumps(d, indent=2)+"\n")
    else:
        compare(d, json.loads(target.read_bytes()))
        subprocess.run([sys.executable, "-B", str(HERE/"capacity.py"), "--check"], check=True)
        print("2990 physical 16-spin cell, triangular flux records and reverse-word readout verified.")
