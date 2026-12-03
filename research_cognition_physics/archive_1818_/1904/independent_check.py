"""Check the finite-box energy ledger and read two shells with one recoiling grating."""
import argparse
from collections import Counter
import itertools
import json
import math
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
SUPPORT_MASS = 100_000
COUPLING = 0.00005
DURATION = 100


def quadratic_shell(square):
    if square < 0:
        return []
    limit = math.isqrt(square)
    return [p for p in itertools.product(range(-limit, limit + 1), repeat=3)
            if sum(j*j for j in p) == square]


def shell_checks():
    # A triple with time-like mass exactly 3 must have three identical velocities.
    shells = []
    for cells in range(1, 25):
        if cells % 3:
            continue
        shell = quadratic_shell(2*(cells//3)**2 - 1)
        if shell:
            shells.append(cells)
    assert shells == [3, 9, 15, 21]
    units = quadratic_shell(1)
    fast = quadratic_shell(17)
    five_side = [sum(sum(p[i] for p in momenta)**2 for i in range(3))
                 for momenta in itertools.product(units, units, fast)]
    assert max(five_side) == 37 and quadratic_shell(41)
    return dict(cells_through_24=shells, five_cell_largest_light_side_p2=max(five_side),
                five_cell_heavy_side_p2=41, low_and_high_light_vector_counts=[len(units), len(fast)])


def paid_shear():
    gap = 2*math.sqrt(2)
    locations = np.array([0, 1/math.sqrt(8), 1])
    paid = 6*gap*(1-locations)
    common = 6*np.sqrt(2+16*locations**2) + paid
    defect = common[0]-common[1]
    assert math.isclose(common[0], common[2]) and math.isclose(defect, 6*(math.sqrt(2)-1))
    coupling = math.sqrt(5/32)*defect
    h = np.diag(common-common[0]) + coupling*(np.eye(3, k=1)+np.eye(3, k=-1))
    values, vec = np.linalg.eigh(h)
    u = (vec*np.exp(-4j*np.pi*values/defect)) @ vec.T
    assert np.linalg.norm(u[:, 0]+np.array([0, 0, 1])) < 1e-12
    assert np.linalg.norm(u[:, 2]+np.array([1, 0, 0])) < 1e-12
    return dict(added_energy=round(6*gap, 10), middle_detuning=round(defect, 10),
                common_arrival_probability=round(float(abs(u[2, 0])**2), 10))


def support_p(state):
    return -sum(px for _, px, _ in state)


def energy(state):
    recoil = support_p(state)
    kinetic_support = recoil**2 / (math.hypot(SUPPORT_MASS, recoil) + SUPPORT_MASS)
    return kinetic_support + math.fsum(math.sqrt((1 if species == 0 else 9) + px*px + py*py)
                                       for species, px, py in state)


def edges(state):
    occ = Counter(state)
    for (species, px, py), number in occ.items():
        for shift in (-2, 2):
            target = (species, px + shift, py)
            new = list(state)
            new.remove((species, px, py))
            new.append(target)
            yield tuple(sorted(new)), math.sqrt(number*(occ[target]+1))


def response(cells, material):
    scale = 1 if material == "six_K" else 3
    transverse = 0 if cells == 3 else 4
    positive = (0 if scale == 1 else 1, scale, scale*transverse)
    negative = (0 if scale == 1 else 2, -scale, -scale*transverse)
    start = tuple(sorted([positive, negative]*(3 if scale == 1 else 1)))
    assert math.isclose(energy(start), cells*2*math.sqrt(2))
    # Entire connected ball of graph radius two; no artificial periodic cutoff.
    basis = {start}
    for _ in range(2):
        basis |= {target for state in basis for target, _ in edges(state)}
    states = sorted(basis)
    index = {s: i for i, s in enumerate(states)}
    hamiltonian = np.diag([energy(s) - energy(start) for s in states])
    for col, state in enumerate(states):
        for target, factor in edges(state):
            if target in index:
                hamiltonian[index[target], col] += COUPLING*factor
    assert np.allclose(hamiltonian, hamiltonian.T, rtol=0, atol=1e-15)
    eigenvalues, vectors = np.linalg.eigh(hamiltonian)
    evolved = vectors @ (np.exp(-1j*DURATION*eigenvalues)*vectors[index[start], :])
    measured = [index[s] for s in states if support_p(s) == 2]
    amplitude = np.linalg.norm(evolved[measured])
    reads = [(energy(target)-energy(start), factor) for target, factor in edges(start)
             if support_p(target) == 2]
    first = math.sqrt(sum((COUPLING*factor*DURATION*np.sinc(delta*DURATION/(2*np.pi)))**2
                          for delta, factor in reads))
    x = 2*len(start)*COUPLING*DURATION
    first_error = x*x/2
    # True and restricted evolutions have identical first two Dyson terms on start.
    amplitude_error = 2*x**3/math.factorial(3)
    assert abs(amplitude-first) < first_error
    def probability_range(center, error):
        return [math.floor(max(0.0, center-error)**2*1e12)/1e12,
                math.ceil(min(1.0, center+error)**2*1e12)/1e12]
    return dict(shell_cells=cells, material=material, incoming_energy=round(energy(start), 9),
                recoil_detuning_and_occupation_factor=[[round(d, 9), round(f, 9)]
                                                       for d, f in sorted(reads)],
                first_order_certified_click_range=probability_range(first, first_error),
                cutoff_radius=2, cutoff_dimension=len(states), cutoff_click=round(amplitude**2, 12),
                full_space_click_outer_rounded=probability_range(amplitude, amplitude_error+1e-8),
                mean_switch_work_bound=round(2*len(start)*COUPLING, 9))


def run():
    rows = [response(n, material) for n in (3, 9) for material in ("heavy_pair", "six_K")]
    for heavy, light in zip(rows[::2], rows[1::2]):
        assert heavy["first_order_certified_click_range"][1] < light["first_order_certified_click_range"][0]
        assert heavy["full_space_click_outer_rounded"][1] < light["full_space_click_outer_rounded"][0]
    return dict(shell_test=shell_checks(), paid_shear=paid_shear(),
                support_mass=SUPPORT_MASS, g=COUPLING, T=DURATION,
                measured_support_momentum=2, two_window_responses=rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    options = parser.parse_args()
    result = run()
    path = HERE / "independent_results.json"
    if options.check:
        assert json.loads(path.read_bytes()) == result
    else:
        path.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print("1904 independent: four finite-volume recoil probabilities and energy shell tests passed")
