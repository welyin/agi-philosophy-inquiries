"""Use one local rotor on both the original loop and the resolved mechanical branch."""
import argparse
import json
import math
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
DATA = json.loads((HERE / "inputs.json").read_text(encoding="utf-8"))
ALPHA = 2 * math.pi * DATA["face_angle_r"] / DATA["original_Z12_order"]
RECOIL = DATA["rotor_energy_t"]


def design(q):
    n, sign = abs(q), int(np.sign(q))
    size = 4 + n
    detuning = DATA["intermediate_detuning_t"]
    onsite = np.zeros(size)
    indices = [1] + list(range(4, size))
    middle = detuning * np.eye(n - 1) + np.eye(n - 1, k=1) + np.eye(n - 1, k=-1)
    green = np.linalg.inv(middle)
    onsite[[indices[0], indices[-1]]] = green[0, 0]
    onsite[indices[1:-1]] = detuning
    displacement = np.zeros(size, dtype=int)
    displacement[4:] = sign * np.arange(1, n + 1)
    # Each directed edge is (start, end, integer momentum sent to rotor, background phase).
    edges = [(0, 1, 0, 0), (1, 2, 0, 0), (2, 3, q, q * ALPHA), (3, 0, 0, 0)]
    edges.extend((i, j, -sign, 0) for i, j in zip(indices, indices[1:]))
    return onsite, edges, displacement, indices


def frozen(onsite, edges, angle):
    matrix = np.diag(onsite).astype(complex)
    for i, j, impulse, offset in edges:
        amplitude = np.exp(1j * (offset + impulse * angle))
        matrix[j, i] = amplitude
        matrix[i, j] = amplitude.conjugate()
    return matrix


def branch_probe(onsite, displacement, chosen, t):
    matrix = np.diag((onsite + RECOIL * displacement ** 2)[chosen])
    matrix += np.eye(len(chosen), k=1) + np.eye(len(chosen), k=-1)
    values, vectors = np.linalg.eigh(matrix)
    state = vectors @ (np.exp(-1j * values * t) * vectors[0].conjugate())
    populations = abs(state) ** 2
    return {"leaf_transfer": populations[-1], "intermediate": sum(populations[1:-1]),
            "mean_rotor_recoil": -populations @ displacement[chosen]}


def projected(q, onsite, edges):
    def energies(x):
        return np.linalg.eigvalsh(frozen(onsite, edges, -ALPHA + x))
    values, vectors = np.linalg.eigh(frozen(onsite, edges, -ALPHA))
    occupation = abs(vectors[:, 0]) ** 2
    weights = [math.sqrt(occupation[j] * occupation[(j+1) % 4]) for j in range(4)]
    predicted = 2 * q ** 2 / sum(1 / w for w in weights)
    step = .001
    # Richardson refinement for the curvature of the actual ground branch.
    slope2 = lambda x: (energies(x)[0] + energies(-x)[0] - 2 * values[0]) / x ** 2
    measured = (4 * slope2(step / 2) - slope2(step)) / 3
    assert abs(measured - predicted) < 1e-7
    zero = max(min(abs(energies(a))) for a in np.linspace(-math.pi, math.pi, 39))
    assert zero < 2e-14
    return occupation, predicted, measured


def shifted(array, count):
    if not count:
        return array
    result = np.zeros_like(array)
    if count > 0:
        result[count:] = array[:-count]
    else:
        result[:count] = array[-count:]
    return result


def release(q, onsite, edges, displacements, angle, limit, steps):
    ell = np.arange(-limit, limit + 1)
    diagonal = onsite[:, None] + RECOIL * ell[None, :] ** 2
    vals, vecs = np.linalg.eigh(frozen(onsite, edges, angle))
    envelope = np.exp(-ell ** 2 / (4 * DATA['initial_rotor_rms_L'] ** 2) - 1j * ell * angle)
    envelope /= np.linalg.norm(envelope)
    initial = vecs[:, 0, None] * envelope
    state = initial.copy()
    dt = DATA['free_rotor_time_hbar_over_t'] / steps
    translations = [(i, j, d, np.exp(1j * off)) for i, j, d, off in edges]

    def rate(z):
        h = diagonal * z
        face_current = 0
        for i, j, d, amp in translations:
            moved = amp * shifted(z[i], d)
            h[j] += moved
            h[i] += amp.conjugate() * shifted(z[j], -d)
            if (i, j) == (2, 3):
                face_current = 2 * q * np.vdot(z[j], moved).imag
        return -1j * h, face_current

    integral = 0
    for _ in range(steps):
        first, j1 = rate(state)
        second, j2 = rate(state + dt * first / 2)
        third, j3 = rate(state + dt * second / 2)
        fourth, j4 = rate(state + dt * third)
        state += dt * (first + 2 * second + 2 * third + fourth) / 6
        integral += dt * (j1 + 2 * j2 + 2 * j3 + j4) / 6
    pop_after = abs(state) ** 2
    diff = pop_after - abs(initial) ** 2
    L = np.sum(diff * ell)
    internal = np.sum(diff * displacements[:, None])
    assert abs(pop_after.sum() - 1) < 1e-9
    assert abs(L + internal - integral) < 1e-9
    assert pop_after[:, [0, -1]].sum() < 1e-12
    return {"mechanical_recoil_hbar": L, "material_index_change": internal,
            "integrated_face_charge_current": integral,
            "initial_flux_clamped_energy_t": vals[0]}


def encode(d):
    return {k: round(float(v), 8) for k, v in d.items()}


def run():
    assert DATA['face_hopping_t'] == DATA['unit_branch_hopping_t'] == 1, 'This normalized graph uses identical calibrated bonds.'
    result = {}
    for q in DATA["charges"]:
        onsite, edges, indices, chosen = design(q)
        pop, predicted, curvature = projected(q, onsite, edges)
        released = {}
        for angle in DATA["holdout_mechanical_angles_rad"]:
            values = release(q, onsite, edges, indices, angle, DATA["max_L"], DATA["steps"])
            accurate = release(q, onsite, edges, indices, angle, DATA["max_L"]+6, DATA["steps"]*2)
            assert max(abs(values[k] - accurate[k]) for k in values) < 1e-8
            released[f"{angle:+.5f}"] = encode(accurate)
        result[str(q)] = {
            "branch_only_finite_pulse": encode(branch_probe(onsite, indices, chosen, DATA["isolated_branch_probe_time_hbar_over_t"])),
            "zero_total_flux_face_ground_populations": np.round(pop[:4], 9).tolist(),
            "matter_curvature_predicted_from_population_t": round(predicted, 8),
            "independent_twisted_spectrum_numerical_curvature_t": round(curvature, 7),
            "finite_release": released}
    return {"round":3194, "conditional_one_particle_results":result}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    result = run()
    path = HERE / "results.json"
    if args.check:
        assert json.loads(path.read_text(encoding="utf-8")) == result
        print("3194 OK: unit steps, conditioned flux curvature and finite mechanical recoil")
    else:
        path.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
