"""Cross-calibrate one-photon recombination in the filled four-orbital lattice."""
import argparse
import itertools
import json
from pathlib import Path

import numpy as np


BASE = Path(__file__).resolve().parent


def second_quantized(basis, row, column):
    """Fermionic c†_row c_column in a fixed-number sector."""
    index = {mask: i for i, mask in enumerate(basis)}
    matrix = np.zeros((len(basis), len(basis)))
    for j, mask in enumerate(basis):
        if not mask & (1 << column):
            continue
        removed = mask ^ (1 << column)
        if removed & (1 << row):
            continue
        before = (mask & ((1 << column)-1)).bit_count()
        after = (removed & ((1 << row)-1)).bit_count()
        matrix[index[removed | (1 << row)], j] = (-1)**(before+after)
    return matrix


def fock_check(u, v, d):
    # Four orbitals at the vacancy momentum and four at the electron momentum.
    # All other filled orbitals are unchanged in this matrix element.
    pauli_x = np.array([[0., 1.], [1., 0.]])
    pauli_y = np.array([[0., -1j], [1j, 0.]])
    plus = np.array([[1, 1], [1, -1]])/np.sqrt(2)
    bands = np.kron(plus, plus)
    local_j = [
        np.kron(pauli_y, np.eye(2)) * (u[0]*d[0]-v[0]*(1-d[0])),
        np.kron(np.eye(2), pauli_y) * (u[1]*d[1]-v[1]*(1-d[1])),
    ]
    parity = np.kron(pauli_x, pauli_x)
    for current in local_j:
        np.testing.assert_allclose(parity @ current @ parity, -current)
    basis = [mask for mask in range(256) if mask.bit_count() == 2]
    sea = np.zeros(len(basis))
    sea[basis.index((1 << 0) | (1 << 4))] = 1
    excited = second_quantized(basis, 6, 0) @ sea
    amplitudes = []
    for current in local_j:
        vertex = bands.T @ current @ bands
        emission = np.zeros((len(basis), len(basis)), dtype=complex)
        for r, s in itertools.product(range(4), repeat=2):
            emission += vertex[r, s] * second_quantized(basis, r, s+4)
        amplitudes.append(abs(sea @ emission @ excited)**2)
        assert abs(sea @ emission @ sea) < 1e-14
    return np.array(amplitudes)


def compute(options):
    model = json.loads((BASE/options["previous_parameters"]).read_text(encoding="utf8"))
    previous = json.loads((BASE/options["previous_scattering"]).read_text(encoding="utf8"))
    L, a = model["length_in_unit_cells"], model["fine_grid_spacing"]
    c = np.sqrt(model["field_electric"] * model["field_magnetic"])
    u, v = np.array(model["intracell_hop_xy"]), np.array(model["intercell_hop_xy"])
    tz = model["hop_z"]
    j, time = options["photon_mode"], options["hold_time"]
    q = 2*np.pi*j/L
    dispersion = lambda k: 2*c/a*np.abs(np.sin(k*a/2))
    omega = dispersion(q)
    x_gap = 2*(u[0]+v[0])
    sine = (omega-x_gap)/(4*tz*np.sin(q/2))
    assert abs(sine)<1
    hole = np.arcsin(sine)-q/2
    m = round(hole*L/(2*np.pi))
    twist = L*hole - 2*np.pi*m
    electron = hole+q
    separation = x_gap+2*tz*(np.cos(hole)-np.cos(electron))
    np.testing.assert_allclose(separation, omega, atol=1e-13)
    # Compare all axial two-photon mode pairs, including crystal Umklapp and opposite signs.
    fine_N = round(L/a)
    modes = np.arange(-fine_N//2, fine_N//2)
    pairs = [(s, h) for s in modes for h in range(int(-fine_N//2+(j-s+fine_N//2)%L),
                                                  int(fine_N//2), L)
             if s and h and (s+h-j)%L == 0]
    detunings = np.array([dispersion(2*np.pi*s/L)+dispersion(2*np.pi*h/L)-omega for s,h in pairs])
    nearest = pairs[int(np.argmin(detunings))]
    assert min(detunings)>0 and set(nearest)=={1,j-1}
    speed_bound = np.linalg.norm([v[0], v[1], 2*tz])
    assert speed_bound<c
    valence_max = -(u-v).sum()+2*tz
    upper_min = min(u[0]-v[0]-(u[1]+v[1]), u[1]-v[1]-(u[0]+v[0]))-2*tz
    results = {"photon_q": q, "photon_omega": omega, "hole_p": hole, "electron_p": electron,
               "hole_grid_index": int(m), "total_z_twist_rad": twist,
               "valence_max": valence_max, "empty_band_min": upper_min, "speed_bound": speed_bound,
               "gauge_low_speed": c, "minimal_axial_two_photon_excess": min(detunings),
               "minimizing_two_axial_indices_sorted": sorted(int(s) for s in nearest)}
    area = previous["pinned_source"]["inferred_g2_times_electric"]
    for label in ("main", "alternate"):
        row = previous[label]["modes"][str(j)]
        soft = previous["inverse_mass_xyz"][0]
        measured = row["amplitude_reduced_xy"][0]
        gap = row["virtual_gaps"][0]
        factor = 2/x_gap-2*gap/(gap**2-omega**2)
        strength = (measured-soft)/factor
        direct = fock_check(u, v, np.array(model[label+"_internal_lengths_xy"]))
        np.testing.assert_allclose(direct, [strength,0], atol=2e-12)
        squared = area*strength/(2*omega*L**3)
        results[label] = {"interband_strength_from_scattering": strength,
                          "from_fock_xy": direct.tolist(), "single_mode_matrix_element_abs": np.sqrt(squared),
                          "probability_leading_per_time_squared": squared,
                          "probability_at_registered_time": squared*time**2}
    results["one_photon_probability_ratio"] = (results["main"]["probability_at_registered_time"] /
                                               results["alternate"]["probability_at_registered_time"])
    assert abs(results["one_photon_probability_ratio"]-36)<1e-8
    return results


def check_values(value, stored):
    if isinstance(value, dict):
        assert value.keys() == stored.keys()
        for k in value:
            check_values(value[k], stored[k])
    else:
        np.testing.assert_allclose(value, stored, rtol=2e-11, atol=1e-24)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    value = compute(json.loads((BASE/"inputs.json").read_text(encoding="utf8")))
    target = BASE/"results.json"
    if args.check:
        check_values(value, json.loads(target.read_text(encoding="utf8")))
        print("3260 main OK")
    else:
        target.write_text(json.dumps(value, indent=2)+"\n", encoding="utf8")
