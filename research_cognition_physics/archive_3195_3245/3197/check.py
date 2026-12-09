"""Finite cubic diamond sample and separately labelled continuum projections."""
import argparse
from collections import Counter, defaultdict
from itertools import combinations
import json
import math
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
DATA = json.loads((HERE / "inputs.json").read_text(encoding="utf-8"))


def network():
    vertices = DATA["tetrahedron_A_origins"]
    tetra = np.array(vertices, dtype=int)
    direction = np.array(DATA["A_to_B_vectors"], dtype=int)
    keys, edges, adjacency = {}, [], defaultdict(list)
    for i, pos in enumerate(tetra):
        for d in direction:
            key = tuple((pos + d) % DATA["fcc_period_in_quarter_a"])
            j = keys.setdefault(key, 4 + len(keys))
            e = len(edges)
            edges.append((i, j, d, (pos + d / 2) / 4))
            adjacency[i].append((j, e, d))
            adjacency[j].append((i, e, -d))
    loops = {}
    def walk(start, here, visited, path, shift):
        if len(path) == 6:
            if here == start and not np.any(shift):
                key = tuple(sorted(path))
                loops[key] = tuple(path)
            return
        for target, e, delta in adjacency[here]:
            if target in visited and (len(path) != 5 or target != start):
                continue
            walk(start, target, visited | {target}, path + [e], shift + delta)
    for start in range(4):
        walk(start, start, {start}, [], np.zeros(3, dtype=int))
    branch_masks = [(sum(1 << edge for edge in loop[::2]), sum(1 << edge for edge in loop[1::2]))
                    for loop in loops.values()]
    ice = defaultdict(list)
    incidence = [sum(1 << e for _, e, _ in adjacency[i]) for i in range(8)]
    for ones in combinations(range(16), 8):
        basis = sum(1 << j for j in ones)
        if any((basis & mask).bit_count() != 2 for mask in incidence):
            continue
        # Flux uses S^z = +/-1/2, orientation A to B; sum d over all oriented bonds is zero.
        disp = sum((edges[e][2] for e in ones), np.zeros(3, dtype=int))
        assert np.all(disp % 4 == 0)
        ice[tuple(disp // 4)].append(basis)
    return edges, branch_masks, ice


def block(bases, masks, potential):
    labels = {s: index for index, s in enumerate(bases)}
    h = np.zeros((len(bases), len(bases)))
    for i, state in enumerate(bases):
        for left, right in masks:
            part = state & (left | right)
            if part in (left, right):
                j = labels[state ^ (left | right)]
                h[i, j] -= 1
                h[i, i] += potential
    assert np.allclose(h, h.T)
    return h


def spin_line(edges, bases, h, reciprocal, direction):
    e, v = np.linalg.eigh(h)
    assert e[1] - e[0] > 1e-9
    axis = np.array(direction)
    unit = axis / np.linalg.norm(axis)
    form = np.array([np.dot(edge[2], unit) / math.sqrt(3)
                     * np.exp(2j * math.pi * np.dot(reciprocal, edge[3])) for edge in edges])
    amplitudes = np.array([sum(((s >> i & 1) - .5) * f for i, f in enumerate(form))
                           for s in bases]) / math.sqrt(len(edges))
    coeff = v.conj().T @ (amplitudes * v[:, 0])
    grouped = Counter()
    for energy, amp in zip(e, coeff):
        if abs(amp) > 1e-9:
            grouped[round(float(energy - e[0]), 8)] += float(abs(amp) ** 2)
    assert abs(sum(grouped.values()) - sum(abs(amplitudes * v[:, 0]) ** 2)) < 1e-12
    return [{"energy_g": f, "integrated_weight": round(w, 10)} for f, w in sorted(grouped.items())]


def run():
    edges, rings, ice = network()
    zero = ice[(0, 0, 0)]
    h0 = block(zero, rings, 0)
    energy = np.linalg.eigvalsh(h0)[0]
    mobile = ice[(1, 0, 0)]
    hm = block(mobile, rings, 0)
    assert np.linalg.norm(h0) == 0
    assert np.allclose(np.linalg.eigvalsh(hm), [-4,0,0,0,0,0,0,4])
    assert np.allclose(hm @ hm @ hm, 16*hm)
    bins = {}
    for phi, bases in ice.items():
        h = block(bases, rings, 0)
        g = np.linalg.eigvalsh(h)[0]
        rk = np.linalg.eigvalsh(block(bases, rings, 1))[0]
        assert abs(rk) < 1e-9
        signature = str(sum(int(f) ** 2 for f in phi))
        bins.setdefault(signature, set()).add((len(bases), round(float(g - energy), 9)))
    bins = {k: sorted([list(x) for x in b]) for k, b in sorted(bins.items())}
    spectra = {}
    for k, d in [([1,0,0],[0,1,0]), ([1,0,0],[0,0,1]), ([1,0,0],[1,0,0]),
                 ([0,1,0],[0,0,1]), ([1,1,0],[0,0,1])]:
        spectra[f"k{k},axis{d}"] = spin_line(edges, mobile, hm, k, d)
    charge, charge_scatter = DATA["Pace_ED_unit_charge_over_sqrt_ag"]
    velocity, velocity_scatter = DATA["Pace_ED_velocity_over_ag_hbar"]
    sx, sy, sz = DATA["long_box_in_a"]
    def flux_gap(phi):
        sides = np.array([sx, sy, sz])
        return 2 * math.pi * charge ** 2 * np.sum((np.array(phi) * sides) ** 2) / (sx*sy*sz)
    dk = 2 * math.pi / sz
    # Canonical D has unit charge Gauss flux. Fourier transform carries 1/sqrt(volume).
    U = 4 * math.pi * charge ** 2
    wt = velocity * dk / (2*U)
    magnetic_over_electric = 4 * math.pi**2 * velocity**2 / U**2
    assert abs(magnetic_over_electric - (velocity / (2*charge**2))**2) < 1e-12
    qmc, qmc_width = DATA['Benton_QMC_zero_point_velocity_over_ag_hbar']
    return {
        "round":3197, "exact_periodic_16_spin_cell":{"spins": len(edges), "hexagons":len(rings),
            "ice_states": sum(map(len,ice.values())), "flux_sectors":len(ice),
            "zero_flux_dimension":len(zero), "zero_flux_ground_energy_g":round(float(energy),9),
            "dimension_and_energy_relative_to_zero_flux_by_squared_flux":bins, "local_axis_spin_pole_sums_prepared_flux_100":spectra},
        "long_wavelength_projected_values_not_new_material_measurements":{
            "alpha":round(charge ** 2 / velocity,8), "lambda0_unitflux_cube_gap_times_L_g_a": round(U/2,9),
            "magnetic_to_electric_unit_flux_energy_ratio":round(magnetic_over_electric,8),
            "magnetic_z_flux_gap_g":round(magnetic_over_electric*flux_gap([0,0,1]),9),
            "Benton_QMC_velocity_minus_Pace_ED_over_combined_shape_scales":round((qmc-velocity)/math.hypot(qmc_width,velocity_scatter),7),
            "electric_stiffness_U_over_g_a":round(U,9),"magnetic_gradient_stiffness_over_g_a":round(velocity**2 / U,9),
            "box_flux_x_gap_g":round(flux_gap([1,0,0]),9),"box_flux_z_gap_g":round(flux_gap([0,0,1]),9),
            "smallest_z_photon_energy_g_leading":round(velocity*dk,9),
            "canonical_transverse_D_mode_weight_units_a_minus1":round(wt,9),
            "shape_spread_box_for_weight_not_confidence":[round((velocity-velocity_scatter)*dk/(8*math.pi*(charge+charge_scatter)**2),9),
                round((velocity+velocity_scatter)*dk/(8*math.pi*(charge-charge_scatter)**2),9)]}}


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    args=parser.parse_args()
    value=run()
    path=HERE/"results.json"
    if args.check:
        assert json.loads(path.read_text(encoding="utf-8")) == value
        print("3197 OK: microscopic ice spectrum and independent low-energy flux/directional predictions")
    else:
        path.write_text(json.dumps(value,indent=2)+"\n",encoding="utf-8")
