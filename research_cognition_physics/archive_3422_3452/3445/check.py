"""Closed flux tubes, fixed-charge pair stiffness and axial work in a finite box."""
import argparse
import itertools
import json
import math
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
PLANES = ((0, 1), (1, 2), (2, 0))


def ring_levels(signs):
    h = np.zeros((4, 4))
    for i, sign in enumerate(signs):
        j = (i + 1) % 4
        h[i, j] = h[j, i] = -sign
    return np.linalg.eigvalsh(h)


def flux_geometry(cfg):
    shape = cfg["shape"]
    column = tuple(cfg["flipped_y_link_column_xy"])
    sites = list(itertools.product(*(range(n) for n in shape)))
    links = {(p, axis): (-1 if axis == 1 and p[:2] == column else 1)
             for p in sites for axis in range(3)}

    def next_site(p, axis):
        q = list(p)
        q[axis] = (q[axis] + 1) % shape[axis]
        return tuple(q)

    signs_by_face = {}
    columns = set()
    flux = {}
    for p in sites:
        for normal_index, (u, v) in enumerate(PLANES):
            signs = (links[p,u], links[next_site(p,u),v],
                     links[next_site(p,v),u], links[p,v])
            flux[p,normal_index] = math.prod(signs)
            key = (normal_index, signs)
            signs_by_face[key] = signs_by_face.get(key, 0) + 1
            if normal_index == 0 and math.prod(signs) == -1:
                columns.add(p[:2])
    bad_cubes = 0
    for p in sites:
        boundary = 1
        for idx, (u, v) in enumerate(PLANES):
            transverse = 3 - u - v
            boundary *= flux[p,idx] * flux[next_site(p,transverse),idx]
        bad_cubes += (boundary != 1)
    assert bad_cubes == 0 and len(columns) == 2
    flat_levels = ring_levels([1]*4)
    excess_by_plane = [0.0]*3
    flux_counts = [0]*3
    for (plane, signs), count in signs_by_face.items():
        excess_by_plane[plane] += count * (ring_levels(signs)[0] - flat_levels[0])
        flux_counts[plane] += count * (math.prod(signs) == -1)
    expected_excess = 2*shape[2]*(2-math.sqrt(2))
    assert np.allclose(excess_by_plane, [expected_excess, 0, 0], atol=1e-11)
    return {"flat_ring_spectrum": flat_levels.tolist(),
            "pi_ring_spectrum": ring_levels([1, 1, 1, -1]).tolist(),
            "flipped_links": sum(x < 0 for x in links.values()),
            "flux_counts_xy_yz_zx": flux_counts, "bad_cubes": bad_cubes,
            "xy_tube_origins": sorted(map(list,columns)),
            "unit_hopping_excess_xy_yz_zx": excess_by_plane,
            "total_ring_particles": 3*len(sites), "total_link_qubits": len(links)}


def pair_twist_control(cfg):
    length, number = cfg["pair_test_ring_sites"], cfg["pair_test_ring_number"]
    coupling = cfg["pair_exchange"]
    basis = [sum(1 << i for i in occ) for occ in itertools.combinations(range(length), number)]
    index = {b:i for i,b in enumerate(basis)}
    dicke = np.ones(len(basis))/math.sqrt(len(basis))

    def matrices(twist):
        h = np.zeros((len(basis), len(basis)), dtype=complex)
        current = np.zeros_like(h)
        for col, occ in enumerate(basis):
            for i in range(length):
                j = (i+1) % length
                right = ((occ >> i) & 1) - ((occ >> j) & 1)
                if right:
                    row = index[occ ^ (1 << i) ^ (1 << j)]
                    phase = np.exp(2j*right*twist/length)
                    h[col,col] += coupling
                    h[row,col] -= coupling * phase
                    current[row,col] -= coupling * phase * 2j*right/length
        return h, current

    zero, current = matrices(0)
    assert np.linalg.norm(zero@dicke) < 1e-13
    null_current = np.linalg.norm(current@dicke)
    twist = cfg["pair_test_total_unit_charge_twist"]
    def second_difference(step):
        energy = np.linalg.eigvalsh(matrices(step)[0])[0]
        return 2*energy/step**2
    exact = 8*coupling*number*(length-number)/(length**2*(length-1))
    secant = (4*second_difference(twist/2)-second_difference(twist))/3
    assert null_current < 1e-13 and abs(secant-exact)<5e-8
    return {"sector_dimension": len(basis), "current_on_dicke_norm": float(null_current),
            "exact_total_twist_curvature": exact, "diagonalized_twist_curvature": secant}


def mechanical_readout(cfg, slope, defect_cost):
    nx, ny, nz = cfg["shape"]
    a0 = cfg["reference_layer_spacing"]
    t0 = cfg["xy_hopping_at_reference"]
    k = cfg["frame_spring_per_layer"]
    nxy = nx*ny
    def hopping(a):
        return t0*math.exp(-slope*(a-a0)/a0)
    def energy(a):
        return nz*2*defect_cost*hopping(a)
    def blank_force(a):
        return k*(a-a0) - 2*nxy*slope*(t0-hopping(a))/a0
    def added_force(a):
        return -2*defect_cost*slope*hopping(a)/a0
    def loaded_force(a):
        return blank_force(a)+added_force(a)

    lo, hi = [a0*(1+s*cfg["strain_window"]) for s in (-1,1)]
    assert loaded_force(lo)<0<loaded_force(hi)
    for _ in range(60):
        mid = (lo+hi)/2
        if loaded_force(mid)>0:
            hi = mid
        else:
            lo = mid
    relaxed = (lo+hi)/2
    step = a0*cfg["readout_halfstep"]
    work = energy(a0+step)-energy(a0-step)
    exact_hold = added_force(a0)
    blank_min_curvature = k-2*nxy*(slope/a0)**2*t0*math.exp(abs(slope)*cfg["strain_window"])
    assert blank_min_curvature > 0 and abs(loaded_force(relaxed)) < 1e-10
    energy_error = cfg["raw_energy_error_bound"]
    return {"s":slope,"stored_energy":energy(a0),"line_energy_density_per_tube":energy(a0)/(2*nz*a0),
            "extra_axial_tension_per_tube": exact_hold/2, "loaded_minus_blank_holding_force":exact_hold,
            "differential_work_between_two_lengths":work,
            "secant_total_holding_force":work/(2*nz*step),
            "four_energy_secant_force_error_bound":4*energy_error/(2*nz*step),
            "relaxed_loaded_spacing":relaxed,"relaxed_total_length_change":nz*(relaxed-a0),
            "blank_lower_force_slope_per_spacing":blank_min_curvature}


def calculate(cfg):
    geom = flux_geometry(cfg)
    volume = math.prod(cfg["shape"])
    number = cfg["pair_number"]
    coherence = number*(volume-number)/(volume*(volume-1))
    stiffness = 8*cfg["pair_exchange"]*coherence
    cost = geom["pi_ring_spectrum"][0]-geom["flat_ring_spectrum"][0]
    return {"flux_geometry":geom, "pairs":{"volume":volume, "fixed_pair_number":number,
            "off_diagonal_one_pair_density":coherence,
            "macroscopic_eigenvalue":number/volume+(volume-1)*coherence,
            "external_unit_charge_phase_per_axial_bond_curvature_per_site":stiffness,
            "whole_axial_twist_curvature":volume*stiffness/cfg["shape"][2]**2},
            "small_ring_check":pair_twist_control(cfg),
            "mechanical":[mechanical_readout(cfg,s,cost) for s in cfg["strain_slopes"]]}


def matches(a,b):
    if isinstance(a,dict):
        return a.keys()==b.keys() and all(matches(a[k],b[k]) for k in a)
    if isinstance(a,list):
        return len(a)==len(b) and all(matches(x,y) for x,y in zip(a,b))
    return math.isclose(a,b,rel_tol=1e-8,abs_tol=1e-8)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--check", action="store_true")
    data = calculate(json.loads((HERE/"inputs.json").read_text(encoding="utf8")))
    output = HERE/"results.json"
    if ap.parse_args().check:
        assert matches(data,json.loads(output.read_text(encoding="utf8")))
        print("3445 closed-tube flux, fixed-number condensate and axial work verified")
    else:
        output.write_text(json.dumps(data,indent=2)+"\n",encoding="utf8")
