"""Source and instrument predictions for two charged offspring on three physical slots."""
import argparse
import hashlib
import json
from itertools import combinations
from math import pi, sqrt
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent


def gauss_flux(xy, fixed_negative):
    charge = [int(i in xy) - int(i in fixed_negative) for i in range(5)]
    assert sum(charge) == 0
    edge = -np.cumsum(charge)[:-1]
    assert np.array_equal(np.diff(np.r_[0, -edge, 0]), charge)
    return edge


def evolve(H, duration):
    energies, vectors = np.linalg.eigh(H)
    return (vectors * np.exp(-1j*duration*energies)) @ vectors.conj().T


def rounded(seq):
    return np.round(seq, 11).tolist()


def run():
    cfg = json.loads((HERE/"inputs.json").read_bytes())
    field = json.loads((HERE/cfg["old_field"]).read_bytes())
    ring = json.loads((HERE/cfg["old_ring"]).read_bytes())
    f = field["field_unit_energy_K"]/2
    assert f > 0 and ring["preparation"]
    configurations = list(combinations(cfg["mobile_slots"], cfg["mobile_positive_charges"]))
    edges = np.array([gauss_flux(state, cfg["fixed_negative_sites"]) for state in configurations])
    # Measure everything below in units of f and hbar/f.
    energy = np.sum(edges*edges, axis=1)
    H = np.diag(energy.astype(float))
    peaks = [cfg["isolated_peak_left"], cfg["isolated_peak_right"]]
    hopping = [sqrt(p/(1-p))/2 for p in peaks]
    for i, occupied in enumerate(configurations):
        for pos in occupied:
            jpos=pos+1
            if jpos not in cfg["mobile_slots"] or jpos in occupied:
                continue
            dest=tuple(sorted((set(occupied)-{pos})|{jpos}))
            j=configurations.index(dest)
            assert np.sum(abs(edges[j]-edges[i])) == 1
            H[i,j] = H[j,i] = -hopping[pos-1]
    assert np.array_equal(energy, [3,2,3])
    eig=np.linalg.eigvalsh(H)
    assert np.allclose(eig,[1.5,3,3.5])
    isolated=[]
    for i,j in [(0,1),(1,2)]:
        H2=H[np.ix_([i,j],[i,j])]
        gap=np.ptp(np.linalg.eigvalsh(H2))
        peak=abs(evolve(H2,pi/gap)[1,0])**2
        isolated.append([float(gap),float(peak)])
    assert np.allclose(np.array(isolated)[:,1],peaks)
    u = evolve(H,pi)
    twice = u@u
    initial = np.eye(3)[:,0]
    mid = u@initial
    last = twice@initial
    assert np.allclose(abs(mid)**2,[.5,0,.5])
    assert np.allclose(last,[0,0,-1])
    assert np.allclose(twice@twice,np.eye(3))
    # The wall-at-3 mark keeps both B and C in one accepted subspace.
    marked=np.diag([int(3 in state) for state in configurations])
    rest=np.eye(3)-marked
    origin=np.outer(mid,mid.conj())
    table=[]
    for direction in (rest,marked):
        branch=u@direction@mid
        table.append(abs(branch)**2)
    assert np.allclose(table,[[.25,0,.25],[.25,0,.25]])
    assert np.allclose(np.trace(H@origin),3)
    post=rest@origin@rest+marked@origin@marked
    assert np.allclose(np.trace(H@post),3)
    _, eigenbasis = np.linalg.eigh(H)
    hist_before = np.diag(eigenbasis.T@origin@eigenbasis).real
    hist_after = np.diag(eigenbasis.T@post@eigenbasis).real
    assert np.allclose(hist_before, hist_after)
    assert np.allclose(hist_before, [.125,.5,.375])
    wall=3-edges[:,2]**2  # y=2 for occupied last internal negative link.
    left=1+edges[:,1]**2
    assert np.array_equal(wall,[s[1] for s in configurations])
    assert np.array_equal(left,[s[0] for s in configurations])
    pointer=[]
    for overlap in (1,0.6,0,-1,1j):
        density=post.astype(complex)
        density+=overlap*(rest@origin@marked)+np.conj(overlap)*(marked@origin@rest)
        result=u@density@u.conj().T
        chance=float(result[2,2].real)
        assert abs(chance-(1+np.real(overlap))/2)<1e-12
        pointer.append([float(np.real(overlap)),float(np.imag(overlap)),round(chance,11)])
    midway_time=pi/2
    sample=evolve(H,midway_time)@initial
    probs=abs(sample)**2
    free_energy=float(np.dot(probs,energy))
    hopping_energy=float(np.vdot(sample,(H-np.diag(energy))@sample).real)
    assert abs(free_energy+hopping_energy-3)<1e-12
    assert np.allclose([free_energy,hopping_energy], [21/8,3/8])
    eps=cfg["centered_H_error_over_f"]
    tick=cfg["half_clock_error_f_over_hbar"]
    gate_error=2*pi*eps+2*(1.5+eps)*tick
    contrast=.5-2*(gate_error+cfg["final_reader_TV_error"])-cfg["mark_instrument_half_diamond_error"]
    return {"ordered_mobile_sites":[list(s) for s in configurations],
            "Gauss_flux_in_order":edges.tolist(),"field_energy_over_f":energy.tolist(),
            "two_frozen_source_calibrations_gap_over_f_and_peak":rounded(isolated),
            "loaded_H_spectrum_over_f":rounded(eig),
            "half_time_in_hbar_over_f":pi,"full_time_in_hbar_over_f":2*pi,
            "illustrative_full_time_seconds":2/cfg["illustrative_K_over_h_Hz"],
            "between_marks_example_time_in_hbar_over_f":round(midway_time,11),
            "between_marks_field_hop_and_total_energy_over_f":rounded([free_energy,hopping_energy,3]),
            "mid_probability_A_B_C":rounded(abs(mid)**2),
            "mid_complete_H_energy_law_unmarked_and_marked":rounded(hist_before),
            "terminal_probability_A_B_C_unmarked":rounded(abs(last)**2),
            "joint_midwall_2_or_3_then_final_A_B_C":rounded(table),
            "original_data_advance_by_one_given_wall_fixed_or_released":[0,1],
            "terminal_left_field_increment_and_right_decrement_over_f":[1,-1],
            "two_full_periods_original_occupancy_recovery":1,
            "pointer_real_imag_and_terminal_page_probability":pointer,
            "minimum_contrast_with_stated_error_budgets":round(contrast,11)}


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check",action="store_true")
    checking=parser.parse_args().check
    raw=(json.dumps(run(),indent=2,ensure_ascii=False)+"\n").encode()
    path=HERE/"results.json"
    if checking:
        if raw!=path.read_bytes():
            raise ValueError("Two-parent fields or physical reader predictions changed")
    else:
        path.write_bytes(raw)
    print(hashlib.sha256(raw).hexdigest()[:12])
