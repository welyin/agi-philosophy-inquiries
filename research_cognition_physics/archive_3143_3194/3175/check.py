"""Two original particles on the same square; interaction resolves a flux doublet."""
import argparse
import json
from fractions import Fraction
from math import ceil, floor, isqrt
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
SCALE = 10**10


def rotor(angle, order=12):
    # exact integer approximation to SCALE times a twelfth root, error <1 per component
    s = isqrt(3 * SCALE**2) // 2
    half = SCALE//2
    entries = ((SCALE,0),(s,half),(half,s),(0,SCALE),(-half,s),(-s,half),
               (-SCALE,0),(-s,-half),(-half,-s),(0,-SCALE),(half,-s),(s,-half))
    return entries[angle % order]


def pair_matrix(r, attraction, charges):
    def single(q):
        a, b = np.zeros((4,4),dtype=np.int64), np.zeros((4,4),dtype=np.int64)
        for j in range(4):
            l = (j+1) % 4
            re, im = rotor(q*r if l == 0 else 0)
            a[l,j] = a[j,l] = -re
            b[l,j], b[j,l] = -im, im
        return a, b
    eye = np.eye(4,dtype=np.int64)
    first, second = (single(q) for q in charges)
    a, b = (np.kron(f,eye)+np.kron(eye,s) for f,s in zip(first,second))
    a -= SCALE * attraction * np.diag(eye.flatten())
    return a, b


def positive_definite(matrix):
    # Fraction-free Sylvester test on an integer real symmetric matrix.
    m = matrix.astype(object)
    previous = 1
    for k in range(len(m)):
        pivot = m[k,k]
        if pivot <= 0:
            return False
        trailing = m[k+1:,k+1:]
        if trailing.size:
            m[k+1:,k+1:] = (pivot*trailing - np.outer(m[k+1:,k],m[k,k+1:])) // previous
        previous = pivot
    return True


def certify(a,b,estimate):
    # Integer Hermitian embedding; <4/SCALE row error to the exact Hamiltonian.
    real = np.block([[a,-b],[b,a]])
    eye = np.eye(len(real),dtype=np.int64)
    lo, hi = floor(estimate*10**6)-2, ceil(estimate*10**6)+2
    mult = SCALE//10**6
    assert positive_definite(real-(lo*mult+4)*eye)
    assert not positive_definite(real-(hi*mult-4)*eye)
    return lo, hi


def physical_row(r,c):
    u = c["onsite_attraction_over_guide_hopping"]
    charges = c["mobile_charges"]
    a,b = pair_matrix(r,u,charges)
    h = (a+1j*b)/SCALE
    values,vectors = np.linalg.eigh(h)
    lo, hi = certify(a,b,values[0])
    p = np.sum(abs(vectors[::5,0])**2)
    t = c["readout_time_in_hbar_over_guide_hopping"]
    wave = vectors @ (np.exp(-1j*t*values)*vectors[0].conj())
    no_u = sum(min(-2*np.cos((2*np.pi*np.arange(4)-q*2*np.pi*r/12)/4)) for q in charges)
    # Uniform-gauge translation sectors, independent eigenvalue construction.
    momentum = [(2*np.pi*np.arange(4)-q*2*np.pi*r/12)/4 for q in charges]
    band = []
    for total in range(4):
        diag = [-2*np.cos(momentum[0][i])-2*np.cos(momentum[1][(total-i)%4]) for i in range(4)]
        band.extend(np.linalg.eigvalsh(np.diag(diag)-u*np.ones((4,4))/4))
    assert np.max(abs(np.sort(band)-values)) < 5e-10
    return {"energy_interval_in_micro_guide_hopping":[lo,hi],"lowest_guide_energy":round(values[0],8),
            "ground_cooccupancy":round(float(p),8) if values[1]-values[0]>1e-7 else None,
            "pair_at_opposite_corner_from_00":round(float(abs(wave[10])**2),8),
            "any_cooccupancy_from_00":round(float(np.sum(abs(wave[::5])**2)),8),
            "free_ground_energy":round(float(no_u),8)}


def run(c):
    old=json.loads((HERE/c["color2_four_particle_intervals"]).read_text(encoding="utf-8"))
    assert old["filling_active_color"]==4 and c["old_k"] == [4,8]
    oldrows=next(x for x in old["canonical_sector_comparisons"] if x["second_ring_k"]==8 and x["spacing"]==1)
    old_intervals=oldrows["energy_interval_micro_J"]
    rows=[physical_row(r,c) for r in range(12)]
    assert rows[5]["free_ground_energy"] == rows[11]["free_ground_energy"]
    p5,p11=(x["energy_interval_in_micro_guide_hopping"] for x in (rows[5],rows[11]))
    assert p11[1]<p5[0]

    def selection(t):
        both=[tuple(Fraction(a) + t*b for a,b in zip(old_intervals[r%6],rows[r]["energy_interval_in_micro_guide_hopping"])) for r in range(12)]
        winner=min(range(12),key=lambda r:both[r][1])
        gap=min(both[r][0]-both[winner][1] for r in range(12) if r!=winner)
        # Old energies 5 and 11 are exactly equal, so their old intervals may be cancelled.
        if winner==11:
            gap=min(t*(p5[0]-p11[1]),*(both[r][0]-both[winner][1] for r in range(12) if r not in (5,11)))
        assert gap>0
        return {"winner":winner,"guaranteed_gap_micro_J":floor(gap)}
    nominal=selection(Fraction(str(c["single_particle_guide_hopping_over_J"])))
    larger=selection(Fraction(str(c["test_hopping_over_J"])))
    assert nominal["winner"]==11 and larger["winner"]==0
    b0,b11=old_intervals[0],old_intervals[5]
    p0=rows[0]["energy_interval_in_micro_guide_hopping"]
    crossing=[(b0[0]-b11[1])/(p11[1]-p0[0]),(b0[1]-b11[0])/(p11[0]-p0[1])]
    # At ANY crossing in this bracket no third candidate lies below the two.
    def lower_difference(r,t):
        return old_intervals[r%6][0]-b11[1]+t*(rows[r]["energy_interval_in_micro_guide_hopping"][0]-p11[1])
    for r in set(range(12))-{0,11}:
        assert min(lower_difference(r,t) for t in crossing)>0
        assert old_intervals[r%6][0] > b11[1] or (r==5 and p5[0]>p11[1])
    assert all(rows[r]["energy_interval_in_micro_guide_hopping"][0] > p0[1] for r in range(1,12))
    n=c["source_ring_sites"]
    up,down=[Fraction(i,n) for i in c["released_weak_highest_weight_counts"]]
    ready=Fraction(c["color3_per_source_ring"],n)*(up+down-2*up*down)
    return {"face_units":"guide hopping","rows_by_r":rows,"nominal":nominal,"larger_guide_hopping":larger,
            "direct_0_11_crossing_bracket_in_J":[floor(crossing[0]*1e5)/1e5,ceil(crossing[1]*1e5)/1e5],
            "pair_split_5_minus_11_in_guide_hopping":[(p5[0]-p11[1])/1e6,(p5[1]-p11[0])/1e6],
            "raw_eligible_fraction":str(ready),
            "raw_joint_opposite_pair_probabilities_5_11":[round(float(ready)*rows[r]["pair_at_opposite_corner_from_00"],8) for r in (5,11)]}


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    args=parser.parse_args()
    result=run(json.loads((HERE/"inputs.json").read_text(encoding="utf-8")))
    out=HERE/"results.json"
    if args.check:
        assert result==json.loads(out.read_text(encoding="utf-8"))
        print("3175 OK")
    else:
        out.write_text(json.dumps(result,indent=2)+"\n",encoding="utf-8")
