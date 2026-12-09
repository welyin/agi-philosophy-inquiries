"""Check the full translation, neutral recoil, and sharp reference-preparation cost."""
import argparse
import json
import math
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent


def plane(L, phase):
    return np.exp(1j*np.arange(L)*phase)/math.sqrt(L)


def physical_momentum(L, group_order, charges, k, fillings):
    eig = 1.0 + 0j
    orbital_sum = 0
    for charge, filling in zip(charges, fillings):
        twist = 2*math.pi*charge*k/group_order
        shift = np.roll(np.eye(L), 1, axis=0).astype(complex)
        shift[0,-1] = np.exp(1j*twist)
        H = -(shift + shift.conjugate().T)
        ps = (2*math.pi*np.arange(L)-twist)/L
        occ = np.argsort(-2*np.cos(ps))[:filling]
        phi = np.column_stack([plane(L,ps[r]) for r in occ])
        assert np.allclose(H@phi, phi*(-2*np.cos(ps[occ])))
        # Fermionic sign for a cyclic shift is retained by the determinant.
        eig *= np.linalg.det(phi.conjugate().T@shift@phi)
        orbital_sum += sum(int(r) for r in occ)
    assert sum(q*n for q,n in zip(charges,fillings)) == 0
    assert abs(eig - np.exp(-2j*math.pi*orbital_sum/L)) < 1e-12
    return (orbital_sum+L//2) % L - L//2


def solve():
    data = json.loads((HERE.parent/"3169"/"inputs.json").read_bytes())
    L, n = 8, 2
    sectors = {}
    for k, S in [(2,0),(10,0),(4,1),(8,1)]:
        fillings = [n]*3 + [n+S,n-S]
        sectors[k] = physical_momentum(L,data["group_order"],data["charges"],k,fillings)
    shift = np.roll(np.eye(L),1,axis=0)
    cosine = (shift+shift.T)/2
    parity = np.diag((-1)**np.arange(L))
    assert np.allclose(parity@cosine+cosine@parity,0)
    delta = 2*math.pi*(sectors[4]-sectors[2])/L
    kick = np.diag(np.exp(-1j*delta*np.arange(L)))
    rest = plane(L,0)
    assert abs(np.vdot(rest, kick@rest)) < 1e-12
    assert abs(np.vdot(kick@rest, kick.conjugate()@rest)) < 1e-12
    assert np.allclose(kick@kick,parity)
    costs = {}
    for visibility in (0.,.5,.9,1.):
        theta = math.asin(visibility)/2
        eta = math.cos(theta)*rest + math.sin(theta)*plane(L,math.pi)
        energy_cost = 2 - 2*float(np.vdot(eta,cosine@eta).real)
        out1,out2 = kick@eta,kick.conjugate()@eta
        assert abs(abs(np.vdot(out1,out2))-visibility) < 1e-12
        assert abs(energy_cost-2*(1-math.sqrt(1-visibility**2))) < 1e-12
        costs[str(visibility)] = round(energy_cost,9)
    # A delocalized station on one residue class mod four can be returned
    # unchanged by either of the recoil kicks, while an even-only one need not.
    period4 = np.array([1 if j%4==0 else 0 for j in range(L)])/math.sqrt(2)
    assert np.allclose(kick@period4,period4)
    assert np.allclose(kick.conjugate()@period4,period4)
    J_R = .1
    two_anchors = {}
    for separation in (1,2,3,4):
        eta = np.zeros(L)
        eta[[0,separation]] = 1/math.sqrt(2)
        prob = abs(np.vdot(eta,kick@eta))**2
        assert abs(prob-math.cos(delta*separation/2)**2)<1e-12
        two_anchors[str(separation)] = round(float(prob),9)
    earlier = json.loads((HERE.parent/"3169"/"independent_results.json").read_bytes())
    threshold = earlier["global_energy_crossing_2lambda_minus_Delta_over_J"]
    return {"L": L, "branch_total_momentum_indices": sectors,
            "same_sign_station_recoil_index_2_to_4": sectors[2]-sectors[4],
            "same_sign_station_recoil_index_10_to_8": sectors[10]-sectors[8],
            "opposite_orientation_recoil_index_2_to_8": sectors[2]-sectors[8],
            "station_JR_over_J": J_R, "initially_stationary_cost_over_J": 2*J_R,
            "matter_plus_rest_station_energy_crossing_2lambda_minus_Delta_over_J":
                round(threshold+2*J_R,10),
            "two_anchor_return_probability_relative_to_one_anchor": two_anchors,
            "minimal_preparation_cost_over_JR_by_branch_visibility": costs}


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check",action="store_true")
    args=parser.parse_args()
    # Normalize integer dictionary keys through the same representation as JSON.
    result=json.loads(json.dumps(solve(),allow_nan=False))
    path=HERE/"independent_results.json"
    if args.check:
        assert result==json.loads(path.read_bytes())
        print("3171 independent OK: translated Gauss sector, recoil selection and optimal finite reference")
    else:
        path.write_text(json.dumps(result,indent=2)+"\n",encoding="utf-8")
