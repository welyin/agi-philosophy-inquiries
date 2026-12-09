"""Full six-state finite-gap readout on the original star 35, in units hbar=1."""
import argparse
import json
import math
from pathlib import Path
import runpy

import numpy as np

HERE=Path(__file__).resolve().parent
OLD=runpy.run_path(str(HERE.parent/"3199"/"check.py"))
DATA=OLD["INPUT"]
_,COORD,EDGES,_=OLD["graph"](DATA["conventional_box"])
SLOTS=sorted((k for k,e in enumerate(EDGES) if e[1]==35), key=lambda k:k%4)
BITS=list(map(int,DATA["expected_final_bits_in_edge_order"]))
AXES=np.asarray(DATA["bond_vectors"])
PAULI=np.array([[[0,1],[1,0]],[[0,-1j],[1j,0]],[[1,0],[0,-1]]])


def setup(mirror=False):
    assert [BITS[k] for k in SLOTS]==[1,0,0,1]
    eye=np.eye(2)
    columns=AXES[:3]+AXES[3]
    if mirror:
        columns[:,1]*=-1
    project=np.zeros((6,6),complex)
    energy=np.zeros_like(project)
    original=OLD["energy"](OLD["charges"](BITS,EDGES,len(COORD)))
    for i,x in enumerate(columns):
        v=x/np.linalg.norm(x)
        q=(eye+np.tensordot(v,PAULI,axes=1))/2
        bits=BITS.copy()
        bits[SLOTS[0]],bits[SLOTS[i]]=bits[SLOTS[i]],bits[SLOTS[0]]
        val=OLD["energy"](OLD["charges"](bits,EDGES,len(COORD)))-original
        sl=slice(2*i,2*i+2)
        energy[sl,sl]=val*eye
        project[sl,sl]=q
    assert np.allclose(energy,np.diag([0,0,1,1,1,1]))
    hopping=np.kron(np.ones((3,3))-np.eye(3),eye)
    observable=np.diag([0,0,1,1,-1,-1])
    return project,energy,hopping,observable


def commutator_coefficients(terms,observable,order):
    # Matrix entries are Gaussian dyadics. Through fifth order all intermediate
    # complex integers/dyadics are exactly representable in double precision.
    level={(0,0,0):observable}
    output={}
    for n in range(1,order+1):
        nxt={}
        for powers,m in level.items():
            for i,term in enumerate(terms):
                powers_new=list(powers)
                powers_new[i]+=1
                key=tuple(powers_new)
                contribution=1j*(term@m-m@term)
                nxt[key]=nxt.get(key,0)+contribution
        level=nxt
        for powers,m in level.items():
            # Initial state slot0, aligned +z spin is basis vector zero.
            value=m[0,0]
            assert value.imag==0
            if value.real!=0:
                output[str((n,*powers))]=float(value.real)
    return output


def measure(h,t,project,observable):
    energy,vectors=np.linalg.eigh(h)
    state=(vectors*np.exp(-1j*t*energy))@vectors[0].conj()
    assert abs(np.linalg.norm(state)-1)<1e-12
    angular=float(np.vdot(state,observable@state).real)
    missed=float(np.linalg.norm((np.eye(6)-project)@state)**2)
    return angular,missed


def run():
    p,u,hop,o=setup()
    gap=np.eye(6)-p
    # Monomial order: total degree, hop, gap, Jzz. Values are nth derivatives.
    bare=commutator_coefficients([hop,gap,u],o,5)
    assert bare=={"(5, 3, 2, 0)":-5.0}
    effective=commutator_coefficients([p@hop@p,p@gap@p,p@u@p],o,3)
    assert effective=={"(3, 3, 0, 0)":-3.0}
    cycle=p[0:2,0:2]@p[4:6,4:6]@p[2:4,2:4]
    factor=np.trace(cycle)
    assert factor==0.25+0.25j
    mirror,mu,mhop,mo=setup(True)
    rows=[]
    t=1
    for delta in (0,1,4,16,64):
        angular,lost=measure(hop+u+delta*gap,t,p,o)
        other,mirror_lost=measure(mhop+mu+delta*(np.eye(6)-mirror),t,mirror,mo)
        assert abs(angular+other)<1e-12 and abs(lost-mirror_lost)<1e-12
        rows.append({"gap_over_g":delta,"P1_minus_P2":round(angular,9),"unaligned_probability":round(lost,9)})
    h_projected=p@(u+hop)@p
    ideal,leak=measure(h_projected,t,p,o)
    assert abs(leak)<1e-25
    return {"round":3213,"calibration_B":35,"four_edges":SLOTS,
            "onsite_offsets_over_Jzz":[0,1,1],"three_ground_directions":["+z","-y","-x"],
            "triangle_overlap_real_imag":[factor.real,factor.imag],
            "cycle_phase_over_pi":round(np.angle(factor)/math.pi,9),
            "full_polynomial_derivatives_through_degree_five":bare,
            "projected_polynomial_derivatives_through_degree_three":effective,
            "time_hbar_over_g":t,"Jzz_over_g":1,"exact_release":rows,
            "projected_P1_minus_P2":round(ideal,9)}


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("--check",action="store_true")
    val=run()
    dest=HERE/"independent_results.json"
    if ap.parse_args().check:
        assert val==json.loads(dest.read_text(encoding="utf-8"))
    else:
        dest.write_text(json.dumps(val,indent=2)+"\n",encoding="utf-8")
    print("3213 six-state finite-gap chirality checks passed")
