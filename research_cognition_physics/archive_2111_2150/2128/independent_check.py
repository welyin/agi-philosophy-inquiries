"""Trace the actual last-plaquette recoil in a finite invariant two-rotor sector."""
import argparse
import hashlib
import json
from math import pi
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent


def read(file):
    return json.loads((HERE/file).read_text(encoding="utf8"))


def rounded(x):
    return [round(float(v), 10) or 0.0 for v in x]


def actual_rotors(kick, initial_momentum, source):
    # Total angular momentum zero. |ell|<=4 has exact invariant embedded test sectors.
    states = [(j, m) for j in range(5) for m in range(-4, 5)]
    index = {state:i for i,state in enumerate(states)}
    coupling = [np.zeros((len(states),len(states))) for _ in range(4)]
    kinetic = np.diag([float(m*m) for _,m in states])  # B_A=B_B=g/2
    for (j,m), i in index.items():
        if j == 4:
            continue
        final_m = m + (kick if j == 3 else 0)
        if (j+1, final_m) in index:
            h = index[j+1,final_m]
            coupling[j][h,i] = coupling[j][i,h] = 1
    h_all = kinetic+sum(coupling)
    invariant = np.diag([m-kick*int(j==4) for j,m in states])
    assert np.array_equal(h_all@invariant,invariant@h_all)
    allowed = [index[j,initial_momentum+kick*int(j==4)] for j in range(5)]
    assert np.all(h_all[np.ix_(allowed,[i for i in range(len(states)) if i not in allowed])]==0)
    hs = h_all[np.ix_(allowed,allowed)]
    delta = (initial_momentum+kick)**2-initial_momentum**2
    expected = np.diag(np.ones(4),1)+np.diag(np.ones(4),-1)
    expected[4,4] = delta
    assert np.array_equal(hs-initial_momentum**2*np.eye(5),expected)
    w, modes = np.linalg.eigh(expected)

    def state(x):
        psi = np.zeros(len(states),dtype=complex)
        psi[allowed] = ((modes*np.exp(-1j*x*w))@modes.T)[:,source]
        return psi

    for t in (0.317, 1.25, pi):
        psi = state(t)
        p = abs(psi[allowed[4]])**2
        receipts = np.array([np.vdot(psi, term@psi).real for term in coupling])
        assert abs(receipts.sum()+delta*p)<2e-12
        if delta == 0:
            assert np.max(abs(receipts))<2e-12
    angular = np.array([m for j,m in states])
    gain = np.vdot(psi,angular*psi).real-initial_momentum
    assert abs(gain-kick*p)<2e-12
    # Full receiver is fresh, has gap 2B_A; auxiliary C is paid at -1.
    # Tag population in the selected A=+1 block, independently of route.
    pay = np.sum(abs(psi[angular==1])**2)
    return p,gain,delta*p,pay


def detector():
    # Physical receiver, total angular momentum and energy (B_A=B_C, gap=2B_A).
    states = [(a,c,k) for a in range(-3,4) for c in (-1,0,1) for k in (0,1)]
    perm = np.arange(len(states))
    i,j=states.index((1,-1,0)),states.index((0,0,1))
    perm[i],perm[j]=j,i
    for index,(a,c,k) in enumerate(states):
        an,cn,kn=states[perm[index]]
        assert a+c == an+cn and a*a+c*c+2*k == an*an+cn*cn+2*kn
    return len(states)


def run():
    paid = read("../2127/results.json")
    paired = read("../2126/inputs.json")
    assert paired["uniform_hopping_in_units_g"] == [1,1,1,1]
    assert paid["links"] == 13 and paid["linkwise_combined_energy_exact"]
    assert detector()==42
    rows = {}
    for name, kick, initial in (("rigid_prepared_minus",0,-1),("recoil_prepared_minus",2,-1),
                                ("rigid_prepared_plus",0,1),("recoil_prepared_plus",2,1)):
        p,angular,quench,receiver=zip(*(actual_rotors(kick,initial,s) for s in (0,1)))
        rows[name]={"arrival":rounded(p),"mean_A_impulse_in_hbar":rounded(angular),
                    "mean_final_decoupling_work_in_g":rounded(quench),
                    "receiver_one_gap_probability":rounded(receiver)}
    assert np.allclose(rows["recoil_prepared_minus"]["arrival"],paid["read_one_source_0_or_1"])
    assert rows["rigid_prepared_minus"]["arrival"]==rows["recoil_prepared_minus"]["arrival"]
    assert rows["rigid_prepared_minus"]["receiver_one_gap_probability"]==[0,0]
    assert rows["recoil_prepared_minus"]["receiver_one_gap_probability"]==rows["recoil_prepared_minus"]["arrival"]
    return {"units":{"B_A_over_g":0.5,"B_B_over_g":0.5,"B_C_over_g":0.5,
                     "read_time_g_t_over_hbar":"pi","receiver_gap_over_g":1},
            "actual_edge_registers":paid["links"], "absolute_rotor_scale_is_additional":True,
            "angle_momentum_sector_dimension_checked":45,"receiver_words_checked":42,
            "source_columns":["initial_j0","initial_j1"],"protocols":rows}


if __name__=="__main__":
    cmd=argparse.ArgumentParser(description=__doc__)
    cmd.add_argument("--check",action="store_true")
    data=(json.dumps(run(),indent=2)+"\n").encode()
    dest=HERE/"independent_results.json"
    if cmd.parse_args().check:
        if dest.read_bytes()!=data:
            raise ValueError("independent recoil or energy-receiver record changed")
    else:
        dest.write_bytes(data)
    print(hashlib.sha256(data).hexdigest()[:12])
