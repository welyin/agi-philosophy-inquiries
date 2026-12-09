"""Pressure response of two one-magnon branches and a momentum/parity null test."""
import argparse
import json
import math
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
# Anfuso et al., Table I; Thielemann et al., polarized phase after removing interladder coupling.
LOG_SLOPES = np.array([[.20,-.40,.65],[1.33,-1.04,-.19]])
JR, JL = 13.1, 3.3  # kelvin
K_TO_MEV = 1.380649e-23 / 1.602176634e-22


def exact_chain(jr, jl, cross, zeeman, period=8):
    # The single flipped spin moves to a neighbor with matrix element J/2.
    h = np.eye(2*period)*zeeman
    for x in range(period):
        up, down = 2*x, 2*x+1
        nxt = 2*((x+1)%period)
        edges = [(up, down, jr),(up, nxt, jl),(down, nxt+1, jl),
                 (up, nxt+1, cross),(down, nxt, cross)]
        for a,b,j in edges:
            h[a,a] -= j/2
            h[b,b] -= j/2
            h[a,b] += j/2
            h[b,a] += j/2
    rows = {}
    for kindex in range(period):
        k = 2*math.pi*kindex/period
        for sign in (1,-1):
            v = np.kron(np.exp(1j*k*np.arange(period)),[1,sign])/math.sqrt(2*period)
            e = np.vdot(v,h@v).real
            analytic = zeeman+(math.cos(k)-1)*jl - jr/2-cross+sign*(jr/2+cross*math.cos(k))
            assert np.max(abs(h@v-e*v))<1e-12 and abs(e-analytic)<1e-12
            rows[kindex,sign]=e
    return rows


def calc():
    null = np.cross(LOG_SLOPES[0],LOG_SLOPES[1])
    null /= null[0]
    assert np.max(abs(LOG_SLOPES@null))<1e-12
    pressure = np.array([.02, .01, 0.])  # GPa
    shifts = LOG_SLOPES @ pressure * [JR, JL]
    base = exact_chain(JR,JL,0,32)
    kept = exact_chain(JR+shifts[0],JL+shifts[1],0,33)  # independent common offset
    tested = {}
    for tag, table in (("base",base),("kept",kept),("extra",exact_chain(JR,JL,.04,31))):
        splits = [table[j,1]-table[j,-1] for j in (0,4)]
        tested[tag] = [*splits,splits[0]-splits[1],table[0,-1]-table[4,-1]]
    a,b,c = [np.array(tested[k]) for k in ("base","kept","extra")]
    assert np.allclose(b[:3],a[:3]) and abs(b[3]-a[3]-2*shifts[1])<1e-12
    assert abs(c[2]-4*.04)<1e-12
    return {"magnetostriction_fit_log_pressure_slopes_per_GPa":LOG_SLOPES.tolist(),
            "neutron_Jr_Jl_K":[JR,JL],"nominal_joint_null_principal_pressures_a_b_cstar":np.round(null,8).tolist(),
            "test_pressures_GPa":pressure.tolist(), "first_order_bandwidth_change_meV": round((b[3]-a[3])*K_TO_MEV,8),
            "first_order_parity_gap_change_meV": round(shifts[0]*K_TO_MEV,8),
            "relative_bandwidth_change":round((b[3]-a[3])/a[3],8),
            "contrasting_diagonal_Jx_K":.04,"signed_rectangular_energy_difference_meV":round(c[2]*K_TO_MEV,8),
            "per_frequency_error_bound_if_independent_absolute_bounds": "one measured four-frequency difference <=4 epsilon; change from another pressure <=8 epsilon"}


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    args=parser.parse_args()
    result=calc()
    path=HERE/"independent_results.json"
    if args.check:
        assert json.loads(path.read_text(encoding="utf8"))==result
    else:
        path.write_text(json.dumps(result,indent=2)+"\n",encoding="utf8")
