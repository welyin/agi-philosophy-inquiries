"""Independent finite-port test for a time-even hopping between like sublattices."""
import argparse
import json
from pathlib import Path

import numpy as np

BASE = Path(__file__).resolve().parent
I = np.eye(2,dtype=complex)
PAULI = np.array([[[0,1],[1,0]], [[0,-1j],[1j,0]], [[1,0],[0,-1]]],dtype=complex)


def matrices(k, cfg, sign):
    beta = np.asarray(cfg["three_gate_hops"])
    b = cfg["same_cell_hop"] * I + np.einsum("...j,j,jab->...ab",np.exp(-1j*k),beta,1j*PAULI)
    direction = np.asarray(cfg["direct_edge_direction"],dtype=float)
    direct = np.einsum("j,jab->ab", direction/np.linalg.norm(direction),PAULI)
    h = np.zeros(k.shape[:-1]+(4,4),dtype=complex)
    h[...,:2,:2] = cfg["a_level"]*I + sign*cfg["same_side_amplitude"]*np.sin(k[...,0])[...,None,None]*direct
    h[...,2:,2:] = cfg["b_level"]*I
    h[...,2:,:2] = b
    h[...,:2,2:] = b.conj().swapaxes(-1,-2)
    return h


def speeds(cfg, sign, wave_number):
    k = np.array([[wave_number,0,0],[-wave_number,0,0]])
    e = np.linalg.eigvalsh(matrices(k,cfg,sign))
    return np.mean((e[:,[1,3]]-e[:,[0,2]])/(2*wave_number),axis=0)


def arrive(cfg, sign, cells):
    axis = np.arange(cells)*2*np.pi/cells
    k = np.array(np.meshgrid(axis,axis,axis,indexing="ij")).reshape(3,-1).T
    e,u = np.linalg.eigh(matrices(k,cfg,sign))
    # Keep both input spin states and their partner labels. Trace only for the final counter.
    u_a = u[:,:2,:]
    shift = np.exp(1j*k[:,0])
    rows = {}
    for tau in cfg["short_times"]:
        propagator = (u_a*np.exp(-1j*tau*e)[:,None,:])@u_a.swapaxes(-1,-2).conj()
        block = np.mean(shift[:,None,None]*propagator,axis=0)
        prob = float(np.vdot(block,block).real/2)
        rows[str(tau)] = prob
    return rows


def evaluate(cfg):
    q0 = cfg["same_cell_hop"]**2 + np.linalg.norm(cfg["three_gate_hops"])**2
    detuning = cfg["b_level"] - cfg["a_level"]
    gap = np.sqrt(detuning**2+4*q0)
    edge = cfg["same_side_amplitude"]
    rates, traces, cutoff = {}, {}, {}
    for sign in (-1,0,1):
        rates[str(sign)] = {}
        for dk in cfg["wave_numbers"]:
            rates[str(sign)][str(dk)] = speeds(cfg,sign,dk).tolist()
        traces[str(sign)] = arrive(cfg,sign,12)
        small = arrive(cfg,sign,8)
        cutoff[str(sign)] = max(abs(small[k]-v) for k,v in traces[str(sign)].items())
    split = {}
    for dk in cfg["wave_numbers"]:
        both = np.array([rates[k][str(dk)] for k in ("-1","1")])
        split[str(dk)] = float(np.mean(both[:,0]**2 - both[:,1]**2))
    predicted = detuning/gap * edge**2
    assert abs(split[str(cfg["wave_numbers"][-1])]-predicted) < 1e-7
    quotients = {}
    for tau in cfg["short_times"]:
        key = str(tau)
        quotients[key] = (traces["-1"][key]+traces["1"][key])/(2*tau**2)
    assert abs(quotients[str(cfg["short_times"][-1])]-edge**2/4)<2e-5
    assert max(cutoff.values()) < 1e-12
    return {"node_gap":float(gap),"node_A_probability_low_high": [(1+detuning/gap)/2,(1-detuning/gap)/2],
            "finite_wavenumber_speeds_low_high":rates,"squared_speed_difference_sign_average":split,
            "from_direct_edge_squared_speed_difference":float(predicted),"neighbor_A_probability":traces,
            "signed_pair_mean_probability_divided_by_time_squared":quotients,
            "short_time_coefficient":edge**2/4,"8_vs_12_cell_probability_errors":cutoff}


def compare(a,b):
    if isinstance(a,dict):
        assert a.keys()==b.keys()
        for key in a:
            compare(a[key],b[key])
    else:
        np.testing.assert_allclose(a,b,rtol=5e-8,atol=3e-13)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    args = parser.parse_args()
    cfg = json.loads((BASE/"independent_inputs.json").read_text(encoding="utf8"))
    result = evaluate(cfg)
    out = BASE/"independent_results.json"
    if args.check:
        compare(result,json.loads(out.read_text(encoding="utf8")))
        print("3377 finite same-sublattice port and two signed cone tests verified")
    else:
        out.write_text(json.dumps(result,indent=2,allow_nan=False)+"\n",encoding="utf8")
