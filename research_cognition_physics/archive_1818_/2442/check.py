"""Torque of a real two-rotor bearing on one link of the same three-address heat contact."""
import argparse
from hashlib import sha256
import json
from math import factorial, pi, sqrt
from pathlib import Path
import runpy

import numpy as np

HERE = Path(__file__).resolve().parent
ADDRESS = (1,2,0)  # 1 -> 2 -> 0 -> 1 is the unfolded line's positive direction


def spin_data(cfg):
    old = runpy.run_path(str(HERE/cfg["birth_material"]))
    swap = old["swap"]
    h0 = sum((np.eye(16)-swap(a,b))/2 for a in range(4) for b in range(a+1,4))
    spec, vec = np.linalg.eigh(h0)
    sub = vec[:,np.isclose(spec,3)]
    p, r = [sub.T@op@sub for op in (swap(0,1),swap(1,2))]
    seed = np.array([0,1,-1,0])/sqrt(2)
    initial = sub.T@np.kron(seed,seed)
    return (r,p,np.eye(2)), [old["pulse"](r,s*pi/4)@initial for s in (1,-1)]


def evolve(energy, t):
    val, basis = np.linalg.eigh(energy)
    return (basis*np.exp(-1j*t*val))@basis.T


def line_distribution(labels, links, psi, kappa, t, coherent=True):
    """Scalar position/rotor kernel with a spin Wilson factor at each starting point."""
    size = len(labels)
    h = np.diag(kappa*labels*(labels-1)) + np.diag(np.ones(size-1),1)+np.diag(np.ones(size-1),-1)
    u = evolve(h,t)
    basis = [np.eye(2)]
    for n in range(size-1):
        basis.append(links[n%3]@basis[-1])
    out = np.zeros(size)
    for offset in range(3):
        starts = np.flatnonzero((labels==0)|(labels==1))[offset::3]
        waves = [u[:,k,None]*(basis[k].T@psi) for k in starts]
        if coherent:
            out += np.sum(abs(waves[0]+waves[1])**2,axis=1)/6
        else:
            out += np.sum(abs(waves[0])**2+abs(waves[1])**2,axis=1)/6
    assert abs(sum(out)-1)<2e-12
    return out


def spin_rotor_h(labels,links,kappa,winding):
    # Here labels combine each m with the three clockwise sites 1,2,0.
    h = np.kron(np.diag(kappa*labels*(labels-1)),np.eye(2))
    for base,m in enumerate(labels):
        offset = base%3
        dest = base+1 if offset<2 else base-2+3*winding
        if 0<=dest<len(labels):
            i,j = 2*dest,2*base
            h[i:i+2,j:j+2] += links[offset]
            h[j:j+2,i:i+2] += links[offset].T
    return h


def direct_dist(labels,u,psi):
    source = np.zeros((2*len(labels),3),complex)
    for k,m in enumerate(labels):
        if m in (0,1):
            source[2*k:2*k+2,k%3] = psi/sqrt(6)
    return (abs((u@source).reshape(len(labels),2,3))**2).sum(axis=(1,2))


def observables(out,labels,kappa):
    delta_n = np.array([sum(out[np.arange(len(labels))%3==ADDRESS.index(j)])-1/3 for j in range(3)])
    impulse = out@labels-0.5
    return np.r_[delta_n,impulse, impulse-(delta_n[1]-delta_n[0])/3, kappa*(out@(labels*(labels-1)))]


def bessel3(x):
    return sum((-1)**j*(x/2)**(2*j+3)/(factorial(j)*factorial(j+3)) for j in range(26))


def run():
    cfg = json.loads((HERE/"inputs.json").read_bytes())
    receipt = json.loads((HERE/cfg["source_receipt"]).read_bytes())
    assert receipt["source_acceptance_before_heat"]=="1/12"
    links, states = spin_data(cfg)
    low, high = cfg["retained_rotor_range"]
    labels = np.repeat(np.arange(low,high+1),3)
    rows=[]
    for t in cfg["time_g_t_over_hbar"]:
        for kappa in cfg["kinetic_factor_hbar_squared_over_I_g"]:
            dists=[line_distribution(labels,links,s,kappa,t) for s in states]
            obs=[observables(out,labels,kappa) for out in dists]
            assert max(abs(line_distribution(labels,links,states[0],kappa,t,False)-
                           line_distribution(labels,links,states[1],kappa,t,False)))<1e-12
            h=spin_rotor_h(labels,links,kappa,1)
            direct=direct_dist(labels,evolve(h,t),states[0])
            assert max(abs(direct-dists[0]))<7e-13
            signed=(obs[0]-obs[1])/2
            if kappa==0:
                assert abs(signed[4])<1e-12
                assert abs(signed[1]+0.75*2/(3*sqrt(3))*bessel3(2*sqrt(3)*t))<2e-12
            rows.append({"time":t,"kappa":kappa,"s_plus":(obs[0].round(11)+0.).tolist(),
                         "s_minus":(obs[1].round(11)+0.).tolist(),
                         "signed_half_difference":(signed.round(11)+0.).tolist()})
    for winding in (0,2):
        u=evolve(spin_rotor_h(labels,links,.4,winding),1)
        dif=direct_dist(labels,u,states[0])-direct_dist(labels,u,states[1])
        if winding==2:
            assert max(abs(dif))<1e-12
        else:
            got=observables(dif,labels,0)[1]+1/3
            baseline=receipt["by_preparation_sign"]["1"][1]["all_single_microcanonical_heats"][1]
            assert abs(got-2*baseline)<2e-10
    # A first omitted line vertex is at least 31 hops away from any occupied initial site.
    tail = 2**31/factorial(31)/(1-2/32)
    return {"round":2442,"per_original_root_preselection":"1/12",
            "columns":["delta_n0","delta_n1","delta_n2","delta_m",
                       "delta_m_minus_endpoint_prediction","rotor_kinetic_gain_over_g"],
            "coherent_equal_weight_initial_rotor_m_0_1":rows,
            "state_norm_error_upper_bound_truncated_vs_full_at_t_le_1":2*tail,
            "calibration_controls":{
                "sharp_initial_m_both_signs_identical_full_endpoint_law":True,
                "winding_two_adjacent_initial_m_both_signs_identical_full_endpoint_law":True}}


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    args=parser.parse_args()
    target=HERE/"results.json"
    blob=(json.dumps(run(),indent=2,ensure_ascii=False)+"\n").encode()
    if args.check or target.exists():
        assert target.read_bytes()==blob
    else:
        target.write_bytes(blob)
    print("2442 primary",sha256(blob).hexdigest()[:12])
