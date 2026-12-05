"""Local loading and nearest-neighbour pair conversion, including detuned pair states."""
import argparse
import hashlib
from itertools import product
import json
from pathlib import Path
import runpy

import numpy as np


HERE = Path(__file__).resolve().parent
CFG = json.loads((HERE/"inputs.json").read_bytes())


def close(a,b,atol=1e-10):
    np.testing.assert_allclose(a,b,atol=atol,rtol=0)


def unitary(h,t):
    eigen,modes = np.linalg.eigh(h)
    return (modes*np.exp(-1j*t*eigen))@modes.conj().T


def load():
    size = CFG["sites_per_axis"]
    positions = list(product(range(size),repeat=3))
    source = np.eye(len(positions),dtype=complex)[:,0]
    count = 0
    for axis in range(3):
        hop = np.zeros((len(source),len(source)))
        phases = np.ones(len(source),complex)
        for i,r in enumerate(positions):
            if r[axis]==0 and not any(r[axis+1:]):
                for sign in (1,-1):
                    dest = list(r)
                    dest[axis] = sign%size
                    j = positions.index(tuple(dest))
                    hop[j,i] = hop[i,j] = 1
                    phases[j] = 1j
                    count += 1
        source = phases*(unitary(hop,np.arccos(1/np.sqrt(3))/np.sqrt(2))@source)
    close(source,np.ones(27)/np.sqrt(27))
    return np.array(positions),source,count


def build():
    grid,source,loading_links = load()
    g = CFG["source_to_pair_on_resonance"]
    chi = g*np.sqrt(len(grid))/6
    pairs = np.array([q for q in product(range(-1,2),repeat=3) if q<=tuple(-j for j in q)])
    # Complete zero-total-momentum two-boson basis; q=0 is a normalized double.
    vertex = np.zeros((len(pairs),2),complex)
    for i,q in enumerate(pairs):
        for axis in range(2):
            site_phase = np.exp(2j*np.pi*(grid@q)/3)/np.sqrt(len(grid))
            difference = site_phase*np.expm1(2j*np.pi*q[axis]/3)
            normalization = np.sqrt(1+int(not np.any(q)))
            vertex[i,axis] = chi*sum(source*2*difference* difference.conj())/normalization
    close(vertex,g*(pairs[:,:2]!=0))
    n = (pairs!=0).sum(axis=1)
    kg = np.sqrt(1+n)
    local = 1+(np.sqrt(2)-1)*n
    gap = 2*np.sqrt(2)
    dimension = 2+len(pairs)
    detuning = np.r_[0.,0.,2*local-gap]
    h = np.diag(detuning).astype(complex)
    h[2:,:2],h[:2,2:] = vertex,vertex.conj().T
    targets = [2+next(i for i,q in enumerate(pairs) if abs(q[j])==1 and n[i]==1) for j in range(2)]
    selected = [0,1,*targets]
    rest = [j for j in range(2,dimension) if j not in targets and np.any(vertex[j-2])]
    block = h[np.ix_(selected,selected)]
    b = h[np.ix_(rest,selected)]
    resolvent_b = b/detuning[rest,None]
    time = np.pi/(2*g)
    # An explicit approximate solution with an off-resonant dressing; see proof.
    correction = np.linalg.norm(resolvent_b,2)
    residual = np.vstack([b.conj().T@resolvent_b,resolvent_b@block])
    bound = 2*correction+time*np.linalg.norm(residual,2)
    emitted = unitary(h,time)[:,:2]
    desired = -1j*np.eye(dimension)[:,targets]
    actual = np.linalg.norm(emitted-desired,2)
    assert actual<bound<.001
    leak = np.linalg.norm(emitted[rest,:],2)
    # Energy from switching and subsequent dispersion matching, for all pumps.
    bare_work = emitted.conj().T @ (detuning[:,None]*emitted)
    off = h-np.diag(detuning)
    close(bare_work,-emitted.conj().T@off@emitted)
    retune = np.r_[0.,0.,2*(kg-local)]
    retune_work = emitted.conj().T@(retune[:,None]*emitted)
    return dict(gap=gap,pairs=pairs,frequency=kg,target=targets,transport=emitted,
                local_error=actual,certified_error=bound,leakage_probability=leak**2,
                load_links=loading_links,work=np.linalg.norm(bare_work,2),
                retune=np.linalg.norm(retune_work,2),pulse=time)


def run():
    model = build()
    receiver = runpy.run_path(str(HERE/CFG["previous_receiver"]))
    src = runpy.run_path(str(receiver["HERE"]/receiver["CFG"]["source"]))
    gamma,live,old,h,duration,_,_ = src["prep"]()
    sigma = np.diag([.25,.25,.1,.1,.1,.1,.1])
    # One local pump b or d has inherited the whole residual field; project onto
    # the Ω-weight=2 block only to calculate a number-preserving observable.
    before = np.kron(live,sigma)
    u = old["unitary"](h,2*duration)
    field = np.trace((u@before@u.conj().T).reshape(3,7,3,7),axis1=1,axis2=3)
    change_basis = np.array([[1.,1.],[1.,-1.]])/np.sqrt(2)
    pump = change_basis@field[1:,1:]@change_basis.T
    output = model["transport"]@pump@model["transport"].conj().T
    q = model["pairs"]
    # Q(n)-Q(n') for the two registered diagonals. In this symmetric pair
    # sector only diagonal q states contribute to the integrated free stress.
    v1,v2 = np.array([2,1,2])/3,np.array([1,2,2])/3
    obs = (2/model["gap"])*((q@v1)**2-(q@v2)**2)/model["frequency"]
    observed = np.dot(np.diag(output)[2:].real,obs)
    ideal = np.dot(np.diag(pump).real,obs[np.array(model["target"])-2])
    expected = json.loads((receiver["HERE"]/"results.json").read_bytes())
    close(ideal,expected["rows"]["t2_lambda1"]["two_oblique_difference_over_gap"])
    bound = 2*np.max(abs(obs))*model["certified_error"]*np.trace(pump).real
    assert abs(observed-ideal)<bound<.001
    def value(x):
        return float(f"{float(x):.8g}")
    return {"total_sites":27,"real_loading_hops":model["load_links"],
            "independent_opposite_mode_pairs":len(q),
            "coupling":CFG["source_to_pair_on_resonance"],"pulse_time":value(model["pulse"]),
            "analytic_ready_code_error_bound":value(model["certified_error"]),
            "observed_ready_code_error":value(model["local_error"]),
            "detuned_probability_less_than_1e_minus_8":bool(model["leakage_probability"]<1e-8),
            "switch_work_norm_below_1e_minus_7":bool(model["work"]<1e-7),
            "retuning_work_norm_below_1e_minus_7":bool(model["retune"]<1e-7),
            "directional_contrast_expected":round(float(ideal),8),
            "directional_contrast_local":round(float(observed),8),
            "directional_contrast_certified_error":value(bound)}


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check",action="store_true")
    args=parser.parse_args()
    result=run()
    saved=HERE/"results.json"
    if args.check:
        if json.loads(saved.read_bytes())!=result:
            raise ValueError("Stored result differs")
        print("1839 PASS",hashlib.sha256(saved.read_bytes()).hexdigest()[:12])
    else:
        saved.write_text(json.dumps(result,indent=2)+"\n",encoding="utf8")
