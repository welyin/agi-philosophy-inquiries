"""Decode cyclic permutation sectors of three harvested GHZ resources."""
import argparse
import hashlib
import itertools
import json
import math
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
letters = list(itertools.product(range(2),repeat=3))
logical = list(itertools.product(range(2),repeat=4))


def rotations(d, site):
    grid = np.arange(d*d,dtype=float).reshape(d,d)
    matrix = np.cos(grid*(site+1.33)) + 1j*np.sin(grid*(site+2.54)+0.2)
    result,_ = np.linalg.qr(matrix)
    return result


def decode(d, physical_rotations, one_staggered):
    n = d**3
    basis = list(itertools.product(range(d),repeat=3))
    idx = {x:j for j,x in enumerate(basis)}
    cycle, flip = np.zeros((n,n)),np.zeros((n,n))
    for j,(a,b,c) in enumerate(basis):
        cycle[idx[c,a,b],j] = 1
        flip[idx[a,c,b],j] = 1
    eye = np.eye(n)
    phase = np.exp(2j*np.pi/3)
    proj = (eye + cycle/phase + cycle@cycle/phase**2)/3
    projectors = [proj,flip@proj.conj()]
    assert np.max(abs(proj@proj-proj))<1e-12
    assert np.max(abs(cycle@proj-phase*proj))<1e-12
    assert np.max(abs(flip@cycle@flip-cycle.T))<1e-12

    grams=[]
    for party in range(4):
        unitary = rotations(d,party) if physical_rotations else np.eye(d)
        columns=[]
        for word in letters:
            vec = np.kron(np.kron(unitary[:,word[0]],unitary[:,word[1]]),unitary[:,word[2]])
            columns.append(vec)
        transformed=np.stack(columns,axis=1)
        mapped = [action@transformed for action in projectors]
        grams.append([[mapped[t].conj().T @ mapped[u] for u in range(2)] for t in range(2)])
    amp=np.array([(-1j)**sum(w)*(-1 if one_staggered and w[1] else 1) for w in letters])/math.sqrt(8)
    density=np.zeros((16,16),complex)
    for a,u in enumerate(logical):
        for b,t in enumerate(logical):
            g = np.ones((8,8),complex)
            for r in range(4):
                g *= grams[r][t[r]][u[r]]
            density[a,b] = np.vdot(amp,g@amp)
    assert np.max(abs(density-density.conj().T))<1e-12
    return density


def estimate(rho):
    pass_all = np.trace(rho).real
    dicke = np.array([int(sum(w)==2) for w in logical])/math.sqrt(6)
    contribution = np.vdot(dicke,rho@dicke).real
    bell_yield = bell_score = 0.0
    bell = np.array([0.0,1.0,1.0,0.0])/math.sqrt(2)
    for helpers in [(0,1),(1,0)]:
        slots = [j for j,w in enumerate(logical) if w[2:]==helpers]
        part = rho[np.ix_(slots,slots)]
        bell_yield += np.trace(part).real
        bell_score += np.vdot(bell,part@bell).real
    return {"all_pass":round(pass_all,11), "dicke_fidelity":round(contribution/pass_all,11),
            "bell_pass":round(bell_yield,11), "bell_fidelity":round(bell_score/bell_yield,11)}


def report():
    inputs=json.loads((HERE/"inputs.json").read_text(encoding="utf8"))
    old=json.loads((HERE/inputs["source"]).read_text(encoding="utf8"))
    ref=decode(2,False,False)
    for dim in inputs["local_dimensions"]:
        assert np.linalg.norm(ref-decode(dim,True,False))<1e-12
    base,staggered=estimate(ref),estimate(decode(3,True,True))
    assert abs(base["all_pass"]-1/6)<1e-10 and base["dicke_fidelity"]==1
    assert abs(base["bell_pass"]-1/9)<1e-10 and base["bell_fidelity"]==1
    assert abs(staggered["all_pass"]-23/162)<1e-10
    assert abs(staggered["dicke_fidelity"]-3/23)<1e-10
    row=old[inputs["source_branch"]]["3"]
    # Use conservative values from the already frozen finite-flight certificate.
    f = row["one_flight_joint_GHZ_fidelity_lower"]-1e-9
    s = row["all_launch_herald_probability"]-1e-14
    out={}
    for target,p in [("four_party_dicke",1/6),("two_party_bell",1/9)]:
        accepted=p-math.sqrt(1-f)
        out[target]={"ideal_given_three":round(p,10),"ideal_per_stock":float(f"{s*p:.10g}"),
            "finite_flight_per_stock_lower":float(f"{s*accepted:.10g}"),
            "finite_flight_conditional_fidelity_lower":round(1-(1-f)/accepted,9)}
    return {"common_basis":base,"one_address_physical_twist":staggered,
            "tested_local_dimensions":inputs["local_dimensions"],"full_launch_and_fidelity":out}


if __name__ == "__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    check=parser.parse_args().check
    path=HERE/"results.json"
    result=report()
    data=json.dumps(result,indent=2)+"\n"
    if check:
        assert json.loads(path.read_text(encoding="utf8"))==result
        print("2529 main",hashlib.sha256(data.encode()).hexdigest()[:12])
    else:
        path.write_bytes(data.encode())
