"""Two angular-momentum ledgers, recoil reset, and two neutral memory readouts."""
import argparse
import json
import math
from collections import defaultdict
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
M = 2
STEPS = (1, 2)
LOAD = (0.31, 0.73)  # two independent cargo gaps
X = np.array([[0, 1], [1, 0]])
Y = np.array([[0, -1j], [1j, 0]])
Z = np.diag([1, -1])
HAD = (X + Z) / math.sqrt(2)
PHASE = np.diag([1, -1j])
READ = np.kron(PHASE, HAD @ PHASE)


def support(s, kind):
    if kind == "quartic":
        return np.array([[s*s/4.8 + 0.012*s**4]])
    return np.array([[s*s/4.8, -0.32], [-0.32, s*s/10.2 + 0.95]])


def unitary(h, time):
    energy, eigen = np.linalg.eigh(h)
    return (eigen * np.exp(-1j*time*energy)) @ eigen.conj().T


# Registers: cargo A,B; neutral memories A,B; two recoil momenta; two shape
# registers; a neutral which-path record. A third, inert keeper carries -M.
BLANK = (0, 0, 0, 0, M, M, 0, 0, 0)


def validate(state):
    assert abs(sum(abs(z)**2 for z in state.values()) - 1) < 2e-13
    assert all(a + 2*b + s1 + s2 - M == M for a,b,_,_,s1,s2,_,_,_ in state)
    return state


def cargo_gate(state, cargo, rotor, gate):
    out = defaultdict(complex)
    for k, z in state.items():
        for bit in (0, 1):
            value = gate[bit, k[cargo]]
            if value:
                dest = list(k)
                dest[cargo] = bit
                dest[4+rotor] += STEPS[cargo]*(k[cargo]-bit)
                out[tuple(dest)] += value*z
    return validate(out)


def free(state, kind, time):
    out = defaultdict(complex)
    propagators = {}
    for k, z in state.items():
        for s in k[4:6]:
            if s not in propagators:
                propagators[s] = unitary(support(s,kind),time)
        phase = np.exp(-1j*time*(k[0]*LOAD[0] + k[1]*LOAD[1]))
        for c, ca in enumerate(propagators[k[4]][:, k[6]]):
            for d, cb in enumerate(propagators[k[5]][:, k[7]]):
                dest = (*k[:6], c, d, k[8])
                out[dest] += phase*ca*cb*z
    return validate(out)


def mark(state, overlap):
    out = defaultdict(complex)
    for k, z in state.items():
        assert k[-1] == 0
        if k[0]:
            out[k] += overlap*z
            out[(*k[:-1],1)] += math.sqrt(1-overlap**2)*z
        else:
            out[k] += z
    return validate(out)


def export(state, cargo, rotor):
    out = defaultdict(complex)
    for k, z in state.items():
        dest = list(k)
        dest[cargo],dest[2+cargo] = k[2+cargo],k[cargo]
        dest[4+rotor] += STEPS[cargo]*(k[cargo]-dest[cargo])
        out[tuple(dest)] += z
    return validate(out)


def reduce_to(state, pair):
    columns = defaultdict(lambda: np.zeros(4,complex))
    for k, z in state.items():
        spectator = tuple(n for j,n in enumerate(k) if j not in pair)
        columns[spectator][2*k[pair[0]]+k[pair[1]]] += z
    return sum(np.outer(col,col.conj()) for col in columns.values())


def metrics(rho):
    pt = rho.reshape(2,2,2,2).transpose(0,3,2,1).reshape(4,4)
    neg = -np.minimum(np.linalg.eigvalsh(pt),0).sum()
    corr = np.array([[np.trace(rho@np.kron(a,b)).real for b in (X,Y,Z)] for a in (X,Y,Z)])
    singular = np.linalg.svd(corr,compute_uv=False)
    return dict(negativity=neg, purity=np.trace(rho@rho).real,
                Cxx=corr[0,0], Czz=corr[2,2], fixed_CHSH=math.sqrt(2)*(corr[0,0]+corr[2,2]),
                optimal_CHSH=2*np.linalg.norm(singular[:2]))


def branch_energy(a,b,kind,split):
    s1,s2 = (M-a,M-2*b) if split else (M-a-2*b,M)
    return (np.linalg.eigvalsh(support(s1,kind))[0] + np.linalg.eigvalsh(support(s2,kind))[0]
            + a*LOAD[0] + b*LOAD[1])


def protocol(kind, split, overlap, time):
    routes = (0,int(split))
    state = {BLANK: 1}
    for cargo,rotor in enumerate(routes):
        state = cargo_gate(state,cargo,rotor,HAD)
    for _ in range(2):
        state = free(state,kind,time/2)
        for cargo,rotor in enumerate(routes):
            state = cargo_gate(state,cargo,rotor,X)
    state = mark(state,overlap)
    raw = reduce_to(state,(0,1))
    assert np.max(abs(raw-np.eye(4)/4)) < 1e-13
    for cargo,rotor in enumerate(routes):
        state = export(state,cargo,rotor)
    assert all(k[:2] == (0,0) and k[4:6] == (M,M) for k in state)
    rho = READ @ reduce_to(state,(2,3)) @ READ.conj().T
    return dict(cargo_only=metrics(raw), exported_memories=metrics(rho))


def compute():
    result = {}
    for kind in ("quartic","radial"):
        config = {}
        for split in (False,True):
            levels = np.array([branch_energy(a,b,kind,split) for a,b in ((0,0),(0,1),(1,0),(1,1))])
            levels -= levels[0]
            K = levels[0]-levels[1]-levels[2]+levels[3]
            config["split" if split else "shared"] = dict(levels_above_blank=levels.tolist(),cross_energy=K)
        shared = config["shared"]
        separate = config["split"]
        assert np.max(abs(np.array(shared["levels_above_blank"][:3])-separate["levels_above_blank"][:3])) < 1e-13
        assert abs(separate["cross_energy"]) < 1e-13
        time = math.pi/shared["cross_energy"]
        config["time"] = time
        for split,name in ((False,"shared"),(True,"split")):
            for overlap in (1.0,0.8,0.0):
                obs = protocol(kind,split,overlap,time)
                config[name][f"marker_overlap_{overlap:.1f}"] = obs
                if split:
                    assert abs(obs["exported_memories"]["negativity"]) < 1e-13
                elif kind == "quartic":
                    mem = obs["exported_memories"]
                    assert abs(mem["negativity"]-overlap/2) < 1e-13
                    assert abs(mem["fixed_CHSH"]-math.sqrt(2)*(1+overlap)) < 1e-13
        result[kind] = config
    return result


def compare(a,b):
    if isinstance(a,dict):
        assert a.keys()==b.keys()
        for key in a:
            compare(a[key],b[key])
    else:
        np.testing.assert_allclose(a,b,atol=2e-11,rtol=2e-11)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    data = compute()
    path = HERE/"independent_results.json"
    if parser.parse_args().check:
        compare(data,json.loads(path.read_bytes()))
        print("3609 independent OK")
    else:
        path.write_text(json.dumps(data,indent=2)+"\n",encoding="utf8")
