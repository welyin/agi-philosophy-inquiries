"""Balanced two-input interference of the two archived mass-degenerate emissions."""
import argparse
import hashlib
import itertools
import json
import math
from pathlib import Path
import runpy

import numpy as np


HERE = Path(__file__).resolve().parent
CFG = json.loads((HERE/"inputs.json").read_bytes())
OUT = HERE/"results.json"


def close(x, y):
    np.testing.assert_allclose(x,y,atol=1e-10,rtol=0)


def tidy(x):
    values = np.asarray(x, dtype=float).copy()
    values[np.abs(values)<1e-11] = 0
    return np.round(values,12).tolist()


def fock(fermion):
    number = 2 if fermion else 6
    each = number//2
    states = [occ for occ in itertools.product(range(2 if fermion else number+1),repeat=4)
              if sum(occ)==number]
    indices = {v:i for i,v in enumerate(states)}
    hop = np.zeros((len(states),len(states)))
    for col,occ in enumerate(states):
        for dest,src in [(0,2),(1,3),(2,0),(3,1)]:
            if not occ[src] or (fermion and occ[dest]):
                continue
            new = list(occ)
            if fermion:
                sign = (-1)**sum(new[:src])
                new[src] -= 1
                factor = sign*(-1)**sum(new[:dest])
            else:
                factor = math.sqrt(occ[src]*(occ[dest]+1))
                new[src] -= 1
            new[dest] += 1
            hop[indices[tuple(new)],col] = factor
    close(hop,hop.T)
    values,vectors = np.linalg.eigh(hop)
    prop = (vectors*np.exp(-1j*math.pi*values/4))@vectors.T
    close(prop.conj().T@prop,np.eye(len(prop)))
    # i is the number of mode-0 quanta in one rail; the other mode carries each-i.
    basis = [indices[(i,each-i,j,each-j)] for i in range(each+1) for j in range(each+1)]
    v = prop[:,basis]
    units = np.array([sum(s[2:])*(3 if fermion else 1) for s in states])
    effects = np.array([v[units==k].conj().T@v[units==k] for k in range(7)])
    swap = np.eye((each+1)**2).reshape((each+1,)*4).transpose(1,0,2,3).reshape(len(basis),-1)
    sign = -1 if fermion else 1
    close(np.tensordot((-1.)**np.arange(7),effects,axes=1),sign*swap)
    close(effects,effects[::-1])
    if not fermion:
        check = effects[2]+effects[4]-3/8*sum(effects[::2])
        assert np.linalg.eigvalsh(check).min()>-1e-10
    def histogram(rho):
        q = np.einsum("kij,ji->k",effects,rho).real
        close(q.sum(),1)
        return q
    ket = np.eye(each+1)[:,-1]
    other = np.eye(each+1)[:,0]
    pure = np.outer(ket,ket)
    same = histogram(np.kron(pure,pure))
    orth = histogram(np.kron(pure,np.outer(other,other)))
    mixed = histogram(np.eye(len(basis))/len(basis))
    if fermion:
        close(same,[0,0,0,1,0,0,0])
        close(orth,[.25,0,0,.5,0,0,.25])
    else:
        close(same,[5/16,0,3/16,0,3/16,0,5/16])
        close(orth,[math.comb(6,i)/64 for i in range(7)])
    # Rail singlet in bosonic Fock space: it still has exactly three particles on each input.
    if not fermion:
        singlet = np.zeros(len(basis))
        for k in range(4):
            singlet[4*k+3-k] = (-1)**k/2
        close(histogram(np.outer(singlet,singlet)),[0,0,0,1,0,0,0])
        close(hop[:,basis]@singlet,np.zeros(len(hop)))
    return {"n_fock":len(states),"identical_pure":tidy(same),"opposite_tags":tidy(orth),
            "iid_uniform_internal":tidy(mixed)}


def run():
    previous = runpy.run_path(str(HERE/CFG["source_program"]))["run"]()
    assert previous == json.loads((HERE/CFG["source_archive"]).read_bytes())
    s = previous["rows"]["0.5"]
    selected = 4/729
    close(s["shared"]["selected_per_trial"],selected)
    close(s["independent"]["selected_per_trial"],2/729)
    fermion, boson = fock(True),fock(False)
    f,b = (np.array(x["identical_pure"]) for x in (fermion,boson))
    mixed = np.convolve([.5,0,0,.5],[1/8,3/8,3/8,1/8])
    half = (f+b+2*mixed)/4
    close(half[[2,4]].sum(),9/32)
    close(half@((-1.)**np.arange(7)),0)
    worst = selected**2*3/16
    assert abs(worst-1/177147)<1e-16
    miss = 1-CFG["zero_false_positive_search_probability"]
    exposures = math.ceil(math.log(miss)/math.log1p(-worst))
    mass = json.loads((HERE/CFG["capture_settings"]).read_bytes())["receiver_rest_mass"]
    omega = math.sqrt(2.)
    k = np.arange(7)
    masses = np.sqrt(mass**2+2*mass*k*omega+k*k)
    close(masses[:4],previous["receiver_mass_spectrum"])
    assert 2*CFG["energy_bin_absolute_error"]<omega
    # Nonlinear competitor: original passive gate on <=3 particles, identity on all six.
    nonlinear = np.array([0,0,0,1,0,0,0])
    close(nonlinear,f)
    return {"original_rate_one_triple":tidy(selected),"two_triples":tidy(selected**2),
            "heavy":fermion,"light":boson,"one_heavy_one_light":tidy(mixed),
            "independent_old_signs_equal_mix_histogram":tidy(half),"absorber_masses":tidy(masses),
            "worst_two_bin_per_six_sources":tidy(worst),"worst_one_bin":tidy(worst/2),
            "paired_trials_for_at_least_one_hit_with_probability_0p95":exposures,
            "bounded_light_two_bin_probability_under_angle_error":
                tidy(3/16-6*CFG["angle_error_radians"])}


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--check",action="store_true")
    r = run()
    if p.parse_args().check:
        if json.loads(OUT.read_bytes())!=r:
            raise SystemExit("1849 results differ")
    else:
        with OUT.open("x",encoding="utf8",newline="\n") as stream:
            stream.write(json.dumps(r,indent=2)+"\n")
    print("1849 PASS",hashlib.sha256(OUT.read_bytes()).hexdigest()[:12])
