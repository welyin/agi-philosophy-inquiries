"""Two material clocks and one late dock; verify sharp distance to path records."""
import argparse
from fractions import Fraction as F
import hashlib
import itertools
import json
import math
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
CFG = json.loads((HERE / "inputs.json").read_bytes())
SIGNS = (-1, 1)
TRIPLES = list(itertools.product(SIGNS, repeat=3))
ORBITS = [(1,1,1), (1,1,-1), (1,-1,1), (1,-1,-1)]
I = np.eye(2)
X = np.array([[0., 1.],[1., 0.]])
Y = np.array([[0., -1j],[1j, 0.]])
Z = np.diag([1., -1.])


def compare_rows(path, signal):
    return [F((1+o[0]*o[1]*signal[0]+o[1]*o[2]*signal[1]+o[0]*o[2]*signal[2])/4) for o in path]


def encoded_path(q, r, k):
    return F(q[2] == r[2]) * (1 + k*q[0]*r[0]) * (1 + k*q[1]*r[1])/4


def fit_distance(k, lam):
    averages = [-k*k/2, -k/2, k*(1-3*lam)/4]
    record = compare_rows(ORBITS, averages)
    uncalibrated = [averages[0]/k**2, averages[1]/k, averages[2]/k]
    t = max(0,3*lam-1) * k*k/(8*(1+k))
    shifted = record.copy()
    for j,delta in enumerate([t,0,-t/2,-t/2]):
        shifted[j] += delta
    shifts = [2*t/k**2,t/k,t/k]
    latent = compare_rows(ORBITS,[a+b for a,b in zip(uncalibrated, shifts)])
    assert min(latent) >= 0 and sum(latent)==1
    mapped = []
    for r in ORBITS:
        reverse = tuple(-x for x in r)
        mapped.append(sum(weight*(encoded_path(q,r,k)+encoded_path(q,reverse,k)) for weight,q in zip(latent,ORBITS)))
    assert mapped == shifted and sum(abs(a-b) for a,b in zip(record,mapped))/2==t
    witness = lambda r:r[0]*r[1]/k**2+(r[0]*r[2]+r[1]*r[2])/k
    hidden_scores=[sum(witness(r)*encoded_path(q,r,k) for r in TRIPLES) for q in TRIPLES]
    assert min(hidden_scores)==-1
    deficit = max(F(0), -1-sum(witness(r)*p for r,p in zip(ORBITS,record)))
    assert t == deficit/(max(map(witness,ORBITS))-min(map(witness,ORBITS)))
    return averages,record,latent,t,deficit


def compiled_end_map(k, middle=True):
    phase = math.asin(float(k))
    close = math.cos(phase/2)
    skew = -1j * math.sin(phase/2)
    gate0 = close*np.eye(8) + skew*np.kron(np.kron(Z,Z),I)
    gate1 = close*np.eye(8) + skew*np.kron(np.kron(Z,I),Z) if middle else np.eye(8)
    ring = np.kron(-.5*I+1j*math.sqrt(3.)*X/2, np.eye(4))
    gates = [gate0,ring,gate1,ring]
    H = np.zeros((40,40),dtype=complex)
    for j,g in enumerate(gates):
        link = math.sqrt((j+1)*(4-j))*g
        left,right = slice(8*j,8*j+8), slice(8*j+8,8*j+16)
        H[right,left], H[left,right] = link, link.conj().T
    energies, vecs = np.linalg.eigh(H)
    evolution = (vecs*np.exp(-.5j*math.pi*energies))@vecs.conj().T
    column=evolution[:, :8]
    assert abs(column[:32]).max() < 1e-13
    assert np.allclose(column[32:],ring@gate1@ring@gate0,atol=2e-14)
    plus=np.array([1.,1.])/math.sqrt(2)
    return column[32:]@np.kron(I,np.kron(plus,plus)[:,None])


def effects(end):
    result={}
    for i,j,q in TRIPLES:
        a,b = (I+i*Y)/2, (I+j*Y)/2
        proj=np.kron((I+q*Z)/2,np.kron(a,b))
        result[i,j,q]=end.conj().T@proj@end
    assert np.allclose(sum(result.values()),I)
    return result


def pair_effect(rows, axes):
    a,b=axes
    return sum(key[a]*key[b]*proj for key,proj in rows.items())


def run():
    k=F(CFG["visibility_of_each_early_clock"])
    lam=F(4,5)
    assert k*k+lam*lam==1
    means,orbits,latent,dist,deficit=fit_distance(k,lam)
    for kn,ln in [(F(5,13),F(12,13)),(F(24,25),F(7,25)),(F(1),F(0))]:
        fit_distance(kn,ln)
    on=effects(compiled_end_map(k))
    off=effects(compiled_end_map(k,False))
    for target,axes in zip(means,[(0,1),(1,2),(0,2)]):
        assert np.allclose(pair_effect(on,axes),float(target)*I,atol=2e-14)
    assert np.allclose(pair_effect(off,(0,2)),-float(k)/2*I)
    for order,prob in zip(ORBITS,orbits):
        assert np.allclose(on[order]+on[tuple(-i for i in order)],float(prob)*I)
    h=F(CFG["cold_load_empty_chance"])
    positive_reconstructed = np.zeros_like(I,dtype=complex)
    for (i,j,q),mat in on.items():
        for initial_load,weight in ((0,h),(1,1-h)):
            final_load=int(q==1)
            positive=int(final_load-initial_load==1)
            positive_reconstructed += float(weight*i*(2*positive/h-1))*mat
    assert np.allclose(positive_reconstructed,float(means[2])*I)
    old=json.loads((HERE/CFG["ring_results"]).read_bytes())
    geo=json.loads((HERE/CFG["static_source_results"]).read_bytes())
    one_early = {}
    for name in ["timed","receiver_2"]:
        previous=geo["quantum_preparations"][name]["signed_geometry_difference_over_full_A_calibration"]
        one_early[name]=round(float(lam)*previous,10)
    assert old["return_original_full_item_excitation"]==.25
    err=sum(CFG["raw_channel_half_errors"])+CFG["frequency_table_tv_tolerance"]
    samples=math.ceil(2*math.log(8/CFG["failure_probability"])/CFG["frequency_table_tv_tolerance"]**2)
    return {
        "round":2405, "clock_k_lambda":[str(k),str(lam)], "pair_means_01_1Q_0Q":list(map(str,means)),
        "middle_on_minus_off_0Q":str(means[2]+k/2),
        "all_start_flip_invariant_orbit_probabilities":list(map(str,orbits)),
        "one_attaining_hidden_orbit_distribution":list(map(str,latent)),
        "sharp_orbit_table_tv_to_classical_path_class":str(dist), "decimal":float(dist),
        "witness_beyond_classical_bound":str(deficit),
        "unrestricted_bad_component_fraction_at_least":str(deficit/(1/k**2-1)),
        "one_early_probe_old_geometry_contrast":one_early,
        "all_full_input_operator_checks":True, "finite_clock_dimension":40,
        "geometry_moment_over_fixed_2403_calibration":list(map(str,[means[1],means[2]])),
        "certified_tv_margin_if_all_budget_met":round(float(dist)-err,10),
        "sufficient_iid_ready_trials_for_empirical_tv":samples,
    }


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("--check",action="store_true")
    bundle=(json.dumps(run(),indent=2,allow_nan=False)+"\n").encode()
    target=HERE/"results.json"
    if ap.parse_args().check:
        if target.read_bytes()!=bundle:
            raise SystemExit("2405 result mismatch")
    else:
        with target.open("xb") as writer:
            writer.write(bundle)
    print("2405",hashlib.sha256(bundle).hexdigest()[:12])
