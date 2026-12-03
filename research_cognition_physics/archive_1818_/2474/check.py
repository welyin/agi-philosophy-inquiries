"""Three synchronized sites, the archived source, and a flagged known-site erasure."""
import argparse
import hashlib
import itertools
import json
import math
from pathlib import Path
import sys

import numpy as np


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]


def ready_source():
    sys.path.insert(0, str(ROOT/"猜想/知行闭环的分化与物质生成猜想/闭环分化验证"))
    import quantum_recursive_ports as seed
    active, clock = seed.tick(seed.seed(0,0),0,7)
    ready = active[1,0,0,:2,:2,0,0,0]
    np.testing.assert_allclose(ready,np.eye(2)/math.sqrt(2),atol=2e-13)
    ybasis = np.array([[1,1],[1j,-1j]])/math.sqrt(2)
    pair = ybasis.conj().T@ready@ybasis
    np.testing.assert_allclose(pair,np.eye(2)/math.sqrt(2),atol=2e-13)
    assert clock==1
    return pair


def qutrit_checks(pair, angle):
    code = np.zeros((3,3,3,2),complex)
    for k in range(2):
        for t in range(3):
            code[t,(t+k)%3,(t+2*k)%3,k] = 1/math.sqrt(3)
    worst_kl = 0.
    fidelities = []
    num = np.arange(3)
    phase = np.exp(-1j*angle*(num[:,None]==num[None,:]))
    carried = np.einsum("ab,abck,kr->abcr", phase,code,pair)
    target = np.diag([np.exp(-1j*angle),1])@pair
    for lost in range(3):
        cl = np.moveaxis(code,lost,0).reshape(3,9,2)
        for i,j in itertools.product(range(3),repeat=2):
            compressed = cl[i].conj().T@cl[j]
            worst_kl = max(worst_kl,float(np.max(abs(compressed-int(i==j)*np.eye(2)/3))))
        survivor = [i for i in range(3) if i!=lost]
        # Decode two real surviving labels into logical k and the value at the lost site.
        decoded = np.zeros((3,3,3,2),complex)
        for u,v in itertools.product(range(3),repeat=2):
            k = ((v-u)*pow(survivor[1]-survivor[0],-1,3))%3
            t = (u-survivor[0]*k)%3
            syndrome = (t+lost*k)%3
            for removed in range(3):
                index = [0]*3
                index[lost]=removed
                index[survivor[0]],index[survivor[1]]=u,v
                decoded[k,syndrome,removed,:]=carried[tuple(index)]
        density = np.einsum("kabr,labv->krlv",decoded,decoded.conj()).reshape(6,6)
        expected=np.zeros((3,2),complex)
        expected[:2]=target
        vec=expected.ravel()
        fidelities.append(float(np.vdot(vec,density@vec).real))
    assert worst_kl<1e-12
    np.testing.assert_allclose(fidelities,[1]*3,atol=1e-12)
    return [round(x,10) for x in fidelities]


def surviving_density(state, lost):
    kept = [i for i in range(state.ndim) if i not in lost]
    grouped = np.transpose(state,kept+list(lost)).reshape(2**len(kept),-1)
    return grouped@grouped.conj().T


def run(data):
    pair = ready_source()
    words = np.array(data["path_words"])
    z = np.array(data["positions_m"])
    common = data["integrated_phase_offset_rad"]
    slope = data["integrated_phase_slope_rad_per_m"]
    curvature = data["integrated_phase_second_derivative_rad_per_m2"]
    phi = common+slope*z+curvature*z*z/2
    diff = words[0]-words[1]
    # Two conditional exchanges of path occupations, with the root never relabeled.
    np.testing.assert_array_equal(words[0][[1,0,3,2]],words[1])
    assert not diff.sum() and abs(diff@z)<1e-15
    theta = float(diff@phi)
    static=np.zeros((2,)*6,complex)
    evolved=np.zeros_like(static)
    for s,r in itertools.product(range(2),repeat=2):
        index=(s,r,*words[s])
        static[index]=pair[s,r]
        evolved[index]=pair[s,r]*np.exp(-1j*words[s]@phi)
    # Any one of the four actual lost particles has orthogonal code records.
    masks = [subset for n in range(1,5) for subset in itertools.combinations(range(2,6),n)]
    for mask in masks:
        np.testing.assert_allclose(surviving_density(static,mask),surviving_density(evolved,mask),atol=1e-12)
    # Uncompute the two controlled swaps. Every other output carrier is unchanged.
    unpacked = np.zeros_like(evolved)
    for s,r in itertools.product(range(2),repeat=2):
        for bitstring in itertools.product(range(2),repeat=4):
            restored = (bitstring[1],bitstring[0],bitstring[3],bitstring[2]) if s else bitstring
            unpacked[(s,r,*restored)]=evolved[(s,r,*bitstring)]
    decoded = unpacked[(slice(None),slice(None),*words[0])]
    assert math.isclose(float(np.linalg.norm(decoded)),1)
    plus = np.eye(2)/math.sqrt(2)
    quadrature = np.diag([1,1j])/math.sqrt(2)
    pcos = abs(np.vdot(plus,decoded))**2
    psin = abs(np.vdot(quadrature,decoded))**2
    np.testing.assert_allclose([pcos,psin],[(1+math.cos(theta))/2,(1+math.sin(theta))/2])
    fractions=data["alternative_spacing_ratio_a_to_b"]
    u,v=fractions
    assert math.gcd(u,v)==1
    all_present=data["independent_survival_per_atom"]**4
    def rounded(x):
        return round(float(x),10)
    return {
        "round":2474, "root_first_tick_ready_probability":1,
        "seed_partner_untouched_during_encoding_and_sensing":True,
        "sensitive_occupations_per_logical_word":words.sum(axis=1).tolist(),
        "second_difference_phase_radians":rounded(theta),
        "Bell_return_without_compensating_signal_phase":rounded(pcos),
        "phase_quadrature_probability_on_separate_repetitions":rounded(psin),
        "nonempty_erasure_masks_checked":len(masks),
        "all_atoms_present_probability":rounded(all_present),
        "heralded_exact_intended_logical_operation_probability":rounded(all_present),
        "best_all_trial_fidelity_to_intended_logical_operation":rounded((1+all_present)/2),
        "linear_leak_for_illustrative_slope_and_misalignment_rad":rounded(slope*data["right_station_misalignment_m"]),
        "primitive_signed_integer_vector_for_unequal_spacing":[v,-(u+v),u],
        "minimal_unit_weight_probes_for_that_spacing":2*(u+v),
        "two_site_equality_qutrit_positive_control_fidelity_for_loss_at_each_site":qutrit_checks(pair,theta)
    }


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("--check",action="store_true")
    args=cli.parse_args()
    result=run(json.loads((HERE/"inputs.json").read_bytes()))
    encoded=(json.dumps(result,indent=2)+"\n").encode()
    out=HERE/"results.json"
    if args.check:
        assert result==json.loads(out.read_bytes())
    else:
        out.write_bytes(encoded)
    print(hashlib.sha256(encoded).hexdigest()[:12])
