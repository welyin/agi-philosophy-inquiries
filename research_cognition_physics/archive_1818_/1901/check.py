"""Resolve one paid absorber's external pulse and bound the recoverable time-order coherence."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import runpy

import numpy as np

HERE = Path(__file__).resolve().parent


def soft(e, p, mu):
    """Difference of the two transverse contractions, for collinear on-shell legs."""
    return (1-mu*mu)*p*p/(e-mu*p)


def fidelity(a, b):
    return float(np.sqrt(np.asarray(a)*np.asarray(b)).sum())


def joint_probe_and_visibility(psi, phi):
    """An explicit branch-preserving pointer; two remote matter codes are 00 and 11."""
    v = np.zeros((4, len(psi)),complex)
    v[0], v[3] = psi/np.sqrt(2), phi/np.sqrt(2)
    reduced = v@v.conj().T
    z = 2*abs(reduced[0,3])
    assert np.isclose(z,abs(np.vdot(psi,phi)))
    X=np.array([[0,1],[1,0]])
    Y=np.array([[0,-1j],[1j,0]])
    Z=np.diag([1.,-1.])
    corr=np.array([[np.trace(reduced@np.kron(a,b)).real for b in (X,Y,Z)] for a in (X,Y,Z)])
    vals=np.linalg.svd(corr,compute_uv=False)
    return z,2*np.hypot(*vals[:2])


def run():
    cfg=json.loads((HERE/"inputs.json").read_bytes())
    old=runpy.run_path(str(HERE/cfg["catalogue"]))
    slots=old["catalogue"]()
    assert slots[(1,1,1)]==("Dirac",(3,0,0),0)
    assert slots[(1,1,2)]==("KG",(3,0,0),0)
    M=cfg["absorber_rest_mass"]
    omega=math.sqrt(2)
    u=cfg["calibrated_single_particle_split_probability"]
    bins=[math.comb(3,j)*u**j*(1-u)**(3-j) for j in range(4)]
    p_mid=bins[1]+bins[2]
    for mu in [-.88,-.3,0,.4,.9]:
        for sign in (-1,1):
            assert np.isclose(soft(3*omega,3*sign,mu),3*soft(omega,sign,mu))
    mu=cfg["side_cosine"]
    def capture(k):
        return soft(M+k*omega,k,mu)+soft(M+(3-k)*omega,3-k,mu)-3*soft(omega,1,mu)
    whole, middle=capture(0),capture(1)
    assert np.isclose(capture(3),whole) and np.isclose(capture(2),middle)
    baseline=json.loads((HERE/cfg["old_receiver_results"]).read_bytes())
    # Cross-check with the old independent integrated-stress numbers in its physical units.
    out_heavy=whole+3/omega
    out_light=(1-p_mid)*whole+p_mid*middle+3/omega
    old_pressure = baseline["rows"][str(u)]["conditional_total_positive_arm_pressure"]
    np.testing.assert_allclose([out_heavy,out_light], old_pressure, atol=1e-9, rtol=0)
    floor=abs(whole-middle)/2
    good_error=2*cfg["unaccounted_in_out_kinetic_energy_sum"]+cfg["propagation_clock_and_readout_absolute_error"]
    assert good_error<floor
    D=np.array([1.,0.]); K=np.array([1-p_mid,p_mid])
    record1=fidelity(D,K)
    record2=fidelity(np.kron(D,K),np.kron(K,D))
    unordered=np.array([1-p_mid,p_mid])
    assert fidelity(unordered,unordered)==1
    eps=cfg["conditional_wrong_or_lost_binary_record"]
    noisy=fidelity([1-eps,eps],[1-p_mid+eps,p_mid-eps])
    low, high = eps, p_mid-eps
    worst_joint = np.array([1-low-high,high,low,0.])
    joint_bound = 1-(math.sqrt(high)-math.sqrt(low))**2
    assert np.isclose(fidelity(worst_joint,worst_joint[[0,2,1,3]]),joint_bound)
    for both in np.linspace(0,low,21):
        joint=np.array([1-low-high+both,high-both,low-both,both])
        assert fidelity(joint,joint[[0,2,1,3]])<=joint_bound+1e-12
    states=[(np.sqrt(D),np.sqrt(K)),(np.sqrt(np.kron(D,K)),np.sqrt(np.kron(K,D)))]
    witnesses=[joint_probe_and_visibility(a,b) for a,b in states]
    assert np.allclose([x[0] for x in witnesses],[record1,record2])
    def tidy(x):
        if isinstance(x,dict): return {k:tidy(v) for k,v in x.items()}
        if isinstance(x,list): return [tidy(v) for v in x]
        if isinstance(x,(float,np.floating)): return round(float(x),10)
        return x
    return tidy({"source":{"single_KG_occupancy_probabilities":bins,"middle_given_three_light":p_mid},
        "conditional_side_pulse":{"whole":whole,"middle":middle,"absolute_separation":2*floor,
            "conditional_absolute_margin":floor-good_error,
            "normalized_midpoint":(whole+middle)/2,"two_absorbers_outgoing_mean_heavy_light":[out_heavy,out_light]},
        "record_bounds":{"first_slot_visibility":record1,"two_time_resolved_visibility":record2,
            "two_slots_from_noisy_marginals_without_independence":joint_bound,
            "pooled_total_record_overlap":1.0,"first_slot_visibility_allowing_error":noisy,
            "optimal_CHSH_at_ideal_one_two_slot_caps":[x[1] for x in witnesses],
            "equatorial_CHSH_at_ideal_one_two_slot_caps":[2*np.sqrt(2)*record1,2*np.sqrt(2)*record2],
            "equatorial_CHSH_cap_with_error":2*np.sqrt(2)*noisy}})


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--check",action="store_true")
    result=run()
    body=json.dumps(result,indent=2)+"\n"
    path=HERE/"results.json"
    if p.parse_args().check: assert json.loads(path.read_bytes())==result
    else: path.write_text(body,encoding="utf8")
    print("1901 capture and interference",hashlib.sha256(body.encode()).hexdigest()[:12])
