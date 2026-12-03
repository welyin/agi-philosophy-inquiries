"""Transverse-mode interventions before fermion exchange and heat readout."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
I = np.eye(2, dtype=complex)
X = np.array([[0, 1], [1, 0]],complex)


def omega_shift(d):
    shift = np.roll(np.eye(d), 1, axis=0)
    clock = np.diag(np.exp(2j*np.pi*np.arange(d)/d))
    return [np.linalg.matrix_power(shift,k) @ np.linalg.matrix_power(clock,l)
            for k in range(d) for l in range(d)]


def overlap(rho, spin, orbit):
    V = np.kron(spin,orbit)
    return float(np.trace(rho @ V @ rho @ V.conj().T).real)


def prob_double(v, transmission=.5):
    return 2*transmission*(1-transmission)*(1-v)


def sample_mixed(d):
    size=2*d
    i,j=np.indices((size,size))
    z=np.cos((i+1)*(j+2)*.47)+1j*np.sin((i+2)*(j+3)*.29)
    rho=z @ z.conj().T
    return rho/np.trace(rho)


def run():
    a=np.diag([.5,.5,0.,0.])
    b=np.diag([.5,0.,0.,.5])
    angles=[(.3,.4),(.2,.9),(.7,1.2),(0,0)]
    for theta,phi in angles:
        rot=np.array([[np.cos(theta),-np.exp(-1j*phi)*np.sin(theta)],
                      [np.exp(1j*phi)*np.sin(theta),np.cos(theta)]])
        assert np.allclose(overlap(a,rot,I),overlap(b,rot,I))
    scans={}
    for key,rho in [("a",a),("b",b)]:
        scans[key]=[prob_double(overlap(rho,I,orb)) for orb in [I,X]]
    assert np.allclose(scans["a"],[.25,.25]) and np.allclose(scans["b"],[.25,.5])
    estimates=[]
    for d in [2,3]:
        rho=sample_mixed(d)
        reduced=rho.reshape(2,d,2,d).trace(axis1=1,axis2=3)
        direct=float(np.trace(reduced @ reduced).real)
        for t in [.4,.5]:
            mean=np.mean([prob_double(overlap(rho,I,U),t) for U in omega_shift(d)])
            inferred=d*(1-mean/(2*t*(1-t)))
            assert abs(inferred-direct)<1e-12
            estimates.append([d,t,round(float(mean),10),round(direct,10)])
    choices=[.5,17/18]
    predicted=[prob_double(x/2) for x in choices]
    assert abs(predicted[0]-predicted[1]-1/9)<1e-13
    return {"round":2545,"spin_rotation_blind_case":{"same_spin_in_two_modes":scans["a"],"spin_correlated_with_mode":scans["b"],"settings":["identity","swap_transverse_modes_on_only_one_copy"]},"arbitrary_spin_orbit_mixed_state_checks_d_T_mean_double_spin_purity":estimates,"two_mode_twirl_parent_holdout":{"target_spin_purities":choices,"after_two_certified_weak_events_double_fractions":predicted,"separation":1/9,"symmetric_probability_error_budget_strictly_below":1/18},"spin_reference_bell_projector_for_example_purified_vs_independent_mixed":[1.0,.25]}


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("--check",action="store_true")
    args=ap.parse_args()
    result=run()
    body=(json.dumps(result,ensure_ascii=False,indent=2)+"\n").encode()
    path=HERE/"independent_results.json"
    if args.check:
        if json.loads(path.read_text(encoding="utf-8-sig"))!=result:
            raise SystemExit("2545 independent mismatch")
    else:
        path.write_bytes(body)
    print("2545 independent",hashlib.sha256(body).hexdigest()[:12])
