"""Two 1917 opposite-charge pairs at separate charge-conserving stations."""
import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
ONE = np.eye(2, dtype=complex)
Z = np.diag([1, -1])
X = np.array([[0, 1], [1, 0]], complex)
Y = np.array([[0, -1j], [1j, 0]])
BASIS = np.eye(4, dtype=complex)[:, [1, 2]]
NEUTRAL = BASIS @ BASIS.conj().T
CHARGE = np.kron(Z, ONE) + np.kron(ONE, Z)


def charged_pairs(signal_angle, reference_angle, reference_plus=0.5):
    """Signal logical input → two local two-slot spaces ordered as (signal, reference)."""
    output = np.zeros((16, 2), complex)
    for signal in (0, 1):
        for ref in (0, 1):
            a, b = 2*signal+ref, 2*(1-signal)+(1-ref)
            ref_weight = reference_plus if ref==0 else 1-reference_plus
            output[4*a+b,signal] = math.sqrt(ref_weight)*np.exp(1j*(signal*signal_angle+ref*reference_angle))
    assert np.allclose(output.conj().T@output,ONE)
    return output


def signature(signal_angle, reference_angle):
    iso=charged_pairs(signal_angle,reference_angle)
    inc=np.ones(2)/math.sqrt(2)
    ket=iso@inc
    joint0=np.kron(NEUTRAL,NEUTRAL)
    prob=float(np.vdot(ket,joint0@ket).real)
    out={"neutral_probability":prob}
    for name,pauli in [("XX",X),("YX",Y)]:
        matrix=np.kron(BASIS@pauli@BASIS.T,BASIS@X@BASIS.T)
        assert np.allclose(matrix@np.kron(CHARGE,np.eye(4)),np.kron(CHARGE,np.eye(4))@matrix)
        assert np.allclose(matrix@np.kron(np.eye(4),CHARGE),np.kron(np.eye(4),CHARGE)@matrix)
        eplus=(joint0+matrix)/2
        out[name+"_joint_plus"]=float(np.vdot(ket,eplus@ket).real)
        out[name+"_conditional_correlation"]=float(np.vdot(ket,matrix@ket).real/prob)
    expected=np.exp(1j*(signal_angle-reference_angle))
    assert np.allclose(out["XX_conditional_correlation"]+1j*out["YX_conditional_correlation"],expected)
    return out


def recover(signal_angle, reference_angle, ref_plus=0.5):
    iso=charged_pairs(signal_angle,reference_angle,ref_plus)
    # After a herald, Alice's labels 01,10 encode the two original input vectors.
    eligible=[1-ref_plus,ref_plus]
    uniform=min(eligible)
    filter_amp=np.sqrt(uniform/np.array(eligible))
    phase=np.diag([1,np.exp(1j*(signal_angle-reference_angle))])
    outcome=[]
    for sign in (1,-1):
        b_vector=BASIS@np.array([1,sign])/math.sqrt(2)
        read=np.kron(BASIS.conj().T,b_vector.conj().reshape(1,4))
        corrected = np.diag([sign,1])@np.diag(filter_amp)@read@iso
        target=math.sqrt(uniform/2)*np.exp(1j*reference_angle)*phase
        assert np.allclose(corrected,target)
        outcome.append(corrected)
    # Bell test with an untouched spectator, not conditioned on Bob's X outcome.
    bell=np.eye(2).flatten()/math.sqrt(2)
    target=np.kron(phase,ONE)@bell
    vectors=[np.kron(k,ONE)@bell for k in outcome]
    state=sum(np.outer(v,v.conj()) for v in vectors)
    p=float(np.trace(state).real)
    return {"uniform_success":p,"Bell_fidelity_to_phase_gate_on_success":float(np.vdot(target,state@target).real/p)}


def allowed_sector_state(angle,reference_angle):
    v=charged_pairs(angle,reference_angle)@np.ones(2)/math.sqrt(2)
    rho=np.outer(v,v.conj())
    qa=np.repeat(np.diag(CHARGE),4)
    qb=np.tile(np.diag(CHARGE),4)
    mask=(qa[:,None]==qa[None,:])&(qb[:,None]==qb[None,:])
    return rho*mask


def calculate():
    zero,pi=allowed_sector_state(0,0),allowed_sector_state(math.pi,0)
    optimum=.5+.25*np.abs(np.linalg.eigvalsh(zero-pi)).sum()
    assert abs(optimum-.75)<1e-12
    # Unknown constant source phase versus fresh, independently randomized phases.
    chi=[0,math.pi/2,math.pi,3*math.pi/2]
    raw=[signature(-math.pi/4+s,r)["XX_joint_plus"] for s in chi for r in chi]
    shared=[signature(-math.pi/4+k,k)["XX_joint_plus"] for k in chi]
    assert np.allclose(np.mean(raw),.25) and np.allclose(shared,shared[0])
    # An isolated payer with sharp initial balance stores opposite signs; in a
    # complete waiting Hamiltonian payer+material have precisely the same energy.
    joint_energies=[(10+q)+(20-q) for q in (-1,1)]
    assert joint_energies[0]==joint_energies[1]
    epsilon=.002
    complex_error=4*math.sqrt(2)*epsilon
    return {"same_reference_phase":{
                "zero_signed_control":signature(0,0),"first_registered_dwell":signature(-math.pi/4,0),
                "second_registered_dwell":signature(-math.pi/2,0)},
            "equal_prior_0_vs_pi_max_discrimination_probability":float(optimum),
            "balanced_heralded_recovery":recover(-math.pi/4,0),
            "three_quarters_plus_reference_after_filter":recover(-math.pi/4,0,.75),
            "four_phase_average_same_source_XX_joint_plus":float(np.mean(shared)),
            "four_phase_average_independent_sources_XX_joint_plus":float(np.mean(raw)),
            "isolated_payer_total_energies_in_both_arms":joint_energies,
            "per_registered_joint_plus_probability_error":epsilon,
            "complex_quadrature_error":complex_error,
            "constant_slope_double_dwell_residual_error":3*complex_error+complex_error**2}


def clean(value):
    if isinstance(value,dict):
        return {k:clean(v) for k,v in value.items()}
    if isinstance(value,list):
        return [clean(v) for v in value]
    return round(float(value),12)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    args=parser.parse_args()
    result=clean(calculate())
    rendered=json.dumps(result,ensure_ascii=False,indent=2,sort_keys=True)+"\n"
    path=HERE/"independent_results.json"
    if args.check:
        if json.loads(path.read_text(encoding="utf-8"))!=result:
            raise SystemExit("Stored independent results differ")
    else:
        path.write_text(rendered,encoding="utf-8")
    print("1940 local opposite-charge reference OK",hashlib.sha256(rendered.encode()).hexdigest()[:12])
