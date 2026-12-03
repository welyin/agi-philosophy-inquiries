"""Recover the fixed mother pair by coherent spectral prediction and phase correction."""

import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np


OUTPUT = Path(__file__).resolve().with_name("independent_results.json")


def squared_norm(values):
    return float(np.vdot(values, values).real)


def trace_error(matrix):
    return np.abs(np.linalg.eigvalsh(matrix)).sum()/2


def case(schmidt, record, z_angle=0., f_angle=0.):
    probability = np.array(schmidt)
    d = len(probability)
    assert abs(sum(probability)-1) < 1.e-13
    amplitudes = np.sqrt(probability)
    env = np.column_stack((np.full(d,math.sqrt(1-record**2)),record*np.eye(d)))
    omega = np.diag(amplitudes)
    psi = omega[:,:,None]*env[:,None,:]
    z_basis = np.eye(d)
    z_basis[:2,:2] = [[math.cos(z_angle),-math.sin(z_angle)],
                       [math.sin(z_angle),math.cos(z_angle)]]
    phase = np.exp(2j*np.pi*np.outer(np.arange(d),np.arange(d))/d)
    readout = phase*np.exp(1j*f_angle*np.arange(d))/math.sqrt(d)
    target_f = phase*amplitudes
    assert np.allclose(readout@readout.conj().T,np.eye(d))
    # B performs a projective prediction, copies its rail to D, then uncomputes.
    actual = np.zeros((d,d,d+1,d),complex)
    ideal_copy = np.zeros_like(actual)
    e_z = 0.
    for j in range(d):
        proj = np.outer(z_basis[:,j],z_basis[:,j])
        branch = np.einsum("xb,abc->axc",proj,psi)
        actual[:,:,:,j] = branch
        ideal_copy[j,:,:,j] = psi[j,:,:]
        e_z += squared_norm(np.delete(branch, j, axis=0))
    assert abs(np.vdot(ideal_copy,actual)-(1-e_z))<1.e-13
    # F tested independently on the same original preparation, with its true weights.
    measured = np.einsum("kb,abc->akc",readout,psi)
    e_f = 0.
    for k in range(d):
        delta = measured[:,k,:] - np.outer(target_f[k],target_f[k].conj()@measured[:,k,:])
        e_f += squared_norm(delta)

    def correct(state):
        final = np.einsum("kb,abct,kt->akct",readout,state,phase.conj())
        junk = np.einsum("at,akct->kc",omega.conj(),final)
        orthogonal = final - np.einsum("at,kc->akct",omega,junk)
        return final, squared_norm(orthogonal)

    final, fail = correct(actual)
    _, ideal_fail = correct(ideal_copy)
    assert abs(ideal_fail-e_f)<1.e-13
    bound = min(1.,math.sqrt(max(0.,2*e_z-e_z**2))+math.sqrt(e_f))
    assert math.sqrt(fail) <= bound+1.e-12
    leakage_floor = record**2 * (1-sum(probability**2))
    if z_angle == f_angle == 0.:
        assert abs(fail-leakage_floor)<1.e-13
        assert abs(math.sqrt(fail)-bound)<1.e-12
    # A distinct physically specified D readout: d+2 effects with nonuniform rates.
    m = d+2
    rows = np.exp(2j*np.pi*np.outer(np.arange(m),np.arange(d))/m)/math.sqrt(m)
    rows[:2,:] = np.array([[0.8,-0.6],[0.6,0.8]]) @ rows[:2,:]
    assert np.allclose(rows.conj().T@rows,np.eye(d))
    joint_error = 0.
    for effect in rows:
        observed = np.einsum("t,akct->akc",effect,final).reshape(d,-1)
        target = omega@effect
        joint_error += trace_error(observed@observed.conj().T-np.outer(target,target.conj()))
    assert joint_error <= math.sqrt(fail)+1.e-12
    return dict(weights=schmidt, inaccessible_record_amplitude=record,
                spectral_angle=z_angle,phase_angle=f_angle, failure_z=e_z,failure_f=e_f,
                decoder_mother_failure=fail,optimal_mother_failure_for_this_source=leakage_floor,
                full_pure_output_distance=math.sqrt(fail), certified_distance_bound=bound,
                held_out_ensemble_size=m,held_out_total_trace_error=joint_error)


def run():
    trials = []
    for weights in ([2/3,1/3],[1/2,1/3,1/6]):
        for params in ((0.,0.,0.),(0.15,0.,0.),(1.,0.,0.),(0.10,0.03,0.05)):
            trials.append(case(weights,*params))
    n = 1_000_000
    alpha = 0.01
    error = -math.expm1(math.log(alpha/2)/n)
    return dict(round=2668,trials=trials,zero_failures_iid_calibration=dict(
                trials_per_setting=n,confidence=1-alpha,error_per_setting=error,
                mother_distance_bound=math.sqrt(2*error-error**2)+math.sqrt(error)))


def tidy(x):
    if isinstance(x,dict):
        return {k:tidy(v) for k,v in x.items()}
    if isinstance(x,list):
        return [tidy(v) for v in x]
    if isinstance(x,(float,np.floating)):
        return 0. if abs(x)<1.e-13 else float(f"{x:.10g}")
    return x


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check",action="store_true")
    args = parser.parse_args()
    result = tidy(run())
    payload = json.dumps(result,indent=2)+"\n"
    if args.check:
        if json.loads(OUTPUT.read_text(encoding="utf-8")) != result:
            raise SystemExit("stored independent numbers differ")
    else:
        OUTPUT.write_text(payload,encoding="utf-8")
    print("2668 independent PASS",hashlib.sha256(payload.encode()).hexdigest()[:12])
