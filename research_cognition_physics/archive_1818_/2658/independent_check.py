"""Physical energy receipts, controlled phase recovery and surviving R-M information."""

import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np


OUT = Path(__file__).resolve().with_name("independent_results.json")


def partial_exchange(i, j, angle):
    """Swap amplitudes at the specified pair of sites in the order S,M,R."""
    gate = np.eye(8, dtype=complex)
    for k in range(8):
        bits = list(map(int, f"{k:03b}"))
        if bits[i] == bits[j]:
            continue
        bits[i], bits[j] = bits[j], bits[i]
        partner = int("".join(map(str, bits)), 2)
        gate[k, k] = math.cos(angle)
        gate[partner, k] = -1j*math.sin(angle)
    return gate


def diagonal(p):
    return np.diag([1-p,p])


def entropy(rho):
    values = np.linalg.eigvalsh(rho)
    assert min(values) > -1.e-13
    return -sum(x*math.log(x) for x in values if x > 1.e-15)


def run(delta, q=0.25):
    angle = math.pi/4
    source_after = (q+delta)*math.cos(angle)**2 + q*math.sin(angle)**2
    gates = partial_exchange(0,2,angle) @ partial_exchange(0,1,angle)
    conditioned = []
    heat = np.zeros(3)
    for i, weight in enumerate([1-q,q]):
        rho = np.kron(np.kron(diagonal(q+delta),diagonal(q)), diagonal(float(i)))
        total = gates @ rho @ gates.conj().T
        mr = np.trace(total.reshape(2,4,2,4), axis1=0, axis2=2)
        conditioned.append(mr)
        r = np.trace(mr.reshape(2,2,2,2),axis1=0,axis2=2)
        for f in range(2):
            heat[f-i+1] += weight*r[f,f].real
    assert np.allclose(heat[[0,2]],math.sin(angle)**2*np.array([q*(1-source_after),
                                                               (1-q)*source_after]))
    z = np.diag([1.,-1.,1.,-1.])
    untreated = (1-q)*conditioned[0] + q*conditioned[1]
    recovered = (1-q)*conditioned[0] + q*(z@conditioned[1]@z)
    transferred = delta*math.sin(angle)*math.cos(angle)*math.sin(angle)
    assert abs(abs(untreated[1,2]) - (1-2*q)*transferred) < 5.e-15
    assert abs(abs(recovered[1,2]) - transferred) < 5.e-15
    assert np.allclose(recovered.diagonal(),untreated.diagonal())
    reference = diagonal(q)
    result = []
    for kappa in [1.,0.8,0.6,0.]:
        # Pure, energy-degenerate two-state meter. Explicit output after discarding it.
        pointers = [np.array([1.,0.]), np.array([kappa,math.sqrt(1-kappa**2)])]
        isometry = np.zeros((8,4))
        for j in range(4):
            isometry[2*j:2*j+2,j] = pointers[j%2]
        mrpointer = isometry @ recovered @ isometry.T
        mr = np.trace(mrpointer.reshape(4,2,4,2),axis1=1,axis2=3)
        assert abs(abs(mr[1,2])-kappa*transferred) < 5.e-15
        m = np.trace(mr.reshape(2,2,2,2),axis1=1,axis2=3)
        r = np.trace(mr.reshape(2,2,2,2),axis1=0,axis2=2)
        mutual = entropy(r)+entropy(m)-entropy(mr)
        local_relative = -entropy(r)-sum(r.diagonal().real*np.log(reference.diagonal()))
        if kappa == 1.:
            relative_before = local_relative + mutual
        error_analytic = error_trace = 0.
        for i, weight in enumerate([1-q,q]):
            state_r = np.trace(conditioned[i].reshape(2,2,2,2),axis1=0,axis2=2)
            p = state_r[1,1].real
            difference = (1-p)*np.outer(pointers[0],pointers[0])-p*np.outer(pointers[1],pointers[1])
            error_trace += weight*(1-np.abs(np.linalg.eigvalsh(difference)).sum())/2
            error_analytic += weight*(1-math.sqrt(1-4*p*(1-p)*kappa**2))/2
        assert abs(error_trace-error_analytic)<1.e-14
        # The loss is independently the entropy gained by discarding the meter.
        loss = relative_before-(local_relative+mutual)
        assert abs(loss-(entropy(mr)-entropy(mrpointer)))<1.e-13
        result.append(dict(pointer_overlap=kappa, best_signed_heat_error=error_trace,
                           corrected_visibility=2*abs(mr[1,2]), mutual_info=mutual,
                           local_relative_entropy=local_relative, joint_relative_entropy=mutual+local_relative,
                           joint_relative_entropy_lost=loss))
    assert result[0]["joint_relative_entropy"] > result[-1]["joint_relative_entropy"] > 0.
    assert result[-1]["best_signed_heat_error"] < 1.e-13
    assert np.isclose(sum(heat),1) and np.isclose(heat[2]-heat[0],delta/4)
    return dict(delta=delta,heat_prob_minus_zero_plus=heat.tolist(), mean_receiver_heat=heat[2]-heat[0],
                uncorrected_visibility=2*abs(untreated[1,2]),corrected_visibility=2*abs(recovered[1,2]),
                marker_cases=result)


def clean(data):
    if isinstance(data, dict):
        return {k:clean(v) for k,v in data.items()}
    if isinstance(data,list):
        return [clean(x) for x in data]
    if isinstance(data,(np.floating,float)):
        return 0. if abs(data)<1.e-14 else float(f"{data:.10g}")
    return data


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check",action="store_true")
    args = parser.parse_args()
    body = clean(dict(round=2658,q=0.25,lambda_and_theta_over_pi=0.25,
                      units="Delta=1, natural logarithms", trials=[run(2.**-k) for k in (3,4,5,6)]))
    payload = json.dumps(body,indent=2)+"\n"
    if args.check:
        if json.loads(OUT.read_text(encoding="utf-8")) != body:
            raise SystemExit("stored independent numbers differ")
    else:
        OUT.write_text(payload,encoding="utf-8")
    print("2658 independent PASS",hashlib.sha256(payload.encode()).hexdigest()[:12])
