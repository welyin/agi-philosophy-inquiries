"""Independent rotation, tomography and entropy audit for round 2730."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
X = np.array([[0, 1], [1, 0]], complex)
Y = np.array([[0, -1j], [1j, 0]], complex)
N = np.diag([0., 1.])
NB = np.kron(np.eye(2), N)
NA = np.kron(N, np.eye(2))
TOL = 3e-12


def resonant(angle, phase):
    k = np.zeros((4, 4), complex)
    k[1, 2] = np.exp(1j * phase)
    k[2, 1] = k[1, 2].conjugate()
    w, v = np.linalg.eigh(k)
    return (v * np.exp(-1j * angle * w)) @ v.conj().T


def obs(rho, operator):
    return np.trace(rho @ operator).real


def entropy(rho):
    prob = np.linalg.eigvalsh(rho)
    assert prob.min() > -TOL
    keep = prob[prob > 1e-14]
    return -np.dot(keep, np.log(keep))


def one_case(q, r, x, phase, angle, phi):
    z = r*np.exp(1j*phase)
    rho = np.diag([1-2*q+x, q-x, q-x, x]).astype(complex)
    rho[1,2], rho[2,1] = z, z.conjugate()
    assert np.linalg.eigvalsh(rho).min() > -TOL
    evolve = np.diag(np.exp(-1j*np.diag(NB)*phi))
    idle = evolve @ rho @ evolve.conj().T
    clock = obs(idle,np.kron(X,X)) + 1j*obs(idle,np.kron(X,Y))
    assert abs(clock - 2*z*np.exp(-1j*phi)) < TOL

    per_phase = []
    for chi in [0, np.pi/2, 0.321]:
        u = resonant(angle,chi)
        post = u @ rho @ u.conj().T
        change_b = obs(post-rho,NB)
        change_a = obs(post-rho,NA)
        assert abs(change_b+change_a) < TOL
        assert abs(change_b + np.sin(2*angle)*(z*np.exp(-1j*chi)).imag) < TOL
        per_phase.append(change_b)
    assert abs(np.hypot(*per_phase[:2])-r*abs(np.sin(2*angle))) < TOL

    back = resonant(-np.pi/4,phase+np.pi/2)
    decoded = back @ rho @ back.conj().T
    assert np.linalg.norm(decoded-np.diag(np.diag(decoded))) < TOL
    populations = [obs(decoded,NA),obs(decoded,NB)]
    assert np.allclose(populations,[q+r,q-r],atol=TOL,rtol=0)
    factors = [np.diag([1-p,p]) for p in populations]
    slack = sum(entropy(f) for f in factors) - entropy(rho)
    assert slack > -TOL
    if abs(x-(q+r)*(q-r)) < 1e-14:
        assert abs(slack) < TOL
        assert np.linalg.norm(decoded-np.kron(*factors)) < TOL
    return slack


def failure_without_stationarity():
    p = np.diag([0.7,0.3])
    rho = np.kron(p,p).astype(complex)
    rho[0,3] = rho[3,0] = 0.05
    assert np.linalg.eigvalsh(rho).min() >= 0
    assert abs(obs(rho,NA)-0.3) < TOL and abs(obs(rho,NB)-0.3) < TOL
    for chi in (0,np.pi/2):
        u = resonant(0.56,chi)
        assert abs(obs(u@rho@u.conj().T-rho,NB)) < TOL
    clock = abs(obs(rho,np.kron(X,X))+1j*obs(rho,np.kron(X,Y)))
    assert abs(clock-0.1) < TOL
    return round(clock,8)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    options = parser.parse_args()
    rng = np.random.default_rng(273001)
    samples = matched = 0
    slack = 0.0
    # q=0 and 1/2 just check the continuous mathematical endpoints.
    for q in [0.,0.08,0.3,0.49,0.5]:
        for fraction in [0.,0.31,0.82,1.]:
            r = q*fraction
            x_star = (q+r)*(q-r)
            for x in [x_star,0.,q-r,float(rng.uniform(0,q-r))]:
                for angle in [0.,np.pi/4,np.pi/2,0.47]:
                    val = one_case(q,r,x,float(rng.uniform(-np.pi,np.pi)),
                                   angle,float(rng.uniform(-1,1)))
                    slack = max(val,slack)
                    samples += 1
                    matched += int(abs(x-x_star)<1e-14)
    result = {"round":2730,"independent_density_matrices_and_pulses":samples,
              "saturating_checks":matched,"largest_entropy_slack_nats":round(slack,8),
              "zero_flow_extra_charge_coherence_clock":failure_without_stationarity()}
    data = (json.dumps(result,indent=2)+"\n").encode()
    dest = HERE/"independent_results.json"
    if options.check:
        assert data == dest.read_bytes()
    else:
        with dest.open("xb") as file:
            file.write(data)
    print("2730 independent verified",hashlib.sha256(data).hexdigest()[:12])


if __name__ == "__main__":
    main()
