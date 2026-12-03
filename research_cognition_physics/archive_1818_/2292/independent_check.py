"""Predict a timed mechanical response from two phased heat-exchange probabilities."""
import argparse
from hashlib import sha256
from itertools import permutations
import json
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent


def evolution(hamiltonian, time):
    values, vectors = np.linalg.eigh(hamiltonian)
    return (vectors*np.exp(-1j*time*values)) @ vectors.conj().T


def run():
    words = list(permutations(range(3)))
    eye = np.eye(6)
    swaps = []
    for i, j in ((0, 1), (1, 2), (2, 0)):
        moved = np.array(words)
        moved[:, [i, j]] = moved[:, [j, i]]
        swaps.append(eye[:, [words.index(tuple(w)) for w in moved]])
    a, b, c = swaps
    cyclic = (a@b-b@a)/(1j*np.sqrt(3))
    mixed = cyclic@cyclic
    np.testing.assert_allclose(mixed@mixed, mixed, atol=2e-15)
    local_rotation = evolution(a, np.pi/4)
    np.testing.assert_allclose(local_rotation@(b-c)@local_rotation.conj().T/np.sqrt(3),
                               cyclic, atol=2e-15)
    word = eye[:, 0]
    coin_high = np.array([0, 1])
    coin_low = np.array([1, 0])
    angle, jump = .35, .4
    radius = 2.0
    new_radius = np.sqrt(radius**2+3*jump+jump**2)
    thermal_high = 1/(1+np.exp(2.0))  # beta=1/2, coin gap=4
    origin = 81/16384
    expected_agreement = []
    rows = []
    for signed_d in (1, -1):
        h = 3*a+2*b+c+signed_d*cyclic
        h_after = h+jump*a
        low = (mixed-mixed@h/radius)/2
        high = mixed-low
        for p, energy in ((low,-radius),(high,radius)):
            np.testing.assert_allclose(h@p, energy*p,atol=1e-14)
            np.testing.assert_allclose(np.vdot(word, p@word), 1/3,atol=1e-14)
        bare_ledger = np.kron(h,np.eye(2))+np.kron(eye,np.diag([0,2*radius]))
        rates, inferred = [], []
        switched_states = None
        for phi in (np.pi/2,-np.pi/2):
            raise_matter = high@(a+np.exp(1j*phi)*b)@low
            contact = np.kron(raise_matter,np.outer(coin_low,coin_high))
            contact = contact+contact.conj().T
            np.testing.assert_allclose(contact@bare_ledger,bare_ledger@contact,atol=2e-14)
            pulse = evolution(contact,angle)
            up = (pulse@np.kron(word,coin_high)).reshape(6,2)[:,0]
            down = (pulse@np.kron(word,coin_low)).reshape(6,2)[:,1]
            probability = float(np.vdot(up,up).real)
            np.testing.assert_allclose(np.vdot(down,down).real,probability,atol=1e-14)
            rates.append(probability)
            strength = (np.arcsin(np.sqrt(3*probability))/angle)**2
            inferred.append(strength)
            if switched_states is None:
                switched_states = [up/np.sqrt(probability),down/np.sqrt(probability)]
        observables = [float(np.trace(low@op@high@op).real/2) for op in swaps]
        angles = [np.pi/(4*new_radius),3*np.pi/(4*new_radius)]
        delay, aperture = .05, .35
        clamped = evolution(h_after-aperture*b,delay).conj().T@evolution(h_after+aperture*b,delay)
        values = []
        for sign, state in zip((1,-1),switched_states,strict=True):
            means, pointer = [], []
            for t in angles:
                ket = evolution(h_after,t)@state
                means.append(-np.vdot(ket,b@ket).real)
                early = evolution(h_after,t-delay/2)@state
                pointer.append(np.vdot(early,clamped@early).imag/np.sin(2*aperture*delay))
            half_difference = (means[0]-means[1])/2
            predicted = sign*jump*(inferred[0]-inferred[1])/(4*new_radius)
            np.testing.assert_allclose(half_difference,predicted,atol=1e-13)
            physical_pointer = (pointer[0]-pointer[1])/2
            values.append([round(float(x),12) for x in (half_difference,predicted,physical_pointer)])
        expected_agreement.append(observables)
        rows.append({"cyclic_coefficient":signed_d,"single_contact_strengths":np.round(observables,12).tolist(),
                     "probabilities_given_ordered_word_and_high_coin":np.round(rates,12).tolist(),
                     "quadrature_strengths_from_measured_probabilities":np.round(inferred,12).tolist(),
                     "up_then_down_force_half_difference_prediction_and_finite_pointer_over_slope":values,
                     "source_plus_coin_to_up_and_down_first_phase":np.round(
                         [origin*thermal_high*rates[0],origin*(1-thermal_high)*rates[0]],12).tolist()})
    np.testing.assert_allclose(*expected_agreement,atol=1e-14)
    np.testing.assert_allclose(rows[0]["probabilities_given_ordered_word_and_high_coin"],
                               rows[1]["probabilities_given_ordered_word_and_high_coin"][::-1])
    return {"rows":rows, "switched_half_gap":round(float(new_radius),12),
            "payment_for_quench_J0_for_upper_lower_branches":[.3,-.3],
            "finite_meter_hold_time":delay, "meter_exchange_perturbation":aperture,
            "contrast_times":np.round(angles,12).tolist()}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check",action="store_true")
    raw = (json.dumps(run(),indent=2)+"\n").encode()
    path = HERE/"independent_results.json"
    if parser.parse_args().check:
        if path.read_bytes()!=raw:
            raise SystemExit("Changed paid heat or transverse force contrast.")
    else:
        path.write_bytes(raw)
    print("2292 independent",sha256(raw).hexdigest()[:12])
