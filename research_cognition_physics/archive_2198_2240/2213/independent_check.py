"""A four-atom, common-analyser test using two labelled momentum quartets."""
import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
U, X, Y, V = range(4)   # one mode at each wing: 00, 01, 10, 11


def close(a, b):
    np.testing.assert_allclose(a, b, atol=4e-14, rtol=4e-14)


def one_pair_operator(total_phase):
    h = total_phase / 2
    axis = np.array([[0, np.exp(-1j*h)], [np.exp(1j*h), 0]])
    return -np.kron(axis,axis)


def observable_values(rho, offset):
    twirls = []
    for j in range(4):
        angle = offset + j*math.pi/2
        one = one_pair_operator(angle)
        twirls.append(np.trace(rho @ np.kron(one,one)).real)
    h = sum(twirls)/4
    def idx(i,j):
        return i*4+j
    def population(i,j):
        return rho[idx(i,j),idx(i,j)].real
    z = rho[idx(U,V),idx(V,U)]
    contaminant = 2*(rho[idx(X,X),idx(Y,Y)] + rho[idx(X,Y),idx(Y,X)]).real
    bound = 2*(math.sqrt(population(X,X)*population(Y,Y))
               + math.sqrt(population(X,Y)*population(Y,X)))
    close(h, 2*z.real+contaminant)
    assert abs(contaminant) <= bound+2e-14
    good = population(U,V)+population(V,U)
    bad = population(X,Y)+population(Y,X)
    acceptance = good+bad
    bell = (np.eye(16)[:,idx(U,V)] + np.eye(16)[:,idx(V,U)])/math.sqrt(2)
    raw_f = np.vdot(bell, rho @ bell).real
    lower = (good+h-bound)/2
    assert lower <= raw_f+2e-14
    return h, acceptance, raw_f/acceptance, lower/acceptance


def counterexample(amplitude):
    eye = np.eye(4)
    waves = [(eye[U]+sign*eye[V])/math.sqrt(2) for sign in (1,-1)]
    states = [np.outer(w,w) for w in waves]
    w = (1+amplitude)/2
    marginal = w*states[0] + (1-w)*states[1]
    shared = w*np.kron(states[0],states[0]) + (1-w)*np.kron(states[1],states[1])
    independent = np.kron(marginal, marginal)
    close(np.diag(shared), np.diag(independent))
    for axes in ((0,2),(1,3)):
        close(np.trace(shared.reshape(4,4,4,4),axis1=axes[0],axis2=axes[1]),marginal)
    for angle in (.04, .67, 1.72):
        close(np.trace(marginal @ one_pair_operator(angle)), -amplitude*math.cos(angle))
    first = observable_values(independent,.17)
    second = observable_values(shared,.17)
    close(first,[amplitude**2/2,.5,(1+amplitude**2)/2,(1+amplitude**2)/2])
    close(second,[.5,.5,1,1])
    # Full four-momentum Hilbert space, with both cross-matched sectors included.
    rng = np.random.default_rng(2213)
    for _ in range(9):
        a = rng.normal(size=(16,6)) + 1j*rng.normal(size=(16,6))
        density = a @ a.conj().T
        observable_values(density/density.trace(),.61)
    return first, second


def cell_probabilities(occupation, efficiency):
    lam = occupation/(1+occupation)
    x = lam*(1-efficiency)**2
    single_true = 2*lam*(1-lam)**2
    clean = (1-x)**4/(1+2*x)
    registered = single_true*efficiency**2/clean
    series = sum((n+1)*(1-lam)**2*lam**n*(n*efficiency*(1-efficiency)**(n-1))**2
                 for n in range(1,55))
    close(registered, series)
    return registered, clean


def thresholds(occupation, efficiency, gap):
    goal = 2/(2+gap)
    lo, hi = 0., 1.
    for _ in range(64):
        mid = (lo+hi)/2
        if ((1-mid)**4/(1+2*mid))**2 > goal:
            lo = mid
        else:
            hi = mid
    x = (lo+hi)/2
    eta_min = 1-math.sqrt(x/(occupation/(1+occupation)))
    lam = x/(1-efficiency)**2
    n_max = lam/(1-lam)
    close(cell_probabilities(occupation, eta_min)[1]**2, goal)
    close(cell_probabilities(n_max, efficiency)[1]**2, goal)
    return goal, eta_min, n_max


def results():
    round9 = lambda x: round(float(x),9)+0.
    amplitude = .86     # paper Fig. 3b fit; used here only for constructing alternatives
    iid, shared = counterexample(amplitude)
    rate, clean = cell_probabilities(.035, .20)
    goal, eta_min, n_max = thresholds(.035,.20,shared[0]-iid[0])
    # Selected rows in the authors' Fig3b_E.txt and Fig3b_E_uncorrelated.txt,
    # downloaded text, not inferred from an image or converted into raw counts.
    paired = [(2.59010407,.80000000,.125),(4.16090407,.60000000,.15384615),
              (5.73170407,-.76923077,-.14285714),(7.30250407,-.33333333,.01522843)]
    plug_in = []
    for i in (0,2):
        a,b = paired[i:i+2]
        assert abs(b[0]-a[0]-math.pi/2) < 4e-6
        plug_in.append([round9((a[j]**2+b[j]**2)/2) for j in (1,2)])
    return {
        "single_pair_fit_amplitude_used_as_example":amplitude,
        "two_quadratures_products_of_published_means_correlated_and_control":plug_in,
        "independent_then_shared_model": {
            "fourfold_dc":[round9(iid[0]),round9(shared[0])],
            "local_number_filter_acceptance":[round9(iid[1]),round9(shared[1])],
            "conditional_encoded_bell_fidelity":[round9(iid[2]),round9(shared[2])]},
        "matched_two_squeezers_per_named_cell_and_independent_loss_model": {
            "mean_pairs_per_squeezer":.035, "single_atom_efficiency":.20,
            "one_left_one_right_click_per_cell":round9(rate),
            "two_cells_both_click_conditions":round9(rate**2),
            "prob_both_cells_true_single_given_these_clicks":round9(clean**2),
            "expected_qualified_registrations_per_named_cell_pair_in_35000_trials":round9(35000*rate**2),
            "adversarial_background_requires_true_fraction_above":round9(goal),
            "single_atom_efficiency_threshold_at_stated_occupation":round9(eta_min),
            "occupation_threshold_at_stated_efficiency":round9(n_max)},
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    data = results()
    if parser.parse_args().check:
        assert data == json.loads((HERE/"independent_results.json").read_bytes())
        digest = hashlib.sha256(json.dumps(data,sort_keys=True).encode()).hexdigest()
        print("2213 four-atom phase average, pairing counterexamples and loss budget PASS",digest[:12])
    else:
        print(json.dumps(data,indent=2))
