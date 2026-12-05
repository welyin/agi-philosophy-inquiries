"""Singlet generators, independent wave-function integrals, and uniform finite-time bounds."""
import argparse
from itertools import permutations, product
import json
import math
from pathlib import Path

import numpy as np
from numpy.polynomial.hermite import hermgauss, hermval


HERE = Path(__file__).resolve().parent


def color():
    identity = np.eye(3)
    generators = []
    for i,j in ((0,1),(0,2),(1,2)):
        a = np.zeros((3,3), complex)
        a[i,j] = .5
        generators.extend([a+a.T, -1j*(a-a.T)])
    generators.extend([np.diag([1,-1,0])/2, np.diag([1,1,-2])/(2*math.sqrt(3))])
    epsilon = np.zeros((3,3,3))
    for p in permutations(range(3)):
        epsilon[p] = (-1)**sum(i>j for a,i in enumerate(p) for j in p[a+1:])
    words = list(product(range(3), repeat=5))
    tensors = np.empty((len(words),4))
    swap = np.zeros((len(words),len(words)))
    for i,w in enumerate(words):
        for k in range(4):
            other = tuple(w[j] for j in range(4) if j != k)
            tensors[i,k] = ((-1)**k)*(w[k]==w[4])*epsilon[other]/math.sqrt(18)
        exchange = (w[2],w[1],w[0],w[3],w[4])
        swap[words.index(exchange),i] = 1.
    gram = tensors.T @ tensors
    eig, vec = np.linalg.eigh(gram)
    basis = tensors @ vec[:,1:] / np.sqrt(eig[1:])
    casimir = np.zeros((243,243), complex)
    worst_ward = 0.
    for generator in generators:
        action = np.zeros((243,243), complex)
        for axis in range(5):
            mat = np.ones((1,1))
            for position in range(5):
                term = (-generator.conj() if axis<4 else generator) if position==axis else identity
                mat = np.kron(mat,term)
            action += mat
        casimir += action.conj().T @ action
        worst_ward = max(worst_ward,np.linalg.norm(action @ basis))
    spectrum = np.linalg.eigvalsh(casimir)
    swap_spectrum = np.linalg.eigvalsh(basis.T @ swap @ basis)
    assert np.count_nonzero(np.abs(spectrum)<1.e-9)==3 and worst_ward<2.e-14
    assert np.allclose(swap_spectrum,[-1,-1,1],atol=1.e-13)
    # Fiberwise parallel transport is multiplication by a unitary SU(3)
    # representation per arm. Using the same links for the return erases their
    # full coordinate dependence, including for an initially entangled word.
    rng = np.random.default_rng(2843)
    parallel = np.eye(1)
    for _ in range(4):
        mat = rng.normal(size=(3,3))+1j*rng.normal(size=(3,3))
        unit, _ = np.linalg.qr(mat)
        unit[:,0] *= np.linalg.det(unit).conj()
        parallel = np.kron(parallel,unit.conj())
    parallel = np.kron(parallel,identity)
    return_residual = np.linalg.norm(parallel.conj().T @ (parallel @ basis)-basis,2)
    assert return_residual < 4.e-14
    return {"gram":gram.tolist(), "casimir_zero_modes":3,
            "next_total_casimir":spectrum[3],"max_generator_residual":worst_ward,
            "same_link_return_error_on_code":return_residual,
            "local_13_exchange_spectrum_in_code":swap_spectrum.tolist()}


def overlaps(size, d):
    # Product of the two displaced Hermite functions after completing the square.
    nodes, weights = hermgauss(size+3)
    def polys(shift):
        return np.array([hermval(nodes+shift,np.eye(size)[n])/math.sqrt(2**n*math.factorial(n))
                         for n in range(size)])
    scale = d/math.sqrt(2)
    return math.exp(-d*d/2)*(polys(scale)*weights) @ polys(-scale).T/math.sqrt(math.pi)


def clock_parameters(h):
    t = math.pi*math.sqrt(99/2)/h
    return t, 98*math.pi/t


def projected(h, delta, t):
    m = np.array([[0,h,0],[h,delta,h],[0,h,0]])
    vals, vecs = np.linalg.eigh(m)
    psi = (vecs*np.exp(-1j*t*vals)) @ vecs.conj().T[:,0]
    return (np.abs(psi)**2).tolist()


def stress(size):
    # Deliberately amplified couplings to expose off-resonant channels numerically.
    # The physical hierarchy is instead covered without an oscillator truncation.
    h = .002
    t, delta = clock_parameters(h)
    n = np.diag(np.arange(size,dtype=float))
    v = math.exp(.5)*h*overlaps(size,1.)
    zero = np.zeros_like(n)
    ham = np.block([[n,v,zero],[v.T,n+np.eye(size)*delta,v.T],[zero,v,n]])
    vals, vecs = np.linalg.eigh(ham)
    prop = (vecs*np.exp(-1j*t*vals)) @ vecs.conj().T
    return [float(np.sum(np.abs(prop[2*size:,n0])**2)) for n0 in (0,1)]


def calculate():
    old = json.loads((HERE.parent/"../archive_2824_2842/2842"/"results.json").read_bytes())["electron_box_alternative"]
    thresholds = json.loads((HERE.parent/"../archive_2824_2842/2841"/"independent_results.json").read_bytes())["run_from_low_boundary"]
    full_time, delta = clock_parameters(1.e-20)
    hbar = 6.582119569e-25
    assert abs(full_time*hbar/old["gate_s"]-1)<1.e-12
    normalized = math.exp(.5)*overlaps(8,1)
    assert np.allclose(np.diag(normalized)[:3],[1.,0.,-.5],atol=2.e-14)
    bound = abs(delta)+math.sqrt(2)*1.e-20*math.exp(.5)
    one_error = 2*bound/.2*(1+full_time*bound)
    role_window = {str(n):{str(part):projected(1.e-20*f,delta,part*full_time)
                           for part in (.5,1.)} for n,f in enumerate((1.,0.,-.5))}
    p_ground = role_window["0"]["1.0"][-1]
    assert abs(p_ground-1)<1.e-12 and role_window["1"]["1.0"][-1] == 0
    p = .01
    thermal = (1-p)**4
    gibbs_high = (1-p*(1-p))**4
    energy_of_which_word_swap = math.pi/(2*full_time)
    # Add the old registered independent local jump/record bound before any new
    # finite preparation, timing and environment budgets supplied by the model.
    four_error = 4*one_error + old["loss"]
    assert four_error < 2.32e-9
    specimens = {}
    for r in ("5.5","6.5"):
        material = thresholds[f"scalar_r{r}_f1e-06"]
        loss = 4*12e-40*material["Mc_GeV"]*full_time/(16*math.pi)
        specimens[r] = {"Mc_GeV":material["Mc_GeV"],"four_slot_registered_loss":loss,
                        "loss_plus_oscillator_bound":loss+4*one_error,
                        "electron_central_rate_upper":material["central_gauge_upper"],
                        "electron_hadronic_box_upper":material["boxed_combined_rate_upper"]}
    assert abs(specimens["6.5"]["four_slot_registered_loss"]/old["loss"]-1) < 1.e-9
    small,large=stress(15),stress(24)
    assert np.max(np.abs(np.array(small)-large))<2.e-8
    return {"color":color(),"relative_oscillator_diagonals":np.diag(normalized)[:6].tolist(),
            "ground_to_first_overlap_in_F_units":normalized[1,0],
            "proper_gate_seconds":full_time*hbar,"detuning_GeV":delta,
            "residual_one_slot_vector_bound":one_error,"four_slot_half_diamond_and_old_loss":four_error,
            "role_probabilities_A_S_C":role_window,"four_slot_binary_one_percent_ideal":thermal,
            "Gibbs_q_point_zero_one_lower_upper_ideal":[thermal,gibbs_high],
            "junction_swap_GeV_for_orthogonal_qutrit":energy_of_which_word_swap,
            "two_size_stress_probability_for_n_zero_one":[small,large],
            "stress_omega_over_ground_h":500,
            "threshold_matched_specimens":specimens}


if __name__ == "__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--write", action="store_true")
    content = json.dumps(calculate(), indent=2, allow_nan=False)+"\n"
    if parser.parse_args().write:
        (HERE/"independent_results.json").write_text(content, encoding="utf-8")
    else:
        print(content, end="")
