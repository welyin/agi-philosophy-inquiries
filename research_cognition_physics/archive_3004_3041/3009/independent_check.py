"""Positive nearest-neighbour lattice carrier, with both directions on the same ring."""
import argparse
import json
import math
import os
from pathlib import Path

os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
import numpy as np

HERE = Path(__file__).resolve().parent
TWOPI = 2*math.pi
OMEGA = 2.375
BASE, B = .75, .5


def bessel1(x):
    term = x/2
    total = term
    for m in range(1, 16):
        term *= -(x/2)**2 / (m*(m+1))
        total += term
    return total, abs(term) * (x/2)**2 / (16*17)


def error_bound(n, t, energy):
    a = TWOPI / n
    # |d^j_y (energy * integral f)| <= k for each j=1..3 and t'<=t.
    k = 2*B*energy*math.sin(min(t, math.pi)/2)
    norm_scale = math.sqrt(2/3)
    third_derivative = norm_scale*(1+3*k+3*(k+k*k)+2*(k+3*k*k+k**3))
    return t*a*a*third_derivative/6


def alias_bound(n):
    """Upper bound on the coherence quadrature error for the shifted half-turn."""
    sup = (2/3)*(1+math.cosh(1))**2*math.exp(OMEGA*math.sinh(1))
    return 2*sup*math.exp(-n)/(1-math.exp(-n))


def sample(n, center, direction, energy):
    assert n % 4 == 0
    y = TWOPI*np.arange(n)/n
    a = TWOPI / n
    # The physical Hamiltonian is unitarily equivalent to H_env+I/a.
    # In envelope variables the hopping is imaginary and its sign tracks the carrier k0.
    shift = np.roll(np.eye(n), -1, axis=0)
    h = -.5j*direction*(shift-shift.T)/a + np.diag(energy*(BASE+B*np.cos(y)))
    e, u = np.linalg.eigh(h)
    initial = math.sqrt(a/(3*math.pi))*(1+np.cos(y-center))
    assert abs(np.vdot(initial,initial)-1) < 1e-13
    projection = u.conj().T @ initial
    def evolve(t):
        actual = u @ (np.exp(-1j*t*e)*projection)
        x = y - direction*t
        phase = energy*(BASE*t + B*direction*(np.sin(y)-np.sin(x)))
        ideal = math.sqrt(a/(3*math.pi))*(1+np.cos(x-center))*np.exp(-1j*phase)
        defect = float(np.linalg.norm(actual-ideal))
        assert defect <= error_bound(n, t, energy)+2e-12
        return actual, ideal, defect
    return evolve


def real(z):
    return [float(z.real),float(z.imag)]


def calculate():
    old = json.loads((HERE.parent/"3008"/"inputs.json").read_text(encoding="utf-8"))
    assert max(old["three_spin_excitations"]) + old["dimer_gap"] == OMEGA
    j1, series_error = bessel1(OMEGA)
    rows = {}
    for n in [64,128,256]:
        row = {}
        for center, directions in [(0, [1]),(math.pi/2, [-1,1])]:
            for direction in directions:
                ground = sample(n, center, direction, 0)
                high = sample(n, center, direction, OMEGA)
                key = "original_plus" if center == 0 else "shifted_direction_%+d"%direction
                capture = []
                for t in [math.pi/2,math.pi,TWOPI]:
                    g, gi, dg = ground(t)
                    x, xi, dx = high(t)
                    coherence = np.vdot(g,x)
                    ideal = np.vdot(gi,xi)
                    assert abs(coherence-ideal) <= dx+dg+1e-12
                    plus = .5*(1+(coherence*np.exp(1j*OMEGA*BASE*t)).imag)
                    if center != 0 and t == math.pi:
                        continuum = .5*(1+direction*4*j1/3)
                        assert abs(plus-continuum) <= .5*(dx+dg+alias_bound(n))+1e-12
                    if t == TWOPI:
                        assert abs(abs(np.vdot(xi,x))**2-1) <= dx**2+1e-12
                    capture.append({"t_in_pi":t/math.pi, "excited_vector_error":dx,
                                    "ground_vector_error":dg, "joint_clock_coherence":real(coherence),
                                    "rephased_plus_Y":float(plus),
                                    "excited_ideal_packet_fidelity":float(abs(np.vdot(xi,x))**2)})
                row[key]=capture
        rows[n]=row
    n=4096
    eps=error_bound(n,TWOPI,OMEGA)
    half_error=.5*(error_bound(n,math.pi,OMEGA)+error_bound(n,math.pi,0)+alias_bound(64))
    return {"material":{"mesh_large":n,"carrier_minimum_full_energy_lower_bound":0,
                        "upper_full_energy_bound":n/math.pi+(BASE+B)*OMEGA,
                        "physical_hopping":n/(4*math.pi),
                        "initial_position_prob_within_pi_over_2_continuum":.5+4/(3*math.pi)},
            "fine_grid_conservative":{"one_lap_any_partner_vector_and_trace_distance":eps,
                        "one_lap_return_failure_upper":eps**2,
                        "continuous_to_grid_half_lap_coherence_error_for_N_at_least_64":alias_bound(64),
                        "half_lap_rephased_output_probability_error":half_error},
            "half_turn_holdout":{"bessel1":j1,"bessel1_omitted_term_bound":series_error,
                        "continuum_forward_backward_probabilities":[.5*(1+4*j1/3),.5*(1-4*j1/3)],
                        "predicted_plus_probability_difference":4*j1/3,
                        "min_signed_difference_with_finite_mesh":4*j1/3-2*half_error},
            "physical_lattice_exact_evolutions":rows}


def close(a,b):
    if isinstance(a,dict):
        return set(a)==set(b) and all(close(a[k],b[k]) for k in a)
    if isinstance(a,list):
        return len(a)==len(b) and all(close(x,y) for x,y in zip(a,b))
    return math.isclose(a,b,rel_tol=3e-10,abs_tol=3e-11)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    group=parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--check",action="store_true")
    group.add_argument("--write",action="store_true")
    args=parser.parse_args()
    answers=json.loads(json.dumps(calculate()))
    target=HERE/"independent_results.json"
    if args.write:
        target.write_text(json.dumps(answers,indent=2)+"\n",encoding="utf-8")
    elif not close(answers,json.loads(target.read_text(encoding="utf-8"))):
        raise SystemExit("finite-ring recomputation differs")
    print("3009 local positive ring and reverse carrier checks passed")
