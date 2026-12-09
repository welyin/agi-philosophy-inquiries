"""Charge retained between two axis-resolved pulses on the four-site ring."""
import argparse
import json
from math import cos, exp, isclose, pi, sin, tanh
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent


def read(name):
    return json.loads((HERE/name).read_text(encoding="utf-8"))


def spectral(h, exponent):
    energies, orbitals = np.linalg.eigh(h)
    return (orbitals * np.exp(exponent*energies)) @ orbitals.conj().T


def evolve(u, rho):
    return u @ rho @ u.conj().T


def mean(rho, op):
    return float(np.trace(rho @ op).real)


def ring(phi, q, t, slope, bond):
    forward = t*np.roll(np.eye(4),1,axis=0)-slope*q*bond
    forward = np.exp(1j*phi/4)*forward
    return -forward - forward.conj().T


def record(rho, op, energies, orbitals, duration):
    # Integrated force, including the equal-energy terms in the middle doublet.
    gaps = energies[:,None]-energies[None,:]
    phases = gaps*duration/2
    kernel = duration*np.exp(1j*phases)*np.sinc(phases/pi)
    integrated = orbitals @ ((orbitals.conj().T @ op @ orbitals)*kernel) @ orbitals.conj().T
    return mean(rho, integrated)


def numerical_source(rho, t, slope, bond, duration, eps, which):
    def branch(amplitude):
        phi,q = (amplitude,0.) if which=="current" else (0.,amplitude)
        return spectral(ring(phi,q,t,slope,bond),-1j*duration)
    plus,minus = branch(eps/2),branch(-eps/2)
    return float(np.trace(plus @ rho @ minus.conj().T).imag/eps)


def euclidean_trace(beta, distance, t, slope, bond):
    m = 4
    hold = beta*m**2/(2*t)
    theta = pi-distance
    prepared = []
    for phi in (theta, -theta):
        h = ring(phi,0,t,slope,bond)
        prepared.append(spectral(h-np.eye(4)*np.linalg.eigvalsh(h)[0], -hold))
    a,b = prepared
    keep = np.trace(b@a).real/np.trace(a@a).real
    reset = np.trace(b).real/np.trace(a).real
    momenta = np.arange(4)*pi/2
    ea,eb = [-2*t*np.cos(momenta+phi/4) for phi in (theta,-theta)]
    boltz_a = np.exp(-hold*(ea-ea.min()))
    boltz_b = np.exp(-hold*(eb-eb.min()))
    assert abs(keep - boltz_a@boltz_b/(boltz_a@boltz_a)) < 1.e-11
    assert keep < 0.9 and abs(reset-1)<1e-12
    return {"delta_times_t": hold*t, "opposite_over_same_retained": float(keep),
            "opposite_over_same_fresh": float(reset)}


def calculate():
    cfg = read("inputs.json")
    t = read(cfg["shared_ring_parameters"])["ring_hop"]
    assert 4 in read(cfg["trace_ring_parameters"])["small_rings"]
    beta = read(cfg["villain_beta_parameters"])["beta"]
    slope = cfg["minus_d_hopping_d_displacement"]
    alpha = cfg["pulse_angle_over_pi"]*pi
    delay = cfg["delay_in_pi_over_t"]*pi/t
    duration = cfg["observation_time_in_pi_over_t"]*pi/t
    x,y = (np.diag(v-.5) for v in np.transpose(cfg["coordinates_in_traversal_order"]))
    source,dest = cfg["stretched_edge_source_destination"]
    bond = np.zeros((4,4))
    bond[dest,source] = 1
    h = ring(0,0,t,slope,bond)
    energies,orbitals = np.linalg.eigh(h)
    free = spectral(h,-1j*delay)
    finish = spectral(h,-1j*duration)
    shift = np.roll(np.eye(4),1,axis=0)
    current = 1j*t*(shift-shift.T)/4
    force = -slope*(bond+bond.T)
    eps = cfg["source_derivative_step"]
    reports = {}
    for beta_t in cfg["inverse_temperature_times_t"]:
        p = 1. if beta_t is None else tanh(beta_t)
        if beta_t is None:
            initial = np.outer(orbitals[:,0],orbitals[:,0].conj())
        else:
            initial = spectral(h,-beta_t/t)
            initial /= np.trace(initial)
        cases = {}
        warm_key = "ground" if beta_t is None else "thermal"
        for sign in (-1,1):
            after_x = evolve(spectral(x,-1j*sign*alpha),initial)
            cost_x = mean(after_x-initial,h)
            after_wait = evolve(free,after_x)
            for eta in cfg["state_retention_probabilities"]:
                before_y = eta*after_wait + (1-eta)*initial
                after_y = evolve(spectral(y,-1j*alpha),before_y)
                cost_y = mean(after_y-before_y,h)
                final = evolve(finish,after_y)
                signal = mean(final,current)
                impulse = record(after_y,force,energies,orbitals,duration)
                assert abs(signal - sign*eta*t*p**2*sin(alpha)**2*sin(2*t*delay)/4)<1e-13
                flux_part = (cos(2*t*delay)-cos(2*t*(delay+duration)))/(2*t)
                predicted = -slope*p*cos(alpha)*(duration-sign*eta*p*sin(alpha)*flux_part)/2
                assert abs(impulse-predicted) < 1e-13
                assert abs(cost_x-t*p*(1-cos(alpha)))<1e-13 and abs(cost_y-cost_x)<1e-13
                for observable,value in (("current",duration*signal),("force",impulse)):
                    derivative = numerical_source(after_y,t,slope,bond,duration,eps,observable)
                    assert abs(derivative-value)<2e-9
                probabilities = np.diag(orbitals.conj().T @ final @ orbitals).real
                cases[f"sign_{sign}_retention_{eta}"] = {
                    "signed_loop_current": signal, "right_edge_impulse": impulse,
                    "work_of_pulses": [cost_x,cost_y], "reset_energy_delivered_to_bath": (1-eta)*cost_x,
                    "final_site_populations": list(final.diagonal().real),
                    "final_energy_probabilities_from_low_to_high": [
                        probabilities[0],sum(probabilities[1:3]),probabilities[3]]}
        reports[warm_key] = cases
    finite = {}
    ground = np.outer(orbitals[:,0],orbitals[:,0].conj())
    for width_t in cfg["finite_rectangular_pulse_durations_times_t"]:
        w = width_t/t
        for sign in (-1,1):
            first = spectral(h+sign*alpha*x/w,-1j*w)
            second = spectral(h+alpha*y/w,-1j*w)
            after = evolve(second@free@first,ground)
            finite[f"width_{width_t}_sign_{sign}"] = {
                "current": mean(after,current), "impulse": record(after,force,energies,orbitals,duration),
                "energy_received": mean(after-ground,h)}
    return {"charge_pulses": reports, "finite_width_same_end_to_start_delay": finite,
            "Euclidean_history": euclidean_trace(beta,cfg["trace_flux_distance_below_pi"],t,slope,bond)}


def equal(a,b):
    if isinstance(a,dict):
        return a.keys()==b.keys() and all(equal(v,b[k]) for k,v in a.items())
    if isinstance(a,list):
        return len(a)==len(b) and all(equal(v,w) for v,w in zip(a,b))
    return isclose(a,b,rel_tol=1e-8,abs_tol=1e-12)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check",action="store_true")
    args=parser.parse_args()
    result=calculate()
    if args.check:
        assert equal(result,read("results.json"))
        print("3286 retained trace, electric pulses, bond impulse, branch sources and work verified")
    else:
        (HERE/"results.json").write_text(json.dumps(result,indent=2)+"\n",encoding="utf-8")
