"""Two co-moving angular-momentum carriers, an unpaired four-ray score and a finite belt."""
import argparse
from fractions import Fraction
from hashlib import sha256
from importlib.util import module_from_spec, spec_from_file_location
import json
from math import cos, pi, sin, sqrt
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent


def rounded(x):
    return round(float(x), 12)


def window_effect(indices, width):
    difference = np.subtract.outer(indices, indices)
    return (2*width/pi)*np.sinc(2*width*difference/pi)


def planar(config):
    indices = np.array(config["rotor_indices"])
    d = len(indices)
    width = pi*float(Fraction(config["window_half_angle_pi"]))
    # Shift to angle zero at the desired relative right angle.
    matrix = np.eye(d)*5/6 + (np.diag(np.ones(d-1), 1)+np.diag(np.ones(d-1), -1))/12
    weights = sqrt(2/(d+1))*np.sin(np.arange(1,d+1)*pi/(d+1))
    scores = np.linalg.eigvalsh(matrix)
    best_mean = 5/6 + cos(pi/(d+1))/6
    assert np.isclose(scores[-1], best_mean)
    assert np.allclose(matrix@weights, best_mean*weights)
    effect = window_effect(indices, width)
    rate = float(weights@effect@weights)
    rates, vectors = np.linalg.eigh(effect)
    best_rate = rates[-1]
    k0, k1, k2 = effect[0]
    assert np.isclose(best_rate, k0+(k2+sqrt(k2*k2+8*k1*k1))/2)
    assert np.isclose(rate,k0+sqrt(2)*k1+k2/2)
    assert k0 < rate < best_rate
    # Independent integration of the amplitude on the actual passing angles.
    grid, quadrature = np.polynomial.legendre.leggauss(32)
    integral = np.abs(np.exp(2j*np.outer(width*grid,indices))@weights)**2
    assert np.isclose(width*np.dot(quadrature,integral)/pi,rate)
    eps = float(Fraction(config["preregistered_mean_deficit"]))
    gap = scores[-1]-scores[-2]
    leak = float(Fraction(config["example_total_charge_leakage"]))
    return {"best_mean_C":rounded(best_mean),"mean_spectral_gap":rounded(gap),
            "threshold_C":rounded(1-sin(width)**2/3),
            "independent_uniform_window":rounded(k0),
            "window_at_best_mean":rounded(rate),"best_window":rounded(best_rate),
            "mean_at_best_window":rounded(vectors[:,-1]@matrix@vectors[:,-1]),
            "near_best_mean_window_abs_error":rounded(sqrt(eps/gap)),
            "separable_full_starts_mean_upper_at_example_leak":rounded(5/6+leak/4)}


def decay_in_belt(config, order):
    h = float(Fraction(config["rest_frame_polar_belt"]))
    beta2 = float(Fraction(config["beta_squared"]))
    nodes, q = np.polynomial.legendre.leggauss(order)
    t = h*nodes
    weight = h*q
    outer = np.sqrt(15/16)*(1-t*t)
    centre = np.sqrt(5/8)*(3*t*t-1)
    source = np.array([sqrt(2),-3,sqrt(2)])/sqrt(13)
    # Two labelled outgoing momentum modes; scores/belt are symmetric under
    # interchange of the two identical bosons in either mode's daughter pair.
    aa = np.outer(outer,outer)[:,:,None]
    bb = np.outer(centre,centre)[:,:,None]
    phi = (np.arange(48)+.25)*2*pi/48
    amp = 2*source[0]*aa*np.cos(2*phi)+source[1]*bb
    polar = np.sqrt(1-beta2)*t/np.sqrt(1-beta2*t*t)
    perp = np.sqrt(1-polar*polar)
    dots = np.outer(polar,polar)[:,:,None] + np.outer(perp,perp)[:,:,None]*np.cos(phi)
    # At beta^2=1/3 all three dyads enter Q with coefficient 1/3.
    actual_score = 1-(polar[:,None,None]**2+polar[None,:,None]**2+dots**2)/3
    angular_score = 1-np.cos(phi)**2/3
    probs = amp**2 * np.outer(weight,weight)[:,:,None]/len(phi)
    accepted = np.sum(probs)
    e2 = Fraction(15,8)*(Fraction(1,10)-Fraction(2,3*10**3)+Fraction(1,5*10**5))
    e0 = Fraction(5,4)*(Fraction(1,10)-Fraction(2,10**3)+Fraction(9,5*10**5))
    exact = (4*e2**2+9*e0**2)/13
    assert np.isclose(accepted, float(exact),atol=2e-14)
    # Independently reconstruct normalized physical four-momenta at sample
    # points, including the Lorentz aberrations away from the equator.
    for i,j,r in [(0,-1,3),(order//2,order//3,17),(-2,-3,37)]:
        matrix = np.zeros((3,3))
        total = np.zeros(4)
        for sign,u,az in [(1,t[i],0),(-1,t[j],phi[r])]:
            for arm in (-1,1):
                en = (1+sign*sqrt(beta2)*arm*u)/4
                tr = arm*sqrt((1-beta2)*(1-u*u))/4
                p = np.array([tr*cos(az),tr*sin(az),(arm*u+sign*sqrt(beta2))/4])
                total += np.r_[en,p]
                matrix += np.outer(p,p)/en
        assert np.allclose(total,[1,0,0,0])
        assert np.isclose(1.5*(1-np.trace(matrix@matrix)),actual_score[i,j,r])
    doublet_polar = np.sqrt(3*(1-t*t)/4)
    branch_probs = np.outer(weight*doublet_polar**2,weight*doublet_polar**2)[:,:,None]
    branch_probs = branch_probs * (1-np.cos(2*phi))/len(phi)
    branch_accepted = float(np.sum(branch_probs))
    assert np.isclose(branch_accepted,(1.5*(h-h**3/3))**2)
    return {"double_belt_probability":rounded(accepted),"exact_belt_rate":str(exact),
            "true_four_momentum_C_given_belt":rounded(np.sum(probs*actual_score)/accepted),
            "projected_axis_score_given_belt":rounded(np.sum(probs*angular_score)/accepted),
            "true_C_times_belt_all_converted":rounded(np.sum(probs*actual_score)),
            "uniform_event_polar_error_bound":rounded(2*(1-beta2)*h*h/(1-beta2*h*h)),
            "old_doublet_with_distinguishable_packets_belt":rounded(branch_accepted),
            "old_doublet_true_C_given_belt":rounded(np.sum(branch_probs*actual_score)/branch_accepted)}


def existing_pair():
    """Replay 2250's named spin/thermal/rotor evolution, then read only |m|."""
    spec = spec_from_file_location("round2250", HERE.parent/"../archive_2241_2267/2250/check.py")
    old = module_from_spec(spec)
    spec.loader.exec_module(old)
    cfg = old.DATA
    p,q,seed = old.material.encode_material()
    indices = np.arange(-cfg["source_m_cap"], cfg["source_m_cap"]+1)
    count = len(indices)
    assert list(indices)==[-2,-1,0,1,2] and cfg["initial_relative_number"]==0
    shift = np.diag(np.ones(count-1),-1)
    torque = (shift-shift.T)/(2j)
    reflection = np.fliplr(np.diag([(-1.)**int(m) for m in indices]))
    assert np.allclose(reflection@torque,torque@reflection)
    heat = np.array([[0,1],[1,0]])
    bare = np.kron(p,np.eye(2)) + np.kron(q,heat)
    kinetic = np.diag(cfg["two_rotor_kinetic_coefficient"]*indices**2)
    hamiltonian = (np.kron(bare,np.eye(count)) + np.kron(np.eye(4),kinetic)
                   + cfg["relative_kick_strength"]*np.kron(np.kron(p,np.eye(2)),torque))
    evolution = old.material.evolution(hamiltonian,pi*cfg["force_window_in_pi"])
    drift = np.diag(np.exp(-1j*np.diag(kinetic)*cfg["free_drift_after_disconnect"]))
    archived = json.loads((HERE.parent/"../archive_2241_2267/2250/results.json").read_text(encoding="utf-8"))
    out = {}
    for sign in (1,-1):
        spin = old.material.evolution(p,sign*pi/4) @ seed
        initial = np.kron(np.kron(spin,[1,0]),np.eye(count)[:,2])
        psi = (np.kron(np.eye(4),drift)@evolution@initial).reshape(2,2,count)
        rows = {}
        for key,block in (("all",psi.reshape(-1,count)),("thermal_three",psi[:,1,:]),
                          ("thermal_zero",psi[:,0,:])):
            rho = block.T@block.conj()
            population = float(np.trace(rho).real)
            assert abs(population-archived["both_material_preparations"][str(sign)][key]["trial_weight"])<1e-10
            assert np.allclose(block[:,1], -block[:,3])
            selected = float(np.sum(np.abs(block[:,[1,3]])**2))
            assert selected > 0 and abs(rho[1,3]+selected/2)<1e-13
            rows[key] = {"thermal_class_and_doublet_all_starts":rounded(selected),
                         "doublet_given_thermal_class":rounded(selected/population)}
        assert abs(rows["all"]["thermal_class_and_doublet_all_starts"] -
                   sum(rows[key]["thermal_class_and_doublet_all_starts"] for key in ("thermal_three","thermal_zero"))) < 2e-12
        out[str(sign)] = rows
    return out


def compute():
    cfg=json.loads((HERE/"inputs.json").read_text(encoding="utf-8"))
    upstream=json.loads((HERE.parent/"2421/results.json").read_text(encoding="utf-8"))
    count=upstream["trained_and_direct_receipts"]["1"]["both_one"]
    n=upstream["denominator_all_six"]
    assert (count,n)==(336,38092)
    check=decay_in_belt(cfg,24)
    assert check == decay_in_belt(cfg,40)
    return {"planar_d3":planar(cfg),"spin_two_finite_3d_belt":check,
            "old_2250_independent_preparations":existing_pair(),
            "upstream_all_starts_fraction":str(Fraction(count,n)),
            "joint_belt_at_perfect_conversion_detection":rounded(
                count/n*check["double_belt_probability"])}


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    args=parser.parse_args()
    payload=(json.dumps(compute(),ensure_ascii=False,indent=2)+"\n").encode()
    path=HERE/"results.json"
    if args.check or path.exists():
        assert payload == path.read_bytes()
    else:
        path.write_bytes(payload)
    print("2428",sha256(payload).hexdigest()[:12])


if __name__ == "__main__":
    main()
