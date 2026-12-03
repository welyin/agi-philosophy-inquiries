"""Independently contract spinors and reconstruct each finite-wave-number curvature."""

import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent


def read(name):
    return json.loads((HERE / name).read_text(encoding="utf-8-sig"))


def spin_geometry(half_k, transverse, mass, axis):
    ident = np.eye(2)
    zero = np.zeros((2,2))
    pauli = [np.array([[0,1],[1,0]]), np.array([[0,-1j],[1j,0]]), np.diag([1,-1])]
    gamma = [np.diag([1,1,-1,-1])]
    gamma.extend(np.block([[zero,x],[-x,zero]]) for x in pauli)
    alpha = gamma[0]@gamma[axis]
    rest = math.hypot(mass,half_k)
    theta = math.asinh(transverse/rest)
    boost = np.eye(4)*math.cosh(theta/2)+alpha*math.sinh(theta/2)
    chi = np.array([1.,1.])/math.sqrt(2)
    pair = [boost @ (math.sqrt(rest+mass)*np.r_[chi,
                    sign*half_k*(pauli[0]@chi)/(rest+mass)]) for sign in (-1,1)]
    bar = pair[1].conj()@gamma[0]
    current = np.array([bar@g@pair[0] for g in gamma])
    u = np.array([math.cosh(theta),0.,0.,0.])
    u[axis] = math.sinh(theta)
    assert np.allclose(current,2*mass*u) and np.isclose(bar@pair[0],2*rest)
    assert np.isclose(np.vdot(pair[0],pair[0]),2*rest*u[0])
    total = 2*rest*u
    stress = (np.outer(total,current)+np.outer(current,total))/4
    assert np.allclose(stress,2*mass*rest*np.outer(u,u))
    return rest, rest*u[0], stress.real/(2*mass*rest)


def curvature(h, k, mass, transverse):
    spatial = []
    for axis in (2,3):
        readings = []
        for sign in (-1,1):
            rest, energy, tensor = spin_geometry(k/2,sign*transverse,mass,axis)
            readings.append(np.sum(h*tensor))
        spatial.append(np.mean(readings))
    _,_,zero = spin_geometry(k/2,0,mass,2)
    g0 = np.sum(zero*h)
    w = (transverse/rest)**2
    return k*k * ((sum(spatial) - 2*(1+w)*g0)/w-g0), 3+4/w, mass*rest/(4*energy)


def tidy(a):
    return [float(f"{v:.10g}") for v in a]


def run():
    cfg = read("inputs.json")
    native = read(cfg["material"])
    light, heavy = read(cfg["original_masses"])["positive_masses_scalar_dirac"]
    xi = read(cfg["source_coupling"])["source_curvature_coupling_example"]
    length = cfg["marked_length_factor"]
    modes = np.array(cfg["longitudinal_labels"])
    momenta = modes/length
    k = 2*momenta
    q = k*k
    trans = cfg["dirac_transverse_momentum"]
    src_trans = native["shear_end"]
    assert np.all(momenta<=cfg["maximum_longitudinal_probe_half_band"])
    assert min([2,8,math.sqrt(68)])>2*cfg["maximum_longitudinal_probe_half_band"]
    energies = np.sqrt(light**2+src_trans**2+momenta**2)
    vol = length*(2*math.pi)**3
    f = 2/(energies*vol)
    c = light**2+q*(3*xi-.5)
    minimal = light**2-q/2
    rows = []
    for kn in k:
        for i in range(4):
            for j in range(i,4):
                h = np.zeros((4,4))
                h[i,j] = h[j,i] = 1
                estimate,condition,conversion = curvature(h,kn,heavy,trans)
                assert abs(estimate-kn**2*(-h[0,0]+h[2,2]+h[3,3])) < 1e-12
        rows.append((condition,conversion))
    cond,conversion = np.array(rows).T
    err = q*cond*cfg["error_per_signed_metric_contraction_in_8piG_F_units"]
    signal_separation = (c[-1]-c[0])-(minimal[-1]-minimal[0])
    assert 2*(err[0]+err[-1]) < signal_separation
    assert np.max(abs(c-minimal))<read(cfg["old_geodesic_resolution"])["worst_scalar_error"]
    # In the measured variables, a no-derivative mass contact is exactly conformal.
    eta = np.diag([-1,1,1,1])
    apparent = np.array([curvature(2*eta/heavy,kn,heavy,trans)[0] for kn in k])
    assert np.allclose(apparent,6*q/heavy)
    coupling = cfg["illustrative_8piG_in_light_mass_units"]
    budget = cfg["error_per_signed_metric_contraction_in_8piG_F_units"]
    sigma_omega = min(conversion*f)*coupling*budget
    # Reserve half the amplitude budget for all systematic effects.
    prob_budget = cfg["pulse_duration"]*sigma_omega
    confidence = cfg["joint_sampling_failure_probability"]
    shots = math.ceil(2*math.log(2*30/confidence)/prob_budget**2)
    return {
        "native_3_plus_3_energy":float(f"{6*math.sqrt(18):.10g}"),
        "maximum_energy_above_native_if_sheared_before_stretch":float(f"{6*(math.sqrt(42)-math.sqrt(18)):.10g}"),
        "actual_six_energies":tidy(6*energies),"wave_numbers":tidy(k),
        "source_cosine_amplitudes":tidy(f),"curvature_per_8piG_F_xi_one_eighth":tidy(c),
        "curvature_per_8piG_F_minimal":tidy(minimal),"five_readout_error_factors":tidy(cond),
        "curvature_per_8piG_F_error_budgets":tidy(err),
        "slope_contrast_separation_5_minus_1":float(f"{signal_separation:.10g}"),
        "max_error_of_one_5_minus_1":float(f"{err[0]+err[-1]:.10g}"),
        "mass_contact_fake_curvature_per_dF":tidy(apparent),
        "illustrative_raw_Omega_budget":float(f"{sigma_omega:.10g}"),
        "illustrative_hoeffding_sufficient_shots_per_each_of_30_records":float(f"{shots:.5g}")}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check",action="store_true")
    result = run()
    wire = json.dumps(result,indent=2)+"\n"
    if parser.parse_args().check:
        assert result == read("results.json")
    else:
        (HERE/"results.json").write_text(wire,encoding="utf-8")
    print("1910 main",hashlib.sha256(wire.encode()).hexdigest()[:12])
