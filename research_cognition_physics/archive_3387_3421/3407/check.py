"""Exact one- and two-excitation sectors, coincidence recoil and loaded response."""
import argparse
import itertools
import json
import math
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent


def microscopic(position, directions, p, number, spin, coupling):
    basis = []
    for indices in itertools.combinations_with_replacement(range(6), number):
        occupation = tuple(indices.count(j) for j in range(6))
        if not spin or max(occupation[:2]) <= 1:
            basis.append(occupation)
    lookup = {n:i for i,n in enumerate(basis)}
    h = np.zeros((len(basis),len(basis)), complex)
    derivative = np.zeros((2,len(basis),len(basis)), complex)
    for col, occupation in enumerate(basis):
        for atom, sign in enumerate((-1,1)):
            for mode, wave in enumerate(directions):
                nm = occupation[mode+2]
                if nm == 0 or (spin and occupation[atom] == 1):
                    continue
                target = list(occupation)
                target[atom] += 1
                target[mode+2] -= 1
                row = lookup[tuple(target)]
                vertex = coupling*np.sqrt(p[mode]*nm*(1+occupation[atom]))*np.exp(0.5j*sign*(wave@position))
                h[row,col] = vertex
                h[col,row] = vertex.conjugate()
                derivative[:,row,col] = 0.5j*sign*wave*vertex
                derivative[:,col,row] = derivative[:,row,col].conjugate()
    return np.array(basis), h, derivative


def spin_ground(position, weights, coupling):
    overlap = weights @ np.cos(position)
    grad = -weights*np.sin(position)
    outer_root = np.sqrt(1+8*overlap**2)
    branch = np.sqrt(3+outer_root)
    slope = 4*overlap/(outer_root*branch)
    second = 4/(outer_root**3*branch)-16*overlap**2/(outer_root**2*branch**3)
    curvature = coupling*(np.diag(slope*weights*np.cos(position))-second*np.outer(grad,grad))
    return -coupling*branch, coupling*slope*grad, curvature


def coincidences(probabil, momenta):
    success = np.sum(probabil)
    mean = probabil @ momenta / success
    second = ((probabil[:,None]*momenta).T@momenta)/success
    return {"two_photon_probability": float(success),
            "momentum_xy_conditional_covariance": float(second[0,1]-mean[0]*mean[1])}


def results(inputs, original):
    dirs = np.array(original["directions"])
    p = np.array(original["single_emitter_conditional_recoil_probabilities"])
    g = original["single_emitter_rabi_amplitude"]
    w = p@(dirs**2)
    springs = np.diag(original["relative_spring_constants"])
    loads = np.array(inputs["applied_relative_force"])
    out = []
    for position in np.pi*np.array(inputs["positions_in_pi"]):
        c = w@np.cos(position)
        dc = -w*np.sin(position)
        record = {"R":position.tolist(),
                  "short_time_covariance":float(2*np.prod(dc)/(1+c**2)),
                  "short_time_success_over_Gt_fourth":float(1+c**2)}
        pair_patterns = []
        short_prob = []
        for i,j in itertools.combinations_with_replacement(range(4),2):
            pair_patterns.append(dirs[i]+dirs[j])
            short_prob.append((2-(i==j))*p[i]*p[j]*(1+np.cos((dirs[i]-dirs[j])@position)))
        assert math.isclose(coincidences(np.array(short_prob),np.array(pair_patterns))
                            ["momentum_xy_conditional_covariance"], record["short_time_covariance"])
        for spin, label in [(True,"saturating"),(False,"harmonic")]:
            basis,h,dh = microscopic(position,dirs,p,2,spin,g)
            e, v = np.linalg.eigh(h)
            init = np.nonzero((basis[:,0]==1)&(basis[:,1]==1))[0][0]
            two = basis[:,:2].sum(axis=1)==0
            mom = basis[two,2:] @ dirs
            force = [-np.vdot(v[:,0],d@v[:,0]).real for d in dh]
            dynamics = {}
            for time in inputs["conditional_times_in_inverse_G"]:
                psi = v@(np.exp(-1j*e*time/g)*v[init,:].conj())
                data = coincidences(abs(psi[two])**2,mom)
                all_p = basis[:,2:] @ dirs
                full_mean = abs(psi)**2 @ all_p
                assert np.linalg.norm(full_mean) < 1e-13
                data["all_shots_momentum_xy"] = float(abs(psi)**2 @ np.prod(all_p,axis=1))
                assert math.isclose(data["all_shots_momentum_xy"],
                                    data["momentum_xy_conditional_covariance"]*data["two_photon_probability"],
                                    abs_tol=1e-13)
                data["both_emitters_excited_probability"] = float(abs(psi[init])**2)
                dynamics[str(time)] = data
            if spin:
                energy, predicted, _ = spin_ground(position,w,g)
                assert math.isclose(e[0],energy) and np.allclose(force,predicted)
            else:
                assert math.isclose(e[0],-2*g*math.sqrt(1+abs(c)))
            record[label] = {"dimension":len(basis),"E2_ground":float(e[0]),
                             "ground_force_on_end_2":force,"probabilities":dynamics}
        _,h1,_ = microscopic(position,dirs,p,1,True,g)
        _,h2,_ = microscopic(position,dirs,p,1,False,g)
        assert np.array_equal(h1,h2)
        out.append(record)
    mechanical = []
    for natural in np.pi*np.array(inputs["zero_overlap_spring_seat_positions_in_pi"]):
        _, force, curvature = spin_ground(natural,w,g)
        assert np.linalg.norm(force)<1e-13
        compliance = np.linalg.inv(springs+curvature)
        position = natural.copy()
        for _ in range(15):
            _, f, cur = spin_ground(position,w,g)
            residual = springs@(position-natural)-f-loads
            if np.linalg.norm(residual)<1e-14:
                break
            position -= np.linalg.solve(springs+cur,residual)
        assert np.linalg.norm(residual)<1e-13
        # Check the full two-photon Hessian by independent energy differences.
        step=2e-4
        def energy(offset):
            _,h,_=microscopic(natural+offset,dirs,p,2,True,g)
            return np.linalg.eigvalsh(h)[0]
        numerical=(energy(np.array([step,step]))+energy(np.array([-step,-step]))
                   -energy(np.array([step,-step]))-energy(np.array([-step,step])))/(4*step**2)
        assert abs(numerical-curvature[0,1])<1e-6
        mechanical.append({"seat":natural.tolist(),"optical_curvature":curvature.tolist(),
                           "loaded_stiffness_eigenvalues":np.linalg.eigvalsh(springs+curvature).tolist(),
                           "linear_displacement":(compliance@loads).tolist(),
                           "nonlinear_displacement":(position-natural).tolist()})
    local_time=math.pi/(2*math.sqrt(2)*g)
    return {"pair_readouts":out,"zero_overlap_response":mechanical,
            "isolated_one_excited_plus_one_bright_photon_calibration":{
                "time":local_time,"saturating_two_photons":1.0,
                "harmonic_two_photons":.5*math.sin(2*g*local_time)**2}}


def equal(a,b):
    if isinstance(a,dict):
        return a.keys()==b.keys() and all(equal(a[k],b[k]) for k in a)
    if isinstance(a,list):
        return len(a)==len(b) and all(equal(x,y) for x,y in zip(a,b))
    return math.isclose(a,b,abs_tol=1e-12,rel_tol=1e-10)


if __name__ == "__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    inputs=json.loads((HERE/"inputs.json").read_text(encoding="utf8"))
    original=json.loads((HERE/inputs["apparatus"]).read_text(encoding="utf8"))
    actual=results(inputs,original)
    path=HERE/"results.json"
    if parser.parse_args().check:
        assert equal(actual,json.loads(path.read_text(encoding="utf8")))
        print("3407 two-excitation spectrum, conditional recoil and cross-compliance verified.")
    else:
        path.write_text(json.dumps(actual,indent=2,allow_nan=False)+"\n",encoding="utf8")
