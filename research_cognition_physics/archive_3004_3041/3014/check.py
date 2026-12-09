"""Test physical homothety and shear with independent electric and magnetic loads."""
import argparse
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent


def energy_form(transform):
    return transform.T @ transform / np.linalg.det(transform)


def flux_tomography(metric, direction, halfwidth):
    directions = np.eye(3).tolist() + [[1,1,0],[1,0,1],[0,1,1]]
    rows = []
    for x,y,z in directions:
        rows.append([x*x,y*y,z*z,2*x*y,2*x*z,2*y*z])
    readings = np.array([v @ metric @ v for v in map(np.array,directions)])
    x,y,z = direction
    target = [x*x,y*y,z*z,2*x*y,2*x*z,2*y*z]
    weights = np.linalg.solve(np.transpose(rows),target)
    return {"individual":readings.tolist(),"weights":weights.tolist(),"predicted_energy":float(weights @ readings),
            "holdout_halfwidth":float(np.linalg.norm(weights,1) * halfwidth)}


def statistics(h, beta):
    e,u = np.linalg.eigh(h)
    p = np.exp(-beta*(e-e[0]))
    p /= p.sum()
    return {"gaps":(e[1:4]-e[0]).tolist(),"mean_energy":float(p@e),
            "entropy":float(-p @ np.log(p))}, (u*p) @ u.conj().T


def compute(cfg):
    e, b = cfg["electric_coefficient"],cfg["magnetic_coefficient"]
    n = cfg["max_flux_number"]
    flux = np.arange(-n,n+1)
    electric = np.diag(flux**2)
    hop = np.diag(np.ones(2*n),1)
    mag = np.eye(2*n+1) - (hop+hop.T)/2
    assert np.linalg.norm(electric @ mag-mag @ electric)>1

    def hamiltonian(form, extra=0):
        return e*(form[0,0]+form[1,1])*electric/2 + b*(form[2,2]+extra)*mag
    beta, s = cfg["inverse_temperature"], cfg["scale"]
    h = hamiltonian(np.eye(3))
    ref, rho = statistics(h,beta)
    scaled = hamiltonian(energy_form(np.eye(3)*s))
    new, rho_scaled = statistics(scaled,s*beta)
    np.testing.assert_allclose(rho,rho_scaled,atol=1e-14)
    np.testing.assert_allclose(np.array(new["gaps"])*s,ref["gaps"])
    strain = energy_form(np.diag(cfg["directional_stretch"]))
    oblique = hamiltonian(strain)
    anis, _ = statistics(oblique,beta)
    norm_force = float(np.trace(rho @ h))/s**2
    # A distinct model retains all unstrained readouts and all electric calibrations.
    competitor = hamiltonian(strain,cfg["fractional_extra_magnetic_energy"]*(strain[0,0]-1))
    alt,_ = statistics(competitor,beta)
    def current(hq):
        ee, uu = np.linalg.eigh(hq)
        evolved = uu @ (np.exp(-1j*ee*cfg["waiting_time"])*uu[n].conj())
        return float(abs(evolved[n])**2)
    S = np.array(cfg["shear_matrix"])
    form = energy_form(S)
    tom = flux_tomography(form,np.array(cfg["heldout_flux"]),cfg["error_per_normalized_flux_reading"])
    np.testing.assert_allclose(form/np.linalg.det(form),S.T@S)
    v = np.array(cfg["heldout_flux"])
    comp = form.copy()
    shear_contact = cfg["fractional_extra_magnetic_energy"] * form[0,1] / 0.35
    comp[0,2] += shear_contact
    comp[2,0] += shear_contact
    assert np.linalg.eigvalsh(comp)[0]>0
    assert abs(v@comp@v-tom["predicted_energy"])>tom["holdout_halfwidth"]+cfg["error_per_normalized_flux_reading"]
    thermal_energy = ref["mean_energy"] - np.linalg.eigvalsh(h)[0]
    return {"at_reference":ref,"at_thermal_rescaling":new,"work_to_support":float(np.trace(rho@(h-scaled))),
            "work_in_excess_of_loaded_ground":float((1-1/s)*thermal_energy),
            "force_in_excess_of_loaded_ground":float(thermal_energy/s**2),
            "end_force_per_base_length":norm_force, "sheared_rotor":anis,"alternative_rotor":alt,
            "sheared_zero_flux_return":current(oblique),"alternative_zero_flux_return":current(competitor),
            "tomography":tom,"independent_magnetic_energy":float(v@form@v),"alternative_magnetic_energy":float(v@comp@v),
            "geometric_tensor":(form/np.linalg.det(form)).tolist()}


def compare(a,b):
    if isinstance(a,dict):
        assert a.keys()==b.keys()
        for key in a:
            compare(a[key],b[key])
    else:
        np.testing.assert_allclose(a,b,atol=4e-12,rtol=2e-10)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    group=parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--write",action="store_true")
    group.add_argument("--check",action="store_true")
    args=parser.parse_args()
    calculated=compute(json.loads((HERE/"inputs.json").read_bytes()))
    if args.write:
        with (HERE/"results.json").open("x",encoding="utf8") as out:
            out.write(json.dumps(calculated,indent=2,allow_nan=False)+"\n")
    else:
        compare(calculated,json.loads((HERE/"results.json").read_bytes()))
        print("3014: fixed flux, crossed strain responses, compact finite material and work verified")
