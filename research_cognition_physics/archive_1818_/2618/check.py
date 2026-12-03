"""Check the same localized force port, displacements, finite resource bounds, and cold-copy calorimetry."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


def occupation(omega, temperature):
    return 1 / np.expm1(omega / temperature)


def chain(params):
    masses = np.array(params["masses"],float)
    incidence = np.diff(np.eye(len(masses)),axis=0)
    hessian = incidence.T @ np.diag(params["springs"]) @ incidence
    scale = np.diag(1/np.sqrt(masses))
    eig, axes = np.linalg.eigh(scale @ hessian @ scale)
    assert abs(eig[0])<1e-12 and np.min(eig[1:])>0
    return np.sqrt(eig[1:]), scale @ axes[:,1:]


def force_matrix(omega, b, times):
    phase = np.exp(1j*np.outer(omega,times))
    amplitude = (1j*b / np.sqrt(2*omega))[:,None] * phase
    return np.vstack((amplitude.real,amplitude.imag))


def calculate(params):
    omega, sites = chain(params)
    r=len(omega)
    times=params["clock_spacing"]*np.arange(1,2*r+3)
    site=params["input_site"]
    force=force_matrix(omega,sites[site],times)
    constraints=np.vstack((np.ones(len(times)),times))
    schedule=np.vstack((constraints,force))
    assert np.linalg.matrix_rank(schedule)==2*r+2
    # A previous tagged impact is canceled in interaction coordinates, allowing free COM propagation.
    desired=-np.concatenate(([1.,0.],force_matrix(omega,sites[site],np.array([0.])).ravel()))
    restoring=np.linalg.solve(schedule,desired)*params["reference_recoil"]
    assert np.max(np.abs(schedule@restoring-params["reference_recoil"]*desired))<1e-12
    differences=np.diff(np.eye(len(times)),n=2,axis=0).T
    assert np.linalg.norm(constraints@differences)<1e-12
    internal=force@differences
    old=occupation(omega,params["initial_temperature"])
    energy=params["mean_internal_energy_supplied"]
    lo,hi=params["initial_temperature"],params["initial_temperature"]+energy+2
    assert omega@(occupation(omega,hi)-old)>energy
    for _ in range(70):
        mid=(lo+hi)/2
        if omega@(occupation(omega,mid)-old)<energy:
            lo=mid
        else:
            hi=mid
    target=(lo+hi)/2
    extra=occupation(omega,target)-old
    desired_cov=np.diag(np.tile(extra/2,2))
    # Four standard normal components mapped through the same physical site.
    drive=differences @ np.linalg.solve(internal,np.diag(np.sqrt(np.tile(extra/2,2))))
    actual=force @ drive
    assert np.linalg.norm(actual@actual.T-desired_cov)<1e-12 and np.linalg.norm(constraints@drive)<1e-12
    gain=sites[params["read_sites"][1]]-sites[params["read_sites"][0]]
    extra_length_variance=float((gain**2 / omega)@extra)
    # Directly calculate the same output quadratic form on the force register.
    length_row=np.concatenate((np.sqrt(2/omega)*gain,np.zeros(r)))
    assert abs(np.sum((length_row@actual)**2)-extra_length_variance)<1e-12
    angle=params["passive_contact_duration_coupling"]*omega**2
    assert np.allclose(np.cos(angle)**2+np.sin(angle)**2,1)
    received=omega*extra*np.sin(angle)**2
    # Held-out energy reading computed using the full covariance of both lattice copies.
    n0=old+.5
    mix=np.block([[np.diag(np.cos(angle)),np.diag(np.sin(angle))],
                  [-np.diag(np.sin(angle)),np.diag(np.cos(angle))]])
    cov=mix@np.diag(np.concatenate((n0+extra,n0)))@mix.T
    assert np.max(np.abs(np.diag(cov)[r:]-n0-received/omega))<1e-12
    assert abs(sum(omega*(np.diag(cov)[:r]-n0-extra))+sum(received))<1e-12
    center_schedule=np.vstack((constraints,force_matrix(omega,sites[len(sites)//2],times)))
    aliases=np.pi*np.arange(1,2*r+3)
    alias_rank=np.linalg.matrix_rank(np.vstack((np.ones(len(times)),aliases,
                        force_matrix(omega,sites[site],aliases))),tol=1e-10)
    center_rank=int(np.linalg.matrix_rank(center_schedule,tol=1e-10))
    assert center_rank==4 and alias_rank<2*r+2
    cutoff=np.log(r/params["tail_probability"])
    radii=np.sqrt(extra*cutoff)
    rounding=params["amplitude_grid"]/np.sqrt(2)
    energy_bound=energy*(1+cutoff)*np.exp(-cutoff)+float(omega@(2*radii*rounding+np.full(r,rounding**2)))
    assert abs(float(omega@extra)-energy)<1e-12
    def values(x):
        return np.asarray(x).round(9).tolist()
    return {"target_temperature_from_mean_budget":round(target,9),"frequencies":values(omega),
            "extra_occupation":values(extra),"restoring_force_sequence":values(restoring),
            "matrix_ranks_endpoint_center_aliased_clock":[int(np.linalg.matrix_rank(schedule)),center_rank,int(alias_rank)],
            "force_schedule_condition_number":round(float(np.linalg.cond(schedule)),6),
            "tagged_preparation_minimum_energy_weighted_displacement":round(float(omega@((np.sqrt(old+extra)-np.sqrt(old))**2)),9),
            "tagged_preparation_input_force_cross_term":round(float(omega@(2*np.sqrt(old)*(np.sqrt(old+extra)-np.sqrt(old)))),9),
            "mean_work_to_lattice":round(float(omega@extra),9),
            "relative_length_variance_increment":round(extra_length_variance,9),
            "cold_copy_contact_receipts_by_mode":values(received),"net_heat_cold_copy":round(float(sum(received)),9),
            "finite_drive_trace_distance_bound":round(params["tail_probability"]+np.sqrt(r)*rounding,9),
            "finite_drive_mean_energy_error_bound":round(energy_bound,9),
            "four_phase_competitor_missing_second_factorial_moment":values(extra**2)}


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    flag=parser.parse_args().check
    folder=Path(__file__).resolve().parent
    result=calculate(json.loads((folder/"inputs.json").read_text(encoding="utf-8")))
    path=folder/"results.json"
    if flag:
        assert json.loads(path.read_text(encoding="utf-8"))==result
    else:
        path.write_text(json.dumps(result,indent=2,sort_keys=True)+"\n",encoding="utf-8")
    print("PASS",hashlib.sha256(json.dumps(result,sort_keys=True).encode()).hexdigest()[:12])


if __name__=="__main__":
    main()
