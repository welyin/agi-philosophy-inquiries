"""Compare paid static work and a local first signal on three finite oscillators."""
import argparse
from hashlib import sha256
import itertools
import json
import math
import os
from pathlib import Path

for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[key] = "1"
import numpy as np


HERE = Path(__file__).resolve().parent


def read(path):
    return json.loads((HERE/path).read_bytes())


def value(x):
    x = round(float(x),8)
    return x if x else 0.


def small_site_matrix(cap, m, f, h, duration):
    size=cap+1
    a=np.diag(np.sqrt(np.arange(1,size)),1)
    eye=np.eye(size)
    osc=[np.kron(np.kron(a,eye),eye),np.kron(np.kron(eye,a),eye),np.kron(np.kron(eye,eye),a)]
    h0=sum(m[i,j]*osc[i].T@osc[j] for i,j in itertools.product(range(3),repeat=2) if m[i,j]!=0)
    vectors,static={},{}
    for s,p in itertools.product((0,1),repeat=2):
        op=h0+s*f*(osc[0]+osc[0].T)+p*h*(osc[2]+osc[2].T)
        eigen,b=np.linalg.eigh(op)
        vectors[s,p]=b@(np.exp(-1j*duration*eigen)*b[0,:])
        static[s,p]=eigen[0]
    # Removal of both single-endpoint phases. No postselection on the oscillator.
    c0,c1=[np.vdot(vectors[s,0],vectors[s,1]) for s in (0,1)]
    d0,d1=[np.vdot(vectors[0,p],vectors[1,p]) for p in (0,1)]
    return {"maximum_probability_of_incomplete_return_at_one_period":value(max(1-abs(z[0])**2 for z in vectors.values())),
            "two_mixed_phases_at_return":list(map(value,[np.angle(c1*c0.conjugate()),np.angle(d1*d0.conjugate())])),
            "mixed_ground_energy":value(static[1,1]-static[1,0]-static[0,1]+static[0,0])}


def run():
    cfg=read("inputs.json")
    old=read(cfg["paid_doublet"])["resonant_contact"]
    assert old["inventory"]==10 and old["half_pulse_preparation_infidelity"]<1e-8
    f,h=cfg["source_force_in_hbar_omega"],cfg["probe_force_in_hbar_omega"]
    j=cfg["nearest_hopping_over_omega"]
    m=cfg["on_site_frequency_over_omega"]*np.eye(cfg["number_of_mediator_sites"])+np.diag([j,j],1)+np.diag([j,j],-1)
    ev,b=np.linalg.eigh(m)
    np.testing.assert_allclose(ev,[2,3,4])
    inv=np.linalg.inv(m)
    np.testing.assert_allclose(inv[0,2],1/48)
    circuit=cfg["return_time_in_inverse_omega"]
    cap=cfg["certified_max_local_occupation"]
    rows=[]
    for t in (0,.3,math.pi/2,math.pi,circuit):
        J=(b*((ev*t-np.sin(ev*t))/ev**2))@b.T
        C=(b*((1-np.cos(ev*t))/ev**2))@b.T
        D=(b*((np.exp(-1j*ev*t)-1)/ev))@b.T
        phase=2*f*h*J[0,2]
        branches={}
        for s,p in itertools.product((0,1),repeat=2):
            F=np.array([s*f,0,p*h])
            branches[s,p]=(D@F,F@J@F)
        def overlap(x,y):
            a,z=branches[x]
            c,w=branches[y]
            return np.exp(-np.vdot(a-c,a-c).real/2+1j*(w-z+np.vdot(a,c).imag))
        active=overlap((1,0),(1,1))*overlap((0,0),(0,1)).conjugate()
        passive=overlap((0,1),(1,1))*overlap((0,0),(1,0)).conjugate()
        for signal,coupling,site in [(active,h,2),(passive,f,0)]:
            np.testing.assert_allclose(signal,np.exp(1j*phase-2*coupling**2*C[site,site]),atol=1e-13)
        rows.append({"time_in_inverse_omega":value(t),"mixed_phase":value(phase),
                     "static_rate_times_t":value(2*f*h*inv[0,2]*t),
                     "one_probe_visibility":value(abs(overlap((1,0),(1,1)))),
                     "one_source_visibility":value(abs(overlap((0,1),(1,1)))),
                     "far_mediator_twice_imaginary_displacement_from_source":value(2*(D[2,0]*f).imag)})
    np.testing.assert_allclose(rows[-1]["mixed_phase"],math.pi/8,atol=1e-8)
    assert rows[2]["mixed_phase"]<0<rows[2]["static_rate_times_t"]
    mu=4*(f*f+h*h)/ev.min()**2
    poisson=lambda n,mean:np.exp(-mean+n*np.log(mean)-math.lgamma(n+1))
    tail=poisson(cap+1,mu)/(1-mu/(cap+2))
    delta=math.sqrt(tail)+circuit*math.sqrt((f*f+h*h)*(cap+1))*(
        math.sqrt(poisson(cap,mu))+math.sqrt(poisson(cap+1,mu)))
    mu_ground=mu/4
    emax=(f*f+h*h)/ev.min()
    eta=emax*poisson(cap,mu_ground)/(1-poisson(cap+1,mu_ground)/(1-mu_ground/(cap+2)))
    beta=cfg["finite_temperature_inverse_in_units_of_hbar_omega"]
    dim=(cap+1)**3
    thermal=math.log1p((dim-1)*math.exp(-beta*(ev.min()-eta)))/beta
    small=small_site_matrix(cfg["independent_small_matrix_max_local_occupation"],m,f,h,circuit)
    assert delta<1e-7 and 4*(eta+thermal)<1e-7
    return {"round":2324,"ladder_states_per_site":cap+1,"finite_mediator_dimension":dim,
            "local_storage_gap_in_original_Delta":old["resonant_storage_gap"],
            "mixed_ground_energy_in_hbar_omega":value(-2*f*h*inv[0,2]),
            "dressed_quasistatic_conditional_energies_in_hbar_omega":[value(-F@inv@F) for F in [
                np.array([s*f,0,p*h]) for s,p in itertools.product((0,1),repeat=2)]],
            "first_nonzero_far_momentum_coefficient_t3":value(f*np.linalg.matrix_power(m,2)[2,0]/3),
            "first_nonzero_remote_mixed_phase_coefficient_t5":value(-2*f*h*np.linalg.matrix_power(m,3)[0,2]/120),
            "same_initial_vacuum_analytic_predictions":rows,"finite_vacuum_evolution_vector_error_until_one_period":float(f"{delta:.7g}"),
            "finite_ground_energy_error_each_branch":float(f"{eta:.7g}"),
            "finite_canonical_mixed_free_energy_error_vs_ground_formula_at_given_beta":float(f"{4*(eta+thermal):.7g}"),
            "mediator_energy_upper_in_hbar_omega":value(4*emax),"independent_six_state_per_site_dense_check":small,
            "source_and_probe_together_supplied_from_root_frequency":None,"physical_gravity_measurement":False}


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--check",action="store_true")
    data=(json.dumps(run(),indent=2,allow_nan=False)+"\n").encode()
    path=HERE/"results.json"
    if cli.parse_args().check:
        if path.read_bytes()!=data:
            raise SystemExit("2324 main result mismatch")
    else:
        with path.open("xb") as out:
            out.write(data)
    print("2324",sha256(data).hexdigest()[:12])
