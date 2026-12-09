"""Full-oscillator swap, impedance response, physical dimer and fixed-number pump."""
import argparse
import json
import math
from pathlib import Path

import numpy as np


HERE=Path(__file__).resolve().parent


def local_h(cutoff,omega,u):
    diag=np.arange(cutoff)+.5
    basis=np.arange(2,cutoff)
    pair=np.diag(np.sqrt(basis*(basis-1)),2)
    return omega*(np.diag(diag*math.cosh(u))+(pair+pair.T)*math.sinh(u)/2)


def dimer_hamiltonian(n,omega,J,h):
    h_left,h_right=local_h(n,omega,h),local_h(n,omega,-h)
    ident=np.eye(n)
    ids=np.arange(n*n).reshape(n,n)
    swap=np.eye(n*n)[ids.T.ravel()]
    return np.kron(h_left,ident)+np.kron(ident,h_right)+J*(np.eye(n*n)-swap)


def dimer_ground(n,omega,J,h):
    # A swap exchanges the site parities. Both-even, both-odd and the combined mixed block remain invariant.
    full=dimer_hamiltonian(n,omega,J,h)
    ids=np.arange(n*n).reshape(n,n)
    left,right=np.indices((n,n))
    blocks=[(left%2==0)&(right%2==0),(left%2==1)&(right%2==1),(left+right)%2==1]
    energies=[np.linalg.eigvalsh(full[np.ix_(ids[mask],ids[mask])])[0] for mask in blocks]
    assert energies[0]<min(energies[1:])
    return energies[0]-omega


def dimer_pulse(omega):
    J,h,t=1.,.0025,.73
    n=8
    h0=dimer_hamiltonian(n,omega,J,0.)
    energies,states=np.linalg.eigh(dimer_hamiltonian(n,omega,J,h))
    initial=np.eye(n*n)[0]
    final=states@(np.exp(-1j*energies*t)*(states.T@initial))
    work=float(np.vdot(final,h0@final).real-omega)
    D=2*omega+2*J
    linear=4*omega**2*h*h*math.sin(D*t/2)**2/D
    assert abs(work/linear-1)<5.e-5
    return {"J":J,"each_side_log_shift":h,"duration":t,"exact_two_site_work":work,
            "weak_pulse_two_site_work":linear,"cutoff":n}


def static_kernel(omega,J,lap):
    return omega*J*lap/(2*(2*omega+J*lap))


def nonlinear_clock(Z,W,depth):
    # Vacuum spherical solution F(N)=-depth; depth=A/r is calibrated from the same far field.
    nodes,weights=np.polynomial.legendre.leggauss(40)
    left,right=.5,1.
    for _ in range(50):
        N=(left+right)/2
        u=(1+N)/2+(1-N)*nodes/2
        distance=(1-N)*np.sum(weights*np.sqrt((Z+W/u**2)/(Z+W)))/2
        if distance>depth:
            left=N
        else:
            right=N
    return (left+right)/2


def fixed_number(cfg,n):
    omega,J=cfg["oscillator_frequency"],cfg["probe_J"]
    total=2*n
    k=np.arange(total+1)
    logp=np.array([math.lgamma(total+1)-math.lgamma(int(i+1))-math.lgamma(int(total-i+1)) for i in k])
    p=np.exp(logp-np.max(logp))
    p/=p.sum()
    # Freeze the extra impedance actuator below half nominal occupancy, not the original pump Rabi clock.
    u=.5*np.log(np.maximum(k,n/2)/n)
    cost_swap=J*np.sum(p*(1-1/np.cosh((u-u[::-1])/2)))
    bare_trial=omega*(np.sum(p*np.cosh(u))-1)
    # The two conditional vacua on a hop k -> k+1 each carry their own overlap amplitude.
    overlap=1/np.sqrt(np.cosh(np.diff(u)/2)*np.cosh(np.diff(u[::-1])/2))
    matrix=np.sqrt((k[:-1]+1)*(total-k[:-1]))
    weights=2*cfg["pump_transfer_Jn0"]/n*np.sqrt(p[1:]*p[:-1])*matrix
    hop_cost=np.sum(weights*(1-overlap))
    assert abs(np.sum(weights)-2*cfg["pump_transfer_Jn0"])<1.e-10
    return {"mean_per_site":n,"unconditional_oscillator_trial_excess":bare_trial,
            "conditional_ground_states_swap_cost":cost_swap,"pump_hopping_overlap_cost":hop_cost,
            "probability_one_site_below_actuator_floor":np.sum(p[k<n/2])}


def calculate(cfg):
    omega=cfg["oscillator_frequency"]
    copies=cfg["number_of_extra_modes_per_site"]
    Z=4*json.loads((HERE/cfg["pump_constants"]).read_text(encoding="utf8"))["total_massless_gradient"]
    platforms=[]
    for J in cfg["edge_exchanges"]:
        W=copies*J/4
        ratio=W/(Z+W)
        beta=(1+ratio)/2
        levels=[]
        for h in cfg["dimer_log_rate_contrasts_each_side"]:
            vals=[dimer_ground(n,omega,J,h) for n in cfg["dimer_cutoffs"]]
            bound=min(J*(1-1/math.cosh(h)),omega*(math.cosh(h)-1))
            assert 0<vals[-1]<=bound+3.e-10 and abs(vals[0]-vals[-1])<2.e-5
            levels.append({"each_side_log_shift":h,"actual_costs_by_cutoff":vals,
                           "two_trial_upper_bound":bound,"matched_local_basis_swap_cost":0.})
        small=.0015
        sec=dimer_ground(cfg["dimer_cutoffs"][0],omega,J,small)/small**2
        exact=static_kernel(omega,J,2)
        assert abs(sec-exact)<3.e-6
        N=nonlinear_clock(Z,W,.02)
        platforms.append({"J":J,"W":W,"beta_static":beta,"fixed_source_A_over_original":Z/(Z+W),
            "bending_coefficient_over_pi":5-ratio,"N_at_A_over_r_point02":N,
            "dimer_K":exact,"dimer_K_from_spectrum":sec,"dimer_windows":levels})
    # Measurable finite pulse, calibrated to the first mode then applied unchanged to another.
    J=cfg["probe_J"]
    pulses=[]
    for length in cfg["probe_wavelengths"]:
        lap=4*math.sin(math.pi/length)**2
        D=2*omega+J*lap
        if not pulses:
            duration=math.pi/D
        amplitude=cfg["weak_log_amplitude"]
        occupation=omega**2*amplitude**2*math.sin(D*duration/2)**2/D**2
        probe_frequency=1.5*omega
        in_phase=omega/2-omega**2*D/(D*D-probe_frequency**2)
        pulses.append({"length":length,"laplacian":lap,"one_quantum_line":omega+J*lap,
            "two_quanta_on_one_site_line":D,"K_log":static_kernel(omega,J,lap),
            "in_phase_zero_frequency":math.sqrt(D*J*lap),"drive_frequency":probe_frequency,
            "in_phase_kernel_at_drive":in_phase,
            "K_over_leading":2*omega/D,"common_rectangular_duration":duration,
            "excited_marker_density_linear_probability":occupation,"absorbed_work_per_site":D*occupation})
    budgets=[]
    error=cfg["maximum_static_dispersion_error"]
    for tol in cfg["beta_tolerances"]:
        J=4*Z*(1/(2*tol)-1)/copies
        largest_lap=2*omega*error/(J*(1-error))
        length=math.ceil(math.pi/math.asin(math.sqrt(largest_lap)/2))
        achieved=static_kernel(omega,J,4*math.sin(math.pi/length)**2)/(J*math.sin(math.pi/length)**2)
        assert achieved>=1-error
        jlap=4*J*math.sin(math.pi/length)**2
        temporal_cut=(2*omega+jlap)*math.sqrt(error*jlap/(2*omega+error*jlap))
        budgets.append({"allowed_beta_deficit":tol,"min_J_per_copy":J,"min_wavelength_for_static_precision":length,
                        "max_frequency_for_separate_temporal_precision":temporal_cut,
                        "source_multiplier_to_restore_baseline_A":1/(2*tol)})
    N=cfg["local_clock_ratio"]
    r=math.log(N)/2
    P0=1/math.cosh(r)
    return {"old_Z":Z,"platforms":platforms,"pulse_holdout":pulses,"dimer_pulse":dimer_pulse(omega),"budgets":budgets,
            "local_reference":{"original_clock_ratio":N,"added_clock_ratio":1.,
                "new_vacuum_X2":1/(2*N),"new_vacuum_P2":N/2,"uniform_quench_P0":P0,
                "uniform_quench_P2":P0*math.tanh(r)**2/2,
                "uniform_quench_mean_absorbed_energy":omega*math.sinh(r)**2},
            "fixed_number_two_site_trials":[fixed_number(cfg,n) for n in cfg["finite_pump_half_counts"]]}


def matches(a,b):
    if isinstance(a,dict):
        return a.keys()==b.keys() and all(matches(a[k],b[k]) for k in a)
    if isinstance(a,list):
        return len(a)==len(b) and all(matches(u,v) for u,v in zip(a,b))
    return math.isclose(a,b,rel_tol=1e-7,abs_tol=2e-8)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--check",action="store_true")
    cfg=json.loads((HERE/"inputs.json").read_text(encoding="utf8"))
    result=calculate(cfg)
    target=HERE/"results.json"
    if p.parse_args().check:
        assert matches(result,json.loads(target.read_text(encoding="utf8")))
        print("3458 oscillator swap, dimer spectra, nonlinear stiffness and source budget verified")
    else:
        target.write_text(json.dumps(result,indent=2)+"\n",encoding="utf8")
