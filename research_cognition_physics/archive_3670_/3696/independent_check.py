"""Thermal Fock-sector trace and incomplete-swap test for the original pair."""
import argparse
import json
import math
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def modulus_probabilities(x, size):
    # One geometric oscillator reduced modulo size; convolve three such registers.
    p=np.array([(1-x)*x**j/(1-x**size) for j in range(size)])
    probs=np.array([math.fsum(p[a]*p[b]*p[(k-a-b)%size]
                            for a in range(size) for b in range(size)) for k in range(size)])
    assert abs(probs.sum()-1)<2e-15
    return probs


def bell_sector(j,angle):
    # Remaining j photons in the discarded mode are necessary to recover the Bell state.
    c=math.cos(angle)
    s=math.sin(angle)
    first=c**j
    second=c**(j+1)-(j*s*s*c**(j-1) if j else 0.)
    # The difference-mode Hamiltonian adds an uncompensated relative phase -angle.
    return (first*first+second*second+2*c*first*second)/4


def test_gate_fock(angle):
    for j in range(7):
        amplitudes=[]
        for signal in (0,1):
            total=j+signal
            # Residual small-angle passive rotation around the ideal SWAP.
            # Index labels occupation of the arrived logical rail.
            h=np.zeros((total+1,total+1))
            for i in range(total):
                h[i,i+1]=h[i+1,i]=math.sqrt((i+1)*(total-i))
            eigen,basis=np.linalg.eigh(h)
            amp=sum(basis[signal,:]**2*np.exp(-1j*angle*(eigen+total)))
            amplitudes.append(amp)
        value=abs(sum(amplitudes)/2)**2
        assert abs(value-bell_sector(j,angle))<4e-15


def calculate():
    cfg=read(HERE/"inputs.json")
    dev=read(HERE/cfg["thermal_device"])
    route=read(HERE/cfg["transfer_device"])
    f=dev["f0_Hz"]*math.sqrt(8*(1+4*dev["lambda"]))
    gate=1/(4*route["swap_rate_Hz"])
    lifetime=route["common_population_lifetime_s"]
    survive=math.exp(-gate/lifetime)
    dur=route["force_gate_after_swap_s"]/lifetime
    mu=survive*(-math.expm1(-dur))/dur
    second=survive*2*(-math.expm1(-dur)-dur*math.exp(-dur))/(dur*dur)
    # Reconstruct single-quantum force from the mode frequency derivative.
    # f^2 = 8 f0^2 [1+4 lambda (1+x g(4))^2] with x=X/ell.
    unit_force=-dev["Planck_Js"]*f*(4*dev["lambda"])/(1+4*dev["lambda"])/dev["length_unit_m"]
    averaged_forces=[unit_force*(alpha+3*beta)*mu*1e18 for alpha,beta in dev["candidate_alpha_beta"]]
    bell0=survive*(1+route["relative_phase_visibility"])/2
    angle=0.01  # explicitly additional, non-fitted sensitivity case in radians
    test_gate_fock(angle)
    out=[]
    for T in dev["temperatures_K"]:
        x=math.exp(-dev["Planck_Js"]*f/(dev["Boltzmann_J_per_K"]*T))
        p0=(1-x)**3
        table=[]
        for M in (2,4,cfg["total_number_modulus"],16):
            accept=float(modulus_probabilities(x,M)[0])
            # Compute contamination by summing Fock tails (avoid subtracting nearly equal numbers).
            nonzero=math.fsum(math.comb(j*M+2,2)*x**(j*M)
                              for j in range(1,100))*p0
            assert abs(accept-(p0+nonzero))<2e-15
            table.append([M,accept,nonzero/accept])
        bell=math.fsum((1-x)*x**j*bell_sector(j,angle) for j in range(160))
        assert x**160<1e-90
        mean=x/(1-x)
        # Number-conserving weak force after equally damped transport.
        blank_variance=mean*second+mean**2*mu**2
        # Uniform trace distance for any reference on a qubit input; no loss yet.
        distance=abs(angle)*(math.sqrt(3*mean+1)+.5)
        assert 1-bell<distance
        out.append({"T_K":T,"modulus_acceptance_and_false_fraction":table,
                    "hot_B_relative_to_purged_blank_bias_aN":[F*mean for F in averaged_forces],
                    "port_number_blank_window_rms":math.sqrt(blank_variance),
                    "port_number_injected_window_rms":math.sqrt(blank_variance+second-mu**2),
                    "one_centiradian_Bell_fidelity_before_losses":bell,
                    "one_centiradian_uniform_single_rail_trace_distance_bound":distance,
                    "post_loss_and_dephasing_Bell_fidelity_lower_bound":bell0-distance})
    return {"ideal_swap_survival":survive,"ideal_swap_final_Bell_fidelity":bell0,
            "matched_blank_differential_force_aN":averaged_forces,
            "sensitivity_angle_rad":angle,"thermal_ports":out}


def verify(a,b):
    if isinstance(a,dict):
        assert a.keys()==b.keys()
        for key in a:
            verify(a[key],b[key])
    elif isinstance(a,list) and a and isinstance(a[0],dict):
        assert len(a)==len(b)
        for x,y in zip(a,b):
            verify(x,y)
    else:
        np.testing.assert_allclose(a,b,rtol=3e-12,atol=0.)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    out=calculate()
    if parser.parse_args().check:
        verify(out,read(HERE/"independent_results.json"))
        print("3696 thermal Fock sectors, residual swap and unchanged-reference tests passed")
    else:
        print(json.dumps(out,indent=2))
