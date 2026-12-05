"""Finite-clock dark passage bound, exact endpoint check and finite-mode stress tests."""
import argparse
import json
import math
from pathlib import Path

import numpy as np
from numpy.polynomial.hermite import hermgauss, hermval


HERE = Path(__file__).resolve().parent
HBAR = 6.582119569e-25
QUARTER = math.pi/2


def read(path):
    return json.loads(path.read_bytes())


def overlap(size,d):
    x,w = hermgauss(size+3)
    polynomials = []
    for shift in (d/math.sqrt(2), -d/math.sqrt(2)):
        polynomials.append(np.array([hermval(x+shift, np.eye(size)[n])/math.sqrt(2**n*math.factorial(n))
                                      for n in range(size)]))
    return (math.exp(-d*d/2)*(polynomials[0]*w)) @ polynomials[1].T/math.sqrt(math.pi)


def propagator_on_input(matrix,duration):
    init = np.zeros(len(matrix)); init[0] = 1
    vals,vecs = np.linalg.eig(matrix)
    return vecs @ (np.exp(-1j*duration*vals)*np.linalg.solve(vecs,init))


def dark_protocol(t,delta,width,size=1,gap=0):
    # Work in units h=1 and the rotating (D,B,S) basis. At the end D=-C.
    n=gap*np.diag(np.arange(size))
    eye=np.eye(size)
    zero=np.zeros_like(n)
    g=math.exp(.5)*overlap(size,1)
    spin=QUARTER/t
    ham=np.block([[n,-1j*spin*eye,zero],[1j*spin*eye,n,g],
                  [zero,g.T,n+(delta-.5j*width)*eye]])
    state=propagator_on_input(ham,t)
    return {"received_elastic":abs(state[0])**2,
            "received_any_binding":np.linalg.norm(state[:size])**2,
            "absorption":1-np.linalg.norm(state)**2,
            "unexpected_intermediate":np.linalg.norm(state[2*size:])**2}


def resource_row(n,eps,coherent,ell,g,h):
    k=(2+QUARTER)*h*ell+QUARTER*g/h
    q=1+math.ceil(k*(16*n*n/eps**2 if coherent else 4*n/eps))
    j=q**4
    nu=h/q
    time=QUARTER/nu
    error=k/q
    total=n*(math.sqrt(error**2+2*error) if coherent else 2*error)
    assert total<=eps/2
    return {"single_slot_passes":n, "target_total_error":eps,
            "radiation_kept_coherent":coherent, "q":q,"K":k,"seconds_per_pass":time*HBAR,
            "sequential_seconds_for_n_passes":time*HBAR*n, "spin_J_each":j,
            "clock_pair_mean_free_energy_GeV":2*QUARTER*j/time,
            "clock_pair_max_free_energy_GeV":4*QUARTER*j/time,
            "single_nojump_vector_bound":error, "n_pass_channel_bound":total}


def calculate():
    cfg=read(HERE/"inputs.json")
    atom=read(HERE/cfg["specimen"])[cfg["threshold_branch"]]
    vib=read(HERE/cfg["binding"])
    y=cfg["fundamental_portal_y"]
    g=y*vib["bare_color_singlet_port_form_factor_GeV"]
    h=g*math.exp(-vib["dimensionless_relative_displacement"]**2/2)
    gap=vib["binding_gap_GeV"]
    width=y**2*atom["Mc_GeV"]/(16*math.pi)*cfg["absorbing_width_in_units_of_y2Mc_over_16pi"]
    delta=2*math.sqrt(2)*49/math.sqrt(99)*h
    inverse=(abs(delta-.5j*width)/h+1)/h
    correction=inverse*g*g/(gap-g)
    ell=(1+g/(gap-g))*inverse/(1-correction)
    assert correction<1.e-16
    old_t=atom["gate_s"]/HBAR
    old=dark_protocol(old_t*h,delta/h,width/h)
    # At this short test duration a separate off-band intertwiner certifies
    # the small departure from the finite elastic 3x3 dynamics.
    v=abs(delta)+width/2+g+QUARTER/old_t
    old_error=2*v/gap*(1+old_t*v)
    assert old["received_elastic"]<.70 and old_error<1.e-12
    fixed_time_floor=(width/(g*g*old_t))/(1+width/(g*g*old_t))
    stress={}
    for t in (22.103063540272,120.,300.):
        a=dark_protocol(t,delta/h,cfg["stress_width_over_elastic_coupling"],9,
                        cfg["stress_gap_over_elastic_coupling"])
        b=dark_protocol(t,delta/h,cfg["stress_width_over_elastic_coupling"],14,
                        cfg["stress_gap_over_elastic_coupling"])
        assert max(abs(a[k]-b[k]) for k in a)<2.e-6
        stress[str(t)]=b
    witnesses=[resource_row(n,eps,mode,ell,g,h) for n,eps in cfg["certificates"] for mode in (False,True)]
    base=witnesses[0]["seconds_per_pass"]
    return {"Mc_GeV":atom["Mc_GeV"],"elastic_h_GeV":h,"bare_G_GeV":g,"detuning_GeV":delta,
            "positive_S_width_GeV":width,"registered_S_lifetime_s":HBAR/width,
            "feshbach_correction":correction,"bright_inverse_on_B0_bound_GeV_inverse":ell,
            "finite_time_floor_at_old_deadline":fixed_time_floor,
            "classical_sweep_in_old_window":old,"old_gate_absolute_probability_band_error":2*old_error,
            "old_gate_s":old_t*HBAR,"resources":witnesses,
            "uncorrected_logical_dephasing_error_at_first_pass":-math.expm1(-2*cfg["uncorrected_word_dephasing_per_second_example"]*base)/2,
            "dimensionless_stress":stress}


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--check",action="store_true")
    d=calculate()
    path=HERE/"results.json"
    if p.parse_args().check or path.exists():
        stored=read(path)
        def agree(a,b,keys=()):
            if isinstance(a,dict):
                return set(a)==set(b) and all(agree(a[k],b[k],keys+(k,)) for k in a)
            if isinstance(a,list):
                return len(a)==len(b) and all(agree(x,y,keys) for x,y in zip(a,b))
            if isinstance(a,float):
                # Only probabilities from eigenvectors and cancellation in
                # 1-||state||² need a unit-scale absolute floor.
                atol=2.e-12 if "dimensionless_stress" in keys or "absorption" in keys else 1.e-90
                return math.isclose(a,b,rel_tol=5.e-11,abs_tol=atol)
            return a==b
        assert agree(d,stored)
    else:
        with path.open("x",encoding="utf-8") as out:
            json.dump(d,out,indent=2,allow_nan=False)
            out.write("\n")
    print("2846: dark passage, autonomous controls, loss and resource quantifiers checked")
