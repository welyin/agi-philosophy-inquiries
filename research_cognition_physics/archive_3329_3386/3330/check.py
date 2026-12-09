"""Two distinguishable carriers exchange their actual successor memories on contact."""
import argparse
import cmath
import importlib.util
import itertools
import json
import math
import sys
from pathlib import Path

import numpy as np

HERE=Path(__file__).resolve().parent
sys.dont_write_bytecode=True


def ordinates(left,right,n):
    x,w=np.polynomial.legendre.leggauss(n)
    return left+(right-left)*(x+1)/2, w*((right-left)/2)


def amplitudes(k,mu,g):
    c=2*mu*g
    return k/(k+1j*c), -1j*c/(k+1j*c)


def shape(k,lo,hi):
    return np.sqrt(8/(3*(hi-lo)))*np.sin(np.pi*(k-lo)/(hi-lo))**2


def finite_width(k,mu,g,width):
    wave=np.sqrt(k*k-4*mu*g/width+0j)
    sinc=width*np.sinc(wave*width/np.pi)
    den=np.cos(wave*width)-1j*(k*k+wave*wave)*sinc/(2*k)
    tr=np.exp(-1j*k*width)/den
    ref=-1j*(k*k-wave*wave)*sinc*tr/(2*k)
    return tr,ref


def orbit_branches(cfg):
    spec=importlib.util.spec_from_file_location("prior_chain3329",HERE/cfg["previous_chain"])
    chain=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(chain)
    n,b=cfg["open_lengths"]
    state=chain.initial_state(n,b)
    pairs=list(itertools.combinations(range(2,len(state)),2))
    branches=[]
    for emitter,length in enumerate((n,b)):
        for k in cfg["ring_lengths"]:
            final=(n-k,b) if emitter==0 else (n,b-k)
            goal=("split",*final,(k,))
            hits=sum(chain.sector(chain.move(state,p))==goal for p in pairs)
            assert hits==length-k
            branches.append({"emitter":("A","B")[emitter],"emitted_k":k,
                             "coarse_given_T":hits/len(pairs),
                             "coherent_given_T":k*(hits/len(pairs))**2})
    return branches


def packet(cfg,mu,g,branches,order):
    lo,hi=cfg["wavepacket_k_limits"]
    k,w=ordinates(lo,hi,order)
    a=shape(k,lo,hi)
    assert abs(w@a**2-1)<2e-13
    _,ref=amplitudes(k,mu,g)
    R=abs(ref)**2
    angular_R=float(w@(a*a*R)/2)
    impulse=float(w@(k*a*a*R))
    # Norm of phi_sc per positive asymptotic port and momentum-weighted impulse.
    momentum=float(w@(a*a*k))
    binned=[]
    x,v=ordinates(*cfg["window_abs_relative_x"],max(32,order//2))
    for tau in cfg["detection_times"]:
        incoming=w*a*np.exp(1j*k*cfg["incoming_center_offset"]-1j*k*k*tau/(2*mu))/math.sqrt(2*math.pi)
        positive=np.exp(1j*np.outer(x,k))
        free_p=positive@incoming
        free_m=positive.conjugate()@incoming
        sc=positive@(ref*incoming)
        # Components along the input |i> and rewired T|i> are orthonormal.
        rewired=float(v@(abs(sc)**2)/4)
        plus=rewired+float(v@(abs(free_p+sc/2)**2))
        minus=rewired+float(v@(abs(free_m+sc/2)**2))
        assert max(plus,minus)<1 and 0<rewired<min(plus,minus)
        binned.append({"time":tau,"all_in_positive":plus,"all_in_negative":minus,
                       "rewired_in_each_window":rewired,
                       "A_one_ring_coarse_each":rewired*branches[0]["coarse_given_T"],
                       "A_one_ring_coherent_each":rewired*branches[0]["coherent_given_T"]})
    return {"asymptotic_reflection":angular_R,"asymptotic_rewiring":angular_R,
            "mean_incoming_p":momentum,"signed_impulse_on_incoming_plus_carrier":-impulse,
            "signed_impulse_on_partner":impulse,"finite_windows":binned}


def circle_energy(mu,g,L):
    c=2*mu*g
    lo,hi=0.,math.pi/L
    for _ in range(65):
        k=(lo+hi)/2
        if k*math.tan(k*L/2)<c:
            lo=k
        else:
            hi=k
    k=(lo+hi)/2
    u=k*L/2
    E=k*k/(2*mu)
    v=2*g*math.cos(u)**2/(L/2+math.sin(2*u)/(2*k))
    p=k**3/(2*mu*(u+math.sin(u)*math.cos(u)))
    assert abs(p-(2*E-v)/L)<4e-15
    return {"L":L,"k":k,"energy":E,"potential_energy":v,"kinetic_energy":E-v,
            "outward_force":p}


def run(cfg):
    branches=orbit_branches(cfg)
    k0=cfg["calibration_k"]
    masses=cfg["moving_masses"]
    mu0=math.prod(masses[0])/sum(masses[0])
    g=-k0*math.tan(cfg["calibration_even_space_odd_memory_phase"]/2)/(2*mu0)
    records=[]
    for pair in masses:
        mu=math.prod(pair)/sum(pair)
        tr,r=amplitudes(k0,mu,g)
        assert abs(abs(tr)**2+abs(r)**2-1)<1e-14
        assert abs(tr-1-r)<1e-14
        p_ref=abs(r)**2/2
        s=tr+r
        spaces=[]
        for L in cfg["ring_circumferences"]:
            row=circle_energy(mu,g,L)
            step=1e-4*L
            fd=(circle_energy(mu,g,L-step)["energy"]-circle_energy(mu,g,L+step)["energy"])/(2*step)
            assert abs(fd/row["outward_force"]-1)<3e-8
            row["energy_difference_force"]=fd
            spaces.append(row)
        sample=packet(cfg,mu,g,branches,104)
        fine=packet(cfg,mu,g,branches,160)
        err=max(abs(a[key]-b[key]) for a,b in zip(sample["finite_windows"],fine["finite_windows"])
                for key in ("all_in_positive","all_in_negative","rewired_in_each_window"))
        assert err<3e-12
        barrier=[]
        km=np.linspace(*cfg["wavepacket_k_limits"],201)
        delta_t,delta_r=amplitudes(km,mu,g)
        for width in cfg["barrier_widths"]:
            tfin,rfin=finite_width(km,mu,g,width)
            assert np.max(abs(abs(tfin)**2+abs(rfin)**2-1))<3e-13
            barrier.append({"width":width,
                            "max_complex_t_error_on_201_k":float(np.max(abs(tfin-delta_t))),
                            "max_complex_r_error_on_201_k":float(np.max(abs(rfin-delta_r))),
                            "max_odd_space_phase_deviation_on_201_k":float(np.max(abs(tfin-rfin-1)))})
        assert all(a["max_complex_r_error_on_201_k"]>b["max_complex_r_error_on_201_k"]
                   for a,b in zip(barrier,barrier[1:]))
        records.append({"masses":pair,"reduced_mass":mu,"plane_k":k0,
                        "odd_memory_even_space_eigenvalue":[s.real,s.imag],
                        "plane_reflection_and_plane_rewiring_each":p_ref,
                        "plane_joint_reflected_rewired":p_ref/2,
                        "plane_partner_impulse":2*k0*p_ref,"finite_packet":fine,
                        "window_quadrature_max_change":err,"circle_pressure":spaces,
                        "finite_width_control":barrier})
    pA1,pA2,pB1,pB2=branches
    def ratio(key):
        return (pB2[key]/pA2[key])/(pB1[key]/pA1[key])
    assert abs(ratio("coherent_given_T")-1.44)<1e-12
    assert abs(ratio("coarse_given_T")-1.2)<1e-12
    return {"g_calibrated":g,"branches":branches,"coarse_length_rate_double_ratio":ratio("coarse_given_T"),
            "coherent_orbit_rate_double_ratio":ratio("coherent_given_T"),"samples":records}


def same(a,b):
    if isinstance(a,dict):
        return a.keys()==b.keys() and all(same(v,b[k]) for k,v in a.items())
    if isinstance(a,list):
        return len(a)==len(b) and all(same(x,y) for x,y in zip(a,b))
    if isinstance(a,float):
        return math.isclose(a,b,rel_tol=8e-8,abs_tol=3e-13)
    return a==b


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check",action="store_true")
    data=run(json.loads((HERE/"inputs.json").read_bytes()))
    output=HERE/"results.json"
    if parser.parse_args().check:
        assert same(data,json.loads(output.read_bytes()))
        print("3330 contact scattering, link memory, recoil, wavepacket windows and force passed")
    else:
        output.write_text(json.dumps(data,indent=2,allow_nan=False)+"\n",encoding="utf-8")
