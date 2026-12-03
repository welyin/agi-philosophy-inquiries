"""Check the same ytterbium platform's two-tone residual-displacement holdout."""
import argparse
from hashlib import sha256
import itertools
import json
import math
from pathlib import Path

import numpy as np


HERE=Path(__file__).resolve().parent


def read(name):
    return json.loads((HERE/name).read_bytes())


def val(x):
    x=round(float(x),8)
    return x if x else 0.


def envelope(y):
    return (3+4*y+y**4)/8


def overlap_floor(fidelity):
    lo,hi=0.,1.
    for _ in range(70):
        mid=(lo+hi)/2
        if envelope(mid)<fidelity:
            lo=mid
        else:
            hi=mid
    return hi


def loop(x,coeff):
    freqs=np.arange(1,len(coeff)+1)+x
    weighted=sum(coeff/freqs)
    amp=(1-np.exp(2j*math.pi*x))*weighted
    phase=2*math.pi*sum(coeff**2/freqs)-math.sin(2*math.pi*x)*weighted**2
    return amp,phase


def atom_check(mean,amp,phase):
    h=np.array([[1,1],[1,-1]])/math.sqrt(2)
    hx=np.kron(h,h)
    s=np.array([a+b for a,b in itertools.product((1,-1),repeat=2)])
    dy=s[:,None]-s[None,:]
    psi=np.exp(1j*phase*s*s)/2
    spin_x=psi[:,None]*psi.conj()[None,:]*np.exp(-(mean+.5)*dy**2*abs(amp)**2)
    rho=hx@spin_x@hx.T
    bell=np.array([1,0,0,1j])/math.sqrt(2)
    fi=np.vdot(bell,rho@bell).real
    even=(rho[0,0]+rho[3,3]).real
    y=math.exp(-2*(2*mean+1)*abs(amp)**2)
    np.testing.assert_allclose(even,(3+y**4)/4,atol=2e-14)
    np.testing.assert_allclose(fi,(3+y**4+4*y*math.cos(4*(phase-math.pi/8)))/8,atol=2e-14)
    return y,even,fi


def calculate():
    cfg=read("inputs.json")
    obs=cfg["measurement"]
    mean,dm=obs["Doppler_mean_and_printed_error"]
    s,ds=obs["hot_single_tone_Bell_fidelity_and_printed_error"]
    t,dt=obs["hot_two_tone_Bell_fidelity_and_printed_error"]
    c1=np.array([.25])
    c2=np.array([-1.,2.])/(4*math.sqrt(3))
    for x in (0.,-.2,.05,.2):
        a1,g1=loop(x,c1)
        a2,g2=loop(x,c2)
        np.testing.assert_allclose(abs(a2),abs(a1)*abs(x)/(math.sqrt(3)*abs(2+x)),atol=1e-14)
        atom_check(mean,a1,g1)
        atom_check(mean,a2,g2)
    bounds=[]
    for target in [s,t,t-dt]:
        y=overlap_floor(target)
        n=mean-dm if target==t-dt else mean
        amp=math.sqrt(-math.log(y)/(2*(2*n+1)))
        # Two members of the boundary family give the same fidelity.
        y0,p0,f0=atom_check(n,amp,math.pi/8)
        y1,p1,f1=atom_check(n,0,math.pi/8+math.acos(2*target-1)/4)
        np.testing.assert_allclose([f0,f1],[target,target],atol=1e-14)
        bounds.append({"Bell_fidelity":target,"mean_motion":n,"minimum_relative_coherence_y":val(y),
            "maximum_residual_displacement_per_unit_S":val(amp),
            "even_probability_pure_displacement":val(p0),"even_probability_pure_phase":val(p1)})
    d=cfg["detuning_range_for_restricted_countermodel"]
    Rmax=d/(math.sqrt(3)*(2-d))
    # Upper bound on |G-Gideal| for all |x|<=d.
    js=np.arange(1,3)
    coeffsum=d/(4*math.sqrt(3)*(1-d)*(2-d))
    gerr=2*math.pi*d*sum(c2**2/(js*(js-d)))+coeffsum**2
    y1min=overlap_floor(s-ds)
    y2min=y1min**(Rmax**2)
    lower=(3+y2min**4+4*y2min*math.cos(4*gerr))/8
    # Bound even allowing independent detunings or mixtures supported in [-d,d].
    amax=2*math.sin(math.pi*d)*coeffsum
    yrand=math.exp(-2*(2*(mean+dm)+1)*amax**2)
    rough=(3+yrand**4+4*yrand*math.cos(4*gerr))/8
    assert lower>rough>t+dt
    site_states=read(cfg["finite_chain"])["ladder_states_per_site"]
    q=mean/(1+mean)
    local_tail=q**site_states
    first_cut=math.ceil(math.log(.01)/math.log(q))-1
    return {"round":2326,"hot_Bell_difference_as_reported_estimates":val(t-s),
        "two_tone_exact_amplitude_ratio_at_plus_five_percent":val(.05/(math.sqrt(3)*2.05)),
        "displacement_only_vs_phase_only_compatible_examples":bounds,
        "common_fixed_symmetric_detuning_conditional_holdout":{
            "abs_fractional_detuning_max":d,"single_tone_fidelity_lower_used":val(s-ds),
            "two_tone_fidelity_floor":val(lower),"hot_two_tone_printed_central_plus_one_error":val(t+dt),
            "gap_to_that_upper_value":val(lower-t-dt),
            "floor_without_single_tone_for_bounded_detuning_mixture_and_quoted_mean_range":val(rough)},
        "two_covariate_matched_occupancy_log_slope_hot_over_cold_if_force_fixed":val((2*mean+1)/(2*obs["typical_sideband_cooled_mean"]+1)),
        "illustrative_hot_thermal_tail_over_previous_single_ladder_cutoff":val(local_tail),
        "smallest_maximum_occupation_for_one_percent_initial_tail_at_mean_53":first_cut,
        "raw_shot_counts_refitted":False,"experimental_return_to_original_motion_certified":False}


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--check",action="store_true")
    data=(json.dumps(calculate(),indent=2,allow_nan=False)+"\n").encode()
    path=HERE/"results.json"
    if cli.parse_args().check:
        if path.read_bytes()!=data:
            raise SystemExit("2326 main result mismatch")
    else:
        with path.open("xb") as out:
            out.write(data)
    print("2326",sha256(data).hexdigest()[:12])
