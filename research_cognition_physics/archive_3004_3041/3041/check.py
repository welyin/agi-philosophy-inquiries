"""Tagged recoil on a freely translating three-body harmonic material. SI inputs."""
import argparse
import json
import math
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent


def normal_modes(masses, mg_frequency):
    mg, ca, holder = masses
    total = sum(masses)
    jacobi = np.array([
        [math.sqrt(ca/(mg+ca)), -math.sqrt(mg/(mg+ca)), 0],
        [math.sqrt(mg*holder/((mg+ca)*total)), math.sqrt(ca*holder/((mg+ca)*total)),
         -math.sqrt((mg+ca)/total)]])
    # Trap and material couplings in particle coordinates; the uniform translation is exact.
    incidence = np.array([[1.,0.,-1.], [0.,1.,-1.], [1.,-1.,0.]])
    springs = mg*(2*np.pi*mg_frequency)**2*(incidence.T@incidence)
    dynamic = springs/np.sqrt(np.outer(masses,masses))
    eig,vec = np.linalg.eigh(jacobi@dynamic@jacobi.T)
    norm_vec = np.vstack((np.sqrt(masses/total),vec.T@jacobi))
    assert np.max(abs(norm_vec@norm_vec.T-np.eye(3)))<1.e-12
    return np.sqrt(eig)/(2*np.pi),norm_vec


def poisson_tail(mean, cut):
    # Probability of strictly more than cut events. Summing the tail avoids cancellation.
    term = math.exp(-mean) * mean**(cut+1)/math.factorial(cut+1)
    partial = term
    for i in range(cut+2,cut+130):
        term *= mean/i
        partial += term
    next_ratio = mean/(cut+130)
    return partial + term*next_ratio/(1-next_ratio)


def skellam(rate, nbar, net):
    # The series consists of nonnegative terms and converges rapidly in our parameter range.
    up,down = rate*(1+nbar),rate*nbar
    add,sub=max(net,0),max(-net,0)
    term = math.exp(-up-down)*up**add*down**sub/math.factorial(abs(net))
    value=term
    for l in range(1,60):
        term*=up*down/((add+l)*(sub+l))
        value+=term
    return value


def species_spectrum(c,old,isotope,wavevector,source):
    unit=c["mass_unit_kg"]
    mg=(old["mg_neutral_u"]-old["electron_u"])*unit
    ca=(old["calcium_neutral_u"][isotope]-old["electron_u"])*unit
    mass=np.array([mg,ca,c["platform_kg"]])
    h,kB=c["h_J_s"],c["kB_J_K"]
    lam=old["laser_wavelength_nm"]*1.e-9
    q_cycles=wavevector/lam
    p=h*q_cycles
    fraction = 0 if source=="tagged" else 2*mg/(mg+ca)
    shares=np.array([fraction,1-fraction,0.])
    bare=p*p/(2*ca*h)
    mg_freq=(old["mg_single_MHz_2015"][0]*1.e6)
    modes,vec=normal_modes(mass,mg_freq)
    energies=(vec@(shares/np.sqrt(mass)))**2*p*p/(2*h)
    center=p*p/(2*sum(mass)*h)
    assert abs(energies[0]/center-1)<1.e-10 and abs(sum(energies)/bare-1)<1.e-12
    T=c["bath_temperature_K"]
    nbar=1/np.expm1(h*modes/(kB*T))
    r=energies[1:]/modes
    rate=sum(r*(1+2*nbar))
    zero_net=np.prod([skellam(a,n,0) for a,n in zip(r,nbar)])
    bins={"carrier":(0,0),"low_gain":(1,0),"low_loss":(-1,0),
          "high_gain":(0,1),"high_loss":(0,-1)}
    cutoff=c["internal_event_cutoff"]
    def probability(net):
        return math.prod(skellam(a,n,j) for a,n,j in zip(r,nbar,net))
    selected={name:probability(indices) for name,indices in bins.items()}
    for i,label in enumerate(("low","high")):
        assert abs(selected[label+"_loss"]/selected[label+"_gain"]-math.exp(-h*modes[i]/(kB*T)))<1.e-13
    # Finite-window certificates. All nets of path length <= cut are generated.
    freq_rel=old["mg_single_MHz_2015"][1]/old["mg_single_MHz_2015"][0]
    temp_lo,temp_hi=(T-c["temperature_halfwidth_K"],T+c["temperature_halfwidth_K"])
    qerr=c["wavevector_relative_halfwidth"]
    low_n=1/np.expm1(h*modes*(1+freq_rel)/(kB*temp_lo))
    high_n=1/np.expm1(h*modes*(1-freq_rel)/(kB*temp_hi))
    rlo=r*(1-qerr)**2/(1+freq_rel)
    rhi=r*(1+qerr)**2/(1-freq_rel)
    up_lo,up_hi=rlo*(low_n+1),rhi*(high_n+1)
    down_lo,down_hi=rlo*low_n,rhi*high_n
    rate_lo=sum(up_lo+down_lo)
    rate_hi=sum(up_hi+down_hi)
    # Each product coefficient is monotone in its four unnormalized rates.
    def weight_bound(net,lower):
        result=1.
        rcorner,ncorner=(rlo,low_n) if lower else (rhi,high_n)
        for a,n,j in zip(rcorner,ncorner,net):
            result*=skellam(a,n,j)
        return result*math.exp((rate_lo-rate_hi) if lower else (rate_hi-rate_lo))
    sigma=q_cycles*math.sqrt(kB*temp_hi/sum(mass))*(1+qerr)
    doppler_guard=8*sigma+center*(1+qerr)**2
    leakage=math.erfc(8/math.sqrt(2))+poisson_tail(rate_hi,cutoff)+1.e-15
    all_nets=[(i,j) for i in range(-cutoff,cutoff+1) for j in range(-cutoff,cutoff+1)
              if abs(i)+abs(j)<=cutoff]
    intervals={}
    min_guard=math.inf
    for name,net in bins.items():
        target=float(modes@net)
        lower=upper=0.
        for n in all_nets:
            distance=abs(modes@n-target)
            shift=abs(modes@n)*freq_rel+doppler_guard+c["frequency_axis_error_bound_Hz"]
            width=c["frequency_bins_halfwidth_Hz"]
            min_guard=min(min_guard,abs(distance-width)-shift)
            if distance+shift<=width:
                lower+=weight_bound(n,True)
            if distance-shift<=width:
                upper+=weight_bound(n,False)
        err=c["additional_probability_halfwidth_per_output_band"]
        intervals[name]=[max(0.,lower-leakage-err),min(1.,upper+leakage+err)]
    return {"isolated_target_recoil_Hz":bare,"center_of_mass_recoil_Hz":center,
            "COM_Doppler_sigma_Hz":q_cycles*math.sqrt(kB*T/sum(mass)),
            "impulse_fractions_Mg_Ca":shares[:2].tolist(),
            "internal_frequencies_Hz":modes.tolist(),"signed_internal_mean_Hz":energies[1:].tolist(),
            "signed_internal_fractions":(energies[1:]/bare).tolist(),
            "Lamb_Dicke_squared":r.tolist(),"thermal_n":nbar.tolist(),
            "coherent_elastic_weight":math.exp(-rate),"mode_preserving_weight":zero_net,
            "resolved_net_weights":selected,"observable_bin_intervals":intervals,
            "min_bin_inout_guard_Hz_for_n_le_cut":min_guard,
            "total_weight_uncontrolled_by_cut":poisson_tail(rate_hi,cutoff),
            "uncontrolled_discrete_first_abs_moment_Hz_upper":
                max(modes)*(1+freq_rel)*rate_hi*poisson_tail(rate_hi,cutoff-1)}


def calculate():
    cfg=json.loads((HERE/"inputs.json").read_text(encoding="utf-8"))
    old=json.loads((HERE/cfg["old_material"]).read_text(encoding="utf-8"))
    cases={}
    for iso in cfg["isotopes"]:
        for fac in cfg["wavevector_factors"]:
            for source in ("tagged","shared"):
                cases[f"{iso}_q{fac}_{source}"]=species_spectrum(cfg,old,iso,fac,source)
    h40=cases["40_q2_tagged"]["observable_bin_intervals"]["high_gain"]
    h48=cases["48_q2_tagged"]["observable_bin_intervals"]["high_gain"]
    shared=cases["48_q2_shared"]["observable_bin_intervals"]["high_gain"]
    assert h40[0]>h48[1] and shared[0]>h48[1]
    return {"cases":cases,"q2_high_positive_band_disjoint_gaps":{
        "40_vs_48_both_tagged":h40[0]-h48[1],
        "48_shared_vs_48_tagged":shared[0]-h48[1]}}


def compare(a,b):
    if isinstance(a,dict):
        assert a.keys()==b.keys()
        for key in a:
            compare(a[key],b[key])
    else:
        np.testing.assert_allclose(a,b,rtol=5.e-11,atol=1.e-12)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    group=p.add_mutually_exclusive_group(required=True)
    group.add_argument("--write",action="store_true")
    group.add_argument("--check",action="store_true")
    flags=p.parse_args()
    result=calculate()
    target=HERE/"results.json"
    if flags.write:
        with target.open("x",encoding="utf-8",newline="\n") as out:
            json.dump(result,out,indent=2,allow_nan=False)
            out.write("\n")
    else:
        compare(result,json.loads(target.read_text(encoding="utf-8")))
        print("3041 recoil partitions, finite thermal sidebands and source discrimination OK")
