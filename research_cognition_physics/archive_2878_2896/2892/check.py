"""Odd-momentum source, finite-box pair kinematics, exact coupling remainder and record."""
import argparse
import json
import math
from pathlib import Path

import numpy as np


HERE=Path(__file__).resolve().parent


def read(file):
    return json.loads((HERE/file).read_text(encoding="utf8"))


def source(w, ly, strength, cutoff):
    norm = (151/315)*ly/w
    def mean(n):
        if n%2==0:
            return 0.0
        p = np.sinc(n*w/ly)**8/norm
        return strength**2*p/(4*math.hypot(1, 2*math.pi*n/ly))
    total = 2*math.fsum(mean(n) for n in range(1,cutoff+1,2))
    tail = (strength**2/4)*2*(ly/(math.pi*w))**8/(7*norm*cutoff**7)
    return mean,total,tail


def kinematics(n,j,z,q,rz,mu):
    energy = math.hypot(1,n*q)
    e1 = math.hypot(j*q,z*rz,mu)
    e2 = math.hypot((n-j)*q,z*rz,mu)
    ef = e1+e2
    # Evaluate E1E2-p1.p2 without subtracting large longitudinal terms.
    p1p2 = j*(n-j)*q*q
    product = e1*e2
    if p1p2 > 0:
        mt2 = (z*rz)**2+mu**2
        longitudinal_difference = mt2*(mt2+(j*q)**2+((n-j)*q)**2)/(product+p1p2)
    else:
        longitudinal_difference = product-p1p2
    s = 2*mu**2+2*(longitudinal_difference+(z*rz)**2)
    mismatch = (s-1)/(ef+energy)
    return energy,e1,e2,s,mismatch


def calculate():
    cfg=read("inputs.json")
    old,original=read(cfg["higgs"]),read(cfg["single_field"])
    write=read(cfg["field_write"])
    lx,ly=read(cfg["torus"])["rectangles_in_inverse_higgs_mass"]["narrow"]
    lz=read(cfg["normal"])["normal_length_in_inverse_mass"]
    assert ly/2==original["arm_separation"] and write["width"]==2
    vol=lx*ly*lz
    mH=old["higgs_mass_GeV"]
    vev=read(cfg["higgs_response"])["vev_from_same_weak_scale_GeV"]
    r=read(cfg["neutral"])["minimum_worst_majorana_fraction"]
    masses=np.array(read(cfg["masses"])["light_neutral_masses_eV"])*1e-9
    q,rz=2*math.pi/ly,2*math.pi/lz
    time=cfg["duration"]
    amp,total,tail=source(write["width"],ly,write["early_strength"],cfg["one_particle_series_positive_cut"])
    cut=cfg["cut_daughter_momentum_over_higgs_mass"]
    count=math.prod(2*math.floor(cut*length/(2*math.pi))+1 for length in (lx,ly,lz))
    out=[]
    for cs in cfg["registered_channels"]:
        n,j,z=cs["n"],cs["j"],cs["z"]
        energy,e1,e2,s,det=kinematics(n,j,z,q,rz,masses[-1]/mH)
        assert max(e1,e2)<cut
        selected = amp(n)*math.exp(-total-tail-1e-14)
        assert selected>0 and n%2==1
        row=dict(n=n,j=j,z=z,initial_E_over_mH=energy,daughter_energies_over_mH=[e1,e2],
                 signed_mismatch_GeV=mH*det,
                 invariant_pair_mass_shift_GeV=mH*(s-1)/(math.sqrt(s)+1),
                 rectangular_window_sinc_squared=np.sinc(time*det/(2*math.pi))**2,
                 expected_mode_number=amp(n),one_higgs_all_start_weight_lower=selected)
        for action in ("A","B"):
            factor = (1+r*r) if action=="A" else (1+3*r*r)
            frob_sq = 2*factor*np.sum((masses/vev)**2)
            norm_bound=math.sqrt(count*frob_sq/(energy*vol))
            u=time*norm_bound
            odd_error=u**3*math.cosh(u)/6
            p1_terms=[]
            for mass in masses:
                mu=mass/mH
                _,e,f,ss,dd=kinematics(n,j,z,q,rz,mu)
                y2=(mass/vev)**2
                scalar=2*(1+r*r)*y2 if action=="A" else 2*(1+r*r)**2*y2
                pseudo=0 if action=="A" else 2*r*r*(1-r*r)*y2
                summed=2*(scalar*(ss-4*mu**2)+pseudo*ss)
                p1_terms.append(time**2*np.sinc(time*dd/(2*math.pi))**2*summed/(8*energy*e*f*vol))
            first=sum(p1_terms)
            # Relative arithmetic buffer well exceeds variation between the runtimes.
            lo=max(0,math.sqrt(first)*(1-1e-10)-odd_error)**2
            hi=(math.sqrt(first)*(1+1e-10)+odd_error)**2
            row[action]=dict(norm_over_mH_upper=norm_bound,amplitude_remainder_upper=odd_error,
                       conditional_first_order=first,conditional_exact_probability=[lo,hi],
                       all_start_exact_probability=[selected*lo, amp(n)*math.exp(-total+1e-14)*hi],
                       all_start_same_X_minus_and_pair_lower=selected*lo,
                       accepted_real_pair_X_minus_lower_at_efficiency=cfg["qualified_pair_collection_efficiency_lower"]*selected*lo)
        assert row["B"]["all_start_exact_probability"][0] > row["A"]["all_start_exact_probability"][1]
        row["maximum_mean_on_off_work_magnitude_in_one_H_source_sector_GeV"] = (
            2*mH*max(row[action]["norm_over_mH_upper"] for action in ("A","B")))
        row["sufficient_independent_starts_for_99_percent_one_true_A_ticket"] = math.ceil(
            -(1+1e-12)*math.log(0.01)/row["A"]["accepted_real_pair_X_minus_lower_at_efficiency"])
        out.append(row)
    # Exhaust the relevant possible transverse and longitudinal lattice points for n=1.
    search=[]
    for y in range(-32,34):
        for kz in (0,1):
            _,_,_,ss,dd=kinematics(1,y,kz,q,rz,masses[-1]/mH)
            search.append((abs(dd)*mH,y,kz,ss))
    nearest=min(search)
    assert nearest[2]==1 and nearest[1] in (-6,7)
    assert abs(nearest[0]-abs(out[0]["signed_mismatch_GeV"])) < 1e-10
    return dict(total_mean_higgs_number=total,omitted_mean_number_bound=tail,
                exactly_one_higgs_probability=total*math.exp(-total),
                one_early_X_minus_probability=(1-math.exp(-2*total))/2,
                one_early_Y_plus_probability=0.5,
                common_work_GeV=mH*write["early_strength"]**2/8,
                max_initial_wave_number_fair_comparison_old_grid=256,
                pair_momentum_count_bound=count,reference_invariant_halfwidth_GeV=cfg["reference_full_invariant_width_GeV"]/2,
                n1_minimum_absolute_energy_mismatch_GeV=nearest[0],rows=out)


def verify(x,y):
    if isinstance(x,dict):
        assert x.keys()==y.keys()
        for k in x: verify(x[k],y[k])
    elif isinstance(x,list) and x and isinstance(x[0],dict):
        assert len(x)==len(y)
        for a,b in zip(x,y): verify(a,b)
    else:
        assert np.allclose(x,y,rtol=5e-11,atol=2e-75)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--check",action="store_true")
    res=calculate()
    if p.parse_args().check:
        verify(res,read("results.json"))
    else:
        (HERE/"results.json").write_text(json.dumps(res,indent=2)+"\n",encoding="utf8")
    print("2892 finite volume source, odd sector and neutral-pair transition passed")
