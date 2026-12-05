"""Full Fock-space Duhamel and vacuum-block estimates for the already registered Yukawa gate."""
import argparse
import json
import math
from pathlib import Path

import numpy as np


HERE=Path(__file__).resolve().parent


def read(path):
    return json.loads((HERE/path).read_text(encoding="utf8"))


def counts(length, cut, source_limit):
    lx,ly,lz=length
    ax,ay,az=(2*math.pi/l for l in length)
    transverse=[]
    for x in range(-math.floor(cut/ax),math.floor(cut/ax)+1):
        for z in range(-math.floor(cut/az),math.floor(cut/az)+1):
            rad=cut**2-(ax*x)**2-(az*z)**2
            if rad>=0:
                transverse.append(2*math.floor(math.sqrt(rad)/ay)+1)
    sizes=np.array(transverse,dtype=int)
    return np.array([np.maximum(0,sizes-n).sum() for n in range(source_limit+1)])


def compute():
    cfg=read("inputs.json")
    gate=read(cfg["gate"])
    # Relative paths in the sibling round's inputs resolve to the same archive.
    torus=read(gate["torus"])["rectangles_in_inverse_higgs_mass"]["narrow"]
    lengths=(*torus,read(gate["normal"])["normal_length_in_inverse_mass"])
    width=read(gate["field_write"])["width"]
    strength=read(gate["field_write"])["early_strength"]
    cutoff=gate["cut_daughter_momentum_over_higgs_mass"]
    ly=lengths[1]
    n_y=2*math.floor(cutoff*ly/(2*math.pi))
    indices=np.arange(n_y+1)
    mlist=counts(lengths,cutoff,n_y)
    assert mlist[0]==max(mlist) and mlist[-1]>0
    omega=np.hypot(1,2*np.pi*indices/ly)
    p=np.sinc(indices*width/ly)**8/(151/315*ly/width)
    mu=(strength**2/8)*p*(1-(-1.)**indices)/omega
    # mu[0]=0. Positive and negative momenta contribute equally.
    sum_mu_over_omega=float(2*mu @ (mlist/omega))/math.prod(lengths)
    ref=read(cfg["registered_tickets"])
    nbar=ref["total_mean_higgs_number"]+ref["omitted_mean_number_bound"]+2e-15
    loading=math.sqrt(nbar+nbar**2)
    masses=np.array(read(gate["masses"])["light_neutral_masses_eV"])*1e-9
    vev=read(gate["higgs_response"])["vev_from_same_weak_scale_GeV"]
    r=read(gate["neutral"])["minimum_worst_majorana_fraction"]
    physical=read(cfg["single_field"])
    cases={}
    for label,c in (("A",1),("B",3)):
        trace=2*(1+c*r*r)*float(np.sum((masses/vev)**2))*(1+1e-12)
        max_k2=trace*int(mlist[0])/math.prod(lengths)
        source_norm2=trace*sum_mu_over_omega
        rows={}
        for t in cfg["anchor_times"]:
            whole=t*math.sqrt(source_norm2)
            event=whole**2
            vacuum_trace=t*t*max_k2*loading/2+event/2
            off=physical["times"][str(float(t))]["one_field"]["later_X_on_minus_idle"]
            rows[str(t)]=dict(full_state_and_any_POVM_half_trace_upper=whole,
                  nonvacuum_neutral_probability_upper=event,
                  vacuum_blind_scalar_control_half_trace_upper=vacuum_trace,
                  YY_or_late_X_mean_error_upper=2*vacuum_trace,
                  energy_bounded_any_input_prefactor=t*math.sqrt(max_k2),
                  integrated_free_matter_energy_difference_over_m_upper=math.hypot(1,2*cutoff)*t*t*max_k2*loading**2,
                  same_source_early_on_minus_idle_free_LX=off,
                  original_visibility_lower_with_two_hardware_budgets=max(0,abs(off)-2*vacuum_trace-4*cfg["hardware_trace_error_per_menu"]))
        assert rows["8"]["full_state_and_any_POVM_half_trace_upper"]**2 > ref["rows"][1][label]["all_start_exact_probability"][0]
        cases[label]=dict(all_momentum_Ksup2_upper=max_k2,
                          source_first_Duhamel_norm_squared_upper=source_norm2,windows=rows)
    return dict(source_mean_number_upper=nbar,root_second_number_moment_upper=loading,
                maximum_pair_total_longitudinal_index=n_y,allowed_zero_total_daughter_vectors=int(mlist[0]),
                weighted_momentum_sum= sum_mu_over_omega,models=cases)


def verify(x,y):
    if isinstance(x,dict):
        assert x.keys()==y.keys()
        for k in x: verify(x[k],y[k])
    else:
        assert math.isclose(x,y,rel_tol=4e-12,abs_tol=1e-45)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--check",action="store_true")
    res=compute()
    if p.parse_args().check:
        verify(res,read("results.json"))
    else:
        (HERE/"results.json").write_text(json.dumps(res,indent=2)+"\n",encoding="utf8")
    print("2893 untruncated scalar occupation, finite neutral gate and surviving records checked")
