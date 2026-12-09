"""Two local spin memories, hidden swap drift, and an undoable reset which fakes a clean packet."""
import argparse
import json
import math
from pathlib import Path
import numpy as np
HERE=Path(__file__).resolve().parent
def read(path):return json.loads((HERE/path).read_text(encoding="utf8"))
def pure(v):return np.outer(v,v.conj())

def source_tests(d):
    zero=np.array([1.,0]);one=np.array([0.,1])
    plus=(zero+one)/np.sqrt(2); minus=(zero-one)/np.sqrt(2)
    bank=(pure(np.kron(zero,plus))+pure(np.kron(one,minus)))/2
    incoming=np.kron(bank,pure(zero))
    # physical order spin, hidden time-bin, memory spin
    swap=np.eye(8).reshape([2]*6).transpose(2,1,0,3,4,5).reshape(8,8)
    phase=np.diag([(-1.)**(s*h) for s in range(2) for h in range(2) for m in range(2)])
    channels={"honest":swap,"mark_erasing":swap@phase}
    theta=2*np.pi*d["J_over_h_MHz"]*1e-3*(1+d["coupling_fractional_uncertainty"])*(
        d["nominal_duration_ns"]+d["duration_error_ns"])
    channels["long_pulse"]=np.cos(theta)*np.eye(8)-1j*np.sin(theta)*swap
    original_hidden=np.trace(bank.reshape(2,2,2,2),axis1=0,axis2=2)
    outputs={}
    for name,u in channels.items():
        out=u@incoming@u.conj().T
        reduced=np.trace(out.reshape([2]*6),axis1=2,axis2=5).reshape(4,4)
        hidden=np.trace(reduced.reshape(2,2,2,2),axis1=0,axis2=2)
        spin=np.trace(reduced.reshape(2,2,2,2),axis1=1,axis2=3)
        joint_swap=float(np.trace(reduced@reduced).real)
        hidden_swap=float(np.trace(hidden@hidden).real)
        outputs[name]={"reset_target_failure":float(spin[1,1].real),
                       "hidden_time_bin_occupation":hidden.diagonal().real.tolist(),
                       "hidden_plus_probability":float((plus@hidden@plus).real),
                       "registered_same_port_balanced":(1-joint_swap)/2,
                       "hidden_swap_after":hidden_swap,
                       "inverse_echo_trace_norm_defect":float(np.linalg.norm(u.conj().T@out@u-incoming,ord="nuc"))}
    # Original accepted pair: the antisymmetric state of carrier+hidden.
    pair=np.kron(bank,bank)
    s=np.eye(16).reshape(4,4,4,4).transpose(1,0,2,3).reshape(16,16)
    odd=(np.eye(16)-s)/2
    accepted=odd@pair@odd
    p=float(accepted.trace().real); accepted/=p
    labels=np.einsum("aibjcidj->abcd",accepted.reshape([2]*8)).reshape(4,4)
    singlet=(np.kron(zero,one)-np.kron(one,zero))/np.sqrt(2)
    return {"before_hidden_swap":float(np.trace(original_hidden@original_hidden).real),
            "original_same_port_balanced":p,"actual_original_target_singlet_after_accept":float((singlet@labels@singlet).real),
            "original_cases":outputs}

def run(d):
    old=read(d["previous"]); published=read(d["old_circuit_results"])
    t1=old["splitter1_T_range"]
    lo=old["same_first_output_true_probability_interval"][0]
    rhi=d["reset_true_same_port_interval"][1]
    duration=(d["nominal_duration_ns"]+d["duration_error_ns"])*1e-9
    differential=math.pi*duration*d["differential_hidden_energy_diameter_over_h_Hz"]
    residual=2*math.pi*duration*sum(d["residual_spin_hidden_halfwidth_over_h_Hz_each"])
    delta=differential+residual
    other=sum(d["reset_polarization_failure_bound_each"])+delta
    common_F=1-(rhi+other)/lo
    kmin=min(4*t*(1-t) for t in t1)
    separate_F=1-(rhi/kmin+other)/lo
    true_pair_min=published["true_accept_floor_before_count_loss"]
    def observed(f):
        return 1-(1-f+old["false_success_per_offered_pair_at_most"]/true_pair_min)/old["detected_valid_fraction_at_least"]-old["accepted_record_trace_distance_disturbance_at_most"]
    theta_off=2*math.pi*d["J_over_h_MHz"]*1e6*(1+d["coupling_fractional_uncertainty"])*duration-np.pi/2
    e=min(d["reset_polarization_failure_bound_each"])-d["observed_reset_failure_rate_for_budget"]
    alpha=d["budget_joint_failure"]
    nspin=math.ceil(math.log(4/alpha)/(2*e**2))
    nport=math.ceil(math.log(4/alpha)/(2*d["endpoint_error_example"]**2))
    return {"two_source_exact":source_tests(d),"single_arm_spin_failure_area_only_at_most":math.sin(theta_off)**2,
            "hidden_odd_population_drift_differential":differential,
            "hidden_odd_population_drift_residual":residual,"drift_bound":delta,
            "true_output_target_F_for_common_splitter":common_F,"true_output_target_F_for_two_gains":separate_F,
            "observed_target_F_common":observed(common_F),"observed_target_F_two_gains":observed(separate_F),
            "sufficient_shots_per_spin_monitor":nspin,"sufficient_shots_per_one_sided_port_monitor":nport}

def same(a,b):
    if isinstance(a,dict):return a.keys()==b.keys() and all(same(a[k],b[k]) for k in a)
    if isinstance(a,list):return len(a)==len(b) and all(same(x,y) for x,y in zip(a,b))
    return math.isclose(a,b,rel_tol=1e-11,abs_tol=2e-12)
if __name__=="__main__":
    parser=argparse.ArgumentParser();parser.add_argument("--check",action="store_true")
    opt=parser.parse_args();out=run(read("independent_inputs.json"))
    if opt.check:
        assert same(out,read("independent_results.json"));print("3799 local memory exchange and hidden-mode drift bounds reproduced")
    else:(HERE/"independent_results.json").write_text(json.dumps(out,indent=2)+"\n",encoding="utf8")
