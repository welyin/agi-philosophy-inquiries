"""A finite kinetic source crossing a flip bond, with an energy store left with the atoms."""
import argparse
import json
import math
from pathlib import Path
import numpy as np

HERE=Path(__file__).resolve().parent

def transmission(energy,gap,J):
    k=np.arccos(np.clip(-energy/(2*J),-1,1))
    kp=np.arccos(np.clip((gap-energy)/(2*J),-1,1))
    inside=(np.abs(energy)<2*J)&(np.abs(energy-gap)<2*J)
    return np.where(inside,np.sin(k)*np.sin(kp)/np.maximum(np.sin((k+kp)/2)**2,1e-30),0)

def finite_chain(p,gaps):
    J=p["source_hopping_over_h_Hz"]
    half=p["half_chain_sites"]
    x=np.arange(-half,half+1)
    right=x>0
    center=p["gaussian_center_site"];width=p["gaussian_rms_sites"]
    packet=np.exp(-((x-center)/(2*width))**2+1j*p["incident_k"]*x)
    packet[right]=0
    packet/=np.linalg.norm(packet)
    state=np.repeat(packet[:,None],len(gaps),axis=1)
    offset=gaps.max()/2
    potential=right[:,None]*gaps[None,:]-offset
    def H(v):
        result=potential*v
        result[:-1]-=J*v[1:]
        result[1:]-=J*v[:-1]
        return result
    def kinetic(v):
        # Ordinary source hopping, tracing out the fixed local latch at the gate.
        pair=np.conj(v[:-1])*v[1:]
        return -2*J*np.real(pair.sum(axis=0)-pair[half])
    initial_energy=kinetic(state)
    dt=p["final_time_s"]/p["taylor_steps"]
    hdt=-2j*np.pi*dt
    for _ in range(p["taylor_steps"]):
        term=state
        update=state.copy()
        for j in range(1,p["taylor_degree"]+1):
            term=(hdt/j)*H(term)
            update+=term
        state=update
    degree=p["taylor_degree"]
    z=abs(hdt)*(2*J+gaps.max()/2)
    single=z**(degree+1)/math.factorial(degree+1)
    err=math.expm1(p["taylor_steps"]*math.log1p(single))
    weight=np.abs(state)**2
    passed=weight[right].sum(axis=0)
    gate=-2*J*np.real(np.conj(state[half])*state[half+1])
    source_loss=initial_energy-kinetic(state)
    assert max(abs(weight.sum(axis=0)-1))<1e-9
    assert max(abs(source_loss-gaps*passed-gate))<1e-8
    # Independent incident wave-number probability, integrated over the measured dispersion.
    nk=16384
    probs=abs(np.fft.fft(packet,n=nk))**2/nk
    k=2*np.pi*np.fft.fftfreq(nk)
    energy=-2*J*np.cos(k)
    linewidth=np.sqrt(np.dot(probs,energy**2)-np.dot(probs,energy)**2)
    theory=np.array([np.dot(probs, np.where(k>0,transmission(energy,g,J),0)) for g in gaps])
    assert max(abs(passed-theory))<2e-7
    # Rigorous tail bound for the extended-by-zero incident packet in a uniform infinite lead.
    extended=np.pad(packet,(3,3))
    moment=extended.copy()
    for _ in range(3):
        moment=-J*(np.roll(moment,1)+np.roll(moment,-1))
    bad_energy=float(np.vdot(moment,moment).real)/2**6
    bad_direction=max(0.,1-np.imag(np.vdot(extended[:-1],extended[1:])))
    bad=min(1.,bad_energy+bad_direction)
    kmin,kmax=np.arccos(2/(2*J)),np.arccos(-2/(2*J))
    dg=p["absolute_local_gap_calibration_error_Hz"]
    kpmin=np.arccos((gaps+dg+2)/(2*J))
    kpmax=np.arccos((gaps-dg-2)/(2*J))
    min_den=np.minimum(np.sin((kmin+kpmin)/2)**2,np.sin((kmax+kpmax)/2)**2)
    rmax=np.sin((kmax-kpmin)/2)**2/min_den
    rmin=np.sin(np.maximum(0.,kmin-kpmax)/2)**2
    lower=np.maximum(0.,1-rmax)*(1-bad)
    upper=1-(1-bad)*rmin
    assert np.all(lower<=theory) and np.all(upper>=theory)
    return passed,source_loss,{"one_sided_incoming_energy_or_direction_bad_probability_upper":bad,
        "asymptotic_T_lower_with_gap_and_energy_uncertainty":lower,
        "asymptotic_T_upper_with_gap_and_energy_uncertainty":upper,"packet_sigma_energy_over_h_Hz":linewidth,
        "finite_time_transmission":passed,"momentum_integral_transmission":theory,
        "source_kinetic_energy_loss_over_h_Hz":source_loss,
        "largest_end_10_sites_probability_final":max((weight[:10]+weight[-10:]).sum(axis=0)),
        "largest_end_gate_interaction_over_h_Hz":max(abs(gate)),
        "taylor_propagator_norm_error_bound_exact_arithmetic":err,
        "largest_finite_vs_scattering_probability_difference":max(abs(passed-theory))}
def encode(v):
    if isinstance(v,dict):
        return {k:encode(t) for k,t in v.items()}
    if isinstance(v,(list,np.ndarray)):
        return [encode(x) for x in v]
    return float(format(float(v),".9g")) if abs(v)>1e-12 else 0.

def run():
    inp=json.loads((HERE/"inputs.json").read_text(encoding="utf8"))
    p=inp["proposal"]
    records=json.loads((HERE/inp["state_source"]).read_text(encoding="utf8"))["three_published_windows"]
    levels=np.array(records["1.2"]["levels_W_over_step"],float)
    gaps=p["base_latch_gap_over_h_Hz"]+p["field_step_over_h_Hz"]*levels
    J=p["source_hopping_over_h_Hz"]
    passed,loss,finite=finite_chain(p,gaps)
    records_out={}
    for t in p["comparison_windows"]:
        weights=np.array(records[t]["level_weights_including_vacuum"])
        weights=weights/weights.sum()
        prob=weights@passed
        records_out[t]={"all_launch_prob_transferred_in_each_bin":weights*passed,
            "all_launch_reflection":1-prob,"latch_set_probability":prob,
            "all_launch_energy_from_source_over_h_Hz":weights@loss,
            "base_latch_energy_over_h_Hz":p["base_latch_gap_over_h_Hz"]*prob,
            "site_dependent_energy_over_h_Hz":weights@(p["field_step_over_h_Hz"]*levels*passed),
            "ideal_energy_with_free_unit_transfer_over_h_Hz":weights@gaps}
    lo=finite["asymptotic_T_lower_with_gap_and_energy_uncertainty"]
    hi=finite["asymptotic_T_upper_with_gap_and_energy_uncertainty"]
    dg=p["absolute_local_gap_calibration_error_Hz"]
    for t in p["comparison_windows"]:
        weights=np.array(records[t]["level_weights_including_vacuum"])
        weights=weights/weights.sum()
        records_out[t]["asymptotic_source_loss_interval_over_h_Hz"]=[
            weights@((gaps-dg)*lo), weights@((gaps+dg)*hi)]
    quadratic=finite.pop("largest_end_gate_interaction_over_h_Hz")
    bound=finite.pop("taylor_propagator_norm_error_bound_exact_arithmetic")
    ans=encode({"gaps_over_h_Hz":gaps,"plane_wave_T_at_minus2_zero_plus2_Hz":
        [transmission(np.array(E,dtype=float),gaps,J) for E in p["plane_wave_energy_offsets_over_h_Hz"]],
        "finite_source":finite,"two_material_preparations":records_out})
    # Preserve small residuals and avoid rounding the reported error bound downward.
    for key in ("largest_end_10_sites_probability_final", "largest_finite_vs_scattering_probability_difference"):
        ans["finite_source"][key]=float(finite[key])
    ans["finite_source"]["largest_final_gate_interaction_abs_over_h_Hz"]=float(format(quadratic,".2g"))
    ans["finite_source"]["taylor_norm_error_bound_in_exact_arithmetic"]=float(np.nextafter(bound,np.inf))
    return ans

if __name__=="__main__":
    parser=argparse.ArgumentParser();parser.add_argument("--check",action="store_true")
    args=parser.parse_args()
    out=run();target=HERE/"results.json"
    if args.check:
        def compare(a,b):
            if isinstance(a,dict):
                assert a.keys()==b.keys()
                for k in a:compare(a[k],b[k])
            else:np.testing.assert_allclose(a,b,rtol=2e-8,atol=1e-10)
        compare(out,json.loads(target.read_text(encoding="utf8")))
        print("3862 finite register, scattering and two-sided energy verified")
    else:
        target.write_text(json.dumps(out,ensure_ascii=False,indent=2)+"\n",encoding="utf8")
