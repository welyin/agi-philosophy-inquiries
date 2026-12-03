"""Cut-local neutral field sign witness and finite mode/source accounting."""
import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent


def entropy(p):
    return 0. if p <= 0 or p >= 1 else -p*math.log(p)-(1-p)*math.log1p(-p)


def spectrum(k):
    # Fourier transform of cos²(pi t/2) on |t|<=1, with sinc handling the poles.
    return np.sinc(k/np.pi)+.5*(np.sinc((k-np.pi)/np.pi)+np.sinc((k+np.pi)/np.pi))


def quadrature(lo, hi, intervals):
    x=np.linspace(lo,hi,intervals+1)
    weights=np.full(x.shape,2.)
    weights[1::2]=4
    weights[[0,-1]]=1
    return x, weights*((hi-lo)/(3*intervals))


def calculate():
    cfg=json.loads((HERE/"inputs.json").read_text(encoding="utf-8"))
    parent=json.loads((HERE/cfg["parent_receipt"]).read_text(encoding="utf-8"))
    assert parent["trigger_prob_by_local_phase_in_pi"]["0.5"] == .5
    r=cfg["read_fraction"]
    t=1-r
    cap=cfg["upper_wavenumber"]
    k,w=quadrature(0.,cap,4096)
    g=spectrum(k)
    norm=float(w@(k*g**2))
    kmean=float(w@(k**2*g**2))/norm
    k2,w2=quadrature(cap,256.,8192)
    omitted=float(w2@(k2*spectrum(k2)**2))
    c_est=math.sqrt(norm/(norm+omitted))
    # Analytic bound for all k>=cap>=2*pi; no numerical quadrature required.
    tail=4*math.pi**4/(9*cap**4)
    inside=.5*math.cos(1)**2
    c_min=math.sqrt(inside/(inside+tail))
    assert c_min <= c_est <= 1
    def sign_test(x):
        v=math.sqrt(x)*c_min*math.exp(-.5)
        e=(1-v)/2
        return {"max_error":e,"min_visibility":v,"min_info_nats":math.log(2)-entropy(e)}
    modes={}
    signs=np.diag([1.,-1.])
    for name,x in (("receiver_tap",r),("through_cut",t)):
        a=np.array([[1-x/2,math.sqrt(x)/2],[math.sqrt(x)/2,x/2]])
        b=signs@a@signs
        avg=(a+b)/2
        assert np.allclose(np.diag(a),np.diag(b))
        assert np.allclose((signs@avg@signs+avg)/2,avg)
        eig=float(np.linalg.eigvalsh(a)[0])
        reference_cross_entropy=-(1-x/2)*math.log(.7)-(x/2)*math.log(.3)
        relative_entropy_each=reference_cross_entropy-entropy(eig)
        relative_entropy_mixture=reference_cross_entropy-entropy(x/2)
        chi=entropy(x/2)-entropy(eig)
        assert abs(relative_entropy_each-relative_entropy_mixture-chi)<1e-12
        modes[name]={"population_one":x/2,"full_mode_chi_nats":entropy(x/2)-entropy(eig),
                     "test_reference_relative_entropy_each":relative_entropy_each,
                     "test_reference_relative_entropy_mixture":relative_entropy_mixture,
                     "full_mode_equal_prior_error":(1-math.sqrt(x))/2,**sign_test(x)}
    # The two arms come from one excitation split coherently, not two copies.
    vac=np.array([1.,0.]); one=np.array([0.,1.])
    joint=(np.kron(vac,vac)+math.sqrt(r)*np.kron(one,vac)+math.sqrt(t)*np.kron(vac,one))/math.sqrt(2)
    assert abs(joint[3])<1e-14 and abs(np.vdot(joint,joint)-1)<1e-12
    degraded=math.sqrt(r/t)*math.sqrt(t)
    assert abs(degraded-math.sqrt(r))<1e-14
    R=cfg["observer_R"]; v0=cfg["pulse_center_v"]
    z,wz=quadrature(-1.,1.,240)
    # <T_vv> per one incident number quantum; half occupation is applied below.
    amp=np.exp(-1j*np.outer(z,k))@(w*k*g/math.sqrt(norm))
    flux=abs(amp)**2/(2*math.pi)
    energy=float(wz@flux)*t/2
    boost=float(wz@((v0+z)*flux))*t/(2*R)
    assert abs(boost/energy-v0/R)<1e-12
    a=cfg["optional_matching_reference_real_amplitude"]
    # Integrated over the full matched mode. The local cross term separately
    # depends on the real quadratures of signal and reference at each event.
    diff_one_mode=2*a*math.sqrt(t)
    deadline=cfg["deadline_tau"]
    return {"units":"hbar=c=1; information in nats","source":{"average_particle_energy":kmean,
            "average_incident_energy":kmean/2,"maximum_single_packet_energy":cap},
            "profile":{"training_free_overlap_squared_norm":norm,"analytic_c_min":c_min,
            "estimated_c":c_est,"analytic_tail_upper":tail},
            "ramsey_meter":{"mean_added_particles":.25,
                "estimated_mean_added_energy":math.pi**3/(16*(norm+omitted)),
                "mean_added_energy_upper_using_analytic_norm_floor":math.pi**3/(16*inside)},
            "modes":modes,"measured_tap_lower_bound_transfers_to_cut_if_matched_loss":modes["receiver_tap"]["min_info_nats"],
            "crossing_window":{"energy":energy,"boost_energy":boost,"ratio":boost/energy,
                 "observer_proper_time_window":[R*math.log((v0-1)/R),R*math.log((v0+1)/R)],
                 "screen_u_minus_two_signal_receipt_tau":R*math.log(R/2),
                 "deadline":deadline},
            "matching_reference_intruding":{"alpha":a,"signal_sign_energy_difference_per_one_particle":diff_one_mode},
            "shared_hidden_sign_without_cut_reference":{"cut_chi_nats":0,"relational_read_unchanged":True},
            "routed_full_trial_ready":{group:rec["enough_for_both_working_children"]
                                       for group,rec in parent["original_four_packet_trials"].items()}}


def rounded(x):
    if isinstance(x,dict):
        return {k:rounded(v) for k,v in x.items()}
    if isinstance(x,list):
        return [rounded(y) for y in x]
    if isinstance(x,float):
        return round(x,9)
    return x


def main():
    cli=argparse.ArgumentParser()
    cli.add_argument("--check",action="store_true")
    args=cli.parse_args()
    result=rounded(calculate())
    out=HERE/"results.json"
    encoded=(json.dumps(result,indent=2,ensure_ascii=False,sort_keys=True)+"\n").encode()
    if args.check:
        assert result==json.loads(out.read_text(encoding="utf-8"))
    else:
        out.write_bytes(encoded)
    print(hashlib.sha256(encoded).hexdigest()[:12])


if __name__=="__main__":
    main()
