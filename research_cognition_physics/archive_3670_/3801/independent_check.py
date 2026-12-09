"""Explicit two-electron/partner contractions and phase-insensitive Fourier holdout."""
import argparse
import json
import math
from pathlib import Path
import numpy as np
HERE=Path(__file__).resolve().parent
def read(p):return json.loads((HERE/p).read_text(encoding="utf8"))
def spectrum(g):
    a=(1+np.sqrt(6*g-2))/3
    return np.array([a,(1-a)/2,(1-a)/2])
def calc(g,w):
    l=spectrum(g);pair=np.kron(l,l);root=np.diag(np.sqrt(pair))
    swap=np.eye(9).reshape(3,3,3,3).transpose(0,1,3,2).reshape(9,9)
    effect=(np.eye(9)-w*swap)/2
    coherent=root@effect.T@root
    flag=coherent.trace()
    assert np.isclose(flag,(1-w*g)/2)
    coherent/=flag
    classical=np.diag(coherent.diagonal())
    ft=np.exp(2j*np.pi*np.outer(np.arange(3),np.arange(3))/3)/np.sqrt(3)
    def observed(state,phase):
        rotated=np.diag(np.exp(1j*np.array(phase)))@ft
        return float(sum(np.vdot(v,state@v).real for v in (np.kron(ft[:,i],rotated[:,i]) for i in range(3))))
    expected=(1-w)/(3*(1-w*g))
    assert abs(observed(coherent,[0,0,0])-expected)<1e-12
    assert abs(observed(classical,[0,0,0])-1/3)<1e-12
    a=l[0]; phi=math.acos((g-a*a-(1-a)**2)/(2*a*(1-a)))
    assert abs(observed(coherent,[0,phi,phi])-1/3)<1e-12
    phases=np.arange(3)*2*np.pi/3
    def coeff(state):
        return abs(sum(observed(state,[0,x+phi,y+phi])*np.exp(-1j*x) for x in phases for y in phases)/9)
    h=coeff(coherent)
    assert abs(h-w*l[0]*l[1]/(3*(1-w*g)))<1e-12 and coeff(classical)<1e-12
    return {"p_partner_equal_coherent":expected,"p_partner_equal_copied":1/3,"bad_fixed_phase_rad":phi,
            "equal_at_bad_phase":observed(coherent,[0,phi,phi]),"phase_cycle_modulus":h,"p_true_flag_balanced":flag}

def compute(d):
    low,high=d["visibility_box"];tlo,thi=d["splitter_T_bounds_for_design"]
    fmin=min(2*tlo*(1-tlo),2*thi*(1-thi))*(1-high)
    eta=d["true_flag_and_partner_detection_lower"];eps=d["invalid_fraction_of_recorded_flags_at_most"]+d["conditional_Fourier_readout_additive_probability_error"]
    single_spectrum_floor=min(spectrum(g)[0]*spectrum(g)[1] for g in [low,high])
    results={}
    for param in ["waveform_time_constant_ps","alternative_dip_fit_time_constant_ps"]:
        shortest,longest=d[param]; horizons={}
        for command in d["commanded_delays_ps"]:
            a,b=d["synchronization_offset_box_ps"]
            nearest=max(a-command,command-b,0);farthest=max(abs(command-a),abs(command-b))
            w0,w1=math.exp(-farthest/shortest),math.exp(-nearest/longest)
            qlo=(1-w1)/(3*(1-w1*low));qhi=(1-w0)/(3*(1-w0*high))
            flo=w0*single_spectrum_floor/(3*(1-w0*low))
            gap=1/3-qhi-2*eps
            n=math.ceil(2*math.log(1/d["decision_error_one_sided"])/gap**2) if gap>0 else None
            # A phase-dependent false click shifts the complex coefficient by <= eps.
            g2=flo-2*eps
            n2=math.ceil(16*math.log(4/d["phase_upshots_joint_confidence_error"])/g2**2) if g2>0 else None
            gmid,life,off=d["central_values"]
            horizons[str(command)]={"overlap_interval":[w0,w1],"coherent_interval":[qlo,qhi],
                "phase_modulus_lower":flo,"aligned_model_gap_after_instrument":gap,
                "accepted_for_aligned_test":n,"accepted_for_phase_cycle":n2,
                "expected_offers_upper_at_accepted_target":None if n is None else math.ceil(n/(eta*fmin)),
                "nominal_independent_lifetime":calc(gmid,math.exp(-abs(command-off)/life))}
        results[param]=horizons
    return {"calibration_boxes":results,"valid_flag_lower_per_offer":fmin,"registered_minimum_throughput":eta*fmin}

def same(a,b):
    if isinstance(a,dict):return a.keys()==b.keys() and all(same(a[k],b[k]) for k in a)
    if isinstance(a,list):return len(a)==len(b) and all(same(x,y) for x,y in zip(a,b))
    if a is None or b is None:return a is b
    return math.isclose(a,b,abs_tol=2e-12,rel_tol=1e-11)
if __name__=="__main__":
    cli=argparse.ArgumentParser();cli.add_argument("--check",action="store_true")
    args=cli.parse_args();out=compute(read("independent_inputs.json"))
    if args.check:
        assert same(out,read("independent_results.json"));print("3801 electron/partner states, false phase, timing envelope and click budgets checked")
    else:(HERE/"independent_results.json").write_text(json.dumps(out,indent=2)+"\n",encoding="utf8")
