"""Inclusive invisible width, the two physical charged-current rows, and finite bin receipts."""
import json
from pathlib import Path
import math

import numpy as np
from numpy.polynomial.legendre import leggauss


HERE=Path(__file__).resolve().parent
def read(name):
    return json.loads((HERE/name).read_text(encoding="utf-8"))


def pmns(data):
    s12,s23,s13=np.sqrt(data["mixing_sin2"])
    c12,c23,c13=np.sqrt(1-np.square([s12,s23,s13]))
    phase=np.exp(1j*np.pi*data["dirac_phase_in_pi"])
    return np.array([[c12*c13, s12*c13, s13/phase],
                     [-s12*c23-c12*s23*s13*phase,c12*c23-s12*s23*s13*phase,s23*c13],
                     [s12*s23-c12*c23*s13*phase,-c12*s23-s12*c23*s13*phase,c23*c13]])


def width(u,s2):
    full=np.eye(4,dtype=complex)
    full[:3,:3]=u
    rot=np.eye(4)
    s,c=np.sqrt(s2),np.sqrt(1-s2)
    rot[2:,2:]=np.array([[c,s],[-s,c]])
    full=rot@full
    proj=full[:3,:].conj().T@full[:3,:]
    lower=proj[:3,:3]
    assert np.max(np.abs(full[:2,:3]-u[:2,:]))<1e-14
    assert np.max(np.abs(full[:2,3]))==0
    assert np.linalg.norm(proj@proj-proj)<1e-12
    return {"light_inclusive":float(np.linalg.norm(proj)**2),
            "only_three_open":float(np.linalg.norm(lower)**2),
            "light_off_diagonal_fraction":float(np.linalg.norm(proj-np.diag(np.diag(proj)))**2/3)}


def running(bench,cfg,threshold):
    windows=np.array(bench["spacelike_bins_GeV2"])
    g=bench["nominal_tree_g"]
    mass=bench["nominal_W_mass_GeV"]
    scale0=np.sqrt(windows.min())
    b=cfg["single_extra_complete_standard_family_b2_change"]
    exposure=bench["fiducial_exposure_GeV2"]
    cm=bench["sqrt_s_GeV"]
    common=(cm**2-bench["muon_mass_GeV"]**2)/(cm**2-bench["electron_mass_GeV"]**2)
    x,w=leggauss(24)
    nominal=[]
    changed=[]
    for left,right in windows:
        breaks=[left]+([threshold**2] if left<threshold**2<right else [])+[right]
        current=0
        for a,z in zip(breaks,breaks[1:]):
            k=(z+a)/2+(z-a)*x/2
            ell=np.maximum(0,np.log(np.sqrt(k)/max(threshold,scale0)))
            modifier=(1-g*g*b*ell/(8*np.pi**2))**-2
            current+=(z-a)/2*(w@(modifier/(k+mass**2)**2))
        factor=exposure*common*g**4/(32*np.pi)
        changed.append(current*factor)
        nominal.append(factor*(right-left)/((mass**2+right)*(mass**2+left)))
    a,ap=np.array(nominal),np.array(changed)
    compensation=a/ap-1
    assert np.max(np.abs(compensation))<bench["relative_bin_rate_error"]
    N=bench["beam_pairs_per_block"]
    def ticket(r):
        sa=r[0]+r[1]
        lock=-np.expm1(N*np.log1p(-sa/N))
        return [float(lock), float(lock*r[0]/sa),float(-np.expm1(N*np.log1p(-r[2]/N)))]
    assert np.max(np.abs(np.array(ticket(ap*(1+compensation)))-ticket(a)))<1e-12
    return {"threshold_GeV":threshold,"three_relative_rate_changes":(ap/a-1).tolist(),
            "per_bin_matching_nuisance":compensation.tolist(),"nominal_A_C_third":ticket(a),
            "uncompensated_A_C_third":ticket(ap)}


if __name__=="__main__":
    cfg=read("inputs.json")
    bench=read(cfg["weak_receipt"])
    u=pmns(read(cfg["three_flavor_mass_dictionary"]))
    lo=cfg["light_neutrino_equivalents"]-cfg["gaussian_multiplier"]*cfg["one_sigma"]
    hi=2*cfg["light_neutrino_equivalents"]-lo
    cases={}
    for s in cfg["tau_sterile_mixing_sine_squared"]:
        result=width(u,s)
        assert abs(result["light_inclusive"]-3)<1e-12 and abs(result["only_three_open"]-(2+(1-s)**2))<1e-12
        result["heavy_model_in_conditional_window"]=bool(lo<=result["only_three_open"]<=hi)
        cases[str(s)]=result
    g=bench["nominal_tree_g"]
    eps=bench["relative_bin_rate_error"]
    db=cfg["single_extra_complete_standard_family_b2_change"]
    z=bench["spacelike_bins_GeV2"]
    maxlever=math.log(math.sqrt(max(v[1] for v in z)/min(v[0] for v in z)))
    part=g*g*db/(8*np.pi**2)
    out={"conditional_LEP_interval":[lo,hi],"tau_sterile_cases":cases,
         "heavy_sector_s2_limit":1-math.sqrt(lo-2),
         "maximum_log_Q_lever_arm":maxlever,
         "largest_differential_spacelike_rate_factor":(1-part*maxlever)**-2,
         "necessary_log_lever_at_known_low_anchor_and_four_percent_high_rate":(1-math.sqrt((1-eps)/(1+eps)))/part,
         "actual_three_bin_countertests":[running(bench,cfg,m) for m in cfg["maximum_running_test_thresholds_GeV"]]}
    s=json.dumps(out,indent=2)+"\n"
    (HERE/"results.json").write_text(s,encoding="utf-8")
    print(s)
