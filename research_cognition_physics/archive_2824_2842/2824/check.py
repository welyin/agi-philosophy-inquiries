"""Real-scale inverse muon decay and a paid first-hit detector."""
import argparse
import json
from math import expm1, log1p, pi, sqrt
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def two_body(s, me, mm):
    root = sqrt(s)
    return ((s - me**2) / (2*root), (s + mm**2) / (2*root),
            -me**2 * mm**2 / s, s - me**2 - mm**2)


def rates(bins, mass, g, s, me, mm, exposure):
    prefactor = exposure * g**4 * (s-mm**2) / (32*pi*(s-me**2))
    return [prefactor * (b-a) / ((mass**2+a)*(mass**2+b)) for a,b in bins]


def lock(rate, n):
    return -expm1(n * log1p(-rate / n))


def outputs(lam, n, populations):
    a = lock(lam[0]+lam[1], n)
    share = lam[0]/(lam[0]+lam[1])
    flipped = a*share
    thermal = [{"prior":p,"locked_and_hot":a*(p+(1-2*p)*share),
                "detector_energy_increment_old_units":0.8*(1-2*p)*flipped} for p in populations]
    return {"bin_block_means":lam,"two_bin_locked":a,"first_bin_flips_D":flipped,
            "third_single_lock":lock(lam[2],n),"shape_bin2_over_1":lam[1]/lam[0],
            "separate_program_thermal_histories":thermal}


def certified(lam, n, eps, ticket):
    bounds = []
    for sign in (-1,1):
        altered=[x*(1+sign*eps) for x in lam]
        bounds.append([lock(altered[0]+altered[1],n)+sign*ticket,lock(altered[2],n)+sign*ticket])
    s_lo=lam[0]*(1-eps)/(lam[0]*(1-eps)+lam[1]*(1+eps))
    s_hi=lam[0]*(1+eps)/(lam[0]*(1+eps)+lam[1]*(1-eps))
    a_lo=bounds[0][0]+ticket
    a_hi=bounds[1][0]-ticket
    share_interval=[(a_lo*s_lo-ticket)/(a_hi+ticket),(a_hi*s_hi+ticket)/(a_lo-ticket)]
    return {"two_bin_locked":[bounds[0][0],bounds[1][0]],
            "third_single_lock":[bounds[0][1],bounds[1][1]],
            "bounded_C_over_A":share_interval,
            "shape_rate_ratio_before_readout":[lam[1]*(1-eps)/(lam[0]*(1+eps)),
                                               lam[1]*(1+eps)/(lam[0]*(1-eps))]}


def extract_prior_values(obj):
    if isinstance(obj, dict):
        if "start_hot" in obj:
            yield obj["start_hot"]
        for value in obj.values():
            yield from extract_prior_values(value)
    elif isinstance(obj,list):
        for value in obj:
            yield from extract_prior_values(value)


def evaluate(d):
    s=d["sqrt_s_GeV"]**2
    me,mm=d["electron_mass_GeV"],d["muon_mass_GeV"]
    m, g, m2=d["nominal_W_mass_GeV"],d["nominal_tree_g"],d["alternative_W_mass_GeV"]
    n, exposure=d["beam_pairs_per_block"],d["fiducial_exposure_GeV2"]
    bins=d["spacelike_bins_GeV2"]
    p, em, zmin, zmax=two_body(s, me, mm)
    assert all(zmin<a<b<zmax for a,b in bins)
    assert em > d["muon_track_threshold_GeV"] + 40
    initial=exposure / n
    make=lambda mass,coupling: rates(bins,mass,coupling,s,me,mm,exposure)
    lam=make(m,g)
    g2=g*(lam[0]/make(m2,g)[0])**0.25
    rival=make(m2,g2)
    assert abs(lam[0]-rival[0])<1e-12 and max(sum(lam),sum(rival))<n
    old=json.loads((ROOT.parent/"../archive_2803_2823/2817"/"results.json").read_text(encoding="utf-8"))
    populations=list(extract_prior_values(old))
    assert len(populations)==2
    e,ticket=d["relative_bin_rate_error"],d["absolute_receipt_error"]
    outputs_all={}
    for name,mass,coupling,means in (("real_scale",m,g,lam),("first_bin_twin",m2,g2,rival)):
        outputs_all[name]={"mass":mass,"g":coupling,"nominal":outputs(means,n,populations),
                           "certified":certified(means,n,e,ticket)}
    lo=outputs_all["real_scale"]["certified"]
    hi=outputs_all["first_bin_twin"]["certified"]
    gaps={"two_bin_locked":hi["two_bin_locked"][0]-lo["two_bin_locked"][1],
          "held_out_lock":hi["third_single_lock"][0]-lo["third_single_lock"][1],
          "share_from_hot_flip":lo["bounded_C_over_A"][0]-hi["bounded_C_over_A"][1]}
    assert min(gaps.values())>0.02
    # Tree unitary gauge. Uniform RMS bound for nonconserved charged currents.
    emax=max(em,(s+me**2)/(2*sqrt(s)))
    amp_long=4*emax**2*mm*me/(m**2*sqrt((s-mm**2)*(s-me**2)))
    low=d["low_transfer_max_GeV2"]
    s_lab=me**2 + 2*me*d["stationary_target_neutrino_energy_GeV"]
    zlab=two_body(s_lab,me,mm)[3]
    assert zlab < low < bins[0][0]
    neutrino=json.loads((ROOT.parent/"../archive_2803_2823/2822"/"inputs.json").read_text(encoding="utf-8"))
    phase=neutrino["neutral_delta31_eV2"]*(1000/neutrino["hbar_c_eVm"])/(2*p*1e9)
    return {"incoming_neutrino_and_outgoing_muon_GeV":[p,em],"z_range_GeV2":[zmin,zmax],
            "formerly_stationary_electron_threshold_GeV":(mm**2-me**2)/(2*me),
            "stationary_electron_zmax_at_200_GeV":zlab,
            "contact_1GeV2_max_relative_to_contact":1-(1+low/m**2)**-2,
            "longitudinal_relative_rate_bound":2*amp_long+amp_long**2,
            "inherited_2822_max_oscillation_phase_at_1km":phase,
            "luminosity_per_incident_pair_GeV2":initial,
            "beam_energy_per_block_GeV":n*sqrt(s),
            "candidates":outputs_all,"positive_gaps":gaps}


if __name__ == "__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--write",action="store_true")
    result=evaluate(json.loads((ROOT/"inputs.json").read_text(encoding="utf-8")))
    serialized=json.dumps(result,ensure_ascii=False,indent=2,allow_nan=False)+"\n"
    if parser.parse_args().write:
        (ROOT/"results.json").write_text(serialized,encoding="utf-8")
    print(serialized,end="")
