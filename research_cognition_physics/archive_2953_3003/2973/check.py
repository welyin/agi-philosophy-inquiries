"""Three atoms: calibrated pair Hamiltonian, a pair-blind competitor, and a colloid odds test."""
import argparse
import json
import math
from pathlib import Path

import numpy as np

HERE=Path(__file__).resolve().parent
TAU=2*math.pi


def operators(pair_MHz, rabi_MHz, three_MHz):
    # Bits from left to right are sites 1,2,3. Frequencies in MHz; times in us.
    bits=[[(i >> k)&1 for k in (2,1,0)] for i in range(8)]
    pairs=[(0,1),(1,2),(0,2)]
    diag=[sum(v*n[i]*n[j] for v,(i,j) in zip(pair_MHz,pairs))+three_MHz*math.prod(n)
          for n in bits]
    H=TAU*np.diag(diag)
    jumps=[]
    for mask in (4,2,1):
        lower=np.zeros((8,8))
        for i in range(8):
            if i&mask:
                lower[i^mask,i]=1
        jumps.append(lower)
        H+=TAU*rabi_MHz/2*(lower+lower.T)
    return H,jumps


def populations(pair, rabi, three, gamma, area, steps):
    H,jumps=operators(pair,rabi,three)
    excitations=np.diag([n.bit_count() for n in range(8)])
    def rhs(rho):
        decay=sum((op@rho@op.T for op in jumps))
        return -1j*(H@rho-rho@H)+gamma*(decay-(excitations@rho+rho@excitations)/2)
    time=area/(TAU*rabi)
    dt=time/steps
    rho=np.zeros((8,8),complex)
    rho[0,0]=1
    for _ in range(steps):
        a=rhs(rho)
        b=rhs(rho+dt*a/2)
        c=rhs(rho+dt*b/2)
        d=rhs(rho+dt*c)
        rho+=dt*(a+2*b+2*c+d)/6
    assert np.min(np.linalg.eigvalsh(rho))>-1e-11
    physical=np.diag(rho).real
    assert abs(sum(physical)-1)<1e-12
    return physical


def apparent(physical, eps):
    out=np.zeros(8)
    for observed in range(8):
        for true,p in enumerate(physical):
            if observed&true==true:
                falsely_excited=(observed^true).bit_count()
                surviving=3-observed.bit_count()
                out[observed]+=p*eps**falsely_excited*(1-eps)**surviving
    assert abs(sum(out)-1)<1e-12
    return out


def compute(data):
    a=data["atom"]
    e,de=a["loss_false_positive"]
    base=a["pair_energies_over_h_MHz_order12_23_13"]
    aux=a["competitor_W_over_h_MHz"]
    omega=a["single_Rabi_frequency_MHz"]
    rows={}
    for o in omega:
        row={}
        for name,w in (("additive",0),("compensated_triple",aux)):
            pars=(base,o,w,a["weak_drive_gamma_per_us"],math.pi*a["chosen_area_over_pi"])
            p,p_fine=(populations(*pars,n) for n in (160,320))
            assert max(abs(p-p_fine))<5.e-7
            loss=apparent(p_fine,e)
            low,hi=(apparent(p_fine,x)[7] for x in (e-de,e+de))
            row[name]={"true_all_g_to_r":p_fine.tolist(),"detected_all_g_to_r":loss.tolist(),
                       "detected_rrr_loss_band":[low,hi]}
        diff=row["compensated_triple"]["detected_rrr_loss_band"][0]-row["additive"]["detected_rrr_loss_band"][1]
        assert diff>0
        row["minimum_detected_rrr_separation_loss_only"]=diff
        # Midpoint decision, independent Bernoulli preparations, exact models apart from loss.
        row["new_repetitions_for_one_sided_error_5pct_Hoeffding"]=math.ceil(2*math.log(20)/diff**2)
        widths=a["prospective_calibration_bounds"]
        duration=a["chosen_area_over_pi"]/(2*o)
        h_err=3*TAU*(o*widths["single_Rabi_relative_per_site"]/2+widths["pair_shift_MHz_each"])
        p_err=duration*(h_err+3*widths["damping_per_us_each"])
        d=diff-2*p_err
        assert d>0
        row["prospective_systematics"]={"max_change_each_probability":p_err,"remaining_separation":d,
                                       "one_sided_5pct_Hoeffding_runs":math.ceil(2*math.log(20)/d**2)}
        rows[str(o)]=row
    p0,p1=a["collective_over_single_measured"]
    c=data["colloid"]
    step=c["clearer_Casimir_projected_gap_range_nm"]
    budget=c["assumed_future_absolute_log_odds_residual"]
    ideal_W_firstmax_false2=[2*x*(1-x) for x in (e-de,e+de)]
    return {"linear_array":{"frequency_ratio_ideal":math.sqrt(3),
                            "measured_relative_peak_width_offset":(math.sqrt(3)-p0)/p1,
                            "within_single_site_5pct_box":[math.sqrt(3)*.95,math.sqrt(3)*1.05],
                            "perfect_one_excitation_apparent_double_at_loss_extrema":ideal_W_firstmax_false2},
            "triangle_at_selected_pi_pulse":rows,
            "colloid":{"one_kBT_across_window_equivalent_mean_force_fN":1.380649e-23*c["critical_temperature_K_fit"][0]/((step[1]-step[0])*1e-9)*1e15,
                       "duration_per_recording_s_approx":c["raw_frames_approx"]/c["sampling_Hz"],
                       "max_each_relative_probability_error_to_resolve_selected_log_odds":math.tanh(budget/4)}}


def same(a,b):
    if isinstance(a,dict):
        return a.keys()==b.keys() and all(same(v,b[k]) for k,v in a.items())
    if isinstance(a,list):
        return len(a)==len(b) and all(same(x,y) for x,y in zip(a,b))
    return math.isclose(a,b,rel_tol=2e-10,abs_tol=2e-12)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    flags=parser.add_mutually_exclusive_group(required=True)
    flags.add_argument("--check",action="store_true")
    flags.add_argument("--write",action="store_true")
    args=parser.parse_args()
    result=compute(json.loads((HERE/"inputs.json").read_bytes()))
    path=HERE/"results.json"
    if args.write:
        path.write_text(json.dumps(result,indent=2)+"\n",encoding="utf-8")
    else:
        assert same(result,json.loads(path.read_bytes()))
        print("2973: Rydberg populations, loss map and critical-Casimir odds criterion verified")
