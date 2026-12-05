"""Check the sector-selective clock and two spatial source interchanges."""
import argparse
import json
from collections import defaultdict
from fractions import Fraction as F
from pathlib import Path

HERE = Path(__file__).resolve().parent
BANK = json.loads((HERE.parent/"2225/inputs.json").read_bytes())
HEAT = json.loads((HERE.parent/"2231/inputs.json").read_bytes())
PUBLISHED = json.loads((HERE.parent/"2231/results.json").read_bytes())
CHARGE = HEAT["gap_steps"]
RATIO = F(*BANK["gibbs_ratio_radiation"])


def weights(top,q):
    w = [q**i for i in range(top+1)]
    return [p/sum(w) for p in w]


def tag(heat):
    return heat % CHARGE == 1


def extra(work,heat):
    return int(work==3 and tag(heat))


def families(n):
    assert CHARGE == 3 and HEAT["calibration_angle_pi_units"] == [1,3]
    heat_weights = weights(BANK["radiation_top"],RATIO)
    active_bins = len(heat_weights)//(2*CHARGE)*(2*CHARGE)
    by_heat = defaultdict(F)
    by_tag = defaultdict(F)
    for h,p in enumerate(heat_weights[:active_bins]):
        for first_role in (0,1):
            first_j = (2,-1)[first_role]
            kick_two = (-1,2)[first_role]
            first_work = n-(3,5)[first_role]-first_j**2
            opposed = (h % 6 < 3) == (first_role == 0)
            choices = ((False,F(1,4)),(True,F(3,4))) if opposed else ((False,F(1)),)
            for exchange, prob in choices:
                delta = (3,-3)[first_role] if exchange else 0
                after_j = (1,-2)[first_role] if exchange else first_j
                final_j = after_j+kick_two
                final_w = first_work-(5,3)[first_role]-(final_j**2-after_j**2)
                assert first_j**2-after_j**2==delta
                assert final_w+final_j**2+h+delta == n-8+h
                assert extra(first_work,h)==extra(first_work,h+delta)
                assert extra(n,h)==0
                if n==11:
                    assert extra(final_w,h+delta)==0
                else:
                    assert n==12 and extra(final_w,h+delta)==(delta==0 and tag(h))
                by_heat[delta] += p*prob/2
                by_tag[delta] += p*prob*tag(h)/2
    active=sum(by_heat.values())
    return active,{q:p/active for q,p in by_heat.items()}, {q:by_tag[q]/p for q,p in by_heat.items()}


def coefficient(z):
    # Differential clock at +a versus -a, lengths measured in units a.
    return 1/abs(z-1)-1/abs(z+1)


def observations(work_pos,heat_pos,n,sector=0,chi=F(0)):
    lm,lw,lh=map(coefficient,map(F,(0,work_pos,heat_pos)))
    freq = {}
    for q in (3,0,-3):
        kinetic=int(q==0)
        w=n-8-q-kinetic
        freq[q]=lm*kinetic+lw*w+lh*q+chi*int(w==3)*sector
    a=(freq[3]+freq[-3])/2-freq[0]
    b=(freq[3]-freq[-3])/2
    mid=-3*(lh-lm)
    return (a,b,mid,3*a+b+mid)


def clean(x):
    return round(float(x),12)+0.


def run():
    active, chance, tagged=families(11)
    assert (active,chance,tagged)==families(12)
    assert all(tagged[q]==F(20,61) for q in chance)
    assert all(abs(float(p)-PUBLISHED["active"]["heat"][str(q)]) < 1e-9 for q,p in chance.items())
    assert abs(active-F(str(PUBLISHED["thermal_active_probability"]))) < F(1,10**9)
    for w in range(BANK["work_top"]+1):
        assert extra(w,0)==0
    for h in range(BANK["radiation_top"]+1):
        assert extra(0,h)==0
    table={}
    for work_pos in (-2,2):
        for heat_pos in (-3,3):
            row=observations(work_pos,heat_pos,11)
            assert row[-1]==0
            assert row==observations(work_pos,heat_pos,12)
            for t in (0,1):
                assert row==observations(work_pos,heat_pos,11,t,F(1))
                held=observations(work_pos,heat_pos,12,t,F(1))
                assert tuple(h-x for h,x in zip(held,row))==(-t,0,0,-3*t)
            table[f"W{work_pos:+d}_H{heat_pos:+d}"]=[str(i) for i in row[:3]]
    w_switch=tuple(a-b for a,b in zip(observations(2,3,11),observations(-2,3,11)))
    h_switch=tuple(a-b for a,b in zip(observations(2,3,11),observations(2,-3,11)))
    determinant=w_switch[0]*h_switch[1]-w_switch[1]*h_switch[0]
    assert determinant==2 and w_switch[2]==0
    work=weights(BANK["work_top"],F(*BANK["gibbs_ratio_work"]))
    recv=weights(BANK["radiation_top"],RATIO)
    source={str(n): F(1,3)*F(1,2)*work[n]*recv[0]*active for n in (11,12)}
    assert source["12"]/source["11"]==F(4,5)
    return {"active_bath":clean(active),"active_heat_probabilities":{str(k):clean(v) for k,v in chance.items()},
            "probability_of_residue_one_given_each_heat":{str(k):str(v) for k,v in tagged.items()},
            "old_thermal_initial_j0_r0_exact_work_n_active_and_same_tree_preparation":
                {key:clean(value) for key,value in source.items()},
            "new_work12_no_jump_residue1_fraction_of_all_sources":clean(source["12"]*chance[0]*tagged[0]),
            "add_one_real_work_quantum_residue1_deltas_A_B_mid_residual_in_chi":[-1,0,0,-3],
            "mirror_offsets_in_a_A_B_mid_in_common_weak_clock_unit":table,
            "W_only_switch_differences_A_B_mid":[str(x) for x in w_switch[:3]],
            "H_only_switch_differences_A_B_mid":[str(x) for x in h_switch[:3]],
            "two_switch_determinant_in_squared_clock_units":str(determinant)}


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("--check",action="store_true")
    result=run()
    if cli.parse_args().check:
        assert result==json.loads((HERE/"independent_results.json").read_bytes())
        print("2232 independent: same three heat branches, passive counterexample and both station swaps verified.")
    else:
        print(json.dumps(result,indent=2))
