"""Invariant thresholds and finite-bin tests of proton-antiproton production."""
import argparse
import hashlib
import itertools
import json
import math
from pathlib import Path

HERE = Path(__file__).resolve().parent


def interval(row, k):
    mean, stat, syst = row
    return mean-k*(stat+syst), mean+k*(stat+syst)


def divide(upper, lower):
    assert min(*upper,*lower)>0
    return upper[0]/lower[1],upper[1]/lower[0]


def phase_window(W, m):
    # beta/W^2 peaks at W=sqrt(6)m. Valid for any positive normalized bin weights.
    lo, hi=W
    values=[math.sqrt(1-(2*m/w)**2)/w**2 for w in (lo,hi)]
    peak=math.sqrt(6)*m
    if lo<=peak<=hi:
        values.append(math.sqrt(1-(2*m/peak)**2)/peak**2)
    return min(values),max(values)


def threshold(m):
    lab_total=7*m
    momentum=math.sqrt(lab_total**2-m**2)
    assert math.isclose((lab_total+m)**2-momentum**2,(4*m)**2)
    gamma=(lab_total+m)/(4*m)
    assert math.isclose(4*math.sqrt(m*m+(momentum/4)**2),lab_total+m)
    perms=list(itertools.permutations(range(3)))
    largest=0
    for left in itertools.product(range(2),repeat=3):
        for right in itertools.product(range(2),repeat=3):
            signed_sum=0
            for perm in perms:
                if left==tuple(right[j] for j in perm):
                    inversions=sum(i>j for i,j in itertools.combinations(perm,2))
                    signed_sum+=(-1)**inversions
            largest=max(largest,abs(signed_sum))
    assert largest==0
    return {"pair_invariant_GeV":2*m,"fixed_pp_invariant_GeV":4*m,
            "beam_total_kinetic_momentum_GeV":[lab_total,lab_total-m,momentum],
            "threshold_lab_gamma":gamma,"each_final_lab_kinetic_GeV":(gamma-1)*m,
            "initial_kinetic_rest_increase_outgoing_kinetic_GeV":[6*m,2*m,4*m],
            "max_spin_antisymmetrizer_numerator_three_protons":largest,
            "free_four_body_phase_exponent":3.5,"smooth_amplitude_min_rate_exponent":4.5}


def calculate(data):
    m=data["mass_GeV"]
    low=data["belle"]["training"]
    energies={}
    angles={}
    for k in (1,2):
        lowrate=interval(low["rate"],k)
        base=phase_window(low["W"],m)
        for name,candidate in [("Belle",data["belle"]["holdout"]),("L3",data["L3"]["holdout"])]:
            shape_ratio=divide(phase_window(candidate["W"],m),base)
            pred=[lowrate[i]*shape_ratio[i] for i in (0,1)]
            obs=interval(candidate["rate"],k)
            assert obs[1]<pred[0]
            energies[f"{name}_{k}"]={"constant_matrix_element_prediction_nb":pred,
                    "observed_nb":obs,"effective_integrated_squared_matrix_element_high_over_low":divide(obs,pred)}
        angular=data["belle"]["angular"]
        ratios=[divide(interval(r["outer"],k),interval(r["inner"],k)) for r in angular]
        double=divide(ratios[1],ratios[0])
        assert ratios[0][1]<1<ratios[1][0] and double[0]>1
        angles[str(k)]={"outer_over_inner_low_high":ratios,"shape_double_ratio":double}
    center=[d["outer"][0]/d["inner"][0] for d in data["belle"]["angular"]]
    pp=[]
    for p,obs in zip(data["NA61"]["beam_momenta_GeV"],data["NA61"]["multiplicities"]):
        w=math.sqrt(2*m*m+2*m*math.hypot(p,m))
        assert w>4*m
        pp.append({"beam_momentum_GeV":p,"sqrt_s_GeV":w,"mean_primary_antiprotons":obs[0],
                   "upper_on_probability_of_any_primary_in_two_width_box":interval(obs,2)[1]})
    # Tracing over two degenerate path flags multiplies the logical off-diagonals
    # by their overlap. Same state on the two classical charge labels in either case.
    overlaps=[]
    for environment in (((1,0),(1,0)),((1,0),(0,1))):
        coherence=sum(a*b for a,b in zip(*environment))
        overlaps.append((1+coherence)/2)
    return {"threshold":threshold(m),"NA61":pp,"energy_tests":energies,
            "angle_central_outer_over_inner":center,"angle_central_double_ratio":center[1]/center[0],
            "angle_boxes":angles,"logical_Bell_overlap_coherent_or_unread_path_page":overlaps}


def tidy(x):
    if isinstance(x,dict):
        return {k:tidy(v) for k,v in x.items()}
    if isinstance(x,(tuple,list)):
        return [tidy(v) for v in x]
    if isinstance(x,float):
        return float(format(x,".12g"))
    return x


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    args=parser.parse_args()
    result=tidy(calculate(json.loads((HERE/"inputs.json").read_text(encoding="utf-8"))))
    body=json.dumps(result,ensure_ascii=False,indent=2)+"\n"
    path=HERE/"results.json"
    if args.check:
        if json.loads(path.read_text(encoding="utf-8"))!=result:
            raise SystemExit("1952 calculation differs from stored result")
    else:
        path.write_text(body,encoding="utf-8")
    print(hashlib.sha256(body.encode()).hexdigest()[:12])
