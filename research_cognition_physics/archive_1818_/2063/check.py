"""Exact four-contact histories, real end receiver, and adversarial thermal words."""
import argparse
from fractions import Fraction as F
import hashlib
import itertools
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent


def read(path):
    return json.loads((HERE / path).read_text(encoding="utf-8"))


def words(d):
    return itertools.product((0, 1), repeat=d)


def ticket_count(word, offset):
    e1,e2,e3,e4 = word
    fair = 2**sum(word) * 5**(4-sum(word))
    signed = (-1)**(e1+e2+e4) * (1-(-1)**e3)
    return fair+offset*signed


def histories(word):
    # X=0 for the singlet; hot contact sets X=1. A cold cell accepts
    # precisely 1/8 of an octet when the fresh template is traced out.
    paths = {(0,):F(1)}
    for heat_in in word:
        new_paths = {}
        for path, weight in paths.items():
            up = F(1) if heat_in else F(7,8)*path[-1]
            for new_state, chance in enumerate((1-up,up)):
                if not chance:
                    continue
                heat_out = heat_in-(new_state-path[-1])
                assert heat_out in (0,1)
                new_paths[path+(new_state,)] = weight*chance
        paths=new_paths
    assert sum(paths.values())==1
    return paths


def evaluate(offset):
    word_counts={w:ticket_count(w,offset) for w in words(4)}
    assert min(word_counts.values())>=0 and sum(word_counts.values())==7**4
    for i,j in itertools.combinations(range(4),2):
        for a,b in words(2):
            count=sum(z for w,z in word_counts.items() if (w[i],w[j])==(a,b))
            assert count==49*(2 if a else 5)*(2 if b else 5)
    total = {}
    for w,z in word_counts.items():
        for path,prob in histories(w).items():
            total[path]=total.get(path,0)+F(z,7**4)*prob
    end=sum(prob for path,prob in total.items() if path[-1]==0)
    means=[sum(prob*path[k] for path,prob in total.items()) for k in range(1,5)]
    joint=[sum(prob*path[k] for path,prob in total.items() if path[-1]==0)
           for k in (1,2,3)]
    cov=[j-m*end for j,m in zip(joint,means)]
    return end, means, joint, cov


def strings(values):
    return [str(x) for x in values]


def run():
    cfg=read("inputs.json")
    old=read(cfg["contact_certificate"])
    raw_r=read(cfg["recoil_calibration"])["conditional_rows"][-1]["channels"]
    assert abs(raw_r["singlet"][2]-8/9)<1e-9 and raw_r["octet"][2]==0
    assert abs(old["population_contraction"]-5/8)<1e-12
    heat=read(cfg["heat_preparation"])
    assert heat["reject_tag"]=="111" and len(heat["true_tags"])==2
    base_e,base_m,base_j,base_c=evaluate(0)
    p,chi=F(5,21),F(5,8)
    assert base_e==p+(1-p)*chi**4
    for k in (1,2,3):
        assert base_j[k-1]==(1-p)*(1-chi**k)*p*(1-chi**(4-k))
        assert base_c[k-1]==-base_m[k-1]*(1-base_m[k-1])*chi**(4-k)
    odds={}
    rP,rQ=map(F,cfg["finite_example_recoil_on_P_and_Q"])
    for h in cfg["ticket_deformations"]:
        end,means,joint,cov=evaluate(h)
        assert end==base_e and means==base_m and joint[::2]==base_j[::2]
        assert joint[1]-base_j[1]==-F(7,32)*F(h,2401)
        actual_recoil=rQ+(rP-rQ)*end
        instrument_covariances=[rQ*m+(rP-rQ)*j-m*actual_recoil for j,m in zip(joint,means)]
        assert all(c==(rP-rQ)*c0 for c,c0 in zip(instrument_covariances,cov))
        odds[str(h)]={"center_given_exact_return":str(joint[1]/end),
                      "center_to_first_covariance_ratio":str(cov[1]/cov[0]),
                      "center_residual_normalized":str(cov[1]-F(39,20)*cov[0])}
    prep=F(3,8)**5*F(7,8)**4
    pulse=old["pulse_half_diamond_upper_bound"]
    geometry=cfg["clock_scale_example_only"]
    r1,r2=geometry["radii_m"]
    signal=geometry["G_SI"]*geometry["energy_joule"]/geometry["c_m_per_s"]**4*(1/r1-1/r2)
    return {"round":2063, "uncensored_excited_fractions_each_stage":strings(base_m),
            "return_to_P_before_scatter":str(base_e),"recoil_all_qualified":str(F(8,9)*base_e),
            "ideal_excited_given_recoil":strings(j/base_e for j in base_j),
            "excited_and_return_joint":strings(base_j),"covariance_with_return":strings(base_c),
            "pure_receipt_center_over_shoulder":str(base_j[1]/base_j[0]),
            "stable_receiver_center_over_shoulder_covariance":str(base_c[1]/base_c[0]),
            "energy_records":odds,"supply_per_raw_block":str(prep),
            "pure_receipt_per_raw_block":str(prep*F(8,9)*base_e),
            "varying_clock_covariance_test_pulse_error_in_normalized_units":round(3*4*pulse*(1+39/20),10),
            "ideal_clock_shift_per_example_energy":float(f"{signal:.11g}")}


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    check=parser.parse_args().check
    result=run()
    if check:
        assert read("results.json")==result
    else:
        (HERE/"results.json").write_text(json.dumps(result,indent=2)+"\n",encoding="utf-8")
    print("2063",hashlib.sha256(json.dumps(result,sort_keys=True).encode()).hexdigest()[:12])

