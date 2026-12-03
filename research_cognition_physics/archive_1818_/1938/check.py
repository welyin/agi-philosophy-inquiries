"""Two static heat contacts, routed RF excitation, real reverse, and a hidden-work control."""
import argparse
import hashlib
import json
import math
import runpy
from itertools import product
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def blocks(U, prob, amp, reverse, initial_rf, final_rf, work_levels=1):
    """Return the unnormalised Choi by F-oriented heat tag for both experiments."""
    def idx(spin, rf, heat, work):
        return ((((spin*2+rf)*2+heat[0])*2+heat[1])*work_levels+work)

    maps = {}
    for initial in product(range(2),repeat=2):
        weight = math.prod(p if b else 1-p for p,b in zip(prob,initial))
        source = [idx(s,initial_rf,initial,work_levels//2) for s in range(2)]
        for final in product(range(2),repeat=2):
            tag = tuple((a-b)*(-1 if reverse else 1) for a,b in zip(initial,final))
            for w in range(work_levels):
                target = [idx(s,final_rf,final,w) for s in range(2)]
                K = U[np.ix_(target,source)]
                if np.linalg.norm(K)<1e-12:
                    continue
                K = amp.conj().T@K if reverse else K@amp
                v = K.T.flatten()
                maps[tag] = maps.get(tag,0) + weight*np.outer(v,v.conj())
    return maps


def routed_operation(angle_a,angle_b,api):
    """RF at lower site, connecting mode, upper site; project only on returned empty links."""
    labels = list(product(range(2),repeat=6)) # pol, RF at a, heat A, heat B, link, RF at b
    def perm(left,right):
        mat = np.zeros((64,64))
        for i, lab in enumerate(labels):
            lab=list(lab)
            lab[left],lab[right]=lab[right],lab[left]
            mat[labels.index(tuple(lab)),i]=1
        return mat

    def embed(U, bit):
        axes = (0,bit,2,3)
        out = np.zeros((64,64),complex)
        for i,l in enumerate(labels):
            for j,r in enumerate(labels):
                if any(l[k]!=r[k] for k in range(6) if k not in axes):
                    continue
                p = tuple(l[k] for k in axes)
                q = tuple(r[k] for k in axes)
                out[j,i] = U[api["LABELS"].index(q),api["LABELS"].index(p)]
        return out

    a = api["gate"](api["Z"],2,angle_a)
    b = api["gate"](api["Y"],3,angle_b)
    shuttle = perm(4,5)@perm(1,4)
    big = shuttle.T@embed(b,5)@shuttle@embed(a,1)
    ready = [i for i,l in enumerate(labels) if l[4:]==(0,0)]
    assert np.allclose(big[np.ix_(ready,ready)],b@a)
    assert np.linalg.norm(big[:,ready][[i for i in range(64) if i not in ready]])<1e-12
    return big[np.ix_(ready,ready)],a


def with_work(api, angle, lower, local_b, other_clock, first):
    """Labelled middle work level compensates the exact upper-site mismatch."""
    deficit=lower-other_clock*local_b
    assert deficit>0
    labels=list(product(range(2),range(2),range(2),range(2),range(3)))
    gen=np.zeros((48,48),complex)
    pol=(np.eye(2)+api["Y"])/2
    for i,(s,rf,a,b,w) in enumerate(labels):
        if (rf,b)!=(0,1) or w==0:
            continue
        for t in range(2):
            j=labels.index((t,1,a,0,w-1))
            gen[j,i]=pol[t,s]
            gen[i,j]=gen[j,i].conjugate()
    eig,vec=np.linalg.eigh(gen)
    second=(vec*np.exp(-1j*angle*eig))@vec.conj().T
    full=second@np.kron(first,np.eye(3))
    H=np.diag([lower*(a+rf)+other_clock*local_b*b+deficit*w for _,rf,a,b,w in labels])
    assert np.linalg.norm(full@H-H@full)<1e-12
    return full,deficit


def maximum_choi_difference(maps, reference):
    assert set(maps)==set(reference)
    return max(np.linalg.norm(maps[k]-m) for k,m in reference.items())


def calculate(data):
    clock=read_json(HERE/data["static_clock"])["static"]["K"]
    api=runpy.run_path(str(HERE/data["source_transfer_and_contacts"]))
    old=read_json(HERE/data["previous_thermal_preparations"])
    amp=api["old_transfer"]()
    trans=api["transposed_swap"]
    gap=data["RF_local_gap_at_a"]
    local_b=gap/clock
    theta_a,theta_b=math.pi/3,math.pi/4
    U,first=routed_operation(theta_a,theta_b,api)
    U_work,deficit=with_work(api,theta_b,gap,local_b,data["static_competitor_clock_ratio"],first)
    prob_a=old["probability_excited_A"]
    odds_a=(1-prob_a)/prob_a
    beta_a=math.log(odds_a)/gap
    old_b=old["probability_excited_B"]
    readings=np.kron(((np.eye(2)+api["Z"])/2).T,(np.eye(2)+api["Y"])/2)
    result={"clock_K":clock,"upper_proper_gap":local_b,"hidden_work_per_upper_transfer_lower_units":deficit}
    def measure(j):
        return float(np.trace(readings@j).real)

    for name,prob_b in [("1935_source_populations",old_b),("common_Tolman",prob_a),
                         ("same_local_beta",1/(1+math.exp(beta_a*local_b)))]:
        probs=(prob_a,prob_b)
        b=(1-prob_b)/prob_b
        d=odds_a/b
        base=abs(amp[0,0])**2
        f=blocks(U,probs,amp,False,0,0)
        r=blocks(U.conj().T,probs,amp,True,0,0)
        assert set(f)==set(r)=={(0,0),(1,-1)}
        F=sum(f.values())
        Rt=trans(sum(r.values()))
        assert np.linalg.norm(Rt-F-(d-1)*f[(1,-1)])<1e-12
        count = measure(f[(1,-1)])
        direct = base*math.sin(theta_a)**2*math.sin(theta_b)**2*.5*prob_a*(1-prob_b)
        assert abs(count-direct)<1e-12
        f_up = blocks(U,probs,amp,False,0,1)
        r_down = blocks(U.conj().T,probs,amp,True,1,0)
        tests=[((np.eye(2)+api["Z"])/2,(np.eye(2)-api["Z"])/2),
               ((np.eye(2)-api["Y"])/2,(np.eye(2)+api["Y"])/2)]
        training=[]
        reverse_obs=[]
        for src,sink in tests:
            meter=np.kron(src.T,sink)
            training.append([float(np.trace(meter@f_up[tag]).real) for tag in [(1,0),(0,1)]])
            reverse_obs.append(float(np.trace(meter@trans(sum(r_down.values()))).real))
        wa,wb=np.linalg.solve(training,reverse_obs)
        assert np.allclose([wa,wb],[odds_a,b])
        assert np.linalg.matrix_rank(np.stack([j.flatten() for j in f_up.values()]))==2
        eps=data["raw_forward_or_reverse_probability_absolute_error"]
        individual={}
        bounds=[]
        for sign,label,excluded in [(1,"A",(0,1)),(-1,"B",(1,0))]:
            src=(np.eye(2)+sign*api["Z"])/2
            sink=(np.eye(2)-sign*api["Y"])/2
            meter=np.kron(src.T,sink)
            assert abs(np.trace(meter@f_up[excluded]))<1e-13
            forward_count=float(np.trace(meter@sum(f_up.values())).real)
            reverse_count=float(np.trace(meter@trans(sum(r_down.values()))).real)
            assert forward_count>eps and reverse_count>eps
            interval=[(reverse_count-eps)/(forward_count+eps),
                      (reverse_count+eps)/(forward_count-eps)]
            bounds.append(interval)
            individual[label]={"no_heat_tag_forward":forward_count,"no_heat_tag_reverse":reverse_count,
                               "backward_to_forward":reverse_count/forward_count}
        assert np.allclose([individual[k]["backward_to_forward"] for k in ("A","B")],[wa,wb])
        lower_d=bounds[0][0]/bounds[1][1]
        upper_d=bounds[0][1]/bounds[1][0]
        eta=max(d-lower_d,upper_d-d)
        def compare(pretend,rev,rf0,rf1):
            Ualt=U_work.conj().T if rev else U_work
            return maximum_choi_difference(blocks(Ualt,probs,amp,rev,rf0,rf1,3),pretend)
        errors=[compare(f,False,0,0),compare(r,True,0,0),
                compare(f_up,False,0,1),compare(r_down,True,1,0)]
        assert max(errors)<1e-12
        stat=measure(Rt)-measure(F)
        report={"coarse_forward_Zp_to_Yp":measure(F), "coarse_reverse_Yp_to_Zp":measure(Rt),
            "actual_A_to_B_and_polarization_per_attempt":count,"reverse_B_to_A_and_polarization":d*count,
            "weight_ratio_from_RF5_training":wa/wb,"coarse_reverse_minus_forward":stat,
            "source_selective_RF5_counts":individual,
            "weight_ratio_from_four_coarse_count_error_box":[lower_d,upper_d],
            "forward_or_reverse_coarse_difference_resolved_at_absolute_error":abs(stat)/2,
            "largest_work_competitor_Choi_error":max(errors),
            "upper_proper_beta_over_lower_for_the_specified_preparation":math.log(b)/local_b/beta_a}
        if name=="same_local_beta":
            beta_ratio=data["independent_local_inverse_temperature_ratio_for_same_local_beta_case"]
            report["inferred_K_given_independent_local_thermometers"]=beta_ratio*math.log(wa)/math.log(wb)
            report["K_range_with_fixed_beta_ratio_and_coarse_rate_error"]=[
                beta_ratio*math.log(bounds[0][0])/math.log(bounds[1][1]),
                beta_ratio*math.log(bounds[0][1])/math.log(bounds[1][0])]
            assert abs(report["inferred_K_given_independent_local_thermometers"]-clock)<1e-12
        if abs(d-1)>eta:
            inferred = stat/(wa/wb-1)
            assert abs(inferred-count)<1e-12
            report["inferred_A_to_B_from_untagged"]=inferred
            report["count_absolute_error_bound_around_model"]= (2*eps+count*eta)/(abs(d-1)-eta)
        else:
            assert np.linalg.norm(Rt-F)<1e-12
        result[name]=report
    return result


def round_report(data):
    if isinstance(data,dict):
        return {k:round_report(v) for k,v in data.items()}
    if isinstance(data,list):
        return [round_report(v) for v in data]
    return 0.0 if abs(data)<1e-12 else round(float(data),11)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    args=parser.parse_args()
    result=round_report(calculate(read_json(HERE/"inputs.json")))
    rendered=json.dumps(result,sort_keys=True,indent=2,ensure_ascii=False)+"\n"
    path=HERE/"results.json"
    if args.check:
        if read_json(path)!=result:
            raise SystemExit("Stored results differ")
    else:
        path.write_text(rendered,encoding="utf-8")
    print("1938 two-height heat loop OK",hashlib.sha256(rendered.encode()).hexdigest()[:12])
