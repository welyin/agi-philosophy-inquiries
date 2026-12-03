"""Two actual birth trees transported by single-charge vacuum shuttles."""
import argparse
import cmath
from fractions import Fraction
import hashlib
import json
import math
from pathlib import Path

HERE = Path(__file__).resolve().parent


def phase(pi_multiple):
    return cmath.exp(1j*math.pi*pi_multiple)


def amp(s,e):
    return phase((e*e+1)/9 if s==1 else e**3/12)


def children(role,s):
    a,b=("C","C") if role=="N" else ("C","N")
    return [(a,s),(b,-s)]


def leaves(s,deep):
    pair=children("N",s)
    if not deep:
        return pair
    child,neutral=children(*pair[0])
    return [child, *children(*neutral), pair[1]]


def charge(role,s):
    return s if role=="C" else 0


def fermi_move(bits,src,dst):
    assert bits[src] and not bits[dst]
    sign=(-1)**sum(bits[min(src,dst)+1:max(src,dst)])
    bits[src]=0
    bits[dst]=1
    return sign


def route(word, order, e0, shell, hidden_midphase=0., undo=False):
    n=len(word)
    modes=[2*i+int(s<0) for i,s in enumerate(word)]
    bits=[0]*(4*n)
    for m in modes:
        bits[m]=1
    e=e0; j=shell-e**2; initial_j=j
    edge_log=[e]; bank_log=[j]; current_log=[]
    amplitude=1+0j
    for step,i in enumerate(order,1):
        s=word[i]; after=e+s
        j += e**2-after**2
        assert 0<=j<=4
        amplitude *= amp(s,e)*fermi_move(bits,modes[i],2*n+modes[i])
        e=after
        assert e**2+j==shell
        high=sum(word[k]*bits[2*n+modes[k]] for k in range(n))
        assert high==e-e0
        if step==2 and high==2:
            amplitude*=phase(hidden_midphase)
        current_log.append(s)
        edge_log.append(e); bank_log.append(j)
    assert e==e0 and j==initial_j
    if undo:
        for i in reversed(order):
            s=word[i]
            previous=e-s
            amplitude *= amp(s,previous).conjugate()*fermi_move(bits,2*n+modes[i],modes[i])
            j += e**2-previous**2; e=previous
        assert e==e0 and j==initial_j and sum(bits[:2*n])==n
    return amplitude, edge_log, bank_log, current_log


def as_pair(z):
    return [round(z.real,10),round(z.imag,10)]


def calculate():
    data=json.loads((HERE/"inputs.json").read_text(encoding="utf-8"))
    source=json.loads((HERE/data["birth"]).read_text(encoding="utf-8"))
    assert all((HERE/data[k]).is_file() for k in ("edge","classification"))
    m=source["additional_matter_dictionary"]
    mn,mc=(m[k]["pinned_energy"] for k in ("N","C"))
    assert source["electric_energy_per_flux_squared"]==data["edge_energy_coefficient"]==data["bank_rung"]==.5
    for s in (1,-1):
        for typ in ("N","C"):
            assert sum(charge(*leaf) for leaf in children(typ,s))==charge(typ,s)
    shell=data["total_field_plus_bank_in_half_rungs"]
    train={}
    response=[]
    for e in data["train_flux"]:
        word=[sign for _,sign in leaves(1,False)]
        fast=route(word,[0,1],e,shell)[0]
        slow=route(word,[1,0],e,shell)[0]
        contrast=fast*slow.conjugate()
        response.append(contrast)
        train[str(e)]={"order_coherence":as_pair(contrast),
                       "X_arm_plus":(1+contrast.real)/2,"minusY_convention_plus":(1+contrast.imag)/2,
                       "initial_bank":shell-e**2}
    z=response[0]*response[1]
    out={}
    for leakage in (False,True):
        for name in ("sorted","alternating"):
            brackets=[]
            for j,s in enumerate((1,-1)):
                word=[sign for _,sign in leaves(s,True)]
                val,history,bank,current=route(word,data[name],0,shell,1 if leakage else 0)
                dressed=phase(data["local_vertex_phase_pi"][j])*val
                brackets.append(dressed)
                assert abs(route(word,data[name],0,shell,undo=True)[0]-1)<1e-11
                if not leakage:
                    out[f"{name}_s{s}"]={"charge_steps":current,"edge":history,"bank":bank}
            out[f"{name}_{'intruding_phase' if leakage else 'original'}"]=brackets[0]*brackets[1].conjugate()
    target=out["sorted_original"]*out["alternating_original"].conjugate()
    bad=out["sorted_intruding_phase"]*out["alternating_intruding_phase"].conjugate()
    assert abs(target-z)<1e-11 and abs(bad+z)<1e-11
    # Neutral logical Choi pair. Undo the independently trained relative phase.
    corrected_choi=abs(1+target*z.conjugate())**2/4
    wrong_choi=abs(1+bad*z.conjugate())**2/4
    # A retained signed midpoint register removes the two Choi off-diagonals.
    copied_choi=sum((.5*.5 for _ in (1,-1)))
    assert abs(corrected_choi-1)<1e-12 and wrong_choi<1e-12
    numerical={}
    for key,val in out.items():
        numerical[key]=as_pair(val) if isinstance(val,complex) else val
    feasible={}
    for e in (-1,0,1):
        paths=[[e,e+s,e] for s in (-1,1)] if e else [[0,s,2*s,s,0] for s in (-1,1)]
        allowed=[j for j in range(5) if all(0<=j+e**2-b**2<=4 for p in paths for b in p)]
        thermal=sum((Fraction(1,2)**j for j in allowed),Fraction(0))/sum(Fraction(1,2)**j for j in range(5))
        feasible[str(e)]={"allowed_initial_j":allowed,"illustrative_thermal_ready":str(thermal)}
    delta=data["registered_per_complex_read_error"]
    return {"source":{"two_leaves_work":2*mc-mn,"four_leaves_work":4*mc-mn,
            "four_vertex_work_sequence":[2*mc-mn,mn,2*mc-mn],
            "one_way_four_hop_time":round(4*math.pi/(2*data["tunnel_g"]),10)},
            "training":train,"independent_order_change_target":as_pair(target),
            "conditional_phase_competitor":as_pair(bad),"numeric_routes":numerical,
            "two_product_difference_uncertainty":4*delta+2*delta**2,
            "edge_and_ladder_support":feasible,
            "corrected_relative_return_choi":{"original":corrected_choi,"extra_phase":wrong_choi,
                    "original_with_orthogonal_midpoint_copy":copied_choi},
            "same_flux_shell_energy":shell*data["bank_rung"]}


def clean(obj):
    if isinstance(obj,float):
        return round(obj,10) if abs(obj)>5e-11 else 0.
    if isinstance(obj,dict):
        return {k:clean(v) for k,v in obj.items()}
    if isinstance(obj,list):
        return [clean(v) for v in obj]
    return obj


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--check",action="store_true")
    args=p.parse_args()
    result=clean(calculate())
    out=HERE/"results.json"
    encoded=(json.dumps(result,indent=2,ensure_ascii=False,sort_keys=True)+"\n").encode()
    if args.check:
        assert json.loads(out.read_text(encoding="utf-8"))==result
    else:
        out.write_bytes(encoded)
    print(hashlib.sha256(encoded).hexdigest()[:12])


if __name__=="__main__":
    main()
