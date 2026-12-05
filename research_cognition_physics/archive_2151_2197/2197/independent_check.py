"""Two work energies, a physical degenerate page and a half-exchange contrast."""
from itertools import product
from pathlib import Path
import argparse
import hashlib
import json
import math
import numpy as np


HERE=Path(__file__).resolve().parent
DATA=json.loads((HERE.parent/"2195"/"inputs.json").read_text(encoding="utf8"))
BASIS=list(product(range(4),range(2),range(2)))  # AB, W, neutral flag
LEFT=BASIS.index((1,1,0))
RIGHT=BASIS.index((2,0,0))


def same(x,y):
    np.testing.assert_allclose(x,y,atol=1e-12,rtol=0)


def walk(rho,u):
    return u@rho@u.conj().T


def rotate(angles):
    u=np.eye(16)
    for f,theta in enumerate(angles):
        indices=[LEFT+f,RIGHT+f]
        c,s=math.cos(theta),math.sin(theta)
        u[np.ix_(indices,indices)]=[[c,s],[-s,c]]
    return u


def flag_action(which):
    u=np.zeros((16,16))
    for i,(j,w,f) in enumerate(BASIS):
        if which=="work":
            bit=w
        else:
            bit=int((j,w)==which)
        u[BASIS.index((j,w,f^bit)),i]=1
    return u


def entropy(matrix):
    values=np.linalg.eigvalsh(matrix)
    return -sum(x*math.log(x) for x in values if x>1e-14)


def audit(initial,u):
    same(u.conj().T@u,np.eye(16))
    energy=[4*(j//2)+(j%2)+3*w for j,w,f in BASIS]
    same(np.diag(energy)@u,u@np.diag(energy))
    rho=walk(initial,u)
    tensor=rho.reshape(4,2,2,4,2,2)
    spins=np.einsum("jwfkwf->jk",tensor)
    work=np.einsum("jwfjyf->wy",tensor)
    flag=np.einsum("jwfjwg->fg",tensor)
    joint=np.trace(tensor,axis1=2,axis2=5).reshape(8,8)
    c=joint[3,4]   # (01,1) vs (10,0)
    b_pop=[]
    for theta in [math.pi/4,-math.pi/4]:
        read=walk(rho,rotate([theta,theta]))
        b_pop.append(sum(read[i,i].real for i,(j,w,f) in enumerate(BASIS) if j%2))
    same(b_pop[0]-b_pop[1],2*c.real)
    return {"C":c.real,"pB_analysis_plus_minus":b_pop,"mutual_information_spin_work_nats":
            entropy(spins)+entropy(work)-entropy(joint),"flag_entropy_nats":entropy(flag),
            "pW_high":work[1,1].real,"spin_diagonals":np.diag(spins).real}


def prep(spin,t,correlated=False):
    a,b=spin[1:3]
    if correlated:
        s1,s2=a,b
    else:
        s1,s2=a*t,b*(1-t)
    angles=[-math.atan(math.sqrt(s1/s2)),math.atan(math.sqrt(s2/s1))]
    rho=np.zeros((16,16))
    for j in range(4):
        high=t
        if correlated and j in (1,2):
            high=float(j==1)
        for w,pw in [(0,1-high),(1,high)]:
            ix=BASIS.index((j,w,0))
            rho[ix,ix]=spin[j]*pw
    tag=flag_action("work")
    saturated=rotate(angles)@tag
    output=audit(rho,saturated)
    same(output["spin_diagonals"],spin)
    same(output["pW_high"],sum(rho[i,i] for i,(j,w,f) in enumerate(BASIS) if w))
    same(output["C"],-math.sqrt(s1*s2))
    uncopy=audit(rho,tag@saturated)
    same(uncopy["C"],0)
    same(uncopy["spin_diagonals"],spin)
    if not correlated:
        fraction=s1/(s1+s2)
        ent=(s1+s2)*(-fraction*math.log(fraction)-(1-fraction)*math.log(1-fraction))
        same(output["mutual_information_spin_work_nats"],ent)
        assert output["flag_entropy_nats"]>=ent
    rare=min(s1,s2)
    mark_left=s1<=s2
    economical_tag=flag_action((1,1) if mark_left else (2,0))
    economical_gate=rotate(angles if mark_left else angles[::-1])@economical_tag
    economical=audit(rho,economical_gate)
    same(economical["C"],output["C"])
    same(economical["pB_analysis_plus_minus"],output["pB_analysis_plus_minus"])
    same(economical["flag_entropy_nats"],-rare*math.log(rare)-(1-rare)*math.log(1-rare))
    return {"relation":output, "attempt_to_erase_record_by_final_work":uncopy,
            "minimum_flag_entropy_at_saturation_nats":economical["flag_entropy_nats"],
            "economical_flag_one_probability":rare}


def check():
    p_a,p_b=DATA["printed_preparation_rows"]["correlated_pi"][:2]
    spin=[(1-p_a)*(1-p_b),(1-p_a)*p_b,p_a*(1-p_b),p_a*p_b]
    a,b=spin[1:3]
    for t in (.2,.5,.8):
        prep(spin,t)
    independent=prep(spin,.5)
    efficiency=math.sqrt(a*b)/2
    t=b/(a+b)
    # A silent block with unconstrained angle can preserve populations when its two
    # initial weights coincide; its coherence is identically zero at every angle.
    untagged=np.zeros((16,16))
    for j,w,f in BASIS:
        if f==0:
            ix=BASIS.index((j,w,f))
            untagged[ix,ix]=spin[j]*(t if w else 1-t)
    for theta in [0.13,0.94,1.57]:
        no_record=audit(untagged,rotate([theta,theta]))
        same(no_record["C"],0)
        same(no_record["spin_diagonals"],spin)
    return {"model_spin_populations":spin, "two_level_maximum_abs_C":efficiency,
            "three_level_or_preloaded_full_support_maximum_abs_C":2*efficiency,
            "largest_two_level_halfpulse_contrast":2*efficiency,
            "independent_two_work_energies_saturated":independent,
            "work_preassigned_by_initial_spin":prep(spin,.5,True)}


def serial(value):
    if isinstance(value,dict):
        return {key:serial(x) for key,x in value.items()}
    if isinstance(value,(list,tuple,np.ndarray)):
        return [serial(x) for x in value]
    if isinstance(value,(np.floating,float)):
        return round(float(value),11) or 0.
    return value


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    args=parser.parse_args()
    data=serial(check())
    payload=json.dumps(data,indent=2,sort_keys=True)+"\n"
    path=HERE/"independent_results.json"
    if args.check:
        assert data==json.loads(path.read_text(encoding="utf8"))
    else:
        path.write_text(payload,encoding="utf8")
    print("2197 independent two-energy audit PASS",hashlib.sha256(payload.encode()).hexdigest()[:12])
