"""Geometric face deletion versus correlations made by a finite material joint."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import runpy

import numpy as np


HERE=Path(__file__).resolve().parent
CFG=json.loads((HERE/"inputs.json").read_bytes())
OUT=HERE/"results.json"
Q=2/7


def close(x,y):
    np.testing.assert_allclose(x,y,atol=2e-11,rtol=0)


def entropy(p):
    p=np.asarray(p)
    nz=p[p>1e-14]
    return -float(nz@np.log(nz))


def compact(x):
    return np.round(np.asarray(x,dtype=float),11).tolist()


def clock_targets(geo,points):
    measures=geo["clock_survey"](points)
    delta=geo["SPEC"]["clock_tick"]*geo["SPEC"]["round_trip_speed"]/4+1e-13
    edges={key:((val**.5-delta)**2,(val**.5+delta)**2) for key,val in measures.items()}
    intervals=[]
    for miss in range(4):
        x,y,z=[i for i in range(4) if i!=miss]
        a,b,c=edges[x,y],edges[x,z],edges[y,z]
        lo=(a[0]+b[0]-c[1])/2
        hi=(a[1]+b[1]-c[0])/2
        mind=0 if lo<=0<=hi else min(abs(lo),abs(hi))
        intervals.append(((a[0]*b[0]-max(abs(lo),abs(hi))**2)**.5/2,
                          (a[1]*b[1]-mind**2)**.5/2))
    return [[4*math.log(2.5)*p[s]/(p[s]+sum(t[1-s] for j,t in enumerate(intervals) if j!=i))
             for s in (0,1)] for i,p in enumerate(intervals)]


def concentrate(n,bits):
    # Pair inputs sorted by decreasing probability with complete ordered output strata.
    buckets=[0]*(2**bits)
    outgoing=[(label,label.bit_count()+j,math.comb(n-bits,j))
              for label in range(len(buckets)) for j in range(n-bits+1)]
    index=0
    remain=outgoing[0][2]
    energy=0
    for weight in range(n+1):
        population=2**weight*5**(n-weight)
        count=math.comb(n,weight)
        while count:
            take=min(count,remain)
            label,ew,_=outgoing[index]
            buckets[label]+=population*take
            energy+=ew*population*take
            count-=take
            remain-=take
            if not remain and index<len(outgoing)-1:
                index+=1
                remain=outgoing[index][2]
    assert sum(buckets)==7**n
    probs=np.array([v/7**n for v in buckets])
    cost=energy/7**n-n*Q
    assert cost>=-1e-11
    return probs,cost


def transfer(donor,lam):
    d=len(donor)
    units=np.array([i.bit_count() for i in range(d)])
    bits=int(math.log2(d))
    dims=(d,d,2*bits+1)
    dim=math.prod(dims)
    flip=np.zeros((dim,dim))
    diagonal=np.zeros(dim)
    energy=np.zeros(dim)
    for x,y,n in np.ndindex(dims):
        i=np.ravel_multi_index((x,y,n),dims)
        m=n+units[y]-units[x]
        out=(y,x,m) if 0<=m<dims[2] else (x,y,n)
        flip[np.ravel_multi_index(out,dims),i]=1
        diagonal[i]=donor[y]/d if n==bits else 0
        energy[i]=units[y]+n
    close(flip.T,flip)
    close(flip@flip,np.eye(dim))
    close(flip*energy,energy[:,None]*flip)
    u=math.sqrt(1-lam)*np.eye(dim)-1j*math.sqrt(lam)*flip
    populations=(abs(u)**2@diagonal).reshape(dims)
    probs=populations.sum(axis=(1,2))
    close(probs,(1-lam)/d+lam*donor)
    gain=(populations.sum(axis=(0,2))-donor)@units
    close(gain,bits-populations.sum(axis=(0,1))@np.arange(dims[-1]))
    return probs,float(gain)


def joined_state(p,c):
    if len(p)==2:
        face=np.diag([p[0],p[1],p[1],p[0]])/2
    else:
        # Columns are the four orthonormal Bell states of the two decoded shape bits.
        bell=np.array([[1,1,0,0],[0,0,1,1],[0,0,1,-1],[1,-1,0,0]])/np.sqrt(2)
        face=(bell*p)@bell.T
    prob=np.array([.25]*2+[.1]*5)
    signs=np.array([-1.]*2+[1.]*5)
    initial=np.diag((np.outer(prob,prob)*(1+c*np.outer(signs,signs))).ravel())
    final=initial.copy()
    idx=[0,1,7,8]
    final[np.ix_(idx,idx)]=(1+c)/4*face
    reduced=final.reshape(7,7,7,7)
    close(np.trace(reduced,axis1=1,axis2=3),np.diag(prob))
    close(np.trace(reduced,axis1=0,axis2=2),np.diag(prob))
    change=entropy(np.linalg.eigvalsh(initial))-entropy(np.linalg.eigvalsh(final))
    close(change,(1+c)/4*(math.log(len(p))-entropy(p)))
    return initial,final,float(change)


def first_strength(n,bits,target):
    p,compression=concentrate(n,bits)
    assert math.log(len(p))-entropy(p)>=target
    lo,hi=0.,1.
    for _ in range(75):
        mid=(lo+hi)/2
        mixture=(1-mid)/len(p)+mid*p
        if math.log(len(p))-entropy(mixture)<target:
            lo=mid
        else:
            hi=mid
    actual,gain=transfer(p,hi)
    c=CFG["joint_sector_correlation"]
    g=CFG["retained_engagement_probability"]
    before,after,saved=joined_state(actual,c)
    unlabeled=entropy(np.linalg.eigvalsh(before))-entropy(np.linalg.eigvalsh((1-g)*before+g*after))
    close(saved,(1+c)*target/4)
    assert unlabeled<g*saved
    return {"cells":n,"strongest_information":compact(math.log(len(p))-entropy(p)),
            "pulse_transition_probability":compact(hi),"pulse_angle":compact(math.asin(math.sqrt(hi))),
            "post_pulse_spectrum":compact(actual),"compression_work_in_gaps":compact(compression),
            "donor_bank_gain_during_swap_in_gaps":compact(gain),
            "beta_total_bank_gain_per_44_join":compact(math.log(2.5)*(gain+compression)),
            "joint_entropy_loss_all_shells_with_flag":compact(g*saved),
            "joint_entropy_loss_all_shells_no_flag_or_actuator":compact(unlabeled)}


def run():
    geo=runpy.run_path(str(HERE/CFG["geometry"]))
    p=np.array(geo["SPEC"]["survey_vertices"])
    total,faces,shared_outer,chords,volume=geo["reconstruction"](p)
    close((2*total-shared_outer)*chords,12*volume)
    old=json.loads((HERE/CFG["face_contract"]).read_bytes())
    assert old["exact_max_unnoticed_single_chance"]=="2/7"
    setting=json.loads((HERE/CFG["correlated_shells"]).read_bytes())
    assert "clock_geometry" in setting
    s=2*math.log(5/2)/total
    targets=2*s*faces
    bounds=clock_targets(geo,p)
    algebra=runpy.run_path(str(geo["HERE"]/geo["SPEC"]["boundary_code"]))
    for size in (4,6):
        states=algebra["singlet_basis"](size).reshape(2,2**(size-1),-1)
        for i in range(states.shape[2]):
            for j in range(states.shape[2]):
                close(states[:,:,i]@states[:,:,j].conj().T,(i==j)*np.eye(2)/2)
    all_rows={}
    for name,bits in (("one_classical_bit",1),("two_face_qubits",2)):
        rows=[]
        for t,(lower,upper) in zip(targets,bounds):
            assert lower<t<upper
            if t>bits*math.log(2):
                assert lower>bits*math.log(2)
                rows.append(None)
                continue
            for n in range(bits,100):
                vals,_=concentrate(n,bits)
                if bits*math.log(2)-entropy(vals)>=t:
                    entry=first_strength(n,bits,t)
                    entry["preceding_maximum"]=compact(bits*math.log(2)-entropy(concentrate(n-1,bits)[0]))
                    assert entry["preceding_maximum"]<lower<upper<entry["strongest_information"]
                    rows.append(entry)
                    break
            else:
                raise ValueError("Threshold absent")
        all_rows[name]=rows
    c=CFG["joint_sector_correlation"]
    assert [r["cells"] if r else None for r in all_rows["one_classical_bit"]]==[None,None,None,15]
    assert [r["cells"] for r in all_rows["two_face_qubits"]]==[68,22,11,9]
    return {"original_ranged_face_areas":compact(faces),"area_response_s":compact(s),
            "threshold_bounds_from_independent_clock_rounding":compact(bounds),
            "new_clock_outer_when_44_contacts":compact(shared_outer),"minimum_information_per_face":compact(targets),
            "old_common_qubit_information_max":compact(math.log(2)-entropy([Q,1-Q])),
            "number_44_fraction":compact((1+c)/4),"registered_half_docking_fixture_gain_per_old_trial_in_gaps":
            compact((1+c)*CFG["retained_engagement_probability"]*CFG["fixture_energy_in_gaps"]/4),
            "limited_controls":all_rows}


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check",action="store_true")
    result=run()
    if parser.parse_args().check:
        if result!=json.loads(OUT.read_bytes()):
            raise SystemExit("1856 results differ")
    else:
        with OUT.open("x",encoding="utf8",newline="\n") as f:
            f.write(json.dumps(result,indent=2)+"\n")
    print("1856 PASS",hashlib.sha256(OUT.read_bytes()).hexdigest()[:12])
