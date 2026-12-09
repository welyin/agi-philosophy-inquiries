"""Two identical fermions with unresolved internal labels in the original 18-site sample."""
import argparse
import importlib.util
import json
import os
import sys
from pathlib import Path
for var in ("OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","OMP_NUM_THREADS"):
    os.environ[var]="1"
import numpy as np
HERE=Path(__file__).resolve().parent
sys.dont_write_bytecode=True


def read(name):
    return json.loads((HERE/name).read_text(encoding="utf8"))


def exchange_frame(n,sym):
    i,j=np.triu_indices(n,0 if sym==1 else 1)
    frame=np.zeros((n*n,len(i)))
    for col,(a,b) in enumerate(zip(i,j)):
        if a==b:
            frame[a*n+b,col]=1
        else:
            frame[a*n+b,col]=1/np.sqrt(2)
            frame[b*n+a,col]=sym/np.sqrt(2)
    assert np.max(abs(frame.T@frame-np.eye(len(i))))<1e-12
    return i,j,frame


def setup(d):
    spec=importlib.util.spec_from_file_location("same_7",HERE/d["sample"])
    old=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(old)
    load=read(d["load"])
    sample=old.Sample(load["flux"],read(d["bare"]),read(d["pin"]))
    bare,orb=np.linalg.eigh(sample.hopping(*load["twists_rad"]))
    eh=sample.filter(bare)
    h1=(orb*eh)@orb.conj().T
    n=sample.nx*sample.ny
    full=np.kron(h1,np.eye(n))+np.kron(np.eye(n),h1)
    all_frames={}
    for sym in (-1,1):
        i,j,u=exchange_frame(n,sym)
        same=(i==j).astype(float)
        neighbours=np.zeros((n,n))
        neighbours[sample.sh.r,sample.sh.s]=sample.sh.contact
        contact=neighbours[i,j]
        occup=(i[:,None]==np.arange(n)).astype(float)+(j[:,None]==np.arange(n))
        def at(xy):
            return occup[:,xy[0]+sample.nx*xy[1]]
        a,b,remote=[at(xy) for xy in (load["A"],load["B"],load["remote_gate_sites"]["D"])]
        h=u.T@full@u+np.diag(contact+sample.u*a)
        if sym==-1:
            original=sample.matrices(*load["twists_rad"])[2]+np.diag(sample.u*a)
            assert np.max(abs(original-h))<1e-10
        all_frames[sym]=(h,same,b-a,remote)
    return all_frames,sample.v_hz,load,old.HK


def thermal_readout(frame,onsite,q,gate,temp,hz,hk,scale):
    base,same,lever,far=frame
    e,v=np.linalg.eigh(base+np.diag(onsite*same+q*lever+gate*far))
    w=np.exp(-(e-e[0])*(hk*hz/temp))
    w/=w.sum()
    sites=abs(v)**2@w
    return np.array([sites@same, -scale*(sites@lever), sites@far, e@w, e[0]])


def output(d):
    frames,hz,load,hk=setup(d)
    scale=6.62607015e-34*hz/(load["length_nm"]*1e-9)*1e18
    purity=sum(p*p for p in d["internal_reference"]["one_source_label_eigenvalues"])
    f=(1-purity)/2
    rows={}
    for onsite in d["onsite_penalties_V"]:
        for t in d["temperatures_K"]:
            for stroke in d["stroke_q"]:
                sectors={}
                for sym in (-1,1):
                    start=thermal_readout(frames[sym],onsite,stroke,0,t,hz,hk,scale)
                    finish=thermal_readout(frames[sym],onsite,stroke,d["remote_gate_V"],t,hz,hk,scale)
                    sectors[sym]=np.array([start[0],finish[0],finish[1]-start[1],
                                           finish[2]-start[2],start[3],finish[3]])
                mix=(1-f)*sectors[-1]+f*sectors[1]
                rows[f"{onsite},{t},{stroke}"]={"symmetric_orbital":sectors[1].tolist(),
                    "antisymmetric_orbital":sectors[-1].tolist(),"source_mix":mix.tolist()}
    true=d["nominal_onsite_V"]
    q0 = d["stroke_q"][0]
    target = rows[f"{true},0.001,{q0}"]["source_mix"][0]
    results={}
    for onsite in d["onsite_penalties_V"]:
        row=rows[f"{onsite},0.001,{q0}"]
        a=row["symmetric_orbital"][0]
        eps=d["onsite_pair_probability_halfwidth"]
        box=[max(0,(target-eps)/a),min(.5,(target+eps)/a)]
        terr=d["beam_splitter_same_output_halfwidth"]
        joint=[max(box[0],f-terr),min(box[1],f+terr)]
        extra={}
        with_splitter={}
        for t in d["temperatures_K"]:
            for q in d["stroke_q"]:
                s=rows[f"{onsite},{t},{q}"]
                av=np.asarray(s["antisymmetric_orbital"])
                dif=np.asarray(s["symmetric_orbital"])-av
                if box[0]<=box[1]:
                    at=av[:,None]+dif[:,None]*np.array(box)
                    extra[f"{t},{q}"]=np.column_stack([at.min(axis=1),at.max(axis=1)]).tolist()
                if joint[0]<=joint[1]:
                    at=av[:,None]+dif[:,None]*np.array(joint)
                    with_splitter[f"{t},{q}"]=np.column_stack([at.min(axis=1),at.max(axis=1)]).tolist()
        results[str(onsite)]={"from_local_pair_only":box if box[0]<=box[1] else None,
            "and_splitter":joint if joint[0]<=joint[1] else None,"holdouts_from_pair_only":extra,
            "holdouts_from_joint_training":with_splitter}
    assert abs(sum(x*x for x in d["dim_rival"])-purity)<1e-12
    return {"column_order":["pair_initial","pair_after_D","force_change_aN","D_charge_change",
                    "mean_energy_initial_V","mean_energy_final_V"],
            "weights":{"purity":purity,"symmetric_orbital":f},"rows":rows,"training_constraints":results}


def agrees(a,b):
    if isinstance(a,dict):
        return a.keys()==b.keys() and all(agrees(a[k],b[k]) for k in a)
    if isinstance(a,list):
        return len(a)==len(b) and all(agrees(x,y) for x,y in zip(a,b))
    if a is None or isinstance(a,str):return a==b
    return bool(np.isclose(a,b,rtol=2e-6,atol=1e-8))


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("--check",action="store_true")
    data=output(read("inputs.json"))
    path=HERE/"results.json"
    if ap.parse_args().check:
        assert agrees(data,read(path))
        print("3797 permutation sectors, label purity, calibration and loaded holdouts verified")
    else:
        path.write_text(json.dumps(data,indent=2)+"\n",encoding="utf8")
