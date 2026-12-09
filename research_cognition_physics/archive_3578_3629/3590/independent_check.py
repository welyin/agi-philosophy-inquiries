"""Four actual S3 links, static conjugate partner, and a mobile charged track."""
import argparse
import itertools
import json
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
GROUP = list(itertools.permutations(range(3)))
MULT = np.array([[GROUP.index(tuple(a[b[j]] for j in range(3))) for b in GROUP] for a in GROUP])
INV = np.array([list(row).index(0) for row in MULT])
GRID = np.array(list(itertools.product(range(6),repeat=4))).T
AA, BB, CC, DD = GRID
FOREST = np.stack([0*AA, AA, CC, MULT[BB,AA]])
HOL = MULT[INV[FOREST[3]], MULT[DD,CC]]
CLASS = np.array([sum(x[i]==i for i in range(3)) for x in GROUP])
# E,T,C have respectively three, one and zero fixed points.
ROLES = [0,1,2,3,1,3,2,3,3]
TIMES = [.1,.6,1.2,2.]
SIDES = np.eye(3)[:,[0,1]] - np.eye(3)[:,[2,2]]
BASIS = np.linalg.qr(SIDES)[0]


def irrep(which):
    rotations=np.array([np.eye(3)[:,p] for p in GROUP])
    if which=="doublet":
        return np.array([BASIS.T@r@BASIS for r in rotations])
    return np.linalg.det(rotations)[:,None,None]


def internal(which):
    rep=irrep(which)
    d=rep.shape[-1]
    eye=np.eye(d)
    labels={}
    data=[]
    def add(name,kind,fn):
        ix=[i for i in range(6) if CLASS[i]==kind]
        profile=np.zeros_like(rep)
        for i in ix:
            mat=fn(rep[i])
            profile[i]=np.sqrt(6/len(ix))*mat/np.linalg.norm(mat)
        labels[name]=len(data)
        data.append(profile)
    add("identity",3,lambda g:eye)
    if which=="doublet":
        add("trans_even",1,lambda g:eye+g)
        add("trans_odd",1,lambda g:eye-g)
        add("cycle_even",0,lambda g:eye)
        add("cycle_odd",0,lambda g:g-g.T)
    else:
        add("trans",1,lambda g:eye)
        add("cycle",0,lambda g:eye)
    phi=np.stack(data,axis=-1)
    sections=[]
    for t in FOREST:
        sect=np.einsum("sij,sjbk->sibk",rep[t],phi[HOL])/np.sqrt(HOL.size)
        sections.append(sect)
        a=sect.reshape(-1,len(data))
        assert np.allclose(a.T@a,np.eye(len(data)),atol=1e-13)
    return rep,sections,labels


def model(which,amp):
    rep,sections,labels=internal(which)
    count=len(labels)
    electric=[]
    highest_error=0.
    # Average each physical link over all six group elements at fixed other links.
    for sect in sections:
        shaped=sect.reshape((6,)*4+sect.shape[1:])
        field=sum(shaped-shaped.mean(axis=i,keepdims=True) for i in range(4)).reshape(-1,count)
        embed=sect.reshape(-1,count)
        block=embed.T@field
        highest_error=max(highest_error,np.linalg.norm(field-embed@block))
        electric.append(block)
    hopping=np.zeros((9*count,9*count))
    charge_energy=np.zeros_like(hopping)
    def sl(role):
        return slice(role*count,(role+1)*count)
    for i,v in enumerate(ROLES):
        charge_energy[sl(i),sl(i)]=electric[v]
    def term(dst,src,link,scale):
        nonlocal highest_error
        before=sections[ROLES[src]]
        after=sections[ROLES[dst]].reshape(-1,count)
        if link is not None:
            before=np.einsum("sij,sjbk->sibk",rep[GRID[link]],before)
        before=before.reshape(-1,count)
        block=after.T@before
        highest_error=max(highest_error,np.linalg.norm(before-after@block))
        hopping[sl(dst),sl(src)]+=scale*block
        hopping[sl(src),sl(dst)]+=scale*block.T
    x,y=amp
    for j,((src,dst),w) in enumerate(zip([(0,1),(1,3),(0,2),(2,3)],[x,y,y,x])):
        term(4+j,src,j,w)
        term(4+j,dst,None,-w)
    for edge,move,w in [(4,1,y),(5,None,x),(6,3,-x),(7,None,-y)]:
        term(8,edge,move,w)
    assert highest_error<2e-13
    return hopping,charge_energy,sl,labels,highest_error


def run(which,amp):
    h,c,sl,lab,error=model(which,amp)
    cases={}
    for name,index in lab.items():
        vec=np.zeros(len(lab))
        vec[index]=1
        cases[name]=vec
    if which=="doublet":
        cases["trans_unbiased"]=(cases["trans_even"]+cases["trans_odd"])/np.sqrt(2)
    entries=[]
    for name,vec in cases.items():
        ket=np.zeros(len(h))
        ket[sl(0)]=vec
        signature=np.linalg.norm((h@h@ket)[sl(8)])**2/np.prod(amp)**2
        rows=[]
        for strength in [0,.4]:
            electric=strength*c
            val,col=np.linalg.eigh(h+electric)
            start_energy=ket@electric@ket
            values=[]
            for t in TIMES:
                psi=col@(np.exp(-1j*val*t)*(col.T@ket))
                work=np.vdot(psi,(electric@psi)).real-start_energy
                kinetic=np.vdot(psi,h@psi).real
                assert abs(work+kinetic)<1e-11
                values.append(dict(t=t,p_face=np.linalg.norm(psi[sl(8)])**2,delta_electric=work))
            rows.append(dict(electric_strength=strength,initial_electric=start_energy,window=values))
        entries.append(dict(preparation=name,normalized_second_norm_sq=signature,gates=rows))
    return dict(physical_dimension=len(h),physical_closure_error=error,entries=entries)


def clean(v):
    if isinstance(v,dict):
        return {k:clean(x) for k,x in v.items()}
    if isinstance(v,list):
        return [clean(x) for x in v]
    if isinstance(v,(np.floating,float)):
        return float("%.12g"%v) if abs(v)>1e-24 else 0.
    return v


def compare(a,b):
    if isinstance(a,dict):
        return a.keys()==b.keys() and all(compare(a[k],b[k]) for k in a)
    if isinstance(a,list):
        return len(a)==len(b) and all(compare(x,y) for x,y in zip(a,b))
    if isinstance(a,str):
        return a==b
    return abs(a-b)<3e-12


def calculate():
    cfg=json.loads((HERE/"inputs.json").read_text(encoding="utf-8"))
    spacing=json.loads((HERE/cfg["equilibrium"]).read_text(encoding="utf-8"))["selected_spacing_in_s"]
    lengths=spacing*np.exp([cfg["strain"],-cfg["strain"]])
    amp=lengths*np.exp((1-lengths**2)/2)
    out={kind:run(kind,amp) for kind in ["doublet","sign"]}
    return clean(dict(four_link_group_configurations=len(HOL),edge_gains=amp.tolist(),**out))


if __name__=="__main__":
    parse=argparse.ArgumentParser()
    parse.add_argument("--check",action="store_true")
    args=parse.parse_args()
    result=calculate()
    path=HERE/"independent_results.json"
    if args.check:
        assert compare(result,json.loads(path.read_text(encoding="utf-8")))
        print("3590 independent check passed")
    else:
        path.write_text(json.dumps(result,indent=2)+"\n",encoding="utf-8")
