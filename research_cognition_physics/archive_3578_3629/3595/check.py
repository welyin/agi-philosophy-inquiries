"""Electric integer basis; all link updates, both virtual partners, and a mobile charge."""
import argparse
import itertools
import json
from pathlib import Path

import numpy as np


HERE=Path(__file__).resolve().parent
CFG=json.loads((HERE/"inputs.json").read_text(encoding="utf-8"))
CYCL=np.array([[1,1,1,1,0,0,0],[-1,0,0,0,1,1,1]])
ROUTES=[[(0,1),(1,1),(2,1),(3,1)],[(4,1),(5,1),(6,1),(0,-1)]]
VERTS=[(0,1),(1,2),(2,3),(3,0),(0,4),(4,5),(5,1)]
ANCHORS=[[0,1,2,3],[0,4,5,1],[0,1]]
PHI=2*np.pi/3


def face_matrix(ab,detuning,flux):
    h=np.diag([0.,detuning,detuning,detuning]).astype(complex)
    for i,t in enumerate(list(ab)*2):
        j=(i+1)%4
        h[j,i]=-t*np.exp(1j*flux*(i==3))
        h[i,j]=h[j,i].conjugate()
    return h


def cold(ab,detuning,label):
    h=face_matrix(ab,detuning,label*PHI)
    val,vec=np.linalg.eigh(h)
    e=val[0]
    d=e-detuning
    a,b=ab
    numerator=a*a*(d*d-a*a)+b*b*(d*d-b*b)+2*a*a*b*b*np.cos(label*PHI)
    assert abs(e-numerator/(d*(d*d-a*a-b*b)))<1e-10
    return e,vec[:,0],val[1]-e


def face_coeff(ab,detuning):
    e0,state,gap0=cold(ab,detuning,0)
    e1,_,gap1=cold(ab,detuning,1)
    k=(e1-e0)*2/3
    return dict(K=k,K_fourth=2*np.prod(ab)**2/detuning**3,ground_zero=e0,
                min_gap=min(gap0,gap1),off_anchor_probability=1-abs(state[0])**2)


def physical(t,detuning):
    labels=list(itertools.product(range(3),range(3),range(4),range(4),range(2)))
    ids={k:i for i,k in enumerate(labels)}
    dim=len(ids)
    hops=[np.zeros((dim,dim)) for _ in range(3)]
    diag=[np.zeros(dim) for _ in range(2)]
    electric=np.zeros((dim,7),int)
    cplus=[]
    for cycle in CYCL:
        cplus.append(np.zeros((dim,dim)))
    amp=[[t[0],t[1]],[t[2],t[0]]]
    for i,(l,m,r,s,c) in enumerate(labels):
        state=(l,m,r,s,c)
        fields=CYCL.T@np.array([l,m])
        pos=[r,s]
        for j,p in enumerate(pos):
            for edge,sign in ROUTES[j][:p]:
                fields[edge]+=sign
            diag[j][i]=detuning*(p!=0)
            nxt=list(state)
            nxt[2+j]=(p+1)%4
            nxt[j]=(nxt[j]+int(p==3))%3
            k=ids[tuple(nxt)]
            hops[j][k,i]=hops[j][i,k]=-amp[j][p%2]
            nxt=list(state)
            nxt[j]=(nxt[j]+1)%3
            cplus[j][ids[tuple(nxt)],i]=1
        fields[0]+=c
        electric[i]=fields%3
        divergence=np.zeros(6,int)
        for field,(source,target) in zip(fields,VERTS):
            divergence[source]+=field
            divergence[target]-=field
        # The three physical strings have divergence +3 at A minus the three current destinations.
        divergence[0]-=3
        for n,p in enumerate([r,s,c]):
            divergence[ANCHORS[n][p]]+=1
        assert np.all(divergence%3==0) and np.all(divergence==0)
        if not c:
            nxt=list(state)
            nxt[4]=1
            k=ids[tuple(nxt)]
            hops[2][k,i]=hops[2][i,k]=-t[0]
    components=[hops[j]+np.diag(diag[j]) for j in range(2)]+[hops[2]]
    return np.array(labels),components,electric,cplus


def flux_state(labels,t,detuning,flux,cargo):
    a,b=flux
    _,u,_=cold([t[0],t[1]],detuning,a)
    _,v,_=cold([t[2],t[0]],detuning,b)
    l,m,r,s,c=labels.T
    # A positive cycle shift has this state's eigenvalue exp(+i Phi).
    return np.exp(-1j*PHI*(a*l+b*m))/3*u[r]*v[s]*cargo[c]


def expectation(psi,op):
    return np.vdot(psi,op@psi).real


def calculate():
    assert CFG["group_order"]==3
    rad=json.loads((HERE/CFG["spacing_source"]).read_text(encoding="utf-8"))["selected_spacing_in_s"]
    lengths=rad*np.array(CFG["length_factors_xyz"])
    t=lengths*np.exp((1-lengths**2)/2)
    pairs=[[t[0],t[1]],[t[2],t[0]]]
    static=[[face_coeff(ab,d) for ab in pairs] for d in CFG["ring_detunings"]]
    d=CFG["working_detuning"]
    keys,components,elec,w=physical(t,d)
    h0=sum(components)
    owner=[np.array([1.,0]),np.array([0.,1.])]
    plus=np.array([1.,1.])/np.sqrt(2)
    # A negative electric angle changes the eigenphase of the positive Wilson shifts by (+1,-1).
    kick=np.exp(-1j*PHI*elec[:,0])
    kick_rows=[]
    for src in CFG["paired_flux_before_kick"]:
        target=[src[0]+1,src[1]-1]
        state=flux_state(keys,t,d,src,plus)
        ref=flux_state(keys,t,d,target,plus)
        assert np.linalg.norm(h0@state-expectation(state,h0)*state)<1e-10
        after=kick*state
        for op,label in zip(w,target):
            assert np.linalg.norm(op@after-np.exp(1j*PHI*label)*after)<1e-11
        delta=[expectation(after,op)-expectation(state,op) for op in components]
        ground=[cold(ab,d,v)[0]-cold(ab,d,u)[0] for ab,u,v in zip(pairs,src,target)]
        proj=abs(np.vdot(ref,after))**2
        assert abs(delta[2]-1.5*t[0])<1e-10 and all(np.array(delta[:2])+1e-12>=ground)
        kick_rows.append(dict(initial_flux=src,final_flux=target,cold_ring_work=ground,
                              sudden_work_by_role=delta,work_total=sum(delta),
                              prob_all_ground=proj,cargo_antibonding=0.75))
    electric=CFG["electric_coefficient"]*(1-np.cos(PHI*elec)).sum(axis=1)
    he=h0+np.diag(electric)
    evals,evecs=np.linalg.eigh(he)
    autonomous=[]
    for sitename,cargo in zip(["A","B"],owner):
        psi=flux_state(keys,t,d,[0,0],cargo)
        start=np.array([expectation(psi,h) for h in components]+[np.vdot(psi,electric*psi).real])
        coeff=evecs.T@psi
        rows=[]
        for time in CFG["times"]:
            ket=evecs@(np.exp(-1j*time*evals)*coeff)
            delta=np.array([expectation(ket,h) for h in components]+[np.vdot(ket,electric*ket).real])-start
            assert abs(delta.sum())<2e-10
            mag=[np.vdot(ket,op@ket) for op in w]
            rows.append(dict(time=time,p_B=np.sum(abs(ket[keys[:,4]==1])**2),sin_faces=[z.imag for z in mag],
                             cos_faces=[z.real for z in mag],change_by_xy_zx_cargo_electric=delta.tolist()))
        autonomous.append(dict(initial_site=sitename,initial_energy_by_role=start.tolist(),rows=rows))
    # Prepare three actual closed electric strings and then translate the open cargo.
    triad=[]
    for c in [0,1]:
        psi=np.zeros(len(keys))
        for l,m in [(1,0),(2,0),(1,1)]:
            psi[np.all(keys==[l,m,0,0,c],axis=1)]=1/np.sqrt(3)
        rates=[np.vdot(psi,1j*(he@(op@psi)-op@(he@psi))).imag for op in w]
        read=[]
        coeff=evecs.T@psi
        for time in [.05,.25,.6,1.2]:
            ket=evecs@(np.exp(-1j*time*evals)*coeff)
            read.append(dict(time=time,sin_faces=[np.vdot(ket,op@ket).imag for op in w]))
        triad.append(dict(open_charge_site=c,initial_mean_energy=expectation(psi,he),
                          initial_cos=[expectation(psi,op) for op in w],
                          initial_sin_slopes=rates,windows=read))
    assert np.allclose(np.subtract(triad[1]["initial_sin_slopes"],triad[0]["initial_sin_slopes"]),
                       CFG["electric_coefficient"]*np.array([-.5,.5]))
    assert abs(triad[0]["initial_mean_energy"]-triad[1]["initial_mean_energy"])<1e-12
    return dict(gains_xyz=t.tolist(),length_xyz=lengths.tolist(),static_per_detuning_xy_zx=static,
                dimension=len(keys),shared_link_kick=kick_rows,autonomous=autonomous,oriented_triad=triad)


def clean(v):
    if isinstance(v,dict):
        return {k:clean(w) for k,w in v.items()}
    if isinstance(v,list):
        return [clean(w) for w in v]
    if isinstance(v,(float,np.floating)):
        return round(float(v),10)
    return v


def compare(a,b):
    if isinstance(a,dict):
        return a.keys()==b.keys() and all(compare(a[k],b[k]) for k in a)
    if isinstance(a,list):
        return len(a)==len(b) and all(compare(x,y) for x,y in zip(a,b))
    if isinstance(a,str):
        return a==b
    return abs(a-b)<2e-9


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    args=parser.parse_args()
    out=clean(calculate())
    path=HERE/"results.json"
    if args.check:
        assert compare(out,json.loads(path.read_text(encoding="utf8")))
        print("3595 check passed")
    else:
        path.write_text(json.dumps(out,indent=2)+"\n",encoding="utf8")
