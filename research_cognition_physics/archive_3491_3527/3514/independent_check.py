"""Zero-field dipole spectra of all three-dimensional relay orbitals, followed by a real flux."""
import argparse
import json
import math
from pathlib import Path
import numpy as np

HERE=Path(__file__).resolve().parent
C=json.loads((HERE/"independent_inputs.json").read_bytes())
P=json.loads((HERE/C["primary"]).read_bytes())
PAULI=(np.array([[0,1],[1,0]]),np.array([[0,-1j],[1j,0]]),np.diag([1,-1]))


def device(m, d, u, B):
    g=math.sqrt(P["matched_arm_strength_squared_over_d"]*d)
    h=P["h_over_d"]*d
    counter=24*g*g*(d*d-h*h)/(d*(d*d-2*h*h))
    coords=[np.zeros(3)]
    bonds=[]
    identity=np.eye(2)
    for i,j,normal in ((0,1,2),(1,2,0),(2,0,1)):
        ex,ey=np.eye(3)[[i,j]]
        for a,b in ((ex,ey),(ey,-ex),(-ex,-ey),(-ey,ex)):
            t=len(coords)
            coords.extend([a,a+b,b])
            bonds.extend([(0,t,-g*identity),(t,t+1,-h*identity),(t+1,t+2,-h*identity),
                          (t+2,0,1j*g*PAULI[normal])])
    pos=np.asarray(coords)*[math.exp(u),1,1]
    A=np.diag(np.repeat([1+m+counter]+[1+m+d]*(len(pos)-1),2)).astype(complex)
    AB=np.zeros_like(A)
    for start,end,hopping in bonds:
        area=(pos[start,0]*pos[end,1]-pos[start,1]*pos[end,0])/2
        link=hopping*np.exp(1j*B*area)
        src=slice(2*start,2*start+2)
        dst=slice(2*end,2*end+2)
        A[dst,src]=link
        A[src,dst]=link.conj().T
        AB[dst,src]=1j*area*link
        AB[src,dst]=AB[dst,src].conj().T
    return A,AB,np.repeat(pos,2,axis=0)


def outcome(m,d,u):
    A,AB,pos=device(m,d,u,0.)
    vals,v=np.linalg.eigh(A)
    z0=vals[0]
    assert max(abs(vals[:2]-(1+m))) < 1e-12 and vals[2]>z0
    low=v[:,:2]
    chosen=low@low[0,:].conj()
    chosen/=np.linalg.norm(chosen)
    lines=[abs(v.conj().T@(chosen*(pos[:,0]+sg*1j*pos[:,1])/math.sqrt(2)))**2 for sg in (1,-1)]
    diff=lines[0]-lines[1]
    freq=np.log(vals/z0)
    mag=float(np.expm1(freq)@diff/2)
    naive=float(freq@diff/2)
    direct=float(-(chosen.conj()@(AB@chosen)).real/z0)
    check1=-(low.conj().T@AB@low)/z0
    assert abs(mag-direct)<1e-12 and abs(np.linalg.eigvalsh(check1)[-1]-abs(mag))<2e-12
    step=C["magnetic_step"]
    valsB,vB=np.linalg.eigh(device(m,d,u,step)[0])
    roots=abs(vB[0,:2])**2
    sign_index=np.argmax(roots)
    magB=(np.log(valsB[1-sign_index])-np.log(valsB[sign_index]))/(2*step)
    assert abs(mag-magB)<2e-8
    return {"mass":m,"d":d,"strain":u,"magnetic_moment_from_zero_field":mag,
            "weak_flux_signed_moment":float(magB),"naive_continuous_time_weight":naive,
            "source_transition_weight_sums":[float(x.sum()) for x in lines],
            "energy_window_to_include_all_lines":float(freq[-1])}


def compute():
    data=[]
    for d in P["relay_detunings"]:
        for m in C["mass_tests"]:
            base=outcome(m,d,0.)
            held=outcome(m,d,C["strain"])
            assert abs(held["magnetic_moment_from_zero_field"]-
                       math.exp(C["strain"])*base["magnetic_moment_from_zero_field"])<1e-11
            data.extend([base,held])
    return data


def same(x,y):
    if isinstance(x,list):
        return len(x)==len(y) and all(same(a,b) for a,b in zip(x,y))
    if isinstance(x,dict):
        return x.keys()==y.keys() and all(same(x[k],y[k]) for k in x)
    return math.isclose(x,y,abs_tol=3e-9,rel_tol=1e-7)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    check=parser.parse_args().check
    r=compute()
    path=HERE/"independent_results.json"
    if check:
        assert same(r,json.loads(path.read_bytes()))
        print("3514 zero-field chiral spectrum, flux and strained area verified")
    else:
        path.write_text(json.dumps(r,indent=2)+"\n",encoding="utf8")
