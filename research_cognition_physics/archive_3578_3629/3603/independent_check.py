"""Three elementary cycles share one real orbital and one mobile charge."""
import argparse
import json
from pathlib import Path
import numpy as np


HERE=Path(__file__).resolve().parent
AXES=[(1,2),(2,0),(0,1)]
STEP=.12
H=.12
T=.001


def routes(reflect):
    loops=[]
    for n,(i,j) in enumerate(AXES):
        e=np.eye(3,dtype=int)
        s=-1 if n==0 and reflect else 1
        points=s*np.array([np.zeros(3,int),e[i],e[i]+e[j],e[j]])
        loops.append(points)
    return loops


def matrix(a,phi,extra):
    mat=np.zeros((10,10),complex)
    edge=[]
    for f,(i,j) in enumerate(AXES):
        ids=[0,1+3*f,2+3*f,3+3*f]
        row=[]
        for t,(v,src,dst) in enumerate(zip([a[i],a[j]]*2,ids,ids[1:]+ids[:1])):
            value=-v*np.exp(1j*(phi[f]/4+extra[f,t]))
            mat[dst,src]=value
            mat[src,dst]=value.conjugate()
            part=np.zeros_like(mat)
            part[dst,src]=1j*value
            part[src,dst]=part[dst,src].conjugate()
            row.append(part)
        edge.append(row)
    return mat,edge


def expectation(v,h):
    return np.vdot(v,h@v).real


def run():
    spec=json.loads((HERE/"inputs.json").read_text(encoding="utf-8"))
    source=json.loads((HERE/spec["registered_cargo"]).read_text(encoding="utf-8"))
    field=json.loads((HERE/spec["registered_field"]).read_text(encoding="utf-8"))
    q=source["charge"]; shape=np.array(source["shape"]); gamma=np.array(field["gamma"])
    elec=np.array(field["electric_coefficients"])
    a=source["ring_bare_hop"]*np.exp(-q*q*np.array(source["link_variance"])/2)
    wh=(0,0,8)
    k=2*np.pi*np.array(wh)/shape
    omega=np.linalg.norm(2*gamma*np.sin(k/2))
    results=[]
    for name,signs,reflect in [("reference",[1,1,1],False),("middle_reversed",[1,-1,1],False),
                                ("face_moved",[1,1,1],True)]:
        phi=np.array(signs)*np.pi/2
        loops=routes(reflect)
        base,parts=matrix(a,phi,np.zeros((3,4)))
        ev,g=np.linalg.eigh(base)
        g=g[:,0]
        flux=[]
        for n in range(3):
            st=np.eye(3)[n]*STEP
            high=matrix(a,phi+st,np.zeros((3,4)))[0]
            low=matrix(a,phi-st,np.zeros((3,4)))[0]
            difference=expectation(g,high-low)
            current=difference/(8*np.sin(STEP/4))
            assert np.max(np.abs(np.array([expectation(g,h) for h in parts[n]])-current))<3e-14
            flux.append(current)
        direct=np.zeros(3,complex); pred=np.zeros(3,complex)
        ext=np.zeros((3,4))
        for n,coords in enumerate(loops):
            for j,(start,end) in enumerate(zip(coords,np.roll(coords,-1,axis=0))):
                v=end-start
                mid=(end+start)/2
                direct+=expectation(g,parts[n][j])*v*np.exp(-1j*k@mid)
                ext[n,j]=q*H*v[1]*np.cos(k@mid)
            i,j=AXES[n]
            center=coords.mean(axis=0)
            e=np.eye(3)
            pred+=flux[n]*2j*np.exp(-1j*k@center)*(e[i]*np.sin(k[j]/2)-e[j]*np.sin(k[i]/2))
        assert np.linalg.norm(pred-direct)<3e-14
        amp=q*np.sqrt(elec)*direct/np.sqrt(2*omega)
        pol=[np.array(v)/np.sqrt(2) for v in [[1,1,0],[1,-1,0],[1,1j,0],[1,-1j,0]]]
        rates=[abs(np.vdot(v,amp))**2 for v in pol]
        circular=(rates[2]-rates[3])/(rates[2]+rates[3])
        grad=expectation(g,matrix(a,phi,ext)[0]-matrix(a,phi,-ext)[0])
        exp_grad=2*flux[0]*(np.sin(q*H)-np.sin(q*H*np.cos(k[2])))*(-1 if reflect else 1)
        assert abs(grad-exp_grad)<1e-14
        # Odd branch of a pair of coherent signed hopping gates, field paused during their area T.
        # Ring graph max row sum <=6 tau; center hopping contributes 2 sum_i |J_i|.
        bound=6*source["ring_bare_hop"]+2*np.sum(source["corner_transport_bare"])
        # Bound only terms that actually populate the target oscillator, all other field states allowed.
        # Dyson n-product: telescoping after replacing each H by its diagonal in its vacuum projector.
        # Any one link produces amplitude <= q sqrt(max U /(2 V omega)).
        allowed=bound*q*np.sqrt(max(elec)/(2*np.prod(shape)*omega))
        rem=allowed*T*(np.cosh(bound*T)-1)
        finite=[]
        for rate in rates:
            moment=T*np.sqrt(rate/np.prod(shape))
            finite.append([max(0,moment-rem)**2,(moment+rem)**2])
        results.append(dict(name=name,elastic_levels=np.where(abs(ev)<1e-13,0.,ev).tolist(),currents_xyz=flux,
                            frozen_signed_works=[8*np.sin(STEP/4)*x for x in flux],
                            volume_times_rate_linear_plus_minus_circular_plus_minus=rates,
                            circular_fraction=circular if abs(circular)>1e-12 else 0.,standing_gradient_signed_work=grad,
                            finite_joint_ranges=finite))
    assert np.allclose(results[0]["elastic_levels"],results[1]["elastic_levels"])
    assert np.allclose(results[0]["currents_xyz"],results[2]["currents_xyz"])
    assert results[0]["finite_joint_ranges"][0][1]<results[1]["finite_joint_ranges"][0][0]
    return dict(winding=list(wh),frequency=omega,h=H,calibration_step=STEP,weak_gate=T,
                rows=results)


def clean(z):
    if isinstance(z,dict):
        return {k:clean(i) for k,i in z.items()}
    if isinstance(z,list):
        return [clean(i) for i in z]
    if isinstance(z,(float,np.floating)):
        return float("%.12g"%z) if abs(z)>1e-22 else 0.
    return z


def same(a,b):
    if isinstance(a,dict):
        return a.keys()==b.keys() and all(same(a[k],b[k]) for k in a)
    if isinstance(a,list):
        return len(a)==len(b) and all(same(x,y) for x,y in zip(a,b))
    if isinstance(a,str):
        return a==b
    return abs(a-b)<1e-9*max(abs(a),abs(b),1e-20)+1e-22


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    args=parser.parse_args()
    out=clean(run())
    path=HERE/"independent_results.json"
    if args.check:
        assert same(out,json.loads(path.read_text(encoding="utf-8")))
        print("3603 independent check passed")
    else:
        path.write_text(json.dumps(out,indent=2)+"\n",encoding="utf-8")
