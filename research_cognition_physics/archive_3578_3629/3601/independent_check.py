"""One-photon matrix elements of explicit directed walks, without a photon cutoff."""
import argparse
import json
from pathlib import Path

import numpy as np


HERE=Path(__file__).resolve().parent
Q=.6
ETA=.08
AREA=.01
MODE=(1,1,0)
WALKS=[[1],[2],[3],[2,3,-2,-3,1],[3,2,-3,-2,1]]


def profile(walk,k):
    loc=np.zeros(3,int)
    line=np.zeros(k.shape,complex)
    for signed_axis in walk:
        i=abs(signed_axis)-1
        step=np.zeros(3,int)
        step[i]=int(np.sign(signed_axis))
        line[:,i]+=step[i]*np.exp(-1j*(k@(loc+step/2)))
        loc=loc+step
    return line,loc


def run():
    base=json.loads((HERE.parent/"3594"/"inputs.json").read_text(encoding="utf-8"))
    geom=json.loads((HERE.parent/"3589"/"inputs.json").read_text(encoding="utf-8"))
    lengths=geom["equilibrium_bond"]*np.array(geom["axis_stretches"])
    gamma=lengths*np.exp((1-lengths**2)/2)
    shape=np.array(base["cells"])
    raw=np.array([x for x in np.ndindex(tuple(shape)) if any(x)])
    k=2*np.pi*raw/shape
    b=2*gamma*np.sin(k/2)
    w=np.linalg.norm(b,axis=1)
    unit=b/w[:,None]
    z=2*base["single_x_hop_work"]*gamma[0]**2/base["unit_charge"]**2
    coeff=np.sqrt(z)/(gamma*np.sqrt(2*np.prod(shape)*w[:,None]))
    def trans(f):
        return f-unit*np.sum(unit*f,axis=1)[:,None]
    projected=[]
    ends=[]
    for walk in WALKS:
        f,end=profile(walk,k)
        projected.append(trans(coeff*f))
        ends.append(end)
    p=np.array(projected)
    var=np.sum(abs(p)**2,axis=(1,2))
    loop=(p[3]-p[4])/2
    cov_by_k=np.sum(p[0].conj()*loop,axis=1)
    assert np.linalg.norm(cov_by_k)<2e-15
    assert np.allclose(var[3:],var[0]+np.linalg.norm(loop)**2)
    deb=np.exp(-.5*Q**2*var)
    j=.2*gamma**2/deb[:3]
    select=int(np.nonzero(np.all(raw==MODE,axis=1))[0][0])
    n=unit[select]
    ez=np.array([0.,0.,1.])
    inplane=np.cross(n,ez)
    rows=[]
    for name,jx,jy,eta in [
        ("matched",1,1,0),("x_plus",1.12,1,0),("y_minus",1,.92,0),
        ("both_longitudinal_tunings",1.12,.92,0),("two_loops",1,1,ETA),
        ("two_loops_reversed",1,1,-ETA),("x_and_loops",1.12,1,ETA)]:
        a=np.array([jx*j[0],jy*j[1],j[2],eta,-eta])
        mat=np.zeros_like(p[0])
        for amp,dw,path,end in zip(a,deb,p,ends):
            mat+=-1j*Q*amp*dw*np.expm1(1j*(k@end))[:,None]*path
        m1=inplane@mat[select]
        m2=ez@mat[select]
        curvature=2*(a[:3]*deb[:3]+np.array([np.sum(a[3:]*deb[3:]),0,0]))
        bound=2*np.sum(abs(a))
        # Same-ordered product of signed matching-gates. Odd arm removes even terms.
        remainder=np.sinh(AREA*bound)-AREA*bound
        window=[max(0.,AREA*abs(m2)-remainder)**2,(AREA*abs(m2)+remainder)**2]
        rows.append(dict(model=name,curvature=curvature.tolist(),sum_one_photon_coeff=np.linalg.norm(mat)**2,
                         selected_inplane_amp=[m1.real,m1.imag],selected_z_amp=[m2.real,m2.imag],
                         selected_inplane_prob_t2=abs(m1)**2,selected_z_prob_t2=abs(m2)**2,
                         rigor_z_joint_prob_lower_upper=window))
    pure,loops=rows[0],rows[4]
    assert np.linalg.norm(pure["curvature"]-2*.2*gamma**2)<2e-15
    assert pure["sum_one_photon_coeff"]<1e-25 and np.allclose(pure["curvature"],loops["curvature"])
    assert rows[3]["selected_z_prob_t2"]<1e-28 and loops["selected_z_prob_t2"]>0
    assert loops["rigor_z_joint_prob_lower_upper"][0]>rows[3]["rigor_z_joint_prob_lower_upper"][1]
    return dict(charge=Q,loop_each_amplitude=ETA,weak_drive_area=AREA,selected_winding=list(MODE),
                impedance=z,bare_j=j.tolist(),vacuum_variance_by_walk=var.tolist(),
                loop_variance=np.linalg.norm(loop)**2,max_covariance_per_mode=max(abs(cov_by_k)),rows=rows)


def clean(v):
    if isinstance(v,dict):
        return {k:clean(x) for k,x in v.items()}
    if isinstance(v,list):
        return [clean(x) for x in v]
    if isinstance(v,(float,np.floating)):
        return float("%.12g"%v) if abs(v)>1e-22 else 0.
    return v


def same(a,b):
    if isinstance(a,dict):
        return a.keys()==b.keys() and all(same(a[k],b[k]) for k in a)
    if isinstance(a,list):
        return len(a)==len(b) and all(same(x,y) for x,y in zip(a,b))
    if isinstance(a,str):
        return a==b
    return abs(a-b)<1e-12*max(abs(a),abs(b),1e-8)


if __name__=="__main__":
    parse=argparse.ArgumentParser()
    parse.add_argument("--check",action="store_true")
    args=parse.parse_args()
    result=clean(run())
    target=HERE/"independent_results.json"
    if args.check:
        assert same(result,json.loads(target.read_text(encoding="utf-8")))
        print("3601 independent check passed")
    else:
        target.write_text(json.dumps(result,indent=2)+"\n",encoding="utf-8")
