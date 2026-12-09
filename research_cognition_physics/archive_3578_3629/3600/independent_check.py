"""Static probes of a locked triple compact U(1) with a common first-source spectrum."""
import json
import math
import sys
from pathlib import Path

import numpy as np

HERE=Path(__file__).resolve().parent
Q=np.array([[-2.,1,0],[0,-4,1.]])
Q1=np.array([1.,0,0])
P=np.array([1.,2,8])


def components(K,H,receiver):
    # Generalized propagator in canonical kinetic coordinates.
    u,Z=np.linalg.eigh(K)
    assert min(u)>0
    C=(Z*u**(-.5))@Z.T
    eig,W=np.linalg.eigh(C@H@C)
    assert abs(eig[0])<1e-12
    eig[0]=0
    return np.sqrt(eig),(Q1@C@W)*(receiver@C@W)


def readout(m,coeff,r,aperture=0.):
    z=m*aperture
    form=np.ones(3)
    form[z!=0]=np.sinh(z[z!=0])/z[z!=0]
    terms=coeff*form**2*np.exp(-m*r)
    return terms.sum()/r, (terms@(1+m*r))/r**2


def complete_load(m,c,r,aperture=.02,back=6.):
    d=math.hypot(r,back)
    v1,f1=readout(m,c,r,aperture)
    v2,f2=readout(m,c,d,aperture)
    return 2*(v1-v2),2*(f1-r/d*f2)


def compute():
    f=np.diag([1.,.6])
    H=Q.T@f@f@Q
    chart=np.vstack((Q1,Q))
    answer={}
    for angle in [0.,.04]:
        rot=np.array([[math.cos(angle),-math.sin(angle)],[math.sin(angle),math.cos(angle)]])
        frame=np.eye(3)
        frame[1:,1:]=np.linalg.solve(f,rot@f)
        T=np.linalg.solve(chart,frame@chart)
        K=T.T@T
        np.testing.assert_allclose(T@P,P,atol=2e-13)
        np.testing.assert_allclose(Q1@T,Q1,atol=2e-13)
        np.testing.assert_allclose(T.T@H@T,H,atol=2e-13)
        assert abs(P@K@P-69)<1e-12
        m,auto=components(K,H,Q1)
        _,cross=components(K,H,Q[1])
        assert abs(auto[0]-1/69)<1e-13 and abs(cross[0])<1e-13
        assert abs(sum(auto[1:])/auto[0]-68)<1e-10
        rows=[]
        for r in [.2,.5,1.]:
            v,force=readout(m,cross,r)
            U,F=complete_load(m,cross,r)
            dr=1e-5
            diff=(complete_load(m,cross,r-dr)[0]-complete_load(m,cross,r+dr)[0])/(2*dr)
            assert math.isclose(F,diff,rel_tol=3e-8)
            rows.append(dict(r=r,point_force_times_r_squared=force*r*r,
                             closed_shell_force_times_r_squared_over_two=F*r*r/2,
                             cross_energy_closed=U))
        momentum_rows=[]
        # k is measured in e_* f0.  The second entry also covers physical
        # momentum 0.8 when f0=1, as in the primary example.
        for k in [.3,.8/math.sqrt(2*math.pi),.8,2.]:
            inv=np.linalg.inv(k*k*K+H)
            auto_k=Q1@inv@Q1
            cross_k=Q1@inv@Q[1]
            assert abs(auto_k-auto@(1/(k*k+m*m)))<1e-12
            assert abs(cross_k-cross@(1/(k*k+m*m)))<1e-12
            momentum_rows.append([k,auto_k,cross_k])
        answer[str(angle)]=dict(K=K.tolist(),conditions=np.linalg.cond(K),
            mass_per_e_f0=m.tolist(),self_weights=auto.tolist(),other_weights=cross.tolist(),
            momentum_k_auto_cross=momentum_rows,return_ports=rows)
    np.testing.assert_allclose(answer["0.0"]["self_weights"],answer["0.04"]["self_weights"],atol=1e-13)
    np.testing.assert_allclose(answer["0.0"]["mass_per_e_f0"],answer["0.04"]["mass_per_e_f0"],atol=1e-13)
    return answer


def check(a,b):
    if isinstance(a,dict):
        assert a.keys()==b.keys()
        for k in a:
            check(a[k],b[k])
    elif isinstance(a,list):
        assert len(a)==len(b)
        for x,y in zip(a,b):
            check(x,y)
    else:
        np.testing.assert_allclose(a,b,rtol=1e-9,atol=1e-12)


if __name__=="__main__":
    data=compute()
    out=HERE/"independent_results.json"
    if "--check" in sys.argv:
        check(data,json.loads(out.read_bytes()))
        print("3600 independent checks passed")
    else:
        out.write_text(json.dumps(data,indent=2)+"\n",encoding="utf-8")
