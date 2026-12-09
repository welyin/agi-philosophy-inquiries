"""Three exchange ports measured by moving sources and by finite-angle on-shell waves."""

import argparse
import json
import math
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
ETA = np.diag([1., -1., -1., -1.])
X = np.array([1., 2., 4., 8.])
EXCHANGE_M2, MASS, LIGHT_ENERGY = 4., 5., 2.


def dot(a, b):
    return a @ ETA @ b


def exchange(a, b, trace=1/3):
    return np.sum((ETA @ a @ ETA)*b)-trace*np.trace(ETA@a)*np.trace(ETA@b)


def divided_weights():
    return np.array([-64/np.prod(x-np.delete(X,i)) for i,x in enumerate(X)])


def monochromatic(x):
    q = math.sqrt(x)
    en = math.hypot(MASS,q/2)
    p = np.array([en,-q/2,0.,0.])
    pp = np.array([en,q/2,0.,0.])
    m = (np.outer(p,pp)+np.outer(pp,p)-ETA*(dot(p,pp)-MASS**2))/(2*MASS**2)
    light = []
    h = q/(2*LIGHT_ENERGY)
    c = math.sqrt(1-h*h)
    for direction in (1,-1):
        ki,kf = np.array([-h,0.,direction*c]),np.array([h,0.,direction*c])
        # Use the same perpendicular linear polarization at the two ends.
        e = np.array([0.,1.,0.])
        bi,bf = np.cross(ki,e),np.cross(kf,e)
        T = np.zeros((4,4))
        T[0,0] = (1+bf@bi)/2
        T[0,1:] = T[1:,0] = (np.cross(e,bi)+np.cross(e,bf))/2
        T[1:,1:] = T[0,0]*np.eye(3)-np.outer(e,e)-(np.outer(bi,bf)+np.outer(bf,bi))/2
        assert abs(np.trace(ETA@T))<1e-12 and np.max(abs(T[1,:]))<1e-12
        light.append(T)
    H = exchange(m,m)
    Bp,Bm = (exchange(m,T) for T in light)
    C = exchange(*light)
    d = x/(4*MASS**2)
    analytic = [2*(1+d)**2/3,(1+d)*c*c,(1+d)*c*c,4*c*c+2*h**4]
    assert np.allclose([H,Bp,Bm,C],analytic)
    return np.array([H,Bp,Bm,C])/(x+EXCHANGE_M2)


def ratio(ports):
    H,Bp,Bm,C=ports
    return 2*Bp*Bm/(H*C)


def geometry(aperture_error_degrees, velocity):
    delta=math.radians(aperture_error_degrees)
    p=np.array([1.,*velocity])
    a=np.array([1.,0.,0.,1.])
    b=np.array([1.,0.,math.sin(delta),-math.cos(delta)])
    m,la,lb=(np.outer(v,v) for v in (p,a,b))
    ports=np.array([exchange(m,m),exchange(m,la),exchange(m,lb),exchange(la,lb)])
    normalized=dot(p,p)**2*dot(a,b)**2/(2*dot(p,a)**2*dot(p,b)**2)
    corrected=normalized*ports[1]*ports[2]/(ports[0]*ports[3])
    assert abs(corrected-.75)<2e-14
    return {"ideal_formula_on_raw":ratio(ports),"with_kinematic_calibration":corrected}


def composite_points():
    nodes, weights=np.polynomial.legendre.leggauss(64)
    theta=(nodes+1)*math.pi/4
    s=4+np.tan(theta)**2
    jac=2*np.tan(theta)/np.cos(theta)**2*math.pi/4
    phase=np.sqrt(1-4/s)/(32*math.pi**2)
    p2=s/4-1
    # Orthogonal STF polarization has rotational mean (e:n n)^2 = 2/15.
    two=(8/15)*p2**2*phase
    scalar=(2/3)**2*phase
    def moments(grid):
        k=np.prod(grid/(s[:,None]+grid),axis=1)
        return (weights*jac*k)@np.array([two,scalar]).T
    i,j=moments(X)
    bm=math.sqrt(.5/(2*i/3+j))
    bl=1/(bm*i)
    out=[]
    for grid in (X,X/4):
        i,j=moments(grid)
        H,B,C=bm**2*(2*i/3+j),bm*bl*i,bl**2*i
        out.append({"H":H,"B":B,"C":C,"ratio":B*B/(2*H*C)})
    assert abs(out[0]["C"]-1.63319147)<1e-7
    return out


def calculate():
    weights=divided_weights()
    assert np.max(abs(weights@np.stack([X**i for i in range(3)],axis=1)))<1e-13
    rows=np.array([monochromatic(x) for x in X])
    kernel=64/np.prod(X+EXCHANGE_M2)
    moments=weights@rows
    r=EXCHANGE_M2/(4*LIGHT_ENERGY**2)
    ir=EXCHANGE_M2/(4*MASS**2)
    assert kernel>0
    assert np.allclose(moments/kernel,
                       [2*(1-ir)**2/3,(1-ir)*(1+r),(1-ir)*(1+r),4*(1+r)+2*r*r])
    apparent=ratio(moments)
    assert abs(apparent-75/82)<2e-13 and all(ratio(row)<.75 for row in rows)
    # Here the pure massive model supplies the known polarization and shape factors.
    d=X/(4*MASS**2)
    h2=X/(4*LIGHT_ENERGY**2)
    mixed=(1+d)*(1-h2)
    acceptance=np.stack([(1+d)**2,mixed,mixed,1-h2+h2**2/2],axis=1)
    reduced=rows/acceptance
    assert abs(ratio(weights@reduced)-.75)<1e-13
    return {"four_spacelike_transfers":X.tolist(),"mass_squared":EXCHANGE_M2,"target_mass":MASS,
            "photon_energy":LIGHT_ENERGY,"pointwise_apparent_ratios":[ratio(row) for row in rows],
            "filtered_H_Bplus_Bminus_Craw":moments.tolist(),
            "uncalibrated_filtered_ratio":apparent,"calibrated_filtered_ratio_for_this_pure_massive_model":ratio(weights@reduced),
            "spurious_min_massless_fraction":4*apparent-3,
            "independent_real_scalar_pair_calibration_and_holdout":composite_points(),
            "rest_geometry_30_degree_error":geometry(30,[0.,0.,0.]),
            "drifting_source_30_degree_error":geometry(30,[0.,.18,-.12])}


def rounded(x):
    if isinstance(x,dict):
        return {k:rounded(v) for k,v in x.items()}
    if isinstance(x,list):
        return [rounded(v) for v in x]
    return float(f"{x:.10g}")


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("--check",action="store_true")
    args=cli.parse_args()
    report=rounded(calculate())
    out=HERE/"independent_results.json"
    if args.check:
        assert report==json.loads(out.read_text(encoding="utf-8"))
        print("3317 independent source geometry and finite-angle checks passed")
    else:
        out.write_text(json.dumps(report,indent=2)+"\n",encoding="utf-8")
