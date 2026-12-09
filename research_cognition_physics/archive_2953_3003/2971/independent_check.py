"""Resolve the four adopted electrodes individually; include pointer channel and discrimination."""
import argparse
import json
import math
from pathlib import Path

import numpy as np

HERE=Path(__file__).resolve().parent
C=40.; OFFSET=1.; SPACING=.5
J=.1; TL=.12; TR=.04


def four_charges(x,sgn):
    # lab coordinate order (x,y,z). Positive pole is at +d/2 on each neutral unit.
    centers=np.array([[0.,0.,0.],[x,0.,OFFSET]])
    pos=np.empty((2,2,3))
    for i in range(2):
        pos[i]=centers[i]+np.array([[0.,0.,-SPACING/2],[0.,0.,SPACING/2]])
    charge=np.array([[-1.,1.],[-sgn,sgn]])
    forces=np.zeros_like(pos)
    V=0.
    for i in range(2):
        for j in range(2):
            r=pos[1,j]-pos[0,i]
            L=np.linalg.norm(r)
            product=C*charge[0,i]*charge[1,j]
            F=product*r/L**3
            forces[1,j]+=F
            forces[0,i]-=F
            V+=product/L
    body=forces.sum(axis=1)
    torque=np.cross(pos-centers[:,None,:],forces).sum(axis=1)
    np.testing.assert_allclose(body.sum(axis=0),0,atol=2e-13)
    np.testing.assert_allclose((torque+np.cross(centers,body)).sum(axis=0),0,atol=2e-13)
    return V,body[1],torque[:,1]


def original_bank(N=131072):
    # Enumerate both independent binary settings, then use Wick inside each conditional source.
    k=(np.arange(N)+.5)*2*math.pi/N
    E=-2*J*np.cos(k)
    v=2*J*np.sin(k)
    f=1/(1+np.exp(E/np.where(v>0,TL,TR)))
    g=f*(1-f)*np.cos(k)
    def measure(n):
        m1=np.mean(n*np.exp(1j*k))
        m2=np.mean(n*np.exp(2j*k))
        db=n.mean()**2-abs(m1)**2
        # Actual and conditional E-current if instead only D=n0 n1 was recorded.
        return np.array([db,n.mean(),m1.real,m2.imag,
                         np.imag(n.mean()*m2-m1**2)])
    whole=measure(f)
    mixed=sum(measure(f+g*np.where(v>0,a,b)) for a in [-1,1] for b in [-1,1])/4
    np.testing.assert_allclose(whole[1:],mixed[1:],atol=4e-13)
    assert abs(whole[4]-.5*whole[3])<4e-13
    heat=-2*J**2*whole[3]
    return whole[0],mixed[0],heat


def root():
    lo,hi=1.32,1.38
    assert four_charges(lo,1)[0]*four_charges(hi,1)[0]<0
    for _ in range(48):
        mid=(lo+hi)/2
        if four_charges(mid,1)[0]>0: hi=mid
        else: lo=mid
    return (lo+hi)/2


def calculate():
    x=root()
    u,force,torque=four_charges(x,1)
    assert abs(u)<3e-13
    _,fopp,topp=four_charges(x,-1)
    np.testing.assert_allclose(fopp,-force,atol=1e-13)
    np.testing.assert_allclose(topp,-torque,atol=1e-13)
    gaussian,mixture,heat=original_bank()
    pe,qe=2*gaussian,2*mixture
    delta_parity=2*(qe-pe)
    mean_force_a=(2*pe-1)*force
    mean_force_b=(2*qe-1)*force
    # gamma is the overlap of pure parity pointer states, assumed real & calibrated.
    gamma=1-2e-7/heat
    sharp_discriminant=(math.sqrt(pe*(1-qe))-math.sqrt(qe*(1-pe)))**2
    cases={}
    for name,g in [("strong",0.),("heat_preserving_to_2e_minus7",gamma)]:
        fidelity_deficit=(1-g*g)*sharp_discriminant
        bound=math.ceil(math.log(1-(1-2*.01)**2)/math.log1p(-fidelity_deficit))
        cases[name]={
            "pointer_overlap":g,"heat_after_parity_pointer":g*heat,
            "heat_after_double_only_pointer":(1+g)*heat/2,
            "single_shot_max_source_distinguishability":abs(pe-qe)*math.sqrt(1-g*g),
            "necessary_independent_copies_for_equal_prior_1pct_error":bound,
        }
    return {"x_zero":x,"four_charge_unit_parity":{"energy":u,"force_on_moving_unit":force.tolist(),
            "torques_y_about_each_unit_center":torque.tolist()},
            "incoming_double_occupancies":[gaussian,mixture],"mean_parities":[2*pe-1,2*qe-1],
            "old_heat":heat,"fixed_geometry_x_force":[float(mean_force_a[0]),float(mean_force_b[0])],
            "mix_minus_gaussian_force_on_moving_unit":(delta_parity*force).tolist(),
            "mix_minus_gaussian_intrinsic_torque_y":(delta_parity*torque).tolist(),
            "pointer_tests":cases}


def compare(a,b):
    if isinstance(a,dict):
        assert a.keys()==b.keys()
        for k in a: compare(a[k],b[k])
    elif isinstance(a,int):
        assert a==b
    else:
        np.testing.assert_allclose(a,b,rtol=2e-11,atol=2e-12)


if __name__=="__main__":
    parser=argparse.ArgumentParser();parser.add_argument("--check",action="store_true")
    args=parser.parse_args();path=HERE/"independent_results.json"; out=calculate()
    if args.check:
        compare(out,json.loads(path.read_text(encoding="utf8")))
        print("2971 individual charges, wall torque and parity-read disturbance checked")
    else:path.write_text(json.dumps(out,indent=2)+"\n",encoding="utf8")
