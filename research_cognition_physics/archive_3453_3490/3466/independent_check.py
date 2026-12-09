"""Exact finite-q contact work and virtual particle-hole relaxation on the original band."""
import argparse
import json
import math
from pathlib import Path

import numpy as np

HERE=Path(__file__).resolve().parent
def read(path):
    return json.loads(path.read_text(encoding="utf-8"))
A=read(HERE.parent/"../archive_3387_3421/3417"/"results.json")[-1]["root"]["angle"]
PUMP=read(HERE.parent/"3453"/"inputs.json")["pump_hopping_times_n0"]


def kernel(size,backgrounds):
    k=2*np.pi*(np.arange(size)+.5)/size
    f=2*(np.cos(A)*np.sin(k)-np.sin(A)*np.sin(3*k))
    xy=f[:,None]**2+f[None,:]**2
    st=np.sin(k)**2
    costxy=(st[:,None]+st[None,:])/3
    mean_e=mean_ec=0.
    for z,sz in zip(f,st):
        energy=np.sqrt(xy+z*z)
        mean_e+=energy.mean()
        mean_ec+=np.mean(energy*(costxy+sz/3))
    eta=mean_e/mean_ec
    q=2*np.pi/size
    coeff=[]
    for n in backgrounds:
        norm=math.sqrt(2*(1+n*n))
        hb,hd=n*(1+n)/norm,n*(n-1)/norm
        db=(1+n)/norm+n*(1-n)/((1+n*n)*norm)
        dd=(n-1)/norm+n*(1+n)/((1+n*n)*norm)
        coeff.append((hb,hd,db,dd))
    data=np.zeros((len(coeff),2))
    for j,z in enumerate(f):
        jp=(j+1)%size
        zp=f[jp]
        e=np.sqrt(xy+z*z)
        ep=np.sqrt(xy+zp*zp)
        dot=(xy+z*zp)/(e*ep)
        w=2-eta*(costxy+st[j]/3)
        wp=2-eta*(costxy+st[jp]/3)
        for i,(hb,hd,db,dd) in enumerate(coeff):
            # Two flavors; the contact is expressed as a shift of the occupied unit vectors.
            path=(1-dot)*(db*db*(e+ep)+dd*dd*(w*e+wp*ep))
            den=(hb*hb+hd*hd*w)*e+(hb*hb+hd*hd*wp)*ep
            vertex=(hb*db+hd*dd*wp)*ep-(hb*db+hd*dd*w)*e
            relax=(1-dot)*vertex*vertex/den
            data[i]+=2*np.array([path.mean(),relax.mean()])/size
    pump=2*PUMP*(2*math.sin(q/2))**2
    ans=[]
    for n,(contact,relax) in zip(backgrounds,data):
        ans.append({"N":n,"sudden_work_kernel":contact+pump,"particle_hole_relaxation":relax,
                    "relaxed_stiffness_at_finite_q":(contact+pump-relax)/q**2})
    slope=(ans[2]["relaxed_stiffness_at_finite_q"]-ans[0]["relaxed_stiffness_at_finite_q"])/.004
    return {"length":size,"eta_from_same_flat_box":eta,"readings":ans,
            "beta_from_torque_and_stiffness":.5-slope/(4*ans[1]["relaxed_stiffness_at_finite_q"])}


def run():
    rows=[kernel(size,(.998,1.,1.002)) for size in (16,32,64,128)]
    assert all(r["readings"][1]["particle_hole_relaxation"]>0 for r in rows)
    assert abs(rows[-1]["beta_from_torque_and_stiffness"]-.47447422)<2e-4
    assert abs(rows[-1]["readings"][1]["relaxed_stiffness_at_finite_q"]-2.22143903)<.005
    return rows


def compare(a,b):
    if isinstance(a,dict): return a.keys()==b.keys() and all(compare(a[k],b[k]) for k in a)
    if isinstance(a,list): return len(a)==len(b) and all(compare(x,y) for x,y in zip(a,b))
    return math.isclose(a,b,abs_tol=1e-12,rel_tol=3e-8)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--check",action="store_true")
    output=run()
    file=HERE/"independent_results.json"
    if p.parse_args().check:
        assert compare(output,read(file))
        print("3466 independent OK: finite-q work, particle-hole line and vacuum-calibrated clock")
    else:
        file.write_text(json.dumps(output,indent=2)+"\n",encoding="utf-8")
