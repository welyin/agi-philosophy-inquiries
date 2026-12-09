"""YZ LiNbO3 half-space, fixed acoustic spectroscopy constants and a held-out delay line."""
import argparse
import json
import math
from pathlib import Path

import numpy as np

HERE=Path(__file__).resolve().parent
RHO=4636.
# C11,C13,C14,C33,C44 [GPa], e22,e15,e31,e33 [C/m2] from Ogi table III.
VALUE=np.array([199.5,67.67,8.7,235.2,59.48,2.39,3.65,.31,1.72])
ERROR=np.array([.20,.26,.2,.4,.04,.03,.03,.04,.18])
EPS=np.diag([398.9,232.0])*.1
VAC=.88541878128   # eps0 in the same scaled potential units
LY=np.array([[1,0,0],[0,0,0],[0,1,0],[0,0,1],[0,0,0]])
LZ=np.array([[0,0,0],[0,1,0],[1,0,0],[0,0,0],[0,0,1]])


def surface(v,constants):
    c11,c13,c14,c33,c44,e22,e15,e31,e33=constants
    c=np.array([[c11,c13,-c14],[c13,c33,0],[-c14,0,c44]])
    piezo=10*np.array([[e22,0,e15],[e31,e33,0]])
    elastic=np.block([[c,piezo.T],[piezo,-EPS]])
    a=LY.T@elastic@LY
    b=LY.T@elastic@LZ
    d=LZ.T@elastic@LZ-np.diag([1.,1.,0])*RHO*v*v*1e-9
    companion=np.block([[np.zeros((3,3)),np.eye(3)],[-np.linalg.solve(a,d),-np.linalg.solve(a,b+b.T)]])
    p,vectors=np.linalg.eig(companion)
    choose=p.imag>1e-8
    assert sum(choose)==3
    p=p[choose]
    w=vectors[:3,choose]
    traction=a@(w*p)+b@w
    z=-1j*traction@np.linalg.inv(w)
    assert np.max(abs(z-z.conj().T))<3e-10
    return z,p


def velocity(constants,shorted):
    def det(v):
        z,_=surface(v,constants)
        zb=z[:2,:2] if shorted else z-np.diag([0.,0.,VAC])
        return np.linalg.det(zb).real
    vmax=math.sqrt(constants[4]*1e9/RHO)
    lo,hi=.75*vmax,(.995 if any(constants[5:]) else .975)*vmax
    vals=np.array([det(v) for v in np.linspace(lo,hi,16)])
    assert sum(vals[:-1]*vals[1:]<0)==1
    sign=det(lo)
    for _ in range(50):
        mid=(lo+hi)/2
        if sign*det(mid)>0:lo=mid
        else:hi=mid
    return (lo+hi)/2


def predict(constants):
    vf,vs=[velocity(constants,s) for s in [False,True]]
    return np.array([vf,vs,200*(vf-vs)/vf])


def run():
    data=predict(VALUE)
    passive=VALUE.copy()
    passive[5:]=0
    uncoupled=predict(passive)
    assert abs(uncoupled[0]-uncoupled[1])<1e-8
    slopes=[]
    for j,width in enumerate(ERROR):
        change=np.eye(len(ERROR))[j]*width
        slopes.append((predict(VALUE+change)-predict(VALUE-change))/2)
    vfree,k2=3492.,4.35
    short_derived=vfree*(1-k2/200)
    ref=np.array([vfree,short_derived,k2])
    _,p=surface(data[0],VALUE)
    return {"predicted_free_mps_short_mps_K2percent":data.tolist(),
            "setting_all_piezo_coefficients_to_zero":uncoupled.tolist(),
            "measured_free_mps_and_K2percent":[vfree,k2],
            "inferred_short_central_mps":short_derived,
            "calc_minus_data_free_short_K2percent":(data-ref).tolist(),
            "coefficient_half_differences":np.array(slopes).tolist(),
            "sum_absolute_sensitivity_at_table_errors":abs(np.array(slopes)).sum(axis=0).tolist(),
            "max_e_fold_depth_over_wavelength":1/(2*math.pi*min(p.imag)),
            "extra_2500um_delay_free_ns":2.5e6/data[0],"extra_2500um_delay_open_short_difference_ns":2.5e6*(1/data[1]-1/data[0])}


def compare(a,b):
    if isinstance(a,dict):
        assert a.keys()==b.keys()
        for k in a:compare(a[k],b[k])
    elif isinstance(a,list):
        assert len(a)==len(b)
        for x,y in zip(a,b):compare(x,y)
    else:assert math.isclose(a,b,rel_tol=1e-8,abs_tol=5e-10),(a,b)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    args=parser.parse_args()
    payload=run()
    file=HERE/"independent_results.json"
    if args.check:
        compare(payload,json.loads(file.read_text(encoding="utf8")))
        print("3385 YZ Rayleigh wave and published delay-line comparison verified")
    else:
        file.write_text(json.dumps(payload,indent=2,allow_nan=False)+"\n",encoding="utf8")
