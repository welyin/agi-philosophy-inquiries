"""Enclose angular derivatives of the straight-path sea throughout the 3417 rectangle."""
import argparse
import json
import math
from pathlib import Path
import runpy

import numpy as np


HERE=Path(__file__).resolve().parent
PREV=runpy.run_path(str(HERE.parent/"3417"/"independent_check.py"))
I=PREV["I"]
SBOX,DBOX=PREV["SBOX"],PREV["DBOX"]


def enclose(grid,s,D,epsilon_only=False):
    one,two,three,four,five,eight=map(I,[1.,2.,3.,4.,5.,8.])
    t=grid.t
    norm=(one+s*s).reciprocal()
    a=three+-(four*t)
    c=one+-(four*t)
    b=one+-(s*a)
    d=one+-(three*s*c)
    X=four*t*b*b*norm
    Xp=-(eight*t*b*(s+a)*norm)
    G=four*(one+-t)*d*d*norm
    Gp=-(eight*(one+-t)*d*(s+three*c)*norm)
    x,y,z=[X.axis(i) for i in range(3)]
    xp,yp,zp=[Xp.axis(i) for i in range(3)]
    gx,gy=G.axis(0),G.axis(1)
    gxp,gyp=Gp.axis(0),Gp.axis(1)
    s2=four*(one+-(three*s))*(one+-(three*s))*norm
    s2p=-(eight*(one+-(three*s))*(s+three)*norm)
    names=("epsilon_theta",) if epsilon_only else ("M_theta","epsilon_theta","F_theta","torque_D")
    out={k:I(0.) for k in names}
    for m in PREV["OLD"]["masses_squared"]():
        u2=I(m.lo/PREV["OLD"]["SCALE"],m.hi/PREV["OLD"]["SCALE"])
        g0=u2*D*D*norm
        m2=g0*(one+s)*(one+s)
        mdm=g0*(one+-(s*s))
        w=m2+x+y+z
        wp=two*mdm+xp+yp+zp
        iw=w.reciprocal()
        ie=w.sqrt().reciprocal()
        wlog=wp*iw
        half=I(.5)
        norm0=I(.25)*ie*iw
        gy_vertex=gyp+-(I(1.5)*gy*wlog)
        y_fraction=y*iw
        yp_fraction=yp*iw+-(y_fraction*wlog)
        eps_p=norm0*(gy_vertex*(one+-y_fraction)+-(gy*yp_fraction))
        if epsilon_only:
            out["epsilon_theta"]+=grid.integral(eps_p,1e7*(2e13/4e16))
            continue
        xy_fraction=x*iw*y_fraction
        xyp_fraction=(xp*y+x*yp)*iw*iw+-(two*xy_fraction*wlog)
        eps=norm0*gy*(one+-y_fraction)
        mag_p=norm0*((gxp*gy+gx*gy_vertex)*(one+-(five*xy_fraction)) + -(five*gx*gy*xyp_fraction))
        f_p=mag_p+-(s2*eps_p)+-(s2p*eps)
        tau_d=ie*(two*mdm+-(half*wp*m2*iw))*D.reciprocal()
        # The inherited summation term uses 6*cap/2e13. Scale only its alias allowance
        # down for the 320^3 grid, because exp(320*.12)-1 > 4e16.
        for key,value,cap in (("M_theta",mag_p,5e10),("epsilon_theta",eps_p,1e7),
                              ("F_theta",f_p,6e10),("torque_D",tau_d,2e4)):
            out[key]+=grid.integral(value,cap*(2e13/4e16))
    return out


def floating(theta,D,n=128):
    p=2*np.pi*np.arange(n//4+1)/n
    multiplicity=np.full(len(p),4/n)
    multiplicity[[0,-1]]=2/n
    i,j,k=np.ix_(multiplicity,multiplicity,multiplicity)
    weights=i*j*k
    ct,st=math.cos(theta),math.sin(theta)
    f=2*(ct*np.sin(p)-st*np.sin(3*p))
    g=2*(ct*np.cos(p)-3*st*np.cos(3*p))
    x,y,z=np.ix_(f*f,f*f,f*f)
    gx,gy,_=np.ix_(g*g,g*g,g*g)
    M=eps=0.
    for u in PREV["GOLD"]:
        w=(u*D*(ct+st))**2+x+y+z
        pref=weights*gy/(4*w**1.5)
        M+=(pref*gx*(1-5*x*y/w**2)).sum()
        eps+=(pref*(1-y/w)).sum()
    return {"M":M,"epsilon":eps,"F":M-4*(ct-3*st)**2*eps}


def run():
    grid=PREV["Grid"](320)
    all_bounds=enclose(grid,I(*SBOX),I(*DBOX))
    epsilon_cells=[]
    sgrid=np.linspace(*SBOX,5)
    dgrid=np.linspace(*DBOX,5)
    for slo,shi in zip(sgrid,sgrid[1:]):
        for dlo,dhi in zip(dgrid,dgrid[1:]):
            epsilon_cells.append(enclose(grid,I(slo,shi),I(dlo,dhi),True)["epsilon_theta"])
    all_bounds["epsilon_theta"]=I(min(x.lo for x in epsilon_cells),max(x.hi for x in epsilon_cells))
    vals={k:v.as_list() for k,v in all_bounds.items()}
    assert vals["M_theta"][1]<0<vals["F_theta"][0] and vals["epsilon_theta"][1]<0
    with (HERE.parent/"3417"/"independent_results.json").open(encoding="utf-8") as stream:
        inherited=json.load(stream)["certificate"]
    stiffness=I(*inherited["K_everywhere"])
    slope=all_bounds["torque_D"]+stiffness*I(*inherited["partial_D_F_everywhere"])*all_bounds["F_theta"].reciprocal()
    seeded_shift=I(-.5)*all_bounds["M_theta"]*stiffness.reciprocal()
    assert slope.lo>0
    centre_theta=.06346488749201
    centre_D=.63344563392817
    off=.0001
    minus=floating(centre_theta-off,centre_D)
    plus=floating(centre_theta+off,centre_D)
    return {"s":list(SBOX),"D":list(DBOX),"momentum_grid":320,"epsilon_parameter_subdivisions":[4,4],"full_rectangle":vals,
            "torque_slope_with_D_along_F_zero":slope.as_list(),
            "angle_shift_over_B2_at_joint_root":seeded_shift.as_list(),
            "zero_field_F_shift_over_B2_at_new_clamp":(all_bounds["F_theta"]*seeded_shift).as_list(),
            "inherited_K":inherited["K_everywhere"],"inherited_F_D":inherited["partial_D_F_everywhere"],
            "central_numerical_check":{"theta":centre_theta,"D":centre_D,"offset":off,
                "lower":minus,"upper":plus,
                "symmetric_slopes":{key:(plus[key]-minus[key])/(2*off) for key in plus}}}


def compare(a,b):
    if isinstance(a,dict):
        assert a.keys()==b.keys()
        for key in a: compare(a[key],b[key])
    elif isinstance(a,list):
        assert len(a)==len(b)
        for x,y in zip(a,b): compare(x,y)
    else:
        assert math.isclose(a,b,rel_tol=2e-8,abs_tol=2e-10),(a,b)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--check",action="store_true")
    args=cli.parse_args()
    results=run()
    target=HERE/"derivative_results.json"
    if args.check:
        compare(results,json.loads(target.read_text(encoding="utf-8")))
        print("3419 derivative --check passed")
    else:
        target.write_text(json.dumps(results,indent=2)+"\n",encoding="utf-8")
