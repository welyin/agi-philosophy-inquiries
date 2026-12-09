"""Finite source/receiver planes and sign-reversed clock calibration."""
import argparse
import json
import math
from pathlib import Path

HERE=Path(__file__).resolve().parent
old=json.loads((HERE.parent/"3453"/"results.json").read_text(encoding="utf-8"))
bond=-2*old["integration"][-1]["massless_sea_gradient"]
pump=old["pump_gradient"]


def stiffness(n):
    return 4*pump-bond*(2+2*(n/(1+n*n))**2)


def lapse(u):
    n=1.
    h=u/3
    def slope(x):
        return -math.sqrt(stiffness(1)/stiffness(x))
    for _ in range(3):
        a=slope(n)
        b=slope(n+h*a/2)
        c=slope(n+h*b/2)
        d=slope(n+h*c)
        n+=h*(a+2*b+2*c+d)/6
    return n


def shoot(strength,extent,port,steps):
    # b=1, launch along +x with identical initial height and laboratory direction.
    def rhs(x,z,angle):
        r=math.hypot(x,z)
        n=lapse(strength/r)
        dn_dr=strength/r**2*math.sqrt(stiffness(1)/stiffness(n))
        p=(n-1)**2/(2*(1+n*n))
        dp=(n*n-1)/(1+n*n)**2
        grad=(2/n+port*dp/(1+port*p))*dn_dr/r
        tan=math.tan(angle)
        return tan, grad*(x*tan-z)
    step=2*extent/steps
    z,angle=1.,0.
    for it in range(steps):
        x=-extent+step*it
        a,b=rhs(x,z,angle)
        c,d=rhs(x+step/2,z+step*a/2,angle+step*b/2)
        e,f=rhs(x+step/2,z+step*c/2,angle+step*d/2)
        g,h=rhs(x+step,z+step*e,angle+step*f)
        z+=step*(a+2*c+2*e+g)/6
        angle+=step*(b+2*d+2*f+h)/6
    return z,angle


def run():
    cube=bond/(12*stiffness(1))
    clock=[]
    for u in (.04,.02,.01):
        estimate=(lapse(u)-lapse(-u)+2*u)/(2*u**3)
        clock.append({"u":u,"attractive":lapse(u),"reversed":lapse(-u),"odd_cubic":estimate})
    assert abs(clock[-1]["odd_cubic"]-cube)<3e-6
    out=[]
    for extent in (.5,2.):
        prediction=math.atan(extent)+extent/(1+extent**2)
        for strength in (.03,.015,.0075):
            rows={}
            for sign in (-1,1):
                rays=[shoot(sign*strength,extent,port,256) for port in (1,-1)]
                a,b=rays
                rows[str(sign)]={"positive_port_end":a,"negative_port_end":b,
                                 "delta_z":a[0]-b[0],"delta_angle":a[1]-b[1]}
                coarse=shoot(sign*strength,extent,1,128)
                assert max(abs(a[i]-coarse[i]) for i in range(2))<2e-9
            den=2*strength**2
            even=(rows["1"]["delta_angle"]+rows["-1"]["delta_angle"])/den
            shift=(rows["1"]["delta_z"]+rows["-1"]["delta_z"])/den
            out.append({"extent_over_impact":extent,"A_over_impact":strength,"rays":rows,
                        "even_delta_angle":even,"even_delta_height_over_b":shift,
                        "limit_angle":prediction,"limit_height":extent*prediction})
        assert abs(even-prediction)<.02 and abs(shift-extent*prediction)<.035
    return {"clock_cubic":cube,"clocks":clock,"finite_plane_rays":out}


def close(a,b):
    if isinstance(a,dict): return a.keys()==b.keys() and all(close(a[k],b[k]) for k in a)
    if isinstance(a,(list,tuple)): return len(a)==len(b) and all(close(x,y) for x,y in zip(a,b))
    return math.isclose(a,b,rel_tol=5e-8,abs_tol=4e-10)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--check",action="store_true")
    result=run()
    target=HERE/"independent_results.json"
    if p.parse_args().check:
        assert close(result,json.loads(target.read_text(encoding="utf-8")))
        print("3463 independent OK: cubic clock reversal and finite tangent launch")
    else:
        target.write_text(json.dumps(result,indent=2)+"\n",encoding="utf-8")
