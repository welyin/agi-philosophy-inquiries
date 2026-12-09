"""Reaction on a spherical clamp from finite force contacts, by two independent methods."""
import argparse
import json
import math
from pathlib import Path


HERE = Path(__file__).resolve().parent
CFG = {"d":.25,"gap":4.8,"lambda":2e5,"mu":1e5,"rho":1e7,"contact_radius":.05,
       "clamp_radius":8.,"frequency_arguments_kR":[0.,2.,3.5,5.5,7.]}


def j1(x):
    if abs(x)<.06:
        return x*(1/3-x*x/30+x**4/840-x**6/45360+x**8/3991680)
    return math.sin(x)/x**2-math.cos(x)/x


def reaction_by_reciprocity(c,k,force):
    d,a,R=(c[p] for p in ("d","contact_radius","clamp_radius"))
    if k==0:
        return -d*force
    return -2*force*R*j1(k*d/2)/j1(k*R)*(3*j1(k*a)/(k*a))


def reaction_by_direct_ode(c,k,force):
    # Radial projection of the actual volume body forces on the two contact balls.
    distance=c["d"]/2
    a,R=c["contact_radius"],c["clamp_radius"]
    volume=4*math.pi*a**3/3
    def radial_force(r):
        if not distance-a < r < distance+a:
            return 0.
        u=(r*r+distance**2-a*a)/(2*r*distance)
        return force*(1-u*u)/(2*volume)
    def rhs(r,y):
        u,v,p,w=y
        coef=2/r**2-k*k
        return [v,coef*u-2*v/r,w,coef*p-2*w/r-radial_force(r)]
    r=.0001
    # First pair: homogeneous regular displacement. Second pair: forced displacement.
    t=(k*r)**2
    y=[r*(1-t/10+t*t/280),1-3*t/10+t*t/56,0.,0.]
    for end,steps in [(distance-a,240),(distance+a,480),(R,6000)]:
        h=(end-r)/steps
        for _ in range(steps):
            k1=rhs(r,y)
            k2=rhs(r+h/2,[a+h*b/2 for a,b in zip(y,k1)])
            k3=rhs(r+h/2,[a+h*b/2 for a,b in zip(y,k2)])
            k4=rhs(r+h,[a+h*b for a,b in zip(y,k3)])
            y=[v+h*(w+2*x+2*t+s)/6 for v,w,x,t,s in zip(y,k1,k2,k3,k4)]
            r+=h
        r=end
    u,v,p,w=y
    return 4*math.pi*R**3*(w-p*v/u)


def compute(c):
    d,gap,R,a=[c[p] for p in ("d","gap","clamp_radius","contact_radius")]
    force=3*gap/d
    dipole=force*d
    K=c["lambda"]+2*c["mu"]/3
    cL=math.sqrt((c["lambda"]+2*c["mu"])/c["rho"])
    cT=math.sqrt(c["mu"]/c["rho"])
    spectra=[]
    for arg in c["frequency_arguments_kR"]:
        wave=arg/R
        ex=reaction_by_reciprocity(c,wave,force)
        calc=reaction_by_direct_ode(c,wave,force)
        assert abs(ex-calc)<2e-6
        spectra.append({"kR":arg,"omega":wave*cL,"rim_moment":ex,
                        "direct_finite_contact_ode":calc,"relative_to_static":ex/(-dipole)})
    first_root_low,first_root_high=4.,5.
    for _ in range(60):
        mid=(first_root_low+first_root_high)/2
        if j1(mid)>0:
            first_root_low=mid
        else:
            first_root_high=mid
    shell=[]
    for rad in [4.,R]:
        vol=4*math.pi*rad**3/3
        sample_stiffness=9*K*vol
        spring=sample_stiffness
        dilation=dipole/(sample_stiffness+spring)
        shift=-dipole*dilation
        assert abs((gap/(1+dilation)**3-gap)-shift)<4e-14
        shell.append({"radius":rad,"radial_fixture_stiffness":spring,
                      "strain_change":dilation,"native_clock_shift":shift})
    assert abs(shell[0]["native_clock_shift"]/shell[1]["native_clock_shift"]-8)<1e-12
    return {"input":c,"change_in_contact_force":force,"dipole_xx":dipole,"cL":cL,"cT":cT,
            "earliest_clamp_signal":(R-d/2-a)/cL,"first_radial_resonance_omega":cL*mid/R,
            "rim_response_on_medium":spectra,"force_resultant_true_and_unbalanced_x":[0,-2*force],
            "breathing_shell":shell}


def clean(x):
    if isinstance(x,dict):
        return {k:clean(v) for k,v in x.items()}
    if isinstance(x,list):
        return [clean(v) for v in x]
    if isinstance(x,float):
        return float(format(x,".11g"))
    return x


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    args=parser.parse_args()
    result=clean(compute(CFG))
    dest=HERE/"independent_results.json"
    if args.check:
        if result!=json.loads(dest.read_text(encoding="utf-8")):
            raise SystemExit("3374 independent results differ")
        print("3374 independent OK")
    else:
        dest.write_text(json.dumps(result,indent=2,allow_nan=False)+"\n",encoding="utf-8")
