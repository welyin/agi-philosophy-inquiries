"""Two-loop R coefficient on a product of a line and hyperbolic 3-space."""
import argparse
import json
import math
from pathlib import Path
import numpy as np

HERE=Path(__file__).resolve().parent


def test_cutoff(tau, cfg, order):
    x, w = np.polynomial.legendre.leggauss(order)
    # Integrate on a logarithmic proper-time mesh; unit masses.
    width=math.log(cfg["final_s"]/tau)
    s=tau*np.exp((1+x)*width/2)
    weights=s*w*width/2
    wt=weights*np.exp(-s)
    c=(4*math.pi)**-2
    tad_integrand=c*wt/s**2
    T=sum(tad_integrand)
    s1=s[:,None]; s2=s[None,:]; pair=s1+s2
    J=c*np.sum(wt[:,None]*wt[None,:]*np.exp(s1*s2/pair)/pair**2)
    ct=-2*T+6*J
    a=s[:,None,None]; b=s[None,:,None]; d=s[None,None,:]
    total=a+b+d
    effective=1/(1/a+1/b+1/d)
    flat_integrand=c*c*wt[:,None,None]*wt[None,:,None]*wt[None,None,:]/(a*b+b*d+a*d)**2
    I=np.sum(flat_integrand)
    flat=T*T-2*I+ct*T
    # Maxwellian radial expectation; integrand is even in the Hermite coordinate.
    hz,hw=np.polynomial.hermite.hermgauss(cfg["hermite_order"])
    radial_weights=2*hw*hz**2/math.sqrt(math.pi)
    assert abs(radial_weights.sum()-1)<1e-13
    ans=[]
    for xi in cfg["curvature_couplings"]:
        coeff=1/6-xi
        TR=coeff*np.sum(tad_integrand*s)
        IR=np.sum(flat_integrand*(coeff*total+effective/6))
        analytic=(2*T+ct)*TR-2*IR
        slopes=[]
        for curv in cfg["negative_curvature_magnitudes"]:
            h=curv/6  # 1/a_radius^2
            Tcurved=np.dot(tad_integrand,np.exp(-(1-6*xi)*h*s))
            gauss=np.zeros_like(effective)
            for z,weight in zip(hz,radial_weights):
                u=2*abs(z)*np.sqrt(effective*h)
                gauss+=weight*u/np.sinh(u)
            Icurved=np.sum(flat_integrand*np.exp(-(1-6*xi)*h*total)*gauss)
            density=Tcurved**2-2*Icurved+ct*Tcurved
            slopes.append((density-flat)/(-curv))
        richardson=2*slopes[1]-slopes[0]
        assert math.isclose(richardson,analytic,rel_tol=2e-6,abs_tol=1e-13)
        ans.append({"xi":xi,"curvature_coefficient":analytic,"figure_eight_R":2*T*TR,
                    "sunset_R":-2*IR,"mass_matching_R":ct*TR,
                    "finite_curvature_slopes":slopes,"extrapolated_slope":richardson})
    return {"tau":tau,"flat_density":flat,"cases":ans}


def calculate(cfg):
    low=[test_cutoff(t,cfg,cfg["order"]-10) for t in cfg["cutoffs"]]
    out=[test_cutoff(t,cfg,cfg["order"]) for t in cfg["cutoffs"]]
    for i,j in zip(low,out):
        assert math.isclose(i["flat_density"],j["flat_density"],rel_tol=1e-10)
        for l,r in zip(i["cases"],j["cases"]):
            assert math.isclose(l["curvature_coefficient"],r["curvature_coefficient"],rel_tol=1e-9)
    return out


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check",action="store_true")
    out=calculate(json.loads((HERE/"independent_inputs.json").read_bytes()))
    path=HERE/"independent_results.json"
    # Every rounding is well below the curvature extrapolation and quadrature checks.
    def rounded(x):
        if isinstance(x,list): return [rounded(y) for y in x]
        if isinstance(x,dict): return {k:rounded(v) for k,v in x.items()}
        return round(float(x),13)
    out=rounded(out)
    if parser.parse_args().check:
        assert json.loads(path.read_bytes())==out
        print("3313 curved and flat two-loop vacuum matching verified")
    else:
        path.write_text(json.dumps(out,indent=2)+"\n",encoding="utf8")
