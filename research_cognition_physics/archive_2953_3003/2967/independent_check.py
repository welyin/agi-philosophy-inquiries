"""Incoming half-chain sine states, three-site resolvent and physical heat-contact amplitudes."""
import argparse
import json
import math
from pathlib import Path

import numpy as np

HERE=Path(__file__).resolve().parent
c=json.loads((HERE/"inputs.json").read_bytes())
t=c["lead_hopping"]; v=c["contact_hopping"]; temp=c["base_temperature"]


def surf(e):
    lo=abs(e)<2*t
    root=np.sqrt(abs(e**2-4*t*t))
    return (e-np.where(lo,1j*root,np.sign(e)*root))/(2*t*t)


def solve(phi,mu,omega,bias,order):
    j=c["hinged_hopping"]; g=c["arm_hopping"]
    h=np.array([[0,-j,-g*np.exp(-1j*phi)],[-j,0,-g],[-g*np.exp(1j*phi),-g,c["apex_onsite"]]])
    D=np.zeros((3,3));D[0,1]=D[1,0]=-j*c["hinged_logarithmic_derivative"]
    z,w=np.polynomial.legendre.leggauss(order)
    inp=np.unique(np.r_[np.linspace(0,math.pi,17),math.acos(-1+omega/(2*t)),math.acos(1-omega/(2*t))])
    momenta=np.concatenate([(a+b+(b-a)*np.sin(math.pi*z/2))/2 for a,b in zip(inp,inp[1:])])
    weights=np.concatenate([(b-a)*math.pi/4*np.cos(math.pi*z/2)*w for a,b in zip(inp,inp[1:])])
    e=-2*t*np.cos(momenta)
    weights*=2*t*np.sin(momenta)/(2*math.pi)
    def resolvent(energy):
        green=surf(energy)
        a=energy[:,None,None]*np.eye(3)-h
        for s in (0,1): a[:,s,s]-=v*v*green
        return np.linalg.inv(a), green
    G,gs=resolvent(e)
    phi1=np.sqrt(-2*gs.imag)
    # Bare lead wave normalisation at n=1. Relative n=2 amplitude = 2 cos k.
    dot=-v*G[:,:,:2]*phi1[:,None,None]
    inc=np.eye(2)[None,:,:]
    loc1=phi1[:,None,None]*inc-v*gs[:,None,None]*dot[:,:2,:]
    loc2=2*np.cos(momenta)[:,None,None]*phi1[:,None,None]*inc + v*t*gs[:,None,None]**2*dot[:,:2,:]
    f=1/(1+np.exp((e[:,None]-mu)/(temp*(1+bias*np.array([1,-1])/2))))
    def heat_matrix(bra,ket):
        l,l1,l2=bra; r,r1,r2=ket
        return 1j*v*(l[:,:2,:].conj()*(mu*r1+t*r2)-
                     (mu*l1+t*l2).conj()*r[:,:2,:])
    def integrate(a):
        return np.einsum("e,ea,esa->s",weights,f,a)
    forward=(dot,loc1,loc2)
    q=integrate(heat_matrix(forward,forward)).real
    force=float(-np.einsum("e,ea,eia,ij,eja->",weights,f,dot.conj(),D,dot).real)
    def scattered(ez):
        g2,s2=resolvent(ez)
        d=g2@D@dot
        return d,-v*s2[:,None,None]*d[:,:2,:],v*t*s2[:,None,None]**2*d[:,:2,:]
    response=integrate(heat_matrix(forward,scattered(e+omega))+heat_matrix(scattered(e-omega),forward))
    return force,q,response


def run():
    old=json.loads((HERE/"results.json").read_bytes())
    rows={}
    for frac,mu in zip(c["flux_rad_over_pi"],c["mu_values"]):
        for sign in [-1,1]:
            saved=old[str(frac)]["directions"][str(sign)]
            for om in c["drive_angular_frequencies"]:
                for bias in [0,c["finite_temperature_difference_over_T"]]:
                    force,q,wave=solve(sign*math.pi*frac,mu,om,bias,48)
                    port=saved["moving"][str(om)][str(bias)]
                    ref=np.array([complex(*port["heat_into_L_per_x"]),complex(*port["heat_into_R_per_x"])])
                    np.testing.assert_allclose(wave,ref,rtol=1e-7,atol=3e-10)
                    assert abs(q[1]-port["baseline_heat_into_R"])<3e-10
                    assert abs(force-port["baseline_force"])<3e-10
                    key=f"{frac}/{sign}/{om}/{bias}"
                    rows[key]=[float(q[1]),force,*[float(x) for x in [wave[0].real,wave[0].imag,wave[1].real,wave[1].imag]]]
            bp=c["finite_temperature_difference_over_T"]
            fp=solve(sign*math.pi*frac,mu,.008,bp,32)[0]
            fm=solve(sign*math.pi*frac,mu,.008,-bp,32)[0]
            assert abs((fp-fm)/(2*bp)-saved["finite_bias_central_force_slope"])<4e-9
    # Untrained symmetric ring. Differential pumping vanishes whereas individual
    # lead heats can remain nonzero at finite frequency through local storage.
    f,q,w=solve(0.,.25,.025,0.,48)
    assert abs(w[0]-w[1])<2e-10 and abs(w[0])>1e-5
    return dict(rows=rows,zero_flux_symmetric_single_lead_harmonic=[float(w[0].real),float(w[0].imag)])


def check(a,b):
    if isinstance(a,dict):
        assert a.keys()==b.keys()
        for k in a: check(a[k],b[k])
    else: np.testing.assert_allclose(a,b,atol=3e-12,rtol=1e-9)


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    g=ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--write",action="store_true")
    g.add_argument("--check",action="store_true")
    opt=ap.parse_args(); out=run()
    path=HERE/"independent_results.json"
    if opt.write: path.write_text(json.dumps(out,indent=2)+"\n",encoding="utf-8")
    else:
        check(out,json.loads(path.read_bytes()))
        print("2967 separate incoming sine states and both contact heat currents verified")
