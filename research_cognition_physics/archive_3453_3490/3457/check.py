"""Second-order static clock and apsidal advance in the pump-generated spherical exterior."""
import argparse
import json
import math
from pathlib import Path

import numpy as np
from numpy.polynomial import polynomial as poly

HERE=Path(__file__).resolve().parent


def orbit(e,strength):
    # radial proper velocity squared is E^2-N^2-j*w^2*N^4, w=p/r.
    lo,hi=1-e,1+e
    nlo,nhi=1-strength*lo,1-strength*hi
    j=(strength*(hi-lo)*(nlo+nhi))/(hi**2*nhi**4-lo**2*nlo**4)
    energy2=nlo**2+j*lo**2*nlo**4
    n=np.array([1.,-strength])
    rad=poly.polysub(poly.polysub([energy2],poly.polypow(n,2)),np.r_[0.,0.,j*poly.polypow(n,4)])
    pos,rem=poly.polydiv(rad,[-lo*hi,lo+hi,-1.])
    assert max(abs(rem))<3e-14
    x,w=np.polynomial.legendre.leggauss(64)
    u=1+e*np.cos(np.pi*(1+x)/2)
    half=np.pi/2*np.sum(w*math.sqrt(j)*(1-strength*u)**2/np.sqrt(poly.polyval(u,pos)))
    return (2*half-2*np.pi)/(np.pi*strength)


def secular(e,angle,dispersion):
    # Average the perturbing Hamiltonian over the original elliptic orbit, with a=A=1.
    anomaly=2*np.pi*(np.arange(512)+.5)/512
    def mean_h(ec):
        rad=1-ec*np.cos(anomaly)
        vx=-np.sin(anomaly)/rad
        vy=np.sqrt(1-ec*ec)*np.cos(anomaly)/rad
        speed2=vx*vx+vy*vy
        vx,vy=np.cos(angle)*vx-np.sin(angle)*vy,np.sin(angle)*vx+np.cos(angle)*vy
        return np.mean(rad*(-1.5*speed2/rad-speed2**2/8+dispersion*(vx**4+vy**4)))
    dh=1e-5
    slope=(mean_h(e-2*dh)-8*mean_h(e-dh)+8*mean_h(e+dh)-mean_h(e+2*dh))/(12*dh)
    return -2*(1-e*e)**1.5*slope/e


def run(cfg):
    original=json.loads((HERE/cfg["bands"]).read_text(encoding="utf8"))[-1]["root"]
    theta=original["angle"]
    c=2*(math.cos(theta)-3*math.sin(theta))
    cubic=(-math.cos(theta)+27*math.sin(theta))/3
    e=cfg["example_eccentricity"]
    direct=[dict(A_over_p=x,advance_over_pi_A_over_p=orbit(e,x)) for x in cfg["turning_point_strengths"]]
    assert abs(direct[-1]["advance_over_pi_A_over_p"]-7)<.002
    assert abs(secular(e,0.,0)-7)<2e-8
    species=[]
    for m in original["masses"]:
        beta4=m*m*cubic/c**3
        values=[secular(e,a,beta4) for a in (0.,math.pi/8,math.pi/4)]
        circular=7-6*beta4
        assert abs(secular(.005,0,beta4)-circular)<1e-4
        species.append(dict(m=m,quartic_anisotropy=beta4,near_circular=circular,
                            advance_for_three_periapse_angles=values))
    return dict(lapse_slope="N=1-A/r",static_beta=.5,continuum_gamma=1.,continuum_orbit=direct,
                physical_lattice_species=species,
                solar_template_excess_arcsec_per_century=cfg["solar_GR_template_arcsec_century"]/6)


def same(a,b):
    if isinstance(a,dict):
        return a.keys()==b.keys() and all(same(a[k],b[k]) for k in a)
    if isinstance(a,list):
        return len(a)==len(b) and all(same(x,y) for x,y in zip(a,b))
    if isinstance(a,(float,int)):
        return math.isclose(a,b,rel_tol=2e-7,abs_tol=1e-9)
    return a==b


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("--check",action="store_true")
    check=ap.parse_args().check
    data=run(json.loads((HERE/"inputs.json").read_text(encoding="utf8")))
    p=HERE/"results.json"
    if check:
        assert same(data,json.loads(p.read_text(encoding="utf8")))
    else:
        p.write_text(json.dumps(data,indent=2)+"\n",encoding="utf8")
    print(json.dumps(data))
