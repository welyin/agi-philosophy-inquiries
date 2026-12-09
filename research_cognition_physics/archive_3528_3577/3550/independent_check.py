"""Conserved finite-angle scalar source, null-trace control and finite transverse aperture."""
import argparse
import json
import math
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ETA = np.diag([1.,-1.,-1.,-1.])
RADIUS = .8
BEAM = .6


def scalar_tensor(p,k,m,xi):
    q=k-p
    t=q@ETA@q
    return (np.outer(p,k)+np.outer(k,p)-(p@ETA@k-m*m)*ETA
            +2*xi*(np.outer(q,q)-t*ETA))


def spin_two(a,b):
    return float(np.sum(a*(ETA@b@ETA)) - .5*np.trace(ETA@a)*np.trace(ETA@b))


def photon_test(momentum,Q):
    c=1-Q*Q/(2*momentum**2)
    s=math.sqrt(1-c*c)
    p=momentum*np.array([1.,0.,0.,1.])
    k=momentum*np.array([1.,s,0.,c])
    q=k-p
    t=q@ETA@q
    shape=math.exp(t*RADIUS**2/2)*(np.outer(q,q)-t*ETA)
    second_axis=np.array([0.,0.,1.,0.])
    errors=[]
    for e in (np.array([0.,1.,0.,0.]),second_axis):
        for d in (np.array([0.,c,0.,-s]),second_axis):
            a=np.outer(p,e)-np.outer(e,p)
            b=np.outer(k,d)-np.outer(d,k)
            tensor=-(a@ETA@b.T+b@ETA@a.T)+.5*ETA*np.sum(a*(ETA@b@ETA))
            errors.extend([abs(np.trace(ETA@tensor)), np.linalg.norm(q@ETA@tensor),
                           abs(spin_two(tensor,shape)/t)])
    return float(max(errors))


def scalar_case(momentum,m,xi,Q):
    M=4.
    cos=1-Q*Q/(2*momentum**2)
    sin=math.sqrt(1-cos*cos)
    p=np.array([math.hypot(momentum,m),0.,0.,momentum])
    k=np.array([p[0],momentum*sin,0.,momentum*cos])
    target_in=np.r_[math.hypot(M,momentum),-p[1:]]
    target_out=np.r_[target_in[0],-k[1:]]
    q=k-p
    t=q@ETA@q
    probe=scalar_tensor(p,k,m,xi)
    target=scalar_tensor(target_in,target_out,M,0.)
    shape=math.exp(t*RADIUS**2/2)
    improvement=shape*(np.outer(q,q)-t*ETA)
    for tensor in (probe,target,improvement):
        assert np.linalg.norm(q@ETA@tensor)<2e-13
    bare=spin_two(probe,target)/t
    change=spin_two(probe,improvement)/t
    exact=shape*(m*m+(1-6*xi)*t/2)
    assert abs(change-exact)<7e-14
    plus,minus=[spin_two(probe,target+sgn*improvement)/t for sgn in (1,-1)]
    asym=(plus**2-minus**2)/(plus**2+minus**2)
    assert abs(asym-2*bare*exact/(bare**2+exact**2))<1e-13
    return dict(probe_mass=m,xi=xi,Q=Q,angle_deg=math.degrees(math.acos(cos)),
                transverse_recoil=momentum*sin, stripped_baseline=bare,
                stripped_half_difference=change,signed_cross_section_asymmetry=asym)


def beam_result(impact,m,xi,momentum,n,azimuth=144):
    nodes,weights=np.polynomial.legendre.leggauss(n)
    # Forward amplitude reconstructed with flat measured k_perp measure and a circular aperture.
    kmax=9.
    k=(1+nodes)*kmax/2
    Q2=2*k*k/(1+np.sqrt(1-(k/momentum)**2))
    spin=m*m-(1-6*xi)*Q2/2
    envelope=np.exp(-(RADIUS**2*Q2+BEAM**2*k*k)/2)
    ct=np.cos(2*np.pi*np.arange(azimuth)/azimuth)
    j1=np.mean(ct*np.sin(np.outer(k*impact,ct)),axis=1)
    reconstructed=float(-weights@(k*k*spin*envelope*j1)*kmax/(4*np.pi))
    w2=RADIUS**2+BEAM**2
    f=math.exp(-impact**2/(2*w2))/(2*math.pi*w2)
    paraxial=f*impact*(-m*m/w2+(1-6*xi)*(4-impact**2/w2)/(2*w2**2))
    return dict(b=impact,mass=m,xi=xi,paraxial=paraxial,aperture_reconstruction=reconstructed)


def calculate():
    maxwell_error=max(photon_test(2.,Q) for Q in (.5,1.,math.sqrt(2),2.))
    assert maxwell_error<2e-13
    rows=[scalar_case(2.,m,xi,Q) for m,xi in ((0.,0.),(0.,1/6),(1.,0.),(1.,1/6))
          for Q in (.5,1.,math.sqrt(2),2.)]
    outputs=[beam_result(b,m,xi,40.,72) for m,xi in ((0.,0.),(0.,1/6),(1.,1/6))
             for b in (1.,2.,3.)]
    for row in outputs:
        check=beam_result(row["b"],row["mass"],row["xi"],40.,96,192)
        assert abs(check["aperture_reconstruction"]-row["aperture_reconstruction"])<3e-14
    assert outputs[0]["aperture_reconstruction"]>0>outputs[2]["aperture_reconstruction"]
    return dict(momentum_CM=2.,target_mass=4.,source_radius=RADIUS,profile_width=BEAM,
                forward_reconstruction_p=40.,forward_aperture_kmax=9.,
                maxwell_max_tensor_residual=maxwell_error,scalar_cases=rows,beam=outputs)


def compare(a,b):
    if isinstance(a,dict):
        assert a.keys()==b.keys()
        for key in a:
            compare(a[key],b[key])
    elif isinstance(a,list):
        assert len(a)==len(b)
        for x,y in zip(a,b):
            compare(x,y)
    else:
        assert math.isclose(a,b,rel_tol=3e-9,abs_tol=2e-12),(a,b)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    path=HERE/"independent_results.json"
    result=calculate()
    if parser.parse_args().check:
        compare(result,json.loads(path.read_text(encoding="utf8")))
        print("3550 exact finite-angle trace, recoil, sign asymmetry and finite-aperture checks passed")
    else:
        path.write_text(json.dumps(result,indent=2)+"\n",encoding="utf8")
