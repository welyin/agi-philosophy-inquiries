"""Independent wave-packet and dynamic dipole checks for round 2748."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


HERE=Path(__file__).resolve().parent


def driven_alpha(gap,d2,occupation,omega):
    # Solve both Fourier components of the linearized two-level Liouville equation.
    # e(t)=cos(omega*t), dH=-D e; rho=rho0+rho1.
    h=np.diag([0.,gap])
    mu=np.array([[0.,np.sqrt(d2)],[np.sqrt(d2),0.]])
    rho=np.diag([1-occupation,occupation])
    comm=mu@rho-rho@mu
    value=0j
    for sign in [-1,1]:
        amp=np.zeros((2,2),complex)
        for i,j in [(0,1),(1,0)]:
            amp[i,j]=-0.5*comm[i,j]/(sign*omega-(h[i,i]-h[j,j]))
        value+=np.trace(mu@amp)
    expected=2*gap*d2*(1-2*occupation)/(gap**2-omega**2)
    assert abs(value-expected)<2e-12
    return value.real


def propagate_center(center, quadratic, k, length):
    # Paraxial Fourier propagator on a box with negligible tails.
    count=1024
    span=36.
    dx=span/count
    x=np.arange(count)*dx-span/2
    momentum=2*np.pi*np.fft.fftfreq(count,d=dx)
    offset=(x-center)/1.8
    psi=np.zeros(count,complex)
    lit=abs(offset)<1
    psi[lit]=np.cos(np.pi*offset[lit]/2)**12
    psi*=np.exp(0.5j*k*quadratic*x*x)
    det=np.fft.ifft(np.fft.fft(psi)*np.exp(-0.5j*length*momentum**2/k))
    prob=abs(det)**2
    centroid=np.dot(x,prob)/sum(prob)
    assert np.sum(prob[abs(x)>span*.46])/sum(prob)<1e-14
    return centroid


def packet_test(gap,d2,omega):
    centers=np.array([[-2.,-1.],[2.,-1.],[0.,2.]])
    count_density=5.0
    gamma=0.0002
    # The two species remain on the same physical plate, with a common beta.
    materials=[(4.,2.),(7.,6.4)]
    beta=0.4
    length=3.2
    k=30*omega
    def marks(pop):
        alpha=sum(driven_alpha(g,d,pop if g==gap else 1/(1+np.exp(beta*g)),omega)
                  for g,d in materials)
        quadratic=gamma*count_density*alpha/2
        det=np.array([[propagate_center(v,quadratic,k,length) for v in xy] for xy in centers])
        b=np.vdot(centers,det)/np.vdot(centers,centers)
        vectors=det[1:]-det[0]
        area=abs(np.linalg.det(vectors))/2
        assert np.max(abs(det-b*centers))<1e-11
        assert abs(area-6*b*b)<1e-10
        return b,area
    p0=1/(1+np.exp(beta*gap))
    heat=.22
    p1=p0+heat/(gap*count_density)
    before,_=marks(p0)
    after,area=marks(p1)
    measured=(after-before)/heat
    theory=-2*length*gamma*d2/(gap**2-omega**2)
    assert abs(measured-theory)<1e-10
    return [round(float(measured),9),round(float(area),9)]


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--check",action="store_true")
    args=ap.parse_args()
    mats=[(4.,2.),(7.,6.4)]
    settings={}
    for w in [1.,2.5]:
        settings[str(w)]=[packet_test(*m,w) for m in mats]
    assert settings["1.0"][0][0]==settings["1.0"][1][0]
    assert abs(settings["2.5"][0][0]-settings["2.5"][1][0])>0.00001
    result={"round":2748,"fft_points_per_axis":1024,
            "materials_gap_and_squared_dipole":mats,
            "per_frequency_directed_gain_and_final_triangle_area":settings}
    data=(json.dumps(result,indent=2)+"\n").encode()
    dest=HERE/"independent_results.json"
    if args.check:
        assert dest.read_bytes()==data
    else:
        with dest.open("xb") as f:
            f.write(data)
    print("2748 independent verified",hashlib.sha256(data).hexdigest()[:12])


if __name__=="__main__":
    main()
