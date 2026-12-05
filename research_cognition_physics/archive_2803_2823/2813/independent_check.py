"""Four-spinor momentum kernel, continuous normalized bump, recoil and fine-work reservoirs."""
import argparse
import json
import math
from decimal import Decimal as D, localcontext
from pathlib import Path

import numpy as np
from numpy.polynomial.legendre import leggauss


HERE = Path(__file__).resolve().parent


def bump(x):
    x=np.asarray(x)
    return np.exp(-1/np.maximum(1-x*x,1e-100))*(abs(x)<1)


def gradient_ratio(dimension):
    # Radial interval enclosures; angular normalization cancels. Width 1/256 is dyadic.
    with localcontext() as ctx:
        ctx.prec=55
        n=256
        lo_norm,hi_der=D(0),D(0)
        for i in range(n):
            a,b=D(i)/n,D(i+1)/n
            ua=1/(1-a*a)
            ub=1/(1-b*b) if i+1<n else None
            minus_at_b=(-2*ub).exp() if ub is not None else D(0)
            radius_guard=a**(dimension-1) if dimension>1 else D(1)
            lo_norm+=radius_guard*minus_at_b/n
            # u^4 exp(-2u) increases until u=2, then decreases.
            peak=max(ua,D(2)) if ub is None else min(ub,max(ua,D(2)))
            hi_der+=4*b**(dimension+1)*peak**4*(-2*peak).exp()/n
        return float(((hi_der+D("1e-40"))/(lo_norm-D("1e-40"))).sqrt())


def eval_kernel(momentum, mass):
    x,y,z=momentum
    mag=np.linalg.norm(momentum)
    energy=math.hypot(mag,mass)
    sig=np.array([[z,x-1j*y],[x+1j*y,-z]])
    chi=np.array([mag+z,x+1j*y])/math.sqrt(2*mag*(mag+z))
    np.testing.assert_allclose(sig@chi,mag*chi,atol=3e-15)
    # Project an independent helicity eigenvector with the exact spectral projectors of h.
    h=np.block([[-sig,mass*np.eye(2)],[mass*np.eye(2),sig]])
    pr=np.diag([0,0,1,1])
    az=np.diag([-1,1,1,-1])
    ap=az@pr
    kz=z*pr/2+(h@ap+ap@h)/4
    seed=np.r_[np.zeros(2),chi]
    up=(np.eye(4)+h/energy)@seed
    down=(np.eye(4)-h/energy)@seed
    up/=np.linalg.norm(up)
    down/=np.linalg.norm(down)
    val=np.vdot(up,kz@down)
    assert abs(val.imag)<4e-14 and abs(val.real-mass*z/(4*energy))<4e-14
    return energy,float(val.real)


def readout(delta, p0, mass, ring, width_nodes):
    nodes,w=leggauss(ring)
    r,wr=(nodes+1)/2,w/2
    window,ww=leggauss(width_nodes)
    time_weights=ww*bump(window)
    time_weights/=sum(time_weights)
    energy0=math.hypot(mass,p0)
    times=np.array([math.pi/(4*energy0),3*math.pi/(4*energy0)])
    half=math.pi/(24*energy0)
    phis=[0.,1.098,2.997]
    # Fine-work reservoir on [1,2], phi(w) proportional to bump(2w-3).
    wnodes,wwork=leggauss(96)
    worknorm=np.dot(wwork,bump(wnodes)**2)
    acc=np.zeros(2)
    normalization=0.
    for a,wa in zip(r,wr):
        for ct,wct in zip(nodes,w):
            st=math.sqrt(1-ct*ct)
            for phi in phis:
                vector=[delta*a*st*math.cos(phi),delta*a*st*math.sin(phi),p0+delta*a*ct]
                energy,element=eval_kernel(vector,mass)
                delta_e=2*(energy-energy0)
                overlap=np.dot(wwork,bump(wnodes)*bump(wnodes+2*delta_e))/worknorm
                assert overlap>=1-(4*delta_e)**2/2-1e-12
                weight=wa*wct*a*a*bump(a)**2/len(phis)
                normalization+=weight
                for j,mid in enumerate(times):
                    acc[j]+=weight*element*overlap*np.dot(time_weights,np.sin(2*energy*(mid+half*window)))
    acc/=normalization
    return float(1.5*(acc[0]-acc[1]))


def run():
    # Independently fixed from the inherited 2812 centre and the 2813 registered receiving band.
    old=json.loads((HERE/"../2812/inputs.json").read_text(encoding="utf8"))
    delta,m,p0,recoil=1e-4,old["mass"],old["momentum"],100.
    e0=math.hypot(m,p0)
    mid2=3*math.pi/(4*e0)
    half=math.pi/(24*e0)
    tmax=mid2+half
    one_d=2*gradient_ratio(1)
    three_d=gradient_ratio(3)
    assert one_d<4 and three_d<6
    # Delta energy on the diagonal of the full-space momentum flux; recoil then vanishes.
    vmin=.75*(1-(8*delta)**2/2)
    element_lower=m*(p0-delta)/(4*(e0+delta))
    pulse_lower=math.cos(math.pi/12+2*delta*tmax)
    lower=4*vmin*element_lower*pulse_lower
    old_ideal=.75*4*m*p0/(4*e0)*math.cos(math.pi/12)
    values=[readout(delta,p0,m,order,24) for order in (14,24)]
    assert min(values)>lower>.434 and abs(values[0]-values[1])<1e-8
    # Independent recoil and continuous work guard on the whole product packet k,l, not only k=l.
    recoil_shift_norm=2*delta
    recoil_energy=(1+recoil_shift_norm)/recoil*recoil_shift_norm
    work_shift=2*delta+recoil_energy
    reservoir_vector_defect=three_d*recoil_shift_norm+one_d*work_shift
    source_phase_defect=2*delta*tmax
    assert reservoir_vector_defect+source_phase_defect < 24.3*delta
    # H1 exterior bound for spatial windows, from differentiating k fhat rather than fhat alone.
    R=1e10
    first=(6/delta+10)/R
    derivative=((p0+delta)*(6/delta+10)+1)/R
    return {"physical_mass":m,"central_momentum":p0,"band_radius":delta,
            "smooth_packet_momentum_gradient_bound_in_band_units":three_d,
            "smooth_fine_energy_gradient_bound":one_d,"late_window_end":tmax,
            "four_spinor_continuum_contrast_two_orders":values,
            "uniform_continuous_source_contrast_lower_per_unit_a":lower,
            "centre_conservative_contrast":old_ideal,
            "product_reservoir_and_phase_norm_error":reservoir_vector_defect+source_phase_defect,
            "each_mode_exterior_L2_bound":first,"each_derivative_exterior_L2_bound":derivative}


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--write",action="store_true")
    data=run()
    file=HERE/"independent_results.json"
    if parser.parse_args().write:
        file.write_text(json.dumps(data,indent=2)+"\n",encoding="utf8")
    else:
        saved=json.loads(file.read_text(encoding="utf8"))
        for key,val in data.items():
            np.testing.assert_allclose(val,saved[key],rtol=5e-9,atol=3e-12)
    print(json.dumps(data))
