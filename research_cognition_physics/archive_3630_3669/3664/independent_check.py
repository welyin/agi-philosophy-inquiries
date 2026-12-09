"""Half-slab via first-integral quadrature; released longitudinal geodesic ruler."""
import argparse
import json
import math
from pathlib import Path

import numpy as np

HERE=Path(__file__).resolve().parent
CFG=json.loads((HERE/'inputs.json').read_text(encoding='utf8'))
PRIOR=json.loads((HERE/CFG['prior']).read_text(encoding='utf8'))
A0=PRIOR['u']*PRIOR['coupling']**2
BETA=CFG['beta']


def primitive(log_a,power):
    exponent=power+.5
    if abs(exponent)<1e-12:
        return -log_a
    return -np.expm1(exponent*log_a)/exponent


def velocity_squared(area,nu,eta):
    log_a=np.log(area)
    return 2*BETA*np.sqrt(area)*(eta*primitive(log_a,nu)+(1-eta)*primitive(log_a,-nu))


def shell(nu,eta,depth,count):
    # Substitution A=1-u^2 removes the integrable square-root at the center.
    nodes,weights=np.polynomial.legendre.leggauss(count)
    def distance(u):
        s=(nodes+1)*u/2
        log_a=np.log1p(-s*s)
        sq=2*BETA*np.exp(log_a/2)*(eta*primitive(log_a,nu)+(1-eta)*primitive(log_a,-nu))
        return np.dot(weights,s/np.sqrt(sq))*u
    lo,hi=0.,.96
    assert distance(hi)>depth
    for _ in range(52):
        mid=(lo+hi)/2
        if distance(mid)<depth:
            lo=mid
        else:
            hi=mid
    area=1-((lo+hi)/2)**2
    return area,-math.sqrt(velocity_squared(area,nu,eta))


def normal_accels(nu,eta):
    # Independent periodic action variation on a smooth test extension, sampled at z=0.
    # Real and virtual deformation profiles need only share the actual central two-jet.
    n=65
    z=2*math.pi*np.arange(n)/n
    dz=z[1]
    area=1-BETA*(1-np.cos(z))
    rod=np.ones(n)
    def deriv(f):
        return np.fft.ifft(1j*np.fft.fftfreq(n,1/n)*np.fft.fft(f))
    # For analytic complex step the derivative must not discard an imaginary perturbation.
    D=np.column_stack([deriv(v).real for v in np.eye(n)])
    def bulk(L,A):
        grad=D@A
        return dz*np.sum((-grad*grad/(4*A)+BETA*(eta*A**nu+(1-eta)*A**(-nu)))/(L*A0))
    marker=np.zeros(n)
    marker[0]=1
    h=1e-24
    dL=bulk(rod+1j*h*marker,area).imag/(h*dz)
    dA=bulk(rod,area+1j*h*marker).imag/(h*dz)
    ddL=A0*dA-A0*dL/2
    ddA=A0*dL
    assert abs(ddA+BETA)<1e-10 and abs(ddL-BETA*nu*(2*eta-1))<1e-10
    return ddA,ddL


def compute():
    depth=CFG['half_slab']
    output=[]
    for eta in [0.,.25,.5,.75,1.]:
        area,slope=shell(1.,eta,depth,40)
        other=np.array(shell(1.,eta,depth,24))
        assert max(abs(other-[area,slope]))<1e-12
        a_acc,l_acc=normal_accels(1.,eta)
        output.append({'fraction_in_gradients':eta,'face_area':area,'face_slope':slope,
                       'central_area_second_time_derivative':a_acc,
                       'central_fractional_radial_geodesic_acceleration':l_acc})
    exact=math.cos(math.sqrt(3*BETA/4)*depth)**(4/3)
    assert abs(output[-1]['face_area']-exact)<2e-12
    u=math.sqrt(1-math.sqrt(output[0]['face_area']))
    cubic=2*(u-u**3/3)/math.sqrt(BETA)
    assert abs(cubic-depth)<2e-12
    return {'shared_beta':BETA,'shared_physical_center_energy':BETA/A0,'face_proper_distance':depth,
            'rows':output,'first_zero_distance_gradient':math.pi/math.sqrt(3*BETA),
            'first_zero_distance_momentum':4/(3*math.sqrt(BETA)),
            'momentum_cubic_solution_u':u,'gradient_closed_area':exact}


def close(a,b):
    if isinstance(a,dict):
        return isinstance(b,dict) and a.keys()==b.keys() and all(close(a[k],b[k]) for k in a)
    if isinstance(a,list):
        return isinstance(b,list) and len(a)==len(b) and all(close(x,y) for x,y in zip(a,b))
    return math.isclose(a,b,rel_tol=1e-9,abs_tol=3e-12)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--check',action='store_true')
    actual=compute()
    file=HERE/'independent_results.json'
    if parser.parse_args().check:
        if not close(actual,json.loads(file.read_text(encoding='utf8'))):
            raise SystemExit('3664 independent results mismatch')
        print('3664 independent check passed')
    else:
        file.write_text(json.dumps(actual,indent=2)+'\n',encoding='utf8')
