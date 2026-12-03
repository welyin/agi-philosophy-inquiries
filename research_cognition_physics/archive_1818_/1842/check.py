"""Half-difference of conserved finite prestress sources and their optical shears."""

from argparse import ArgumentParser
from fractions import Fraction as F
import hashlib
from itertools import combinations
import json
import math
from pathlib import Path
import runpy

import numpy as np


HERE=Path(__file__).resolve().parent
CFG=json.loads((HERE/'inputs.json').read_bytes())
R=CFG['support_radius']


def close(a,b,eps=1e-11):
    np.testing.assert_allclose(a,b,rtol=0,atol=eps)


def matched_pressure():
    old=runpy.run_path(str(HERE/CFG['old_pair']))
    prior=runpy.run_path(str(old['HERE']/old['CFG']['source']))
    gamma,_,ring,contact,t,_,_=prior['prep']()
    sigma=np.diag([.25,.25,.1,.1,.1,.1,.1])
    route=np.kron(old['converter'](),np.eye(7))
    cycle=route@ring['unitary'](contact,2*t)
    terminal=cycle@np.kron(gamma,sigma)@cycle.conj().T
    close(np.trace(terminal[14:,14:]),2/9)
    close(np.trace(terminal[16:,16:]),1/9)
    field=runpy.run_path(str(HERE/CFG['old_material']))
    m=np.array(field['MASS'],float)
    eigen,rot=np.linalg.eigh(m)
    close(eigen,[1,4])
    q=np.array(CFG['selected_momentum'])
    t=sum(old['tensor_for_mode'](s*q,m,rot[:,0],field['stress']) for s in (-1,1))
    close(t,np.diag([2*math.sqrt(2),0,math.sqrt(2),0]))
    vol=(2*math.pi*CFG['box_side_over_2pi'])**3
    return t[2,2]/vol


def airy(x,amplitude):
    x=np.asarray(x)
    s=x@x/R**2
    if s>=1:
        return np.zeros((3,3))
    h=(amplitude/R**2)*(-10*(1-s)**4*np.eye(3)+80*(1-s)**3*np.outer(x,x)/R**2)
    return np.array([[h[2,2],0,-h[0,2]],[0,0,0],[-h[2,0],0,h[0,0]]])


def d4(pos,indices):
    # Fourth derivative of the Newtonian exterior potential 1/r.
    x=np.array([pos[i] for i in indices])
    r2=sum(v*v for v in pos)
    delta_xx=0
    for i,j in combinations(range(4),2):
        a,b=(k for k in range(4) if k not in (i,j))
        delta_xx+=int(indices[i]==indices[j])*x[a]*x[b]
    delta2=sum(int(indices[0]==indices[j])*int(indices[a]==indices[b])
               for j,a,b in [(1,2,3),(2,1,3),(3,1,2)])
    return (105*np.prod(x)-15*r2*delta_xx+3*r2*r2*delta2)/r2**4.5


def optics(b,phi,Z,nquad):
    # Return integrated R_xkxk and R_ykyk divided by G * int Phi.
    nodes,wts=np.polynomial.legendre.leggauss(nquad)
    value=np.zeros(2)
    for j,w in zip(nodes,wts):
        pos=(b*math.cos(phi),b*math.sin(phi),Z*j)
        xx,zz,xz,xy=[d4(pos,v) for v in
                       [(0,0,0,0),(2,2,2,2),(0,0,2,2),(0,0,1,1)]]
        rx=-2*xx-3*xz-zz
        ry=-2*xy+xz+zz
        close(rx+ry,0)
        value+=Z*w*np.array([rx,ry])
    return value


def run():
    p=matched_pressure()
    a=p*R**2*CFG['prestress_potential_in_units_of_pressure_times_radius_squared']
    modulus=p*CFG['young_modulus_in_pressure_units']
    baseline=np.diag([0.,-p,0.])
    xs=[np.array([.12,.26,-.34])*R,np.zeros(3),np.array([.58,-.22,.33])*R]
    for x in xs:
        s=airy(x,a)
        close(np.sum((baseline+s)**2)/(2*modulus),np.sum((baseline-s)**2)/(2*modulus))
        h=R*1e-5
        div=sum((airy(x+h*n,a)[:,i]-airy(x-h*n,a)[:,i])/(2*h)
                for i,n in enumerate(np.eye(3)))
        close(div,np.zeros(3),2e-11)
    mom=4*sum(F((-1)**i*math.comb(5,i),2*i+3) for i in range(6))
    # int Phi = pi * A R^3 * mom; the finite central column of Szz also analytic.
    center=-10*sum(F(2*(-1)**i*math.comb(4,i),2*i+1) for i in range(5))
    close(float(center),-512/63)
    M=math.pi*a*R**3*float(mom)
    nodes,weights=np.polynomial.legendre.leggauss(24)
    close(sum(R*w*airy([0,0,R*z],a)[2,2] for z,w in zip(nodes,weights)),a/R*float(center))
    rows=[]
    eta=CFG['half_read_length_over_impact']
    for b in CFG['impact_parameters']:
        assert b>math.pi*math.sqrt(2)*CFG['box_side_over_2pi']
        for angle in CFG['screen_angles_degrees']:
            phi=math.radians(angle)
            finite=optics(b,phi,eta*b,160)
            refined=optics(b,phi,eta*b,224)
            close(finite,refined)
            full=-24*math.cos(4*phi)/b**4
            bound=612/(eta*b)**4
            assert abs(finite[0]-full)<bound
            rows.append({'impact':b,'azimuth_deg':angle,'window_half_length':eta*b,
                         'infinite_Kxx_over_G_M':round(full,12),
                         'finite_Kxx_over_G_M':round(float(finite[0]),12),
                         'tail_absolute_bound_in_same_units':round(bound,12)})
    return {'single_y_pair_energy':round(2*math.sqrt(2),12),'matched_y_pressure':round(float(p),12),
            'potential_integral_over_pi_A_R_cubed':str(mom),
            'calibrated_integral_M':round(float(M),12),'central_column_over_A_div_R':str(center),
            'tail_relative_bound_on_extreme_axes':round(25.5/eta**4,12),
            'finite_optical_holds':rows,'exterior_Ricci_half_difference_zero':True,
            'stationary_closed_integrated_spatial_stress':0}


if __name__=='__main__':
    parser=ArgumentParser(description=__doc__)
    parser.add_argument('--check',action='store_true')
    args=parser.parse_args()
    data=run()
    path=HERE/'results.json'
    if args.check:
        if json.loads(path.read_bytes())!=data:
            raise SystemExit('1842 results differ')
    else:
        with path.open('x',encoding='utf8',newline='\n') as f:
            f.write(json.dumps(data,indent=2)+'\n')
    print('1842 PASS',hashlib.sha256(path.read_bytes()).hexdigest()[:12])
