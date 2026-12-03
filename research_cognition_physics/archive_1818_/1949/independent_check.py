"""Inverse-tensor optical moments and a real trapped-pair pulse response."""
import argparse
import hashlib
import itertools
import json
from pathlib import Path

import numpy as np

BASE = Path(__file__).resolve().parent
I = np.eye(3)
ZERO = np.zeros((3,3))
DIRECTIONS = [*I, *((I[i]+I[j])/np.sqrt(2) for i,j in [(0,1),(0,2),(1,2)])]


def cofactor(a):
    return np.linalg.det(a)*np.linalg.inv(a).T


def magnetic(b):
    x,y,z=b
    return np.array([[0,z,-y],[-z,0,x],[y,-x,0]])


def tomography(vals):
    d = np.diag(vals[:3]).astype(float)
    for val,(i,j) in zip(vals[3:],[(0,1),(0,2),(1,2)]):
        d[i,j]=d[j,i]=val-(d[i,i]+d[j,j])/2
    return d


def inverse(total, hall):
    x = (np.trace(hall@total)*total/2-total@hall@total)/np.linalg.det(total)
    return total/2-x, total/2+x


def impulse(neg, pos, b, binding):
    mat = np.block([[neg,ZERO],[ZERO,pos]])
    mass = np.linalg.inv(mat)
    current = np.vstack((-I,I)).T @ mat
    spring = .7**2*mass + binding*np.block([[I,-I],[-I,I]])
    gyro = np.block([[-magnetic(b),ZERO],[ZERO,magnetic(b)]])
    a = np.block([[np.zeros((6,6)),mat],[-spring,gyro@mat]])
    drive = np.vstack((np.zeros((6,3)),-I,I))
    read = np.hstack((np.zeros((3,6)),current))
    poles, basis = np.linalg.eig(a)
    assert np.max(np.abs(poles.real)) < 1e-10
    left,right = read@basis, np.linalg.solve(basis,drive)
    response0 = left@right
    response1 = (left*poles)@right
    np.testing.assert_allclose(response0,neg+pos,atol=2e-12)
    hall = cofactor(pos)-cofactor(neg)
    np.testing.assert_allclose(response1,magnetic(hall@b),atol=4e-12)
    return sorted(float(z.imag) for z in poles if z.imag > 0)


def spectral_characterisation(neg,pos):
    total = neg+pos
    hall = cofactor(pos)-cofactor(neg)
    reads = [float(v@hall@v) for v in DIRECTIONS]
    a,b = inverse(total,tomography(reads))
    np.testing.assert_allclose(a,neg,atol=2e-12)
    np.testing.assert_allclose(b,pos,atol=2e-12)
    for e in DIRECTIONS:
        np.testing.assert_allclose(neg@magnetic(e)@neg,magnetic(cofactor(neg)@e),atol=1e-12)
    return {'longitudinal':total.tolist(),'unit_field_hall_6':reads,
            'B08_z_then_x_signed_first_moment': [.8*reads[2],.8*reads[0]],
            'free_gyro_frequencies_B11_z':[1.1*np.sqrt(t@cofactor(m)@t) for t in [I[2]] for m in [neg,pos]],
            'free_gyro_frequencies_B11_x':[1.1*np.sqrt(t@cofactor(m)@t) for t in [I[0]] for m in [neg,pos]],
            'poles_B08_x_binding035':impulse(neg,pos,.8*I[0],.35),
            'poles_B08_x_binding11':impulse(neg,pos,.8*I[0],1.1)}


def run():
    first = spectral_characterisation(I,.5*I)
    second = spectral_characterisation(np.diag([1.1,.9,1]),np.diag([.4,.6,.5]))
    # An off-diagonal, non-coaxial positive pair checks the inverse away from scalar S.
    l=np.array([[1,.2,-.1],[.2,.9,.05],[-.1,.05,.8]])
    r=np.array([[.6,.04,.08],[.04,.5,-.02],[.08,-.02,.7]])
    assert np.linalg.norm(l@r-r@l)>.003
    noncoaxial = spectral_characterisation(l,r)
    assert min(np.linalg.eigvalsh(l).min(),np.linalg.eigvalsh(r).min())>.35
    exact_worst_frob = 0.
    for sign in itertools.product((-1.,1.),repeat=6):
        noise=tomography(sign)
        reconstructed=inverse(1.5*I,noise)[1]-.75*I
        exact_worst_frob=max(exact_worst_frob,np.linalg.norm(reconstructed,'fro'))
    assert exact_worst_frob <= np.sqrt(27)/1.5+1e-13
    return {'isotropic':first, 'anisotropic':second, 'non_coaxial':noncoaxial,
            'fixed_isotropic_S_frob_inverse_error_per_unit_directional_box':
                exact_worst_frob,'absolute_area_tail_and_norm_required':True}


def tidy(x):
    if isinstance(x,dict):
        return {k:tidy(v) for k,v in x.items()}
    if isinstance(x,list):
        return [tidy(v) for v in x]
    if isinstance(x,(np.floating,float)):
        return 0. if abs(x)<1e-12 else float(format(x,'.10g'))
    return x


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--check',action='store_true')
    opt=parser.parse_args()
    result=tidy(run())
    text=json.dumps(result,ensure_ascii=False,indent=2)+'\n'
    dst=BASE/'independent_results.json'
    if opt.check:
        if json.loads(dst.read_text(encoding='utf-8'))!=result:
            raise SystemExit('Independent result mismatch')
    else:
        dst.write_text(text,encoding='utf-8')
    print(hashlib.sha256(text.encode()).hexdigest()[:12])
