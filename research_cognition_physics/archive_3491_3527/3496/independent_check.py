"""A transverse-flux curvature deficit fixed entirely by the measured flat-band projectors."""
import argparse
import json
from pathlib import Path

import numpy as np


HERE=Path(__file__).resolve().parent
I=np.eye(2)
X=np.array([[0,1],[1,0]],complex)
Y=np.array([[0,-1j],[1j,0]])
Z=np.diag([1.,-1.])


def spectral(q,kx,ky,kz,mass,J):
    def dispersion(a):
        d=[J*np.sin(v) for v in (a,ky,kz)]
        M=mass+J*(3-np.cos(a)-np.cos(ky)-np.cos(kz))
        e=np.sqrt(sum(v*v for v in d)+M*M)
        return d,M,e
    d,M,e=dispersion(kx)
    dp,Mp,ep=dispersion(kx+q)
    overlap=1-(d[0]*dp[0]+d[1]*dp[1]-d[2]*dp[2]+M*Mp)/(e*ep)
    return np.mean(2*(.5*J*np.cos(kx+q/2)*np.cos(ky))**2*overlap/(e+ep))


def direct(q,x,ky,kz,mass,J,eta,b):
    n=len(x)
    phase=b*np.sin(q*x)/(2*np.sin(q/2))
    links=[np.roll(np.eye(n),1,axis=0).T,
           np.diag(np.exp(1j*(ky+phase))),np.eye(n)*np.exp(1j*kz)]
    p=[(t-t.conj().T)/(2j) for t in links]
    c=[np.eye(n)-(t+t.conj().T)/2 for t in links]
    odd=sum(np.kron(a,v) for a,v in zip((X,Y,Z),p))
    wtag=J*np.kron(I,sum(c))
    wcoh=J/2*(odd@odd+np.kron(I,sum(z@z for z in c)))
    H=np.kron(X,J*odd)+np.kron(Z,mass*np.eye(2*n)+(1-eta)*wtag+eta*wcoh)
    return float(np.linalg.eigvalsh(H)[:2*n].sum()/n)


def calc():
    ref=json.loads((HERE.parent/"3494"/"inputs.json").read_bytes())
    J=ref["J"]
    rows=[]
    for mass in ref["masses"]:
        whole=[]
        for n in (32,64,96):
            grid=(np.arange(n)+.5)*2*np.pi/n-np.pi
            xx,yy,zz=np.ix_(grid,grid,grid)
            zero=float(spectral(0,xx,yy,zz,mass,J))
            dq=2*np.pi/16
            finite=float(spectral(dq,xx,yy,zz,mass,J))
            whole.append(dict(grid=n,soft_curvature_quadratic_coefficient=zero,
                              finite_q_curvature_quadratic_coefficient=finite))
            assert zero>0 and finite>0
        n=24
        x=np.arange(n)
        q=2*np.pi/n
        ky,kz=.48,.7
        expected=spectral(q,x*q,ky,kz,mass,J)
        comparisons=[]
        # curvature divided by the mean-square spatial profile = 1/2.
        for b in (1e-3,4e-4):
            K=[]
            for eta in (0,.5,1):
                values=[direct(q,x,ky,kz,mass,J,eta,v) for v in (-b,0,b)]
                K.append(2*(values[0]+values[2]-2*values[1])/b**2)
            exact=4*(K[1]-(K[0]+K[2])/2)
            assert abs(exact-expected)<2e-6
            comparisons.append(dict(stripe_peak_flux=b,three_curvatures=K,
                                    quadratic_coefficient_from_real_sea=exact))
        rows.append(dict(mass=mass, held_out_slice_q=q, held_out_slice_ky_kz=[ky,kz],
                         real_slice_spectral_coefficient=float(expected), real_checks=comparisons, bulk=whole))
    return dict(rows=rows)


def close(a,b):
    if isinstance(a,dict):
        return a.keys()==b.keys() and all(close(a[k],b[k]) for k in a)
    if isinstance(a,list):
        return len(a)==len(b) and all(close(x,y) for x,y in zip(a,b))
    return np.isclose(a,b,rtol=2e-6,atol=1.6e-6)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    values=calc()
    path=HERE/"independent_results.json"
    if parser.parse_args().check:
        assert close(values,json.loads(path.read_bytes()))
    else:
        with path.open("x",encoding="utf8") as out:
            out.write(json.dumps(values,indent=2)+"\n")
    print("direction-record curvature deficit and full finite charge sea reproduced")
