"""Late chemical relaxation, conditional blackbody freeze-out, and photon-number audit."""
import argparse
import json
import math
from functools import lru_cache
from pathlib import Path

import numpy as np


HERE=Path(__file__).resolve().parent
PI=math.pi
ALPHA=1/137.03600367491742
ME=510998.95
MPL=1.22089e28
ZETA3=1.2020569031595943
NPH=2*ZETA3/PI**2
SGAMMA=4*PI**2/45
EPSILONS=[2.280366762575486e-5,3e-5,4e-5,4.7563925364490904e-5]


def gauss(a,b,n):
    x,w=np.polynomial.legendre.leggauss(n)
    return (x+1)*(b-a)/2+a,w*(b-a)/2


class Tables:
    def __init__(self,n):
        self.u,self.w=gauss(0,8,n)
        self.c,self.cw=gauss(0,1,n)
        self.y,self.yw=gauss(0,70,2*n)

    def kve(self,n,z):
        z=np.asarray(z)[...,None]
        y=self.u**2
        c=1+y/z
        polynomial=c if n==1 else 2*c*c-1
        return (2*np.exp(-y)*polynomial/np.sqrt(2*z+y))@self.w

    @lru_cache(maxsize=16000)
    def thermal_factor(self,x):
        y=2+self.u**2/x
        beta2=(y-2)*(y+2)/y**2
        r=(1-beta2[:,None])/(1-beta2[:,None]*self.c**2)
        integral=2*(r*r+(1-r)**2)@self.cw
        numerator=self.u*np.exp(-self.u**2)*y*y*np.sqrt(beta2)*integral*self.kve(1,x*y)
        return float(numerator@self.w/(2*self.kve(2,x)**2))

    @lru_cache(maxsize=16000)
    def thermo(self,x):
        # A single scalar charge state: n/T^3, rho/T^4, and entropy/T^3.
        if x>90:
            return 0.,0.,0.
        energy=np.sqrt(x*x+self.y**2)
        weight=self.yw*self.y**2/(2*PI**2*np.expm1(energy))
        number=float(weight.sum())
        rho=float(weight@energy)
        return number,rho,rho+float(weight@(self.y**2/(3*energy)))


def background(x,tabs):
    n,rho,s=tabs.thermo(x)
    sem=SGAMMA+4*s
    gs=sem*45/(2*PI**2)
    ratio=(gs/9.5)**(1/3)
    radiation=PI**2/15+4*rho+7*PI**2/40*ratio**4
    return sem,gs,radiation,(NPH+4*n)/sem,ratio


def rates(x,eps,tabs,equality):
    m=eps*ME; t=m/x
    sem,gs,rho,_,_=background(x,tabs)
    # Three two-helicity neutrinos have rho/T_nu^4 = 7*pi^2/40.
    late=PI**2/15+7*PI**2/40*(2/9.5)**(4/3)
    matter=late*equality/t*(gs/2)
    hub=t*t*math.sqrt(8*PI*(rho+matter)/3)/MPL
    factor=tabs.thermal_factor(x)
    sigma0=2*PI*ALPHA**2*eps**4/m**2
    density=x*x*math.exp(-x)*tabs.kve(2,x)/(2*PI**2) if x<720 else 0.
    drag=4*(PI**2/15*t**4)*(4*sigma0/3)/(3*m)
    return {'Yeq':density/sem,'A':sem*t**3*sigma0*factor/hub,
            'thermally_averaged_over_threshold':factor,'annihilation_rate_over_H':density*t**3*sigma0*factor/hub,
            'Thomson_drag_over_H':drag/hub,'H_eV':hub}


def freeze(eps,grid,tables,equality,empty):
    mass=eps*ME
    y=0. if empty else rates(grid[0],eps,tables,equality)['Yeq']
    first=None
    for left,right in zip(grid[:-1],grid[1:]):
        x=math.sqrt(left*right)
        rate=rates(x,eps,tables,equality)
        eq=rate['Yeq']
        ent_left=background(left,tables)[1]
        ent_right=background(right,tables)[1]
        elapsed=math.log(right/left)-math.log(ent_right/ent_left)/3
        # Exact positivity-preserving update for constant midpoint coefficients.
        a=rate['A']*elapsed
        if eq>1e-60:
            b=math.tanh(a*eq)
            y=(y+eq*b)/(1+y*b/eq)
        else:
            y=y/(1+y*a)
        if x>3 and first is None and eq and y>=1.5*eq:
            first=x
    ratio=4*y*SGAMMA/NPH
    return {'x_at_50_percent_departure_midpoint':first,'all_scalar_per_photon':ratio,
            'conditional_omega_h2':mass*ratio*410.7/10537.}


def run():
    tab=Tables(48)
    test=Tables(72)
    assert abs(tab.thermal_factor(1e5)-1)<1e-4
    for x in (.5,2,4,10,100):
        assert abs(tab.thermal_factor(x)-test.thermal_factor(x))<1e-9
    matrix=[]
    for x in (0.,1.,2.,3.,4.,5.,8.,15.):
        sem,gs,rho,number,ratio=background(x,tab)
        matrix.append({'x':x,'EM_gs':gs,'Tnu_over_T_if_equilibrium':ratio,
                       'comoving_photons_plus_scalars_relative_to_relativistic':number/(NPH/SGAMMA)})
    rows=[]
    for eps in EPSILONS:
        samples={str(x):rates(x,eps,tab,.8) for x in (.5,2,4,6,8,10,15,30)}
        grid=np.geomspace(2,2e4,1201)
        ordinary=freeze(eps,grid,tab,.8,False)
        finer=freeze(eps,np.geomspace(2,2e4,2401),tab,.8,False)
        empty=freeze(eps,grid,tab,.8,True)
        assert abs(ordinary['all_scalar_per_photon']/finer['all_scalar_per_photon']-1)<2e-4
        assert abs(ordinary['all_scalar_per_photon']/empty['all_scalar_per_photon']-1)<1e-7
        rows.append({'epsilon':eps,'mass_eV':eps*ME,'sample_rates':samples,'with_matter':finer,
                     'radiation_only':freeze(eps,grid,tab,0.,False)})
    return {'Mpl_eV':MPL,'equilibrium_entropy_number_test':matrix,'late_equilibrium_Tnu_over_T':(2/9.5)**(1/3),
            'late_equilibrium_neutrino_Neff':3*(5.5/9.5)**(4/3),'benchmarks':rows}


def close(a,b):
    if isinstance(a,dict):
        return a.keys()==b.keys() and all(close(v,b[k]) for k,v in a.items())
    if isinstance(a,list):
        return len(a)==len(b) and all(close(v,w) for v,w in zip(a,b))
    return math.isclose(a,b,abs_tol=1e-11,rel_tol=1e-8)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--check',action='store_true')
    args=parser.parse_args()
    result=run()
    target=HERE/'independent_results.json'
    if args.check:
        assert close(result,json.loads(target.read_text(encoding='utf-8')))
        print('3355 thermal rate, conditional relic, and comoving-number checks passed')
    else:
        target.write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8')
