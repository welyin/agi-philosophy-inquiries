"""Transport a genuine relative KG number excitation alongside the kinetic closure."""

from argparse import ArgumentParser
import hashlib
import json
import math
from pathlib import Path
import runpy

import numpy as np


HERE=Path(__file__).resolve().parent
CFG=json.loads((HERE/'inputs.json').read_bytes())
OLD=runpy.run_path(str(HERE/CFG['native_model']))
C=OLD['CFG']['coupling_8piG_gap_over_initial_volume']
DUST=OLD['CFG']['rest_budget_in_gaps']
GAP=OLD['GAP']


def close(a,b,tol=3e-9):
    np.testing.assert_allclose(a,b,atol=tol,rtol=0)


def read(state,weights,kg):
    l,h=state[:3].real,state[3:6].real
    u,v=state[6:9],state[9:12]
    vol=math.exp(l.sum())
    p2=np.exp(-2*l)
    omega=np.sqrt(1+p2)
    absv=abs(v)**2
    absu=abs(u)**2
    rho_kg=(2/GAP)*weights@(absv+omega**2*absu)+DUST/vol
    p_kg=(2/GAP)*(weights@(absv-omega**2*absu)+2*weights*p2*absu)
    rho_kin,p_kin=OLD['material'](l,weights,DUST)
    rho,p=(rho_kg,p_kg) if kg else (rho_kin,p_kin)
    return (rho,p,vol,p2,omega,h,u,v)


def rhs(state,weights,kg):
    rho,p,vol,p2,omega,h,u,v=read(state,weights,kg)
    kh=h.sum()
    grav=C*(p+.5*(rho-p.sum()))-kh*h
    pump=.5*(kh-p2*h/omega**2)
    return np.r_[h,grav,v,-kh*v-omega**2*u,abs(pump)]


def survey(weights,kg,resolution):
    h0=math.sqrt(C*(DUST+weights.sum())/3)
    w0=math.sqrt(2)
    u0=np.full(3,1/math.sqrt(2*w0))
    state=np.r_[np.zeros(3),np.full(3,h0),u0,-1j*w0*u0,np.zeros(3)]
    dt=1/resolution
    records={}
    worst=0.
    for m in range(resolution+1):
        rho,p,vol,p2,w,h,u,v=read(state,weights,kg)
        constraint=abs(h[0]*h[1]+h[1]*h[2]+h[2]*h[0]-C*rho)
        wr=vol*(u*v.conj()-v*u.conj())
        worst=max(worst,constraint,float(max(abs(wr-1j))))
        # These are instantaneous oscillator coordinates relative to the transported mode.
        beta2=vol*abs(w*u-1j*v)**2/(2*w)
        factor=2*vol*w*abs(u)**2
        integral=state[12:15].real
        assert np.all(beta2<=np.sinh(integral)**2+1e-9)
        assert np.all(factor>=np.exp(-2*integral)-1e-9)
        assert np.all(factor<=np.exp(2*integral)+1e-9)
        e_kg=(2/GAP)*weights@(abs(v)**2+w**2*abs(u)**2)
        e_v=(2/(GAP*vol))*weights@w
        close(e_kg-e_v,4/(GAP*vol)*weights@(w*beta2),1e-8)
        # Direct time derivative of stress from the two respective matter equations.
        kh=h.sum()
        if kg:
            drho=(2/GAP)*weights@(-2*kh*abs(v)**2-2*h*p2*abs(u)**2)-kh*DUST/vol
        else:
            drho=-kh*rho-(2/(GAP*vol))*weights@(h*p2/w)
        close(drho+kh*rho+h@p,0,1e-9)
        if any(m==round(t*resolution) for t in CFG['proper_clock']):
            records[str(m/resolution)]=np.array([p[0]-p[1],h[0]-h[1],
                                                 (state[0]-state[1]).real,e_kg/e_v-1,
                                                 max(beta2),max(integral)])
        if m==resolution:
            break
        k1=rhs(state,weights,kg)
        k2=rhs(state+dt*k1/2,weights,kg)
        k3=rhs(state+dt*k2/2,weights,kg)
        k4=rhs(state+dt*k3,weights,kg)
        state+=dt*(k1+2*k2+2*k3+k4)/6
    return records,worst


def compact(vec):
    return [round(float(x),10) or 0. for x in vec]


def run():
    weights=OLD['emission']()
    h0=math.sqrt(C*(DUST+4/9)/3)
    results={}
    for phase in CFG['source_weights']:
        w=weights[phase]
        d0=(w[0]-w[1])/2
        out={}
        for kg in [False,True]:
            coarse,*_=survey(w,kg,CFG['steps_per_unit_time'][0])
            fine,err=survey(w,kg,CFG['steps_per_unit_time'][1])
            assert err<2e-8
            for key in fine:
                close(coarse[key],fine[key],2e-8)
            out['KG' if kg else 'kinetic']={key:compact(val) for key,val in fine.items()}
        results[str(phase)]={'initial_pressure_difference':round(d0,10),
            'initial_pressure_derivatives_KG_kinetic':compact([-2*h0*d0,-4.5*h0*d0]),
            'shear_second_derivative_split':round(C*2.5*h0*d0,10),
            'windows':out}
        if phase==0:
            for obj in out.values():
                for row in obj.values():
                    close(row[:3],np.zeros(3))
    return {'initial_H':round(h0,10),'columns':['Px_minus_Py','Hx_minus_Hy',
            'log_ax_over_ay','same_geometry_relative_KG_energy_excess_over_kinetic_pairs',
            'max_beta_squared','max_integrated_absolute_pump'],
            'relative_energy_and_Wronskian_checked':True,'rows':results}


if __name__=='__main__':
    p=ArgumentParser(description=__doc__)
    p.add_argument('--check',action='store_true')
    args=p.parse_args()
    result=run()
    path=HERE/'results.json'
    if args.check:
        if json.loads(path.read_bytes())!=result:
            raise SystemExit('1844 results differ')
    else:
        with path.open('x',encoding='utf8',newline='\n') as f:
            f.write(json.dumps(result,indent=2)+'\n')
    print('1844 PASS',hashlib.sha256(path.read_bytes()).hexdigest()[:12])
