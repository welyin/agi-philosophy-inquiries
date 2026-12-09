"""Return-pulse spectroscopy of a seven-orbital triangular star with calibrated phase shifters."""
import json
import math
from pathlib import Path
import sys

import numpy as np


SPACING=1.1256551158214805
OMEGA=math.sqrt(math.e)
AXES=np.arange(6)*math.pi/3
MARK=np.cos(2*AXES)
CHI=3.
BRIGHT=np.r_[0.,np.ones(6)/math.sqrt(6)]


def source(strain,mode,chi):
    if mode=="dilation":
        lengths=SPACING*np.full(6,math.exp(strain))
        rate=np.ones(6)
    else:
        dx=np.cos(AXES)**2*math.exp(2*strain)
        dy=np.sin(AXES)**2*math.exp(-2*strain)
        lengths=SPACING*np.sqrt(dx+dy)
        rate=(dx-dy)/(dx+dy)
    g=OMEGA*lengths*np.exp(-lengths**2/2)
    phi=chi*MARK*np.log(lengths/SPACING)
    dphi=chi*MARK*rate
    arm=g*np.exp(1j*phi)
    def star(v):
        a=np.zeros((7,7),dtype=complex)
        a[1:,0]=v
        a[0,1:]=v.conj()
        return a
    h=np.diag([0.]+[1.]*6)+star(arm)
    amplitude=star(arm*rate*(1-lengths**2))
    phase=star(1j*arm*dphi)
    shift=OMEGA*np.exp(-4*lengths**2)
    return h,amplitude,phase,dphi,float(np.sum(shift)),float(np.sum(-8*rate*lengths**2*shift))


def evolve(h,t,state):
    e,v=np.linalg.eigh(h)
    return v@(np.exp(-1j*t*e)*(v.conj().T@state))


BASE=source(0.,"dilation",0.)[0]
E,V=np.linalg.eigh(BASE)
G=V[:,0]
P=V[:,-1]
DARK=np.diag([0.]+[1.]*6)-np.outer(BRIGHT,BRIGHT)


def read(state):
    pd=float(np.linalg.norm(DARK@state)**2)
    pu=float(abs(np.vdot(P,state))**2)
    return dict(dark=pd,upper=pu,work=pd*(1-E[0])+pu*(E[-1]-E[0]))


def resolve(strain,mode):
    ht=source(strain,mode,0.)[0]
    ev=np.linalg.eigvalsh(ht)
    return 2*math.pi/(ev[-1]-ev[0])


def smooth(mode,strain,chi,rise,count,velocity_source=False):
    h_peak=source(strain,mode,chi)[0]
    hold=resolve(strain,mode)
    psi=G.copy()
    work=np.zeros(3)
    for up in [True,False]:
        if not up:
            if velocity_source:
                h_peak=source(strain,mode,0.)[0]
            psi=evolve(h_peak,hold,psi)
        for i in range(count):
            x=(i+.5)/count
            f=x*x*(3-2*x)
            u=strain*(f if up else 1-f)
            du=strain*6*x*(1-x)/rise*(1 if up else -1)
            h,hg,hp,dphi,common,dcommon=source(u,mode,chi)
            if velocity_source:
                h=source(u,mode,0.)[0]+np.diag(np.r_[0.,du*dphi])
            e,v=np.linalg.eigh(h)
            mid=v@(np.exp(-.5j*rise*e/count)*(v.conj().T@psi))
            psi=v@(np.exp(-.5j*rise*e/count)*(v.conj().T@mid))
            work+=(rise*du/count)*np.array([np.vdot(mid,hg@mid).real,
                np.vdot(mid,hp@mid).real,dcommon])
    return psi,work


def compute():
    u=.06
    modes={}
    for mode in ['dilation','area_preserving']:
        hold=resolve(u,mode)
        rows={}
        for tag,chi in [('real',0.),('phased',CHI)]:
            h,_,_,_,scalar,_=source(u,mode,chi)
            raw=read(evolve(h,hold,G))
            lab=h[1:,0]
            ref=source(u,mode,0.)[0]
            assert np.max(abs(np.linalg.eigvalsh(h)-np.linalg.eigvalsh(ref)))<1e-12
            assert np.max(abs(abs(ref[1:,0])-abs(lab)))<1e-12
            psi,w=smooth(mode,u,chi,.04,160)
            fine,wf=smooth(mode,u,chi,.04,320)
            vel,_=smooth(mode,u,chi,.04,320,True)
            finite=read(fine)
            err=abs(finite['work']-sum(wf))
            vel_error=np.linalg.norm(vel-fine)
            assert err<1e-6 and vel_error<3e-6 and np.linalg.norm(psi-fine)<2e-6
            row=dict(hold=hold,sudden=raw,smooth=finite,work_amplitude_phase_common=wf.tolist(),
                     work_residual=float(err), velocity_source_state_discrepancy=float(vel_error),
                     phase0_minus_phase1=float(np.angle(lab[0]*np.conj(lab[1]))))
            if mode=='dilation':
                overlap=(5+4*math.cos(1.5*chi*u))/9
                q=float(np.vdot(G[1:],G[1:]).real)*(1-overlap)
                e0=np.linalg.eigvalsh(h)[0]
                analytic=4*q*(1-q)*math.sin((1-e0)*hold/2)**2
                assert abs(raw['upper']+raw['dark']-analytic)<1e-12
                row['independent_return_loss']=analytic
            dhs=source(0.,mode,chi)[1:3]
            kick=(dhs[0]+dhs[1])@G
            row['infinitesimal_line_weights']=[float(abs(np.vdot(P,kick))**2),
                                                float(np.linalg.norm(DARK@kick)**2)]
            rows[tag]=row
        modes[mode]=rows
    return dict(strain=u,spacing=SPACING,chi=CHI,rise_and_fall_each=.04,
                dark_gap=1-E[0],upper_gap=E[-1]-E[0],modes=modes)


def compare(a,b):
    if isinstance(a,dict):
        assert a.keys()==b.keys()
        for k in a:compare(a[k],b[k])
    elif isinstance(a,list):
        assert len(a)==len(b)
        for x,y in zip(a,b):compare(x,y)
    else:
        assert math.isclose(a,b,rel_tol=2e-7,abs_tol=2e-11),(a,b)


if __name__=='__main__':
    dest=Path(__file__).with_name('independent_results.json')
    result=compute()
    if sys.argv[1:]==['--check']:
        compare(result,json.loads(dest.read_text(encoding='utf8')))
        print('3579 independent OK')
    elif not sys.argv[1:]:
        dest.write_text(json.dumps(result,indent=2)+'\n',encoding='utf8')
    else:
        raise SystemExit('use --check or no argument')
