"""RF-phase dependent quantum exchange between spin probes on the driven three-ion crystal."""
import argparse
import json
import math
from pathlib import Path
import runpy

import numpy as np

HERE=Path(__file__).resolve().parent


def hessian(x,az,ky):
    z,u=x[:2]
    pos=np.array([[-z,u],[0,-2*u],[z,u]])
    matrix=np.diag([az]*3+[ky]*3)
    for i in range(3):
        for j in range(i):
            v=pos[i]-pos[j]
            r=np.linalg.norm(v)
            block=az*(3*np.outer(v,v)/r**2-np.eye(2))/r**3
            a,b=[i,i+3],[j,j+3]
            for rows,cols,sign in ((a,a,1),(b,b,1),(a,b,-1),(b,a,-1)):
                matrix[np.ix_(rows,cols)]+=sign*block
    return matrix


def substep(K,dt):
    # Taylor series for cos(sqrt(K)t), sin(sqrt(K)t)/sqrt(K), and both primitives.
    eye=np.eye(len(K))
    functions=[]
    for initial in range(4):
        term=(dt**initial/math.factorial(initial))*eye
        total=term.copy()
        for j in range(1,6):
            term=(-dt**2/((2*j+initial)*(2*j+initial-1)))*(K@term)
            total+=term
        functions.append(total)
    C,S,D,E=functions
    return np.block([[C,S],[-K@S,C]]),np.vstack((D,S)),np.hstack((S,D)),E


def cycle_response(cfg,prior,mesh):
    data=json.loads((HERE/cfg['trap_calibration']).read_bytes())
    az,ay,q=prior['dc_z'],prior['dc_y'],prior['q_radial']
    dt=math.pi/mesh
    orbit=np.r_[prior['coordinates_initial'],0.,0.]
    def derivative(t,s):
        z,u,vz,vu=s
        coupling=az/(z*z+9*u*u)**1.5
        return np.array([vz,vu,-az*z+coupling*z+az/(4*z*z),
                         -(ay-2*q*math.cos(2*t))*u+3*coupling*u])
    steps=[]
    for j in range(mesh):
        t=j*dt
        def step(s,u,h):
            a=derivative(u,s)
            b=derivative(u+h/2,s+h*a/2)
            c=derivative(u+h/2,s+h*b/2)
            e=derivative(u+h,s+h*c)
            return s+h*(a+2*b+2*c+e)/6
        mid=step(orbit,t,dt/2)
        orbit=step(mid,t+dt/2,dt/2)
        K=hessian(mid,az,ay-2*q*math.cos(2*t+dt))
        steps.append((*substep(K,dt),K))
    assert max(abs(orbit-np.r_[prior['coordinates_initial'],0.,0.]))<2e-8
    def one(site,phase):
        P=np.eye(12)
        v=np.zeros(12)
        row=np.zeros(12)
        b=0.
        f=np.eye(6)[site+3]/(cfg['width_fraction']*math.pi)
        for j in range(mesh):
            M,D,integral,E,_=steps[(j+phase)%mesh]
            if j<round(mesh*cfg['width_fraction']):
                r=.5*f@integral
                b+=r@v+.5*f@E@f
                row+=r@P
                v=M@v+D@f
            else:
                v=M@v
            P=M@P
        return P,v,row,b
    h=cfg['periods_between_same_source']
    delay=cfg['second_source_delay_periods']
    output={}
    force=cfg['force_impulse']
    # Use 3036's high-accuracy clock frequencies, not the two readers' gate phases.
    theta=np.pi*2*np.array([data['secular_kHz']['y'][0],data['secular_kHz']['z'][0],
                             *prior['driven_relative_kHz']])/data['drive_kHz']
    c=np.array([1.])
    for a in theta:
        c=np.convolve(c,[1,-2*np.cos(h*a),1])
    c/=max(abs(c))
    assert len(c)==cfg['pulse_count_each']
    for phase in cfg['rf_phase_in_periods']:
        transforms=[one(i,round(phase*mesh)) for i in range(3)]
        P=transforms[0][0]
        symp=np.block([[np.zeros((6,6)),np.eye(6)],[-np.eye(6),np.zeros((6,6))]])
        np.testing.assert_allclose(P.T@symp@P,symp,atol=2e-12)
        for site in (1,2):
            phis=[]
            tails=[]
            for sign in (1,-1):
                state=np.zeros(12)
                action=0.
                for j,weight in enumerate(c):
                    for which,mult,blank in ((0,1,delay-1),(site,sign,h-delay-1)):
                        M,v,r,b=transforms[which]
                        amp=force*weight*mult
                        action+=amp*(r@state)+amp**2*b
                        state=M@state+v*amp
                        if j==len(c)-1 and which==site: break
                        state=np.linalg.matrix_power(P,blank)@state
                phis.append(action)
                tails.append(np.linalg.norm(state))
            cross=(phis[0]-phis[1])/2
            output[f'p{phase}_site{site}']={'phase':cross,'signed_spin_YZ':-np.sin(2*cross),
                                          'final_coordinate_norm_at_mesh':max(tails)}
    width=int(round(mesh*cfg['width_fraction']))
    state=np.zeros(12)
    drive_work=np.zeros(2)
    rf_work=0.
    max_displacement=0.
    # One vacuum-centered coherent branch at zero RF phase, +Z at both outer ions.
    # Keep the three independent sources (optical A, optical B, entire RF Hessian).
    for period in range(h*(len(c)-1)+delay+1):
        which=period%h
        site=0 if which==0 else 2
        f=np.zeros(6)
        if which in (0,delay):
            f[3+site]=force*c[period//h]/(math.pi*cfg['width_fraction'])
        for j in range(mesh):
            M,D,_,_,K=steps[j]
            active=bool(j<width and which in (0,delay))
            after=M@state+(D@f if active else 0)
            if active:
                drive_work[int(site==2)] += f@(after[:6]-state[:6])
            qvec=after[:6]
            rf_work+=.5*qvec@(steps[(j+1)%mesh][4]-K)@qvec
            max_displacement=max(max_displacement,max(abs(qvec)))
            state=after
    excess=(state[6:]@state[6:]+state[:6]@steps[0][4]@state[:6])/2
    assert abs(excess-sum(drive_work)-rf_work)<1e-9
    output['outer_work_ledger']={'drive_work':drive_work.tolist(),'rf_work':rf_work,
             'final_excess_at_cycle_boundary':excess,'max_sampled_site_displacement':max_displacement}
    # A model trained only on the COM spectra did not reproduce both measured
    # relative frequencies. Evaluate the actual pulse polynomial at those two lines.
    def filt(freq):
        arg=2*np.pi*h*freq/data['drive_kHz']
        return abs(c@np.exp(1j*arg*np.arange(len(c))))
    output['filter_at_published_centers']={key:float(filt(value[0]))
                              for key,value in data['held_out_kHz'].items()}
    envelopes={}
    for key,(freq,err) in data['held_out_kHz'].items():
        limits=2*np.pi*h*np.array([freq-err,freq+err])/data['drive_kHz']
        assert 0<min(limits)<max(limits)<np.pi
        co=np.cos(limits)[:,None]-np.cos(h*theta)
        assert np.all(co[0]*co[1]>0)
        envelopes[key]=(abs(c[0])*2**len(theta)*
                        np.prod([np.min(abs(co),axis=0),np.max(abs(co),axis=0)],axis=1)).tolist()
    output['filter_bounds_on_reported_frequency_ranges']=envelopes
    return output


def compute(cfg):
    old=runpy.run_path(str(HERE/cfg['loaded_model']))
    data=json.loads((HERE/cfg['trap_calibration']).read_bytes())
    prior=old['solve']([x[0] for x in data['secular_kHz'].values()],data['drive_kHz'],480)
    tables=[cycle_response(cfg,prior,i) for i in cfg['period_mesh']]
    mesh_diff=max(abs(tables[0][key]['phase']-r['phase']) for key,r in tables[-1].items()
                  if key.startswith('p'))
    differences={}
    for site in (1,2):
        differences[str(site)]=tables[-1][f'p0.5_site{site}']['phase']-tables[-1][f'p0_site{site}']['phase']
    assert mesh_diff<.0001 and differences['2']<-.10
    return {'calibration_q':prior['q_radial'],'meshes':tables,'max_phase_mesh_difference':mesh_diff,
            'phase_switch_at_each_receiver':differences,
            'drive_duration_us':(6*(cfg['pulse_count_each']-1)+3+cfg['width_fraction'])*1e3/data['drive_kHz']}


def compare(a,b):
    if isinstance(a,dict):
        assert a.keys()==b.keys()
        for k in a: compare(a[k],b[k])
    elif isinstance(a,list):
        assert len(a)==len(b)
        for i,j in zip(a,b): compare(i,j)
    else: np.testing.assert_allclose(a,b,atol=2e-8,rtol=1e-9)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    g=p.add_mutually_exclusive_group(required=True)
    g.add_argument('--write',action='store_true')
    g.add_argument('--check',action='store_true')
    args=p.parse_args()
    out=compute(json.loads((HERE/'inputs.json').read_bytes()))
    path=HERE/'results.json'
    if args.write:
        with path.open('x',encoding='utf8',newline='\n') as f:
            f.write(json.dumps(out,indent=2,allow_nan=False)+'\n')
    else:
        compare(out,json.loads(path.read_bytes()))
        print('3037 same crystal finite Floquet fanout, closure protocol and spin response verified.')
