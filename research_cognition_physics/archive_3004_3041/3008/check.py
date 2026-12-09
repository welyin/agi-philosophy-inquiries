"""Test the same finite routing degree of freedom against two clocks and a joint holdout."""
import argparse
import json
from pathlib import Path

import numpy as np


HERE=Path(__file__).resolve().parent


def level(x,g,det):
    h=np.array([[x,g],[g,det]])
    e, v=np.linalg.eigh(h)
    root=np.hypot(x-det,2*g)
    lo=(x+det-root)/2
    p=(1-(x-det)/root)/2
    c=-2*g*g/root**3
    np.testing.assert_allclose([e[0],abs(v[0,0])**2, e[1]-e[0]], [lo,p,root])
    return lo,p,c


def route_checks():
    # Generic four-port controller, including two working ports.
    k=np.array([[0.,1,.2,0],[1,-1.,0,.3],[.2,0,2.,.7],[0,.3,.7,-.5]])
    p=np.diag([1,1,0,0])
    vals=[]
    for x in (-.5,0,.8,1.875):
        e,u=np.linalg.eigh(k+x*p)
        a=u.conj().T @ p @ u[:,0]
        prob=float(a[0].real)
        curvature=-2*sum(abs(a[1:])**2/(e[1:]-e[0]))
        dt=2e-4
        energy=lambda z: np.linalg.eigvalsh(k+z*p)[0]
        fd=(energy(x-dt)+energy(x+dt)-2*energy(x))/dt**2
        assert abs(fd-curvature)<2e-7
        assert 2*prob*(1-prob)/(e[-1]-e[0])-1e-13 <= -curvature <= 2*prob*(1-prob)/(e[1]-e[0])+1e-13
        vals.append([x,prob,float(curvature)])
    return vals


def compute(cfg):
    assert json.loads((HERE/cfg['three_spin_register']).read_bytes())['drive_g_over_J']==.0625
    assert json.loads((HERE/cfg['second_clock']).read_bytes())['assisted_gaps_A_M_B'][2]==cfg['dimer_gap']
    a=cfg['three_spin_excitations'][1]
    b=cfg['dimer_gap']
    g=cfg['hopping']
    out={}
    for d in cfg['parking_detunings']:
        f=lambda x: level(x,g,d)[0]
        E={str(x):f(x)-f(0) for x in cfg['three_spin_excitations']+[b,a+b]}
        cross=f(a+b)-f(a)-f(b)+f(0)
        maxband=max(np.hypot(-d,2*g),np.hypot(a+b-d,2*g))
        p_lo=level(a+b,g,d)[1]
        p_hi=level(0,g,d)[1]
        minvar=min(p_lo*(1-p_lo),p_hi*(1-p_hi))
        lower=2*minvar*a*b/maxband
        assert -cross >= lower-1e-13
        ctime=cfg['ramsey_time']
        # Conditional phase witness after local |+> clock preparations in the dressed encoding.
        phase=-cross*ctime
        conc=abs(np.sin(phase/2))
        direct=np.exp(-1j*ctime*np.array([[f(0),f(b)],[f(a),f(a+b)]]))/2
        np.testing.assert_allclose(2*abs(np.linalg.det(direct)),conc,atol=1e-13)
        signal_force=cfg['source_detuning_slope']*(level(a,g,d)[1]-p_hi)
        h=1e-5
        alt=lambda y:level(a,g,y)[0]-level(0,g,y)[0]
        np.testing.assert_allclose(signal_force,-cfg['source_detuning_slope']*(alt(d+h)-alt(d-h))/(2*h),atol=1e-10)
        out[str(d)]={'excitation_spectrum':E,'small_gap_rate':p_hi,'first_clock_rate':E[str(a)]/a,
                     'second_clock_rate':E[str(b)]/b,'conditional_shift':cross,'bound_on_absolute_shift':lower,
                     'conditional_phase':phase,'decoded_two_clock_concurrence':conc,
                     'clock_state_force_difference':signal_force}
    lines=[out[str(d)]['excitation_spectrum'][str(a)] for d in cfg['parking_detunings']]
    tol=4*(cfg['loaded_model_halfwidth']+cfg['independent_line_or_joint_phase_energy_halfwidth'])
    for row in out.values():
        assert abs(row['conditional_shift'])>tol
    x=np.array([0,a,b,a+b])
    gate=np.diag(np.exp(-1j*cfg['step_period_in_hbar_over_J']*x))
    step=np.block([[np.zeros((4,4)),np.eye(4)],[gate,np.zeros((4,4))]])
    np.testing.assert_allclose(step@step,np.kron(np.eye(2),gate),atol=1e-14)
    return {'settings':out,'finite_perturbation_four_port_samples':route_checks(),
            'first_clock_rate_ratio':lines[1]/lines[0], 'four_energy_difference_error':tol}


def compare(a,b):
    if isinstance(a,dict):
        assert a.keys()==b.keys()
        for k in a:
            compare(a[k],b[k])
    else:
        np.testing.assert_allclose(a,b,atol=4e-10,rtol=2e-10)


if __name__=='__main__':
    cli=argparse.ArgumentParser()
    mode=cli.add_mutually_exclusive_group(required=True)
    mode.add_argument('--write',action='store_true')
    mode.add_argument('--check',action='store_true')
    args=cli.parse_args()
    r=compute(json.loads((HERE/'inputs.json').read_bytes()))
    path=HERE/'results.json'
    if args.write:
        with path.open('x',encoding='utf8') as f:
            json.dump(r,f,indent=2,allow_nan=False)
            f.write('\n')
    else:
        compare(r,json.loads(path.read_bytes()))
        print('3008: finite autonomous dwell, joint gaps, material force and cyclic alternative verified')
