"""Two real material branches on one pressure-actuated, finite elastic graph."""
import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np

HERE=Path(__file__).resolve().parent


def path(n):
    bond=np.eye(n)[1:]-np.eye(n)[:-1]
    return bond.T@bond


def load(cfg,m,n):
    # Average the registered interface over each finite x pad. The same averaging
    # is used both by the ruler and by the y/z mechanical transmissions.
    size=cfg['sites_x']
    xi=(np.arange(size)+.5)/size
    cos_avg=np.cos(2*np.pi*m*xi)*np.sinc(m/size)
    smoothing=1+cfg['elastic_smoothing_first_harmonic']*m*m
    return n*n/(m*m+n*n)*(1-cos_avg/smoothing)/cfg['pressure_stiffness']


def lattice(cfg,q,heavy=False,competitor=False):
    dy,dz=[4*np.sin(k*np.pi/cfg['transverse_sites'])**2 for k in cfg['harmonics_y_z']]
    y=np.exp(-2*cfg['gear_gain']*q)
    z=np.exp(2*cfg['gear_gain']*q)
    if heavy and competitor:
        y=y*(1+cfg['selective_link_gain']*np.tanh(q))
    return path(len(q))+np.diag(dy*y+dz*z)


def port(mat,Z):
    left=np.eye(len(mat))[:,0]
    return np.linalg.solve(mat-Z*np.eye(len(mat)),left)[-1]


def finite_port(L,mass2,Z,cfg,qabs):
    # A force of area one, constant on [0,tau]. The measured output is integrated
    # only until T. The missing tail bound uses the lower spectral frequency.
    t=cfg['terminal_time']
    tau=cfg['rectangular_impulse_duration']
    s=np.sqrt(Z+mass2)
    force=np.expm1(1j*s*tau)/(1j*s*tau)
    v,U=np.linalg.eigh(L)
    freq=np.sqrt(v+mass2)
    weights=U[0]*U[-1]
    integral=0j
    for w,weight in zip(freq,weights):
        # After the rectangular pulse, response = sinc(w*tau/2)*sin(w*(t-tau/2))/w.
        pplus=np.exp(-1j*w*tau/2)*np.exp(1j*(s+w)*t)/(-1j*(s+w))
        pminus=np.exp(1j*w*tau/2)*np.exp(1j*(s-w)*t)/(-1j*(s-w))
        integral+=weight*np.sinc(w*tau/(2*np.pi))*(pplus-pminus)/(2j*w)
    inf=port(L,Z)
    finite=inf-integral/force
    # Independent direct quadrature of the actual finite-time trace.
    times=np.linspace(0,t,round(t/cfg['readout_time_step'])+1)
    w=freq[:,None]
    tt=times[None,:]
    signal=np.where(tt<=tau,(1-np.cos(w*tt))/(tau*w*w),
                    np.sinc(w*tau/(2*np.pi))*np.sin(w*(tt-tau/2))/w)
    data=np.exp(1j*s*times)*(weights@signal)
    trap=(data[:-1]+data[1:]).sum()*0.5*(times[1]-times[0])/force
    # Uniform across both links and every allowed pad error, including competitor.
    dy,dz=[4*np.sin(k*np.pi/cfg['transverse_sites'])**2 for k in cfg['harmonics_y_z']]
    floor=math.sqrt(mass2)
    ceiling2=mass2+4+math.exp(2*cfg['gear_gain']*qabs)*(dz+dy*(1+abs(cfg['selective_link_gain'])))
    tail=np.exp(-s.imag*t)/(s.imag*floor*abs(force))
    assert abs(finite-inf)<=tail*(1+1e-10)
    assert abs(trap-finite)<2e-9
    # Composite trapezoid error from uniform bounds on derivatives; tau is a node.
    h=cfg['readout_time_step']
    u_bound=1/floor
    ud_bound=1.
    udd_bound=1/tau+ceiling2/floor
    sampling=t*h*h*(abs(s)**2*u_bound+2*abs(s)*ud_bound+udd_bound)/(12*abs(force))
    return {'drive_frequency':s.real,'electronic_weight_decay':s.imag,
            'pulse_transform_magnitude':abs(force),'finite_response':pair(finite),
            'direct_trace_response':pair(trap),'tail_upper':tail,'sampling_upper':sampling}


def pair(z):
    return [float(z.real),float(z.imag)]


def run(c):
    count=c['sites_x']
    angles=np.arange(3)*2*np.pi/3
    beams=np.stack((np.cos(angles),np.sin(angles)),axis=1)
    np.testing.assert_allclose((2/3)*beams.T@beams,np.eye(2),atol=1e-14)
    O=np.array([[.8,-.6],[.6,.8]])
    mass2=np.array(c['onsite_squared_frequencies'])
    M=O@np.diag(mass2)@O.T
    Z=complex(*c['common_squared_spectral_coordinate'])
    assert Z.imag>0 and path(count).shape==(count,count)
    dy,dz=[4*np.sin(k*np.pi/c['transverse_sites'])**2 for k in c['harmonics_y_z']]
    q0=np.zeros(count)
    L0=lattice(c,q0)
    W=np.linalg.inv(L0-Z*np.eye(count))
    zero=port(L0,Z)
    cases={}
    for m,n in ((1,2),(2,1)):
        q=load(c,m,n)
        L=lattice(c,q)
        relevant=np.linalg.eigvalsh(L)
        assert relevant.min()<Z.real<relevant.max()
        exact=port(L,Z)
        weak_derivative=-(W@np.diag(2*c['gear_gain']*(dz-dy)*q)@W)[-1,0]
        h=1e-5
        symmetric=(port(lattice(c,h*q),Z)-port(lattice(c,-h*q),Z))/(2*h)
        assert abs(symmetric-weak_derivative)<1e-9
        alternative=port(lattice(c,q,True,True),Z)
        # Explicit two-pol component graph; ports project on onsite eigenvectors.
        Kfull=np.kron(L,np.eye(2))+np.kron(np.eye(count),M)
        for b in (0,1):
            entire=np.linalg.inv(Kfull-(mass2[b]+Z)*np.eye(2*count))
            source=np.kron(np.eye(count)[0],O[:,b])
            dest=np.kron(np.eye(count)[-1],O[:,b])
            cross=np.kron(np.eye(count)[-1],O[:,1-b])
            np.testing.assert_allclose(dest@entire@source,exact,atol=1e-13)
            assert abs(cross@entire@source)<1e-13
        qabs=np.max(abs(q))+c['each_profile_read_error']
        finite=[finite_port(L,mm,Z,c,qabs) for mm in mass2]
        # Finite wave-number group velocities at a separately calibrated plateau.
        ky,kz=[2*np.pi*k/c['transverse_sites'] for k in c['harmonics_y_z']]
        kx=c['group_velocity_kx']
        w2=4*np.sin(kx/2)**2+dy*np.exp(-2*c['gear_gain']*q[0])+dz*np.exp(2*c['gear_gain']*q[0])
        groupx=[np.sin(kx)/np.sqrt(w2+mm) for mm in mass2]
        # Frozen physical q probe inputs. Bound arbitrary errors for the competitor too.
        dq=c['each_profile_read_error']
        qabs=np.max(abs(q))+dq
        expbound=np.exp(2*c['gear_gain']*qabs)
        lam=abs(c['selective_link_gain'])
        base_dL=2*c['gear_gain']*(dy+dz)*expbound*dq
        extra_dL=dy*lam*(2*c['gear_gain']+1)*expbound*dq
        base_error=base_dL/(Z.imag**2)
        alt_error=(base_dL+extra_dL)/(Z.imag**2)
        # Even if branch trials use separately reloaded pads, the two model
        # prediction disks remain disjoint after counting measurement errors twice.
        measured=sum(f['sampling_upper']+f['tail_upper'] for f in finite)
        measured+=2*c['each_complex_port_calibration_error']
        error=3*base_error+alt_error+2*measured
        center=q[count//2]
        gain=c['gear_gain']
        y,z=np.exp(-2*gain*center),np.exp(2*gain*center)
        common_force=gain*(dy*y-dz*z)
        select=c['selective_link_gain']
        alt_force=common_force+select*dy*y*(gain*np.tanh(center)-.5/np.cosh(center)**2)
        cases[f'TM{m}{n}0']={'pad_q':q.tolist(),'center_pad_force_per_unit_pattern_norm2':[common_force,alt_force],
            'finite_spatial_spectrum':relevant.tolist(),
            'common_port_response':pair(exact),'pump_off_to_on_response':pair(exact-zero),
            'weak_pump_derivative_at_zero':pair(weak_derivative),
            'selective_heavy_response':pair(alternative),
            'selective_heavy_minus_light_magnitude':abs(alternative-exact),
            'selected_discrimination_error_upper':error,
            'separation_certified':bool(abs(alternative-exact)>error),
            'finite_ports_light_heavy':finite,'sampled_group_vx_light_heavy':groupx}
    assert cases['TM120']['separation_certified']
    return {'round':2661,'pressure_off_response':pair(zero),'onsite_matrix':M.tolist(),
            'squared_frequency_spacing':float(mass2[1]-mass2[0]),'cases':cases}


def clean(x):
    if isinstance(x,dict):
        return {k:clean(v) for k,v in x.items()}
    if isinstance(x,list):
        return [clean(v) for v in x]
    if isinstance(x,(float,np.floating)):
        return float(format(x,'.8g'))
    return x


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--check',action='store_true')
    c=json.loads((HERE/'inputs.json').read_text(encoding='utf8'))
    result=clean(run(c))
    buf=(json.dumps(result,indent=2,ensure_ascii=False,allow_nan=False)+'\n').encode('utf8')
    out=HERE/'results.json'
    if p.parse_args().check:
        assert json.loads(out.read_text(encoding='utf8'))==result
    else:
        out.write_bytes(buf)
    print('2661 PASS',hashlib.sha256(buf).hexdigest()[:12])
    for name,x in result['cases'].items():
        print(name,x['pad_q'],x['common_port_response'],
              x['selective_heavy_minus_light_magnitude'],x['selected_discrimination_error_upper'])
