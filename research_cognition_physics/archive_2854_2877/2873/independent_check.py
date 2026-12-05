"""Independent conformal Maxwell bounds and phase enclosure for a local late pulse."""
import argparse
import json
import math
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent


def read(path):
    return json.loads((HERE/path).read_text(encoding="utf8"))


def transfer_check():
    # A finite oblique momentum, both transverse components, noncommuting metric steps.
    d = np.array([2., -1., 3.])
    w = np.linalg.norm(d)
    _, _, vh = np.linalg.svd(d.reshape(1, 3))
    u = vh[1:].T
    curl = np.cross(d, u.T).T
    zero, eye = np.zeros((2, 2)), np.eye(2)
    J = np.block([[zero, eye], [-eye, zero]])
    G0 = np.diag([w*w,w*w,1,1])
    cov = (w/2)*np.linalg.inv(G0)
    gamma = np.zeros(3)
    total_var = 0.
    for gamma_next,dt in [([.025,-.015,-.01],5.), ([-.015,.03,-.015],47.), ([0.,0.,0.],9.3)]:
        total_var += np.max(np.abs(gamma_next-gamma))
        gamma = np.asarray(gamma_next)
        fac = np.diag(np.exp(2*gamma))
        G = np.block([[curl.T @ fac @ curl,zero],[zero,u.T @ fac @ u]])
        vals,vecs = np.linalg.eigh(G)
        sqrt = (vecs*np.sqrt(vals)) @ vecs.T
        vals,vecs = np.linalg.eigh(1j*sqrt @ J @ sqrt)
        rotation = ((vecs*np.exp(-1j*dt*vals)) @ vecs.conj().T).real
        X = np.linalg.solve(sqrt, rotation @ sqrt)
        cov = X @ cov @ X.T
        radius=np.linalg.eigvalsh(sqrt @ cov @ sqrt)/(w/2)
        assert math.exp(-2*total_var)<=radius.min() and radius.max()<=math.exp(2*total_var)
    return [float(radius.min()),float(radius.max())]


def calculate():
    light = read('../2871/results.json')['narrow']
    block = read('../2869/results.json')['histories']['narrow']['menus']
    base = read('../2865/results.json')
    kappa = base['dimensionless_einstein_coupling']
    n=np.array(light['grid'])
    spacing=read('../2865/inputs.json')['initial_spacing_times_mass']
    vol=float(np.prod(n))*spacing**3
    k=2*math.sin(math.pi*spacing/2)/spacing
    rhoEM=light['maxwell_vacuum_density']+2*k/vol
    dEM=light['maxwell_vacuum_pressures'][0]-light['maxwell_vacuum_pressures'][1]
    h=2.3e-15
    T=read('../2868/inputs.json')['T_in_inverse_mass']
    clock = read('../2868/inputs.json')['relative_window']
    upper = T*max(clock)+.05
    A=h*upper
    rho0=(64+2+1)/spacing**3+rhoEM
    rho=rho0*math.exp(6*A)
    H0=math.sqrt(kappa*rho0/3)
    bootstrap=H0+upper*(3*kappa*rho+3*h*h)
    assert bootstrap<h
    # With initially zero shear: max|Hi-Hj| <= 2 kappa*rho exp(6A) t.
    # This also dominates |Hi-H|, so the same integral bounds Var(gamma).
    V=kappa*rho*math.exp(6*A)*upper**2
    rel=math.expm1(6*V)
    em_err=abs(dEM)*math.expm1(4*A)+2*rhoEM*math.exp(4*A)*rel
    geom={}
    for setting,old in block.items():
        scalar=old['d0']
        d0=scalar+dEM
        base_error=(abs(d0)*math.expm1(7*A)+math.exp(7*A)*(em_err+
                    2*old['y_norm']*math.exp(10*A)*V))
        slope=math.exp(17*A)*old['asym_norm']*10*h
        osc=math.exp(4*A)*(abs(scalar)*(1+1.e-12)+
                  .5*math.exp(4*A)*(1+4*A)*old['osc_norm_over_w'])
        ends=[]
        for t in [T*min(clock)-.05, upper]:
            central= -k*kappa*d0*t**3/3
            err=k*kappa*(base_error*t**3/3+slope*t**4/12+osc*t*t)
            ends.append([central-err, central+err])
        geom[setting]=[min(x[0] for x in ends),max(x[1] for x in ends)]
    port=light['regional_flat_pulse']
    amplitude=port['imaginary_axis_coherence_response']
    contrast=amplitude*(math.sin(geom['record'][0])-math.sin(geom['idle'][1]))
    width=read('../2871/inputs.json')['regional_ramsey_window_over_inverse_mass']
    wmax=math.sqrt(8)/spacing  # only kz=0 survives the sum of sites
    min_sinc=math.sin(wmax*width*.5)/(wmax*width*.5)
    phase_cap=(2*port['ramsey_field_work']/(min_sinc**2)*math.exp(A+6*V)*width/6+
               .5*port['optimal_lambda']**2*port['variance_with_finite_window']*
               math.expm1(20*V)/min_sinc**2)
    # Freeze only common b across the pulse; its positive sinc drift cannot rotate the code.
    gain_drift=wmax*width*math.expm1(A)/(4*min_sinc)
    complex_drift=8*(math.expm1(12*V)+wmax*width**2*h*math.exp(A))/min_sinc
    product=math.expm1(4*math.log1p(complex_drift))
    four_real=math.expm1(4*math.log1p(gain_drift))
    variance_drift=math.expm1(2*math.log1p(2*(gain_drift+complex_drift)))
    gain=math.exp(2*variance_drift)*(1+four_real)-1
    ports={}
    for setting,(lo,hi) in geom.items():
        # Allow all matter twice in the late pulse. Forces act on the geometry for <=width.
        terminal_kick=8*k*kappa*rho*math.exp(7*A)*width**3
        lo-=terminal_kick
        hi+=terminal_kick
        de=amplitude*(product*(1+gain)+gain*math.sin(hi))
        ports[setting]=[(amplitude*math.sin(lo)-de)*math.cos(phase_cap),
                        amplitude*math.sin(hi)+de]
    joint_gap=ports['record'][0]-ports['idle'][1]-2.e-6
    assert joint_gap>0
    return {'H0':H0, 'H_upper':bootstrap, 'variation_gamma':V,
            'Maxwell_pressure_xy_error':em_err, 'vac_plus_pair_d0':dEM,
            'relative_conformal_covariance_stress_error':rel, 'phase_by_setting':geom,
            'frozen_flat_parity_separation_lower':contrast,'time_ordered_phase_cap':phase_cap,
            'signed_parity_after_transport':ports,'separation_after_terminal_bias':joint_gap,
            'oblique_mode_final_covariance_eigenrange':transfer_check()}


def agrees(a,b):
    if isinstance(a,dict): return a.keys()==b.keys() and all(agrees(x,b[k]) for k,x in a.items())
    if isinstance(a,list): return len(a)==len(b) and all(agrees(x,y) for x,y in zip(a,b))
    return math.isclose(a,b,rel_tol=1e-10,abs_tol=1e-22)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--check',action='store_true')
    z=calculate()
    if parser.parse_args().check:
        assert agrees(z,read('independent_results.json'))
        print('2873 independent phase/Maxwell OK')
    else:
        (HERE/'independent_results.json').write_text(json.dumps(z,indent=2)+'\n',encoding='utf8')
