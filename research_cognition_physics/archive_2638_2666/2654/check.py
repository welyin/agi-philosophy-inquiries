"""Finite nonlinear mechanical echo and optical contrast in the two-mode shear cavity."""
import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent


def normal_moment(power, mean, variance):
    total = 0.
    for j in range(power//2+1):
        double_fact = math.prod(range(1,2*j,2))
        total += math.comb(power,2*j)*mean**(power-2*j)*variance**j*double_fact
    return total


def make_setup(c):
    k2, width = c['quadratic_stiffness_over_Delta'], c['q_zero_point_width']
    slope, curvature = 3/5, 41/25
    bare = k2-curvature
    ratio = math.sqrt(k2/bare)
    quantum = 2*k2*width**2
    return dict(k2=k2,bare=bare,ratio=ratio,quantum=quantum,
                width=width,shift=slope/k2,mean_occ=c['bare_mean_occupation'])


def bounds(c,p):
    n=p['mean_occ']
    radius,pad=c['linear_gear_radius'],c['soft_gear_excess']
    mean=2*p['shift']
    var=p['width']**2*(2*n+1)*p['ratio']
    # Gaussian norm under the displaced quadratic propagator, uniformly in phase.
    local=(math.exp(radius)/3)*math.sqrt(normal_moment(6,mean,var))
    logtail=min(0.,math.log(2)-(radius-mean)**2/(2*var))
    tail_upper=math.exp(max(-700.,logtail))
    remainder_l4=(math.exp(radius+pad)+1+0.6*normal_moment(4,mean,var)**0.25
                  +0.82*normal_moment(8,mean,var)**0.25)
    outer=remainder_l4*tail_upper**0.25
    return (local+outer)/p['quantum'],logtail/math.log(10),local,outer


def reference_vis(theta,p):
    ratio,n=p['ratio'],p['mean_occ']
    g=p['shift']/p['width']
    return math.exp(-(n+0.5)*g*g*(ratio*math.sin(theta)**2
                                   +(1-math.cos(theta))**2/ratio))


def worst_reference_exponents(theta,slack,p):
    # Valid interval bounds using the mean-value theorem component by component.
    si,one_cos=abs(math.sin(theta)),1-math.cos(theta)
    mult=(p['mean_occ']+0.5)*(p['shift']/p['width'])**2
    ratio=p['ratio']
    low=mult*(ratio*max(0.,si-slack)**2+max(0.,one_cos-slack)**2/ratio)
    high=mult*(ratio*min(1.,si+slack)**2+min(2.,one_cos+slack)**2/ratio)
    return math.exp(-high),math.exp(-low)


def clipped(q,r,pad):
    return np.sign(q)*(np.minimum(abs(q),r)+pad*np.tanh(np.maximum(0.,abs(q)-r)/pad))


def nonlinear_check(c,p,dimension):
    # Oscillator quadrature and two-level optical branch propagation. Agreement
    # of basis sizes is a numerical check; the errors certified above use no cutoff.
    n=np.arange(dimension,dtype=float)
    annihilation=np.diag(np.sqrt(n[1:]),1)
    q=p['width']*(annihilation+annihilation.T)
    qvals,vecs=np.linalg.eigh(q)
    g=clipped(qvals,c['linear_gear_radius'],c['soft_gear_excess'])
    href=np.diag(n+0.5)
    def potential(vals):
        return (vecs*vals)@vecs.T
    hbare=href+potential(-.82*qvals**2/p['quantum'])
    eb,vb=np.linalg.eigh(hbare)
    beta=p['ratio']*math.log1p(1/p['mean_occ'])
    pops=np.exp(-beta*(eb-eb[0]))
    rho=(vb*(pops/pops.sum()))@vb.T
    hs=[]
    for sign in (-1,1):
        epsilon=np.sqrt(np.cosh(2*g)+sign*.6*np.sinh(2*g))
        hs.append(np.linalg.eigh(href+potential((epsilon-1-.82*qvals**2)/p['quantum'])))
    rows={}
    for name,theta in [('quarter',math.pi/2),('half',math.pi),('cycle',2*math.pi)]:
        minus,plus=[(v*np.exp(-1j*theta*e))@v.T for e,v in hs]
        z=np.trace(rho@minus.conj().T@plus)
        assert abs(z.imag)<2e-11
        difference=plus-minus
        defect=float(np.trace(difference@rho@difference.conj().T).real/2)
        best_phase=np.angle(np.trace(rho@plus))
        residual=plus-np.exp(1j*best_phase)*np.eye(dimension)
        distance=math.sqrt(max(0.,np.trace(residual@rho@residual.conj().T).real))
        rows[name]={'optical_contrast':float(z.real),'one_minus_contrast':defect,
                    'purified_return_distance_modulo_common_phase':distance}
    return rows


def run(c):
    p=make_setup(c)
    rate,logtail,local,outer=bounds(c,p)
    slack=c['angular_clock_error']
    data={}
    for name,theta in [('quarter',math.pi/2),('half',math.pi),('cycle',2*math.pi)]:
        per=theta*rate
        v=reference_vis(theta,p)
        branch_dist=math.sqrt(2*(1-v))+2*per
        lower=max(0.,v-2*per,1-branch_dist**2/2)
        upper=min(1.,v+2*per)
        vlo,vhi=worst_reference_exponents(theta,slack,p)
        err=(theta+slack)*rate
        # Near the full cycle the exact harmonic sine bounds are much tighter.
        if name=='cycle':
            cutoff=(p['mean_occ']+.5)*(p['shift']/p['width'])**2
            vlo=math.exp(-cutoff*(p['ratio']*slack**2+slack**4/(4*p['ratio'])))
            vhi=1
        timed_lo=max(0.,vlo-2*err,1-(math.sqrt(2*(1-vlo))+2*err)**2/2)
        data[name]={'phase_over_pi':theta/math.pi,'reference_optical_contrast':v,
                    'single_branch_duhamel':per,
                    'optical_contrast_interval':[lower,upper],
                    'with_timing_error_interval':[timed_lo,min(1.,vhi+2*err)]}
    ratio=p['ratio']
    n=p['mean_occ']
    nh=(n+.5)*(ratio+1/ratio)/2-.5
    anomalous=(n+.5)*(ratio-1/ratio)/2
    rotation_rms=math.sqrt(2*nh**2+nh+anomalous**2)
    timed_purified=((2*math.pi+slack)*rate+slack*rotation_rms
                    +math.sqrt((2*n+1)*ratio)*p['shift']/p['width']*slack/2)
    # A finite bin in a separate half-period run. + branch has negative q.
    angle=math.pi
    error=(angle+slack)*rate
    sigma=p['width']*math.sqrt((2*n+1)*ratio)
    mean_low=p['shift']*(1+math.cos(slack))
    band=c['deadband_plus_position_error']
    correct_lower=.5*math.erfc((band-mean_low)/(math.sqrt(2)*sigma))-error
    pos_error=c['absolute_position_readout_error']
    assert band>pos_error
    # Wrong sign requires passing the nominal threshold despite the worst meter shift.
    wrong_upper=.5*math.erfc((band-2*pos_error+mean_low)/(math.sqrt(2)*sigma))+error
    seq=[nonlinear_check(c,p,m) for m in c['numerical_basis_sizes']]
    for name in data:
        lo,hi=data[name]['optical_contrast_interval']
        value=seq[-1][name]['optical_contrast']
        assert lo-1e-10<=value<=hi+1e-10
        assert abs(value-seq[0][name]['optical_contrast'])<5e-8
    assert seq[-1]['cycle']['purified_return_distance_modulo_common_phase']<=2*math.pi*rate
    assert timed_purified<.04 and data['cycle']['with_timing_error_interval'][0]>.998
    assert data['half']['with_timing_error_interval'][1]<.025 and correct_lower>.84
    cost={'I_Delta_over_hbar2':1/(4*p['k2']*p['width']**4),
          'cycle_in_hbar_over_Delta':2*math.pi/p['quantum'],
          'initial_mean_mechanical_energy_over_Delta':(n+.5)*p['quantum']/ratio,
          'initial_photon_energy_quadratic_error_upper_over_Delta':
              local+outer,
          'success_opportunities_per_registered_trial':'retain original thermal release, storage and retrieval efficiencies'}
    old=json.loads((ROOT.parent/'2653'/'inputs.json').read_text(encoding='utf8'))
    # L=2 ell, Delta=sqrt(5) pi hbar c/L and I=16m ell² in round 2653.
    inertia_old=old['inertia_over_single_ballast_mass_halfside_squared']*(5*math.pi**2/4)*old['ballast_rest_energy_over_photon_energy']
    k2_old=(4*(.6**4)*inertia_old)**(1/3)
    old_cfg=dict(c, quadratic_stiffness_over_Delta=k2_old, q_zero_point_width=.6/k2_old)
    old_p=make_setup(old_cfg)
    old_rate,_,_,_=bounds(old_cfg,old_p)
    old_e=2*math.pi*old_rate
    old_mirror={'ballast_rest_energy_over_Delta':old['ballast_rest_energy_over_photon_energy'],
                'unchanged_I_Delta_over_hbar2':inertia_old,
                'new_bare_stiffness_over_Delta':old_p['bare'],
                'q_zero_point_width':old_p['width'],
                'cycle_in_hbar_over_Delta':2*math.pi/old_p['quantum'],
                'exact_time_purified_return_upper':old_e,
                'exact_time_cycle_contrast_lower':1-2*old_e**2,
                'exact_time_half_contrast_upper':reference_vis(math.pi,old_p)+old_e}
    cutoff=c['optional_preparation_bare_level_cutoff']
    rejected=(n/(1+n))**(cutoff+1)
    finite_prep={'highest_initial_bare_level':cutoff,'rejected_thermal_probability':rejected,
                 'purification_distance_from_full_gibbs':
                     math.sqrt(2*rejected/(1+math.sqrt(1-rejected)))}
    return {'round':2654,'original_ballasts_alt':old_mirror,'optional_filter':finite_prep,'setup':p,'cost':cost,'branch_error_per_radian':rate,
            'reference_all_times_log10_outer_probability_upper':logtail,
            'duhamel_residual_over_Delta_local':local,'outer_residual_upper_over_Delta':outer,
            'calibrated_phase_intervals':data,'exact_time_purified_branch_return_upper':2*math.pi*rate,
            'timed_purified_branch_return_upper':timed_purified,
            'separate_half_cycle_spatial_test':{'correct_signed_bin_lower':correct_lower,
                'wrong_signed_bin_upper':wrong_upper,'nominal_bin_edge':band-pos_error},
            'nonlinear_numerical_check':seq[-1],
            'two_basis_contrast_agreement_within':5e-8}


def outward(value, upper):
    if value==0 or value==1:
        return float(value)
    unit=10.**(math.floor(math.log10(abs(value)))-9)
    adjusted=value+(1 if upper else -1)*abs(value)*1e-13
    count=math.ceil(adjusted/unit) if upper else math.floor(adjusted/unit)
    return float(format(count*unit,'.10g'))


def round_output(x):
    if isinstance(x,dict):
        result={}
        for key,value in x.items():
            if key.endswith('_interval'):
                result[key]=[outward(value[0],False),outward(value[1],True)]
            elif key.endswith('_upper'):
                result[key]=outward(value,True)
            elif key.endswith('_lower'):
                result[key]=outward(value,False)
            else:
                result[key]=round_output(value)
        return result
    if isinstance(x,list):
        return [round_output(v) for v in x]
    if isinstance(x,float):
        return float(format(x,'.7g'))
    return x


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--check',action='store_true')
    cfg=json.loads((ROOT/'inputs.json').read_text(encoding='utf8'))
    result=round_output(run(cfg))
    blob=(json.dumps(result,ensure_ascii=False,indent=2,allow_nan=False)+'\n').encode('utf8')
    out=ROOT/'results.json'
    if parser.parse_args().check:
        assert result==json.loads(out.read_text(encoding='utf8'))
    else:
        out.write_bytes(blob)
    print('2654 PASS',hashlib.sha256(blob).hexdigest()[:12])
    print(result['calibrated_phase_intervals'])
    print(result['nonlinear_numerical_check'],result['separate_half_cycle_spatial_test'])
    print('return',result['exact_time_purified_branch_return_upper'],
          result['timed_purified_branch_return_upper'])
