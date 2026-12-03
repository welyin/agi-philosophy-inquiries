"""Ray and mass matching outside two stationary stores of the measured fusion surplus."""
import argparse
import hashlib
import json
import math
from fractions import Fraction
from pathlib import Path
import runpy

import numpy as np


HERE = Path(__file__).resolve().parent
CFG = json.loads((HERE/'inputs.json').read_bytes())


def close(x,y):
    np.testing.assert_allclose(x,y,atol=4e-13,rtol=4e-12)


def clean(x):
    if isinstance(x,dict):
        return {k:clean(v) for k,v in x.items()}
    if isinstance(x,(tuple,list)):
        return [clean(v) for v in x]
    return round(float(x),14) or 0.


def fusion():
    archived=runpy.run_path(str(HERE/CFG['source']))['run']()
    primary=runpy.run_path(str(HERE/CFG['admission_and_routes']))['run']()
    ratio=primary['relative_dark_weight']
    px=4/(4+ratio)
    p_success=(4+ratio)/20
    assert abs(p_success-primary['singlet_and_admission_given_44'])<1e-10
    close(px*p_success,1/5)
    for r in [Fraction(1,2), Fraction(2,3), Fraction(9,10), Fraction(1)]:
        attenuation=2*(1-r)
        assert (1-attenuation/10)*Fraction(1,4)*4/(4+r)==Fraction(1,5)
    # Original Born data reconstructed at source; published outputs are rounded.
    delta=archived['gap_excess_in_kg_units']
    expected=delta*px
    assert abs(expected-archived['work_store_gain_per_accepted_shell_relative_to_unsplit'])<2e-10
    assert abs(1-px-archived['dark_population_in_accepted_total'])<2e-10
    c=CFG['correlated_parent_c']
    inherited=json.loads((HERE/CFG['old_two_parent_history']).read_bytes())
    assert any(row[0]==c for row in inherited['histories'])
    p44=(1+c)/4
    return delta,px,p_success,p44,expected


def f(m,r):
    return 1-2*m/r


def shell(m_in,m_out,r):
    """Proper rest energy and tangential pressure in geometrical mass units."""
    a,b=math.sqrt(f(m_in,r)),math.sqrt(f(m_out,r))
    rest=2*(m_out-m_in)/(a+b)
    surface_density=rest/(4*math.pi*r*r)
    pressure=((1-m_out/r)/b-(1-m_in/r)/a)/(8*math.pi*r)
    assert surface_density>abs(pressure)
    close(rest,r*(a-b))
    return dict(proper=rest,pressure_over_density=pressure/surface_density)


def solve_static(mu1,M,R1,R2,Rref,read_radii):
    m=mu1-mu1**2/(2*R1)
    inner=shell(0,m,R1)
    outer=shell(m,M,R2)
    close(mu1,inner['proper'])
    match=f(M,R2)/f(m,R2)
    def squared(r):
        if r<=R1:
            return match*f(m,R1)/f(M,Rref)
        if r>=R2:
            return f(M,r)/f(M,Rref)
        return match*f(m,r)/f(M,Rref)
    close(squared(R2),match*f(m,R2)/f(M,Rref))
    # Independent static normalisation: integrate d ln N /dr in each vacuum interval.
    roots,weights=np.polynomial.legendre.leggauss(24)
    def integral(mass,a,b):
        if a==b:
            return 0.
        rr=a+(1+roots)*(b-a)/2
        return ((b-a)/2)*np.dot(weights,mass/(rr*rr*(1-2*mass/rr)))
    squared_values={}
    for name,r in read_radii.items():
        val=squared(r)
        if r<=R2:
            integ=integral(m,max(r,R1),R2)+integral(M,R2,Rref)
        else:
            integ=integral(M,r,Rref)
        close(val,math.exp(-2*integ))
        squared_values[name]=val
    return dict(intermediate_mass=m,inner=inner,outer=outer,clock_sq=squared_values)


def run():
    delta,px,success,p44,mean=fusion()
    radii=CFG['radii']
    R1,R2,Rref=[radii[k] for k in ['inner','outer','reference']]
    r=radii['midpoint_clock']
    a,b,c=radii['middle_clocks']
    read=dict(center=0.,middle=r,gap1=a,gap2=b,gap3=c,exterior=50.)
    data=CFG['new_static_fixture']
    mu=data['inner_proper_mass_length_base']
    M=data['total_ADM_mass_length']
    e=data['geometry_length_per_KG_energy']*delta
    # Only an actual X branch transfers one rung. All other endpoints cancel in differences.
    inside=solve_static(mu+e,M,R1,R2,Rref,read)
    outside=solve_static(mu,M,R1,R2,Rref,read)
    D={key:outside['clock_sq'][key]-inside['clock_sq'][key] for key in read}
    mI,mO=inside['intermediate_mass'],outside['intermediate_mass']
    for key,rv in read.items():
        if rv<R2:
            theory=(f(M,R2)/f(M,Rref)*2*(mI-mO)*(1/max(rv,R1)-1/R2)
                    /(f(mI,R2)*f(mO,R2)))
            close(D[key],theory)
    ratio=(1/r-1/R2)/(1/R1-1/R2)
    close(D['middle'],ratio*D['center'])
    fraction=(1/b-1/c)/(1/a-1/c)
    close(D['gap2'],fraction*D['gap1']+(1-fraction)*D['gap3'])
    close(D['exterior'],0)
    shell_transfer=outside['outer']['proper']-inside['outer']['proper']
    compensation=shell_transfer-e
    close(shell_transfer,2*(mI-mO)/(math.sqrt(f(mI,R2))+math.sqrt(f(mO,R2))))
    # Omitting the outer adjustment while holding the proper deposited energy
    # leads to another ADM Schwarzschild mass, tested by the external clock.
    incorrect_outer_rest=inside['outer']['proper']+e
    M_unclosed=mO+incorrect_outer_rest*math.sqrt(f(mO,R2))-incorrect_outer_rest**2/(2*R2)
    unclosed=solve_static(mu,M_unclosed,R1,R2,Rref,read)
    h1=CFG['finite_layers']['inner_halfwidth']
    h2=CFG['finite_layers']['outer_halfwidth']
    assert R1+h1<a<b<c<R2-h2
    lo=(1/r-1/(R2-h2))/(1/(R1-h1)-1/(R2-h2))
    hi=(1/r-1/(R2+h2))/(1/(R1+h1)-1/(R2+h2))
    for x in [R1-h1,R1+h1]:
        for y in [R2-h2,R2+h2]:
            rr=(1/r-1/y)/(1/x-1/y)
            assert lo-2e-16<=rr<=hi+2e-16
    # One alternative thick store = several ordinary static thin layers; use
    # the same endpoint ADM mass and different interior/pressure profiles.
    layer_radii=[R1-h1,R1+h1,R2-h2,R2+h2]
    def nested(r,ms):
        log=0.
        for index,R in enumerate(layer_radii):
            if r<R:
                log+=math.log(f(ms[index+1],R)/f(ms[index],R))
        current=ms[sum(R<=r for R in layer_radii)]
        base=1. if r==0 else f(current,r)
        return base*math.exp(log)/f(M,Rref)
    mbase=[0.,.03,.12,.27,M]
    malt=[0.,.031,.125,.271,M]
    for mass_list in [mbase,malt]:
        for j,R in enumerate(layer_radii):
            shell(mass_list[j],mass_list[j+1],R)
    thick=[nested(rv,malt)-nested(rv,mbase) for rv in [0.,a,b,c,r]]
    close(thick[2],fraction*thick[1]+(1-fraction)*thick[3])
    tol=CFG['clock_budget']['single_endpoint_squared_rate_error']
    assert abs(D['center'])>4*tol
    return clean(dict(source=dict(single_X_energy=delta,P_X_given_success=px,
                    P_success_given_four_four=success,P_four_four=p44,
                    P_paid_X_per_four_four=success*px,P_paid_X_per_original_parent_trial=p44*success*px,
                    deposited_energy_per_success=mean,
                    deposited_energy_per_all_four_four=success*mean,
                    deposited_energy_per_original_parent_trial=p44*success*mean),
             inner_placement=inside,outer_placement=outside,
             active_branch=dict(D_clock_squared=D,outer_proper_mass_gain=shell_transfer,
                     outer_regulator_net=compensation,actual_mI_minus_mO=mI-mO,
                     weak_center_log_rate=e*(1/R1-1/R2),
                     exact_center_log_rate=.5*math.log(outside['clock_sq']['center']/inside['clock_sq']['center'])),
             complete_44_ensemble_clock_differences={j:v*px*success for j,v in D.items()},
             complete_source_ensemble_clock_differences={j:v*px*success*p44 for j,v in D.items()},
             middle_center_thin_ratio=ratio,three_middle_weight_first=fraction,
             first_order_finite_width_ratio_interval=[lo,hi],
             explicit_multilayer_D=thick,explicit_multilayer_middle_over_center=thick[-1]/thick[0],
             measurement=dict(max_single_endpoint_squared_error=tol,thin_ratio_residual_bound=2*tol*(1+ratio),
                              three_gap_interpolation_residual_bound=4*tol),
             omitted_outer_regulator=dict(ADM_mass_mismatch=M_unclosed-M,
                              exterior_D_with_different_reference_redshift=unclosed['clock_sq']['exterior']-inside['clock_sq']['exterior'])))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--check',action='store_true')
    args=p.parse_args()
    result=run()
    target=HERE/'results.json'
    if args.check:
        if result!=json.loads(target.read_bytes()):
            raise ValueError('1859 archived source or geometric prediction changed')
        print('1859 PASS',hashlib.sha256(target.read_bytes()).hexdigest()[:12])
    else:
        target.write_text(json.dumps(result,indent=2)+'\n',encoding='utf8')
