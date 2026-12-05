"""Check the static support, finite-thickness lapse and transfer without subtracting nearby lapses."""
import argparse
import json
from decimal import Decimal, localcontext
from pathlib import Path


HERE=Path(__file__).resolve().parent
D=Decimal


def read(name):
    return json.loads((HERE/name).read_text(encoding="utf8"),parse_float=D,parse_int=D)


def compute():
    old=read('../2874/results.json')
    c=read('../2863/inputs.json')['physical_light_speed_m_s']
    kggev=read('../2854/inputs.json')['kg_GeV']
    mu=D('1e36')/kggev
    m_in=old['example_mass_kg']
    # The two histories must use precisely the old convention for G/c².
    Gc=old['example_schwarzschild_radius_m']/(2*m_in)
    r=D(100)
    d=D('1e-7')
    pi=D('3.1415926535897932384626433832795028842')
    g=read('../../archive_2843_2853/2851/inputs.json')['g']
    alpha=(1-2*Gc*m_in/r).sqrt()
    beta=alpha-Gc*mu/r
    m_out=(1-beta**2)*r/(2*Gc)
    binding_per_mass=1-(m_out-m_in)/mu
    shell_pressure=(1/(alpha*beta)-1)/4
    sigma=mu/(4*pi*r*r)
    assert abs(m_out-m_in-(mu*alpha-Gc*mu**2/(2*r)))<D('1e-33')
    assert 0<shell_pressure<1
    # Smooth shell: m'=mu*w(r)*sqrt(f) for a chosen proper-mass profile.  For the
    # lapse envelope and curvature only 0<=w<=2/d, supported at R+-d/2, is needed.
    inner=r-d/2
    m_cap=m_in+mu
    fmin=1-2*Gc*m_cap/inner
    psi=Gc*m_cap/(inner**2*fmin)
    radial_log=psi*d
    redshift=radial_log.exp()-1
    density=2*mu/(4*pi*inner**2*d)
    pt=inner*psi/2*(r+d/2)/inner
    tidal=2*Gc*m_cap/inner**3+4*pi*Gc*density*(1+2*pt)
    # Geometric amplitude error on an ideal fixed-id, resonantly driven trimer hop.
    weak=read('../../archive_2843_2853/2852/inputs.json')
    energy=(weak['momentum_abs_GeV']**2+max(weak['masses_GeV'].values())**2).sqrt()
    # Conservative allocation: rest-transfer energy on antipodal sides of the
    # step, 2 * (largest colour cost + U(1) + binding ~ 1GeV) at the station and bank.
    moved=2*energy+2
    detuning=moved*redshift
    drive_eps=redshift
    # For a detuned two-level half-Rabi pulse, probability loss is bounded by
    # u² + (pi/2)^2 (|delta g/g|+u²/[2(1-|delta g/g|)])², u=|delta E/(2g)|.
    u=detuning/(2*g*(1-drive_eps))
    half_loss=u*u+(pi/2*(drive_eps+u*u*(1+drive_eps)/2))**2
    old_s=read('../../archive_2843_2853/2853/results.json')
    shifts = {}
    rs=2*m_out*Gc
    for k, row in read('../../archive_2824_2842/2825/results.json')['runs'].items():
        L=row['common_baseline_km']*1000
        shifts[k]=2/c*((beta-1)*L+beta*rs*((L+r-rs)/(r-rs)).ln())
    answer = {k:float(v) for k,v in {
        'proper_shell_kg':mu,'ADM_mass_total_kg':m_out,
        'ADM_new_over_proper_fraction_defect':binding_per_mass,'surface_pressure_over_surface_energy':shell_pressure,
        'surface_mass_density_kg_m2':sigma,'hoop_pressure_N_m':shell_pressure*sigma*c*c,
        'test_to_loaded_clock_fractional_change':1-beta/alpha,'finite_shell_radial_log_lapse_bound':radial_log,
        'finite_shell_redshift_ratio_minus_one_upper':redshift,'smooth_density_upper_kg_m3':density,
        'smooth_tangential_pressure_over_energy_upper':pt,'absolute_orthonormal_Riemann_upper_per_m2':tidal,
        'example_per_hop_detuning_bound_GeV':detuning,'three_hops_fixed_id_leak_upper':3*half_loss,
        'rare_flag_prior_success_lower':old_s['one_way_all_trials_probability_interval'][0],
        'full_instrument_old_one_percent_budget':old_s['sufficient_total_instrument_error_for_one_percent_conditional']
    }.items()}
    answer['radar_shift_from_flat_areal_time_s']={k:float(v) for k,v in shifts.items()}
    return answer


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--check',action='store_true')
    with localcontext() as ctx:
        ctx.prec=80
        result=compute()
    file=HERE/'independent_results.json'
    if p.parse_args().check:
        assert result==json.loads(file.read_text(encoding='utf8'))
        print('2875 supported shell independent OK')
    else:
        file.write_text(json.dumps(result,indent=2)+'\n',encoding='utf8')
