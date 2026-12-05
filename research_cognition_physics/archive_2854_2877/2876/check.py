"""Local weak charge transfer, finite temporal-mode collector, and all starts."""
import argparse
import json
import math
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent


def read(path):
    return json.loads((HERE/path).read_text(encoding='utf-8-sig'))


def compute():
    cfg = read('inputs.json')
    matter = read(cfg['constituents'])
    trimer = read(cfg['trimer'])
    kinetic = read(cfg['kinematics'])
    hbar = trimer['hbar_GeV_s']
    me = kinetic['electron_MeV'] * 1e-3
    p = kinetic['central_momentum_eV'] * 1e-9
    masses = matter['masses_GeV']
    pu = matter['momentum_abs_GeV']
    delta = (masses['d']**2-masses['u']**2)/(math.hypot(pu,masses['d'])+math.hypot(pu,masses['u']))
    M = cfg['support_mass_GeV']
    def recoil(k):
        return k*k/(math.hypot(M,k)+M)
    lo, hi = 0., p
    for _ in range(72):
        mid=(lo+hi)/2
        if math.hypot(mid,me)+recoil(p-mid) > p-delta:
            hi=mid
        else:
            lo=mid
    pout=(lo+hi)/2
    bank_release=9*trimer['lambda']
    assert math.isclose(bank_release/trimer['unit'],9)
    same_p_miss=delta+me**2/(math.hypot(p,me)+p)
    assert same_p_miss>1e-5
    # Trapped excitation in the rest frame of the moving, recoiling absorber.
    ee=math.hypot(pout,me)
    # sqrt[(M+ee)^2-pout^2]-M = ee - pout^2/[sqrt(.)+M+ee].
    absorb_recoil=pout*pout/(math.sqrt((M+ee)**2-pout**2)+M+ee)
    n=cfg['bins']
    duration=cfg['pulse_window_s']
    dt=duration/n
    vg=cfg['guide_group_speed_over_c']
    bandwidth=math.pi*hbar/dt/vg
    assert bandwidth<5e-9 and cfg['ring_sites']>=2*n
    cosine=math.exp(-cfg['exponent']/(2*n))
    sine=math.sqrt(-math.expm1(-cfg['exponent']/n))
    kernel=sine*cosine**np.arange(n-1,-1,-1)
    envelope=kernel/np.linalg.norm(kernel)
    trap=0.
    for incident in envelope:
        trap=cosine*trap+sine*incident
    capture=1-math.exp(-cfg['exponent'])
    assert math.isclose(trap**2,capture,rel_tol=1e-13)
    # Convex transfer kernel for a matched emitted state. Conservative L1 vector shifts.
    spread=cfg['support_halfwidth_GeV']
    recoil_overlap=3*(12+6)*1e-9 * math.pi/(2*spread)
    recoil_phase=3*(p+abs(p-pout)+4e-8)*spread/M*duration/hbar
    abs_error=cfg['matched_mode_loading_vector_error']+recoil_overlap+recoil_phase
    old_tag=read(cfg['tag'])
    slow=old_tag['arms']['slower_hop']
    empty=slow['one_empty_edge_population_envelope']
    # During the capture window compare with both probes frozen in their outside orbitals.
    probe_error=2*slow['g_GeV']*duration/hbar + 2*math.sqrt(2*empty)
    # Use the charge-3 amplitude, then discriminate it from empty-charge branches
    # by the material acceptance flag. No background is subtracted from true counts.
    detected=(math.sqrt(capture*slow['live_double_hit_lower'])-abs_error-probe_error)**2
    assert 0.96 < detected < 1
    rates=read(cfg['beam_rates']); s=rates['trial_weak_per_e']
    rel=read(cfg['weak'])['relative_accepted_operator_error']
    low, high=read(cfg['order'])['one_way_all_trials_probability_interval']
    front=read(cfg['front'])['preparation_instrument_half_diamond_error']
    cstar=4*(1+rel)**2*s
    ready_good=(1-rel)**2*s*detected
    all_good=low*ready_good-front*cstar
    extra=cfg['nonempty_background_per_eligible_trial']
    d=read(cfg['tag_setup'])['local_false_positive_given_out']
    dark=(empty+(1-empty)*d)**2
    eligible=high+front
    stats={}
    for menu,signal,bg in [('ready',ready_good,dark+extra),('five_slot',all_good,eligible*(dark+extra))]:
        nominal=-math.log(cfg['aim_no_hit'])/signal
        unit=10**int(math.floor(math.log10(nominal)))
        trials=math.ceil(nominal/unit)*unit
        stats[menu]={'on_true_lower':signal,'bypass_click_upper':bg,
                     'on_minus_bypass_lower':signal-bg,
                     'trials_sufficient_for_any_hit_classifier':trials,
                     'sum_two_testing_errors_upper':cfg['aim_no_hit']+trials*bg}
        assert stats[menu]['sum_two_testing_errors_upper']<0.01
    shell=read(cfg['shell'])
    timing={k:row['radar_proper_s']+read(cfg['pupil'])['additional_signal_and_hardware_delay_s']
              +duration+slow['sampling_delay_s']+read(cfg['tag_setup'])['slow_sample_error_s']
              for k,row in shell['trials'].items()}
    assert max(timing.values()) < read(cfg['pupil'])['archive_and_target_storage_s']
    return {'matched_pout_GeV':pout,'central_delta_p_eV':(p-pout)*1e9,
            'fixed_same_momentum_mismatch_eV':same_p_miss*1e9,'binding_flavour_difference_eV':delta*1e9,
            'old_flux_routed_to_bank_GeV':bank_release,'weak_support_recoil_eV':recoil(p-pout)*1e9,
            'trapping_excitation_GeV':ee-absorb_recoil,'trap_recoil_defect_eV':absorb_recoil*1e9,
            'guide_band_halfwidth_eV_over_c':bandwidth*1e9,'collector_site_pitch_m':vg*299792458*dt,
            'finite_mode_capture_probability':capture,'loading_and_recoil_vector_error':abs_error,
            'probes_during_loading_vector_error':probe_error,'true_tag_and_capture_efficiency_lower':detected,
            'empty_two_probes_per_eligible_upper':dark,'tests':stats,'radar_plus_service_envelope_s':timing}


def same(a,b):
    if isinstance(a,dict):
        assert a.keys()==b.keys()
        for k in a: same(a[k],b[k])
    elif isinstance(a,int):
        assert a==b
    else:
        assert math.isclose(a,b,rel_tol=2e-12,abs_tol=0.)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--check',action='store_true')
    if parser.parse_args().check:
        same(compute(), read('results.json'))
    else:
        (HERE/'results.json').write_text(json.dumps(compute(),indent=2)+'\n',encoding='utf8')
    print('2876 weak port, collector and registered denominators PASS')
