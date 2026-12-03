"""Correlated charges, finite soft band and a distinct measured dimuon reference."""
import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent


def read(path):
    return json.loads((HERE/path).read_text(encoding="utf-8"))


def tree(s):
    # The two charged parents create C_t,N_{-t}. Only their neutral children split again.
    inherited = (s,-s)
    spectators = list(inherited)
    neutral = [-t for t in inherited]
    pairs = [(t,-t) for t in neutral]
    assert pairs[0][0] == -pairs[1][0]
    assert sum(spectators)+sum(sum(p) for p in pairs)==0
    return spectators, pairs


def pair_field(axis,n,beta):
    x = n@axis
    return (2*beta/(1-beta*beta*x*x))[:,None]*(axis - x[:,None]*n)


def six_leg_check(s,axes,v):
    """Compare the actual signed external four-currents, including the two resting spectators."""
    spectators,pairs = tree(s)
    n = np.array([.36,.48,.8])
    for routing in (1,-1):
        current = np.array([float(sum(spectators)),0.,0.,0.])
        for pair,unit in zip(pairs,(axes[0],routing*axes[1])):
            for charge,vel in zip(pair,(v*unit,-v*unit)):
                current += charge*np.r_[1.,vel]/(1-n@vel)
        assert abs(current[0]-n@current[1:])<1e-13
        transverse = current[1:]-n*(n@current[1:])
        expected = -s*(pair_field(axes[0],n[None,:],v)
                       -routing*pair_field(axes[1],n[None,:],v))[0]
        assert np.allclose(transverse,expected,atol=1e-13)


def modes(g,order):
    beta = g['p_over_Estar']/math.hypot(g['p_over_Estar'],g['mass_charged_over_Estar'])
    angle = g['opening_axes_rad']
    axes = np.array([[0,0,1],[math.sin(angle),0,math.cos(angle)]])
    for s in (-1,1):
        six_leg_check(s,axes,beta)
    nodes, weights = np.polynomial.legendre.leggauss(order)

    def mapped(lo,hi):
        return ((hi-lo)*nodes+lo+hi)/2, weights*(hi-lo)/2

    z, wz = mapped(*g['cos_polar_band'])
    phi, wp = mapped(0,2*math.pi)
    t, wt = mapped(*np.log(g['omega_over_Estar']))
    cz,az = np.meshgrid(z,phi,indexing='ij')
    u,v = cz.ravel(),az.ravel()
    n = np.stack([np.sqrt(1-u*u)*np.cos(v),np.sqrt(1-u*u)*np.sin(v),u],axis=1)
    angular_w = np.outer(wz,wp).ravel()
    f, h = [pair_field(axis,n,beta) for axis in axes]
    assert np.max(np.abs(np.sum(n*f,axis=1))) < 1e-12
    assert np.max(np.abs(np.sum(n*h,axis=1))) < 1e-12
    delay = g['delta_t_Estar_over_hbar']-g['position_delta_x_Estar_over_hbar_c']*n[:,0]
    cross = np.sum(f*h,axis=1)
    coeff = g['alpha_illustrative']/(4*math.pi**2)
    out = np.zeros(5)
    for log_w, time_weight in zip(t,wt):
        phase = np.exp(1j*np.exp(log_w)*delay)[:,None]
        intensities = [np.sum(f*f,axis=1),np.sum(h*h,axis=1),
                       np.sum(abs(f-phase*h)**2,axis=1),np.sum(abs(f+phase*h)**2,axis=1),
                       cross*phase.real.ravel()]
        out += time_weight*np.array([angular_w@d for d in intensities])*coeff
    assert abs(out[2]+out[3]-2*(out[0]+out[1]))<2e-14
    return out


def run():
    g = read('inputs.json')
    params = read(g['matter_1915'])
    old = read(g['old_results'])
    spectrum = params['additional_matter_dictionary']
    C,N = (spectrum[x]['pinned_energy'] for x in ('C','N'))
    lam = params['electric_energy_per_flux_squared']
    for s in [1,-1]:
        spectators,pairs=tree(s)
        assert {x for x,y in pairs} == {-1,1}
        assert len(spectators) == 2 and len(pairs)==2
    pinned = 3*(2*C + lam-N)+2*N
    assert old['neutral_root_recursion'][2]['net_work']==7.5 and pinned==18.5
    m,p = g['mass_charged_over_Estar'],g['p_over_Estar']
    v = p/math.hypot(p,m)
    wmax = max(g['omega_over_Estar'])
    hard_add = 4*(math.hypot(p,m)-m)
    wvac = g['regime']['post_hard_neutral_rest_mass_over_Estar']
    lines = modes(g,32)
    drift = np.max(np.abs(lines-modes(g,24)))
    assert drift < 1e-14
    a = 2*math.sin(g['opening_axes_rad']/2)
    c = max(abs(x) for x in g['cos_polar_band'])+a
    cap = 1.0-v*v*c*c
    axis_err = a/math.sqrt(1-c*c)*(1/cap+2*v*v*c/(cap*cap))
    phase_err = wmax*(abs(g['delta_t_Estar_over_hbar'])+abs(g['position_delta_x_Estar_over_hbar_c']))
    marker_err = math.sqrt(2*g['regime']['maximum_abs_one_minus_marker_overlap'])
    # Compare e^{ikd} f_2 |h_2> to f_1 |h_1> by replacing f_2 by f_1 first.
    total = axis_err+phase_err+marker_err+g['regime']['full_process_remainder_amplitude_over_one_pair']
    assert lines[2]/lines[0] < total**2 and lines[3]/lines[0] > (2-total)**2
    expr = g['delphi']
    obs, theory = [np.array(expr[field])[:,0] for field in ('uncorrected_measured','uncorrected_predicted')]
    counts = (np.array(expr['counts_in_pt_cut'])-np.array(expr['external_background']))/(2*expr['events'])*1000
    transfer = obs[0]*theory[1]/theory[0]
    model = np.array(expr['measured_over_predicted'])
    intervals = [(a-b-c,a+b+c) for a,b,c in model]
    fmin = math.sqrt(intervals[1][0]/intervals[0][1])
    fmax = math.sqrt(intervals[1][1]/intervals[0][0])
    mass_drop = (2*wmax)/(1+math.sqrt(1-2*wmax/wvac))
    return {'pinned_work_partial_tree':pinned,'four_free_tracks_kinetic_plus_pinned_baseline':pinned+hard_add,
            'recoil_work_loss_at_upper_frequency':round(mass_drop,10),
            'one_two_dark_bright_and_real_cross_yields_per_hard_event':np.round(lines,12).tolist(),
            'dark_bright_over_first_single':np.round(lines[2:4]/lines[0],9).tolist(),
            'decohered_over_first_single':round(float((lines[0]+lines[1])/lines[0]),9),
            'max_absolute_quadrature_crosscheck':'below 1e-14',
            'relative_amplitude_allowances':np.round([axis_err,phase_err,marker_err,g['regime']['full_process_remainder_amplitude_over_one_pair']],8).tolist(),
            'finite_band_dark_upper_bright_lower_over_first_single':np.round([total**2,(2-total)**2],8).tolist(),
            'DELPHI_background_subtracted_yields_per_1000_mu_raw_count_crosscheck':np.round(counts,6).tolist(),
            'DELPHI_predicted_high_band_from_low_central_per_1000_mu_uncorrected':round(transfer,8),
            'DELPHI_high_over_low_radiative_charge_amplitude_central':round(math.sqrt(obs[1]/transfer),8),
            'DELPHI_amplitude_ratio_marginal_stat_and_syst_width_box':np.round([fmin,fmax],8).tolist()}


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--check',action='store_true')
    args=parser.parse_args()
    result=run()
    dest=HERE/'results.json'
    if args.check:
        assert json.loads(dest.read_text(encoding='utf-8'))==result,'Stored results differ'
    else:
        dest.write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    print('1916',hashlib.sha256(dest.read_bytes()).hexdigest()[:12])
