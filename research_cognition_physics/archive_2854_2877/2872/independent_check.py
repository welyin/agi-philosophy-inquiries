"""Independent interval estimates, with Decimal arithmetic for the tiny positive load."""
import argparse
import json
from decimal import Decimal, localcontext
from pathlib import Path


HERE = Path(__file__).resolve().parent
D = Decimal


def source(path):
    with (HERE / path).open(encoding="utf8") as f:
        return json.load(f, parse_float=D, parse_int=D)


def evaluate():
    spec = source('inputs.json')
    field = source(spec['full_grid'])['histories']['narrow']
    kg_unit = D('1.782661922e-27')  # kg per GeV/c²
    c = source(spec['portal'])['physical_light_speed_m_s']
    hbar = source(spec['newton'])['hbar_eV_s']
    higgs = source(spec['mass'])['higgs_mass_GeV']
    high_H = field['initial_H_over_m'] * higgs * 10**9 / hbar
    rails = source(spec['rail'])['two_initial_excitations_GeV']
    sites = source(spec['tiles'])['histories']['narrow']['site_count']
    one_clock = source(spec['bank'])['initial_bank_per_site_over_m'] * higgs
    beam = source(spec['beam'])
    flights = source(spec['flights'])['runs']
    side = spec['box_side_per_long_baseline'] * flights['17']['common_baseline_km'] * 1000
    two_copies = 2 * rails
    rest = two_copies + sites * one_clock
    packet_p = beam['central_momentum_eV']
    eta = beam['relative_momentum_radius']
    cap = spec['positive_H_cap_per_s']
    maxmass = spec['mass_slack_eV']
    pmin, pmax = packet_p * (1-eta), packet_p * (1+eta)
    beam_energy_GeV = (pmax**2 + maxmass**2).sqrt() / 10**9
    rho = (rest + beam_energy_GeV) * kg_unit / side**3
    pi = D('3.14159265358979323846264338328')
    loaded_H = (8*pi*D('6.67430e-11')*rho/3).sqrt()
    # On the expanding branch 0 <= H <= H_i.  Bootstrap with a < 2, then close.
    # Distinguish travel along k and arrival at the plane normal to the beam axis.
    axial_cos = (1-(eta/(1-eta))**2).sqrt()
    vmin = axial_cos / (1+(2*maxmass/pmin)**2).sqrt()
    dmsq = D('0.002510')  # upper for largest gap in each specific fitted 2825 spectrum
    fitted = source('../../archive_1798_1815/1799/results.json')
    fits = list(fitted['same_two_tensor_mixed_type_I_and_II'].values())
    fits.extend(fitted['at_identical_signed_CP_and_identical_charged_and_oscillation_inputs'].values())
    mass_sets = [item['low']['masses_eV'] for item in fits if isinstance(item,dict) and 'low' in item]
    assert len(mass_sets)==5
    assert all(max(ms)<maxmass and max(ms)**2-min(ms)**2 < dmsq for ms in mass_sets)
    ans = {'old_H_per_s':high_H, 'cubic_box_side_m':side,'rest_GeV':rest,
           'double_loaded_rails_GeV':two_copies, 'bank_GeV':sites*one_clock,
           'loaded_H_per_s':loaded_H, 'rho_upper_kg_m3':rho, 'receiver_only':{}}
    for label, flight in flights.items():
        T = flight['common_baseline_km']*1000/c
        old_window = T*(1+beam['relative_time_window'])
        # (1+3Ht)^(2/3)-1 in high precision, no cosmological-distance package.
        limit = ((1+3*high_H*old_window)**(D(2)/3)-1)/(2*high_H)
        first = ((1+2*high_H*T)**D('1.5')-1)/(3*high_H)
        # Comoving massive packet: dx/dt >= v_min exp(-Hcap t).
        time_top = -(1-cap*T/vmin).ln()/cap
        a_top = (cap*time_top).exp()
        assert a_top<2 and time_top> T and first>old_window
        # For fixed q the phase-gap rate increases at most by a_top; elapsed time shifts, too.
        rad = (a_top*time_top-T)*dmsq/(2*pmin*hbar)
        energy_diff = pmax*(1-1/a_top)
        # All three momentum coordinates with sum of absolute shifts <= sqrt(3) |delta p|.
        receiver = 6*(1+D(3).sqrt())*energy_diff/beam['reference_halfwidth_eV']
        # Independently evaluate the limiting constant-H light ray. Its null phase integral
        # for fixed source momentum in the relativistic approximation is T/(1-H*T).
        exact_rel_phase = (T/(1-cap*T)-T)*dmsq/(2*pmin*hbar)
        assert 0<exact_rel_phase<rad and loaded_H<cap
        ans['receiver_only'][label] = {'T_s':T, 'old_max_distance_fraction':limit/T,
            'old_earliest_to_flat_time_ratio':first/T, 'time_delta_cap_s':time_top-T,
            'a_max_minus_one':a_top-1,'delta_flavour_phase_rad':rad,
            'check_constant_H_light_phase_rad':exact_rel_phase,
            'max_momentum_or_energy_shift_eV':energy_diff, 'receiver_four_coord_norm_cost':receiver}
    return ans


def printable(x):
    return {k:printable(v) for k,v in x.items()} if isinstance(x,dict) else float(x)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--check',action='store_true')
    with localcontext() as ctx:
        ctx.prec=72
        result=printable(evaluate())
    file=HERE/'independent_results.json'
    if parser.parse_args().check:
        assert result == json.loads(file.read_text(encoding='utf8'))
        print('2872 independent OK')
    else:
        file.write_text(json.dumps(result,indent=2)+'\n',encoding='utf8')
