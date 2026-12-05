"""PTB two enriched references, two real weights, and later transport checks."""

import argparse
import hashlib
import json
import math
from pathlib import Path


HERE = Path(__file__).resolve().parent
BIPM = 'https://www.bipm.org/documents/20126/48150799/'
SOURCES = {
    '2019': BIPM+'CCM.M-K8.2019.pdf/1212a40a-5e5e-f614-0d2b-dd89404424f8',
    '2021': BIPM+'CCM.M-K8.2021.pdf/9a71fc63-fb10-614e-27df-727d3722ff52',
    '2024': 'https://www.bipm.org/documents/d/guest/ccm-m-k8-2024',
    'crystals': 'https://doi.org/10.3390/cryst10060500',
    'isotope_masses': 'https://physics.nist.gov/cgi-bin/Compositions/stand_alone.pl?ele=Si',
}
# Vector order AVO28-S8c/109, AVO28-S8c/Si14-02, Si28kg01a/109, Si28kg01a/Si14-02.
OFFSETS = [135, -4257, 144, -4249]  # micrograms from 1 kg. PTB values in 2019 Table 4.
WIDTH = [15.5, 15.6, 13.6, 13.7]
CORR = [[1, .98, .54, .53], [.98, 1, .54, .55],
        [.54, .54, 1, .98], [.53, .55, .98, 1]]


def cov(a, b):
    return sum(s*t*WIDTH[i]*WIDTH[j]*CORR[i][j]
               for i,s in enumerate(a) for j,t in enumerate(b))


def isotope_leverage():
    mass29, mass30 = 28.97649466490, 29.973770136
    molar_a, x29a, x30a = 27.97697012, 4.136e-5, 11.21e-7
    molar_b, x29b, x30b = 27.976942666, 1.4921e-5, 6.095e-7
    a = [mass29*x29a/molar_a, mass30*x30a/molar_a]
    b = [mass29*x29b/molar_b, mass30*x30b/molar_b]
    w29,w30 = [s-t for s,t in zip(a,b)]
    eta = -12.33e-7   # example in 2222/NEXT, not a measured acceleration
    delta = eta/(1-eta/2)
    def ratio_change(d29,d30):
        return (w29*d29+w30*d30)/(1+b[0]*d29+b[1]*d30)
    cancel = -w29*delta/w30
    assert abs(ratio_change(delta,cancel)) < 1e-24
    return {'fraction_A_minus_B_of_total_core_mass_29':round(w29,13),
            'fraction_A_minus_B_of_total_core_mass_30':round(w30,13),
            'example_eta29_28':eta,
            'conditional_1kg_signal_microgram_if_30_tracks_28':round(1e9*ratio_change(delta,0),9),
            'null_delta30_with_same_nonzero_delta29':round(cancel,12),
            'one_width_on_delta29_alone_at_109_linearized':round(math.sqrt(cov([-1,0,1,0],[-1,0,1,0]))*1e-9/w29,9)}


def run():
    pt, si, close = [-1,0,1,0], [0,-1,0,1], [1,-1,-1,1]
    norms = {}
    for name,vector in [('Pt109_B_minus_A',pt),('Si14_02_B_minus_A',si),('Si_minus_Pt_closure',close)]:
        norms[name] = {'observed_microgram': sum(x*c for x,c in zip(OFFSETS,vector)),
                       'std_microgram': round(math.sqrt(cov(vector,vector)),8)}
    mass = [1.+x*1e-9 for x in OFFSETS]
    prediction = 1e9*(mass[1]*mass[2]/mass[0] - 1)
    assert abs(prediction + 4248) < 1e-4
    assert math.isclose(cov(close,close),cov(pt,pt)+cov(si,si)-2*cov(si,pt),abs_tol=1e-12)
    bipm_2019 = [177.3, -4191.2]   # BIPM assignments to 109 and Si14-02, Table 4 (micrograms)
    contrasts_2019 = [round((OFFSETS[k]-bipm_2019[0])-(OFFSETS[k+1]-bipm_2019[1]),2)
                      for k in (0,2)]
    years = {}
    # Published PTB-BIPM offsets and widths for 109, Si14-02 in micrograms, Table 5 of each campaign.
    for year,(x,y,sx,sy,rho) in {'2021':(-43.6,-57.9,14.3,15.5,.87),
                                  '2024':(-15.7,-30.2,13.7,14.8,.88)}.items():
        years[year] = {'PTB_minus_BIPM_Pt_then_Si_microgram':[x,y],
                       'Pt_minus_Si_microgram':round(x-y,2),
                       'u_Pt_minus_Si_microgram':round(math.sqrt(sx*sx+sy*sy-2*rho*sx*sy),6)}
    return {'sources': SOURCES,'2019_absolute_g_free_at_one_site':norms,
            '2019_4th_mass_offset_prediction_microgram':round(prediction,4),
            '2019_correlation_two_reference_changes':round(cov(pt,si)/math.sqrt(cov(pt,pt)*cov(si,si)),8),
            '2019_cross_site_Pt_minus_Si_for_A_and_B_microgram': contrasts_2019,
            'new_visits_same_two_objects':years,'core_model':isotope_leverage()}


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--check',action='store_true')
    args = parser.parse_args()
    serial = json.dumps(run(),indent=2,sort_keys=True)
    if args.check:
        assert json.loads(serial) == json.loads((HERE/'independent_results.json').read_text(encoding='utf-8-sig'))
        print('2223 PTB two-crystal cross-comparison and two later visits PASS',hashlib.sha256(serial.encode()).hexdigest()[:12])
    else:
        print(serial)
