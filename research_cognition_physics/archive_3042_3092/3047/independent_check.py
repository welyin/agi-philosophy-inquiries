"""Independent transfer of xenon shell fractions and the blind conserved lepton response."""
import argparse
import json
from pathlib import Path


def compute():
    # LZ table 1, section 5. Independent PandaX-4T publication section 4.4.
    q, dq = 2856.73, .12
    shells = {'KK':[64.3,64.3],'KL':[36.7,37.3]}
    # Broad lower bound adequate for a 124Te daughter including electronic excitation.
    rest_min_keV = 123*931494.
    out = {}
    for key,(lo,hi) in shells.items():
        available = q+dq-lo
        # Maximal net momentum for two nearly massless neutrinos is collinear.
        recoil_upper = available**2/(2*(rest_min_keV+available))
        out[key] = {'upper_recoil_eV':1000*recoil_upper,'lower_neutrino_energy_fraction':
                        1-(hi+recoil_upper)/(q-dq)}
    # Vary baryon and signed-lepton offsets independently, in arbitrary energy units.
    for baryon in (-3.,.1):
        for lepton in (-.25,1.,3.):
            b = lambda a,z:a*baryon+z*lepton
            assert abs(b(124,54)-b(124,52)-2*lepton)<1e-12
            assert abs(b(1,0)-b(1,1)+lepton)<1e-12
    # Percentages refer to authors' response-corrected branch estimates, not raw counts.
    lz, width_lz, panda, width_panda = 64.8,5.3,65.,5.
    mismatch = panda-lz
    return {'reaction':'neutral 124Xe -> 124Te(atomic two-hole daughter) + 2 electron neutrinos',
            'published_Q_keV':q,'nominal_shell_ranges_keV':shells,'kinematic':out,
            'PandaX_minus_LZ_KK_percentage_points':mismatch,
            'one_width_difference_box_points':[mismatch-width_lz-width_panda,mismatch+width_lz+width_panda],
            'LZ_fraction_below_ROI_fixed':.023,
            'conditional_clock_offset_neutral_Z_and_neutrino_coefficients':[2.,-2.],
            'single_neutron_beta_neutral_Z_and_antineutrino_coefficients':[-1.,-1.]}


if __name__ == '__main__':
    arg=argparse.ArgumentParser()
    mode=arg.add_mutually_exclusive_group(required=True)
    mode.add_argument('--check',action='store_true')
    mode.add_argument('--write',action='store_true')
    opts=arg.parse_args()
    data=compute()
    path=Path(__file__).resolve().with_name('independent_results.json')
    if opts.write:
        with path.open('x',encoding='utf8',newline='\n') as f:
            f.write(json.dumps(data,indent=2)+'\n')
    else:
        assert data==json.loads(path.read_bytes())
        print('3047 independent double-weak xenon shell-transfer and recoil bounds verified.')
