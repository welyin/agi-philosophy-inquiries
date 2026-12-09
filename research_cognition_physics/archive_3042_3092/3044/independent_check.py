"""Independent trapped-atom holdout using the reported Machluf et al. timings."""
import argparse
import json
import math
from pathlib import Path

HERE = Path(__file__).resolve().parent
H = 6.62607015e-34
M = 86.90918053 * 1.66053906660e-27
G = 9.81


def split(gap_time, rotation_time, trap_hz, kick, at_start):
    w = 2*math.pi*trap_hz
    w1 = w / math.sqrt(2)
    t = gap_time
    x = G/(2*w1*w1) * (1-math.cos(w1*t))
    v = G/(2*w1) * math.sin(w1*t)
    if at_start:
        x += kick*math.sin(w1*t)/w1
        v += kick*math.cos(w1*t)
    else:
        v += kick
    phase = w*rotation_time
    d = x*math.cos(phase) + v*math.sin(phase)/w
    residual_v = v*math.cos(phase) - w*x*math.sin(phase)
    return {'input_separation_um': x*1e6, 'input_velocity_mm_s': v*1e3,
            'release_separation_um': d*1e6, 'release_velocity_mm_s': residual_v*1e3,
            'fraunhofer_fringe_um': H*.010/(M*d)*1e6}


def calculate():
    t = .0007
    cases = {name:split(t,.002,100,kick,at_start) for name,kick,at_start in (
        ('no_extra_impulse',0,False),('gp_velocity_at_pulse_end',.00058,False),
        ('same_impulse_at_start',.00058,True))}
    desired = H*.010/(M*8e-6)*1e6
    # Construct a true phase/amplitude discriminator from the same kinematic model.
    # Two known phase-space rotations remove the degeneracy of a single fringe.
    w = 2*math.pi*100
    phases = [.002*w,.003*w]
    det = math.sin(phases[1]-phases[0])
    assert .58 < det < .60
    # Equal first separation, with a 1 micrometre change before rotation.
    dx = 1e-6
    dv = -w*dx/math.tan(phases[0])
    separation_diff = math.cos(phases[1])*dx + math.sin(phases[1])*dv/w
    assert abs(math.cos(phases[0])*dx+math.sin(phases[0])*dv/w) < 1e-20
    assert abs(separation_diff) > .6e-6
    return {'cases': cases,'inferred_from_published_8um_under_far_field_um':desired,
            'prospective_two_rotation_determinant':det,'equal_2ms_perturbation_dx_um':dx*1e6,
            'equal_2ms_perturbation_dv_mm_s':dv*1e3,
            'predicted_separation_change_at_3ms_um':separation_diff*1e6,
            'real_fringe_source':'https://arxiv.org/pdf/1208.2526',
            'scope':'Central-value checks of a published preprint, figure captions 5 and 6. The GP collision velocity is supplied by authors, and its impulse timing is varied as a sensitivity. Magnitude-only fringes need an independent sign and wavefront calibration.'}


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    g=p.add_mutually_exclusive_group(required=True)
    g.add_argument('--check',action='store_true')
    g.add_argument('--write',action='store_true')
    args=p.parse_args()
    found=calculate()
    path=HERE/'independent_results.json'
    if args.write:
        with path.open('x',encoding='utf8',newline='\n') as f:
            f.write(json.dumps(found,ensure_ascii=False,indent=2)+'\n')
    else:
        def verify(a,b):
            if isinstance(a,dict):
                assert a.keys()==b.keys()
                for k in a:
                    verify(a[k],b[k])
            elif isinstance(a,str):
                assert a==b
            else:
                assert math.isclose(a,b,rel_tol=1e-11,abs_tol=1e-12)
        verify(found,json.loads(path.read_bytes()))
        print('3044 independent trapped-rubidium transfer, spatial fringes and two-window test verified.')
