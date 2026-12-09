"""Recompute the ambient-gradient loop and a displaced, equal-dwell control."""
import argparse
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parent
M_RB = 1.44316065e-25  # kg, sufficient for quoted precision
HBAR = 6.62607015e-34 / math.tau
T = 0.001
D = 0.211
DSIG = 0.005
G = 9.81  # nominal value for independent propagation only


def propagated(accelerations, durations, launch):
    # Down is positive. L/m = v²/2 + b*z on a piece of constant force m*b.
    z, v, action = 0., launch, 0.
    for b, t in zip(accelerations, durations):
        action += (0.5 * v**2 + b*z)*t + b*v*t**2 + b**2*t**3/3.
        z += v*t + 0.5*b*t**2
        v += b*t
    return z, v, action


def paths(shift, launch, d=D):
    times = (T + shift, 2*T, T - shift)
    a = propagated((G+d,G,G+d),times,launch)
    b = propagated((G,G+d,G),times,launch)
    dz = a[0]-b[0]
    dv = a[1]-b[1]
    phase = (M_RB/HBAR)*(a[2]-b[2] - 0.5*(a[1]+b[1])*dz)
    assert abs(dv) < 5.e-16
    assert math.isclose(dz,4*d*T*shift,abs_tol=1.e-18)
    return dz, dv, phase


def phase_double_difference(shift, speed):
    shifts, launches = (shift, -shift), (speed, -speed)
    phases = [[paths(t,v)[2] for v in launches] for t in shifts]
    return (phases[0][0]-phases[0][1])-(phases[1][0]-phases[1][1])


def calculate():
    control_shift = 0.00025
    speed = 0.001
    displacement, _, _ = paths(control_shift,0.)
    closed_phase = paths(0.,0.)[2]
    assert math.isclose(abs(closed_phase),M_RB/HBAR*T**3*D*(2*G+D),rel_tol=1.e-12)
    double = phase_double_difference(control_shift,speed)
    theoretical_abs = 4*M_RB/HBAR*speed*abs(displacement)
    assert math.isclose(abs(double),theoretical_abs,rel_tol=1.e-11)
    visibilities = {}
    for width in [0.001,0.004]:
        def contrast(d):
            return math.exp(-0.5*(4*M_RB/HBAR*width*d*T*control_shift)**2)
        visibilities[str(width)] = {
            'central':contrast(D),
            'd_one_quote_range': [contrast(D+DSIG),contrast(D-DSIG)]
        }
    solar_amp = 1.65e-10
    return {
        'source_chip_off': {'tof_d_m_s2':[D,DSIG],
                           'phase_converted_d_m_s2':[0.221,0.005],
                           'tau_s':T,'pi_nominal_s':16e-6},
        'model_constants': {'m_Rb_kg': M_RB,'hbar_J_s': HBAR,
                            'g_nominal_m_s2':G},
        'symmetric_closed_loop':{
            'end_dx_um':round(paths(0.,0.)[0]*1e6,12),
            'halfway_separation_um':D*T**2*1e6,
            'abs_phase_rad_nominal_g':abs(closed_phase),
            'motion_overlap_ideal_all_launch_distributions':1.0},
        'proposed_open_loop_not_data': {
            'common_inversion_time_shift_s':control_shift,
            'launch_offsets_plus_minus_m_s':speed,
            'end_displacement_um':displacement*1e6,
            'end_displacement_unc_from_tof_um':4*DSIG*T*control_shift*1e6,
            'end_dv_m_s_exact':0,
            'abs_control_phase_double_difference_rad':abs(double),
            'unc_phase_from_tof_alone_rad':theoretical_abs*DSIG/D,
            'normalized_visibility_at_rms_m_s':visibilities
        },
        'solar_clock_independent_external_source':{
            'potential_amplitude_over_c2':solar_amp,
            'Rb_Cs_differential_sensitivity':[0.11e-6,1.04e-6],
            'fractional_ratio_annual_amplitude_and_sigma':[
                solar_amp*0.11e-6, solar_amp*1.04e-6]},
        'boundaries':{'reported_shifted_echo_measurement':False,
                      'solar_clock_same_transition_as_QGI':False,
                      'active_spin_source_estimated':False}
    }


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--check',action='store_true')
    args = p.parse_args()
    target = ROOT/'independent_results.json'
    data = calculate()
    if args.check:
        if json.loads(target.read_text(encoding='utf-8')) != data:
            raise SystemExit('independent results differ')
        print('3724 independent check OK')
    else:
        target.write_text(json.dumps(data,indent=2,ensure_ascii=False)+'\n',encoding='utf-8')
