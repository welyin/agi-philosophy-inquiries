"""Independent phase-sensitive second-sound temperature/current comparison."""
from pathlib import Path
import argparse
import hashlib
import json
import math
import numpy as np


def propagate(theta, current, kd):
    """Move a temperature and normalized current phasor to the left by d."""
    c, s = np.cos(kd), np.sin(kd)
    return c*theta-1j*s*current, c*current-1j*s*theta


def recover(left_temperature, right_temperature, kd):
    return 1j*(left_temperature-np.cos(kd)*right_temperature)/np.sin(kd)


def run():
    radius=0.009
    tube_length=0.1
    frequency=195.
    # Example assumes independent modal calibration at kL=2pi.
    c2=frequency*tube_length
    d=c2/(4*frequency)
    full_k=2*np.pi*frequency/c2
    temperature=complex(1)
    examples=[]
    for fraction in (0.2,0.8):
        y_total=0.5
        receiver=fraction*y_total
        bypass=y_total-receiver
        source_temp,source_current=propagate(temperature,receiver,full_k*tube_length)
        injected=source_current+bypass*source_temp
        midpoint,_=propagate(temperature,receiver,full_k*tube_length/2)
        qtemp,_=propagate(temperature,receiver,full_k*d)
        rebuilt=recover(qtemp,temperature,full_k*d)
        assert abs(injected-y_total)<1e-12 and abs(source_temp-temperature)<1e-12
        assert abs(midpoint+1)<1e-12 and abs(rebuilt-receiver)<1e-12
        examples.append(dict(receiver_admittance=receiver,bypass=bypass,source_power_phasor=injected.real,
                             far_temperature=temperature.real,midpoint_temperature=midpoint.real,
                             quarter_from_receiver_imag=qtemp.imag,recovered_heat_current=rebuilt.real,
                             receiver_entropy_rate_in_normalized_units=receiver/2))
    kd=math.pi/2+0.02j
    t=1+0.2j
    j=0.4-0.3j
    left,_=propagate(t,j,kd)
    assert abs(recover(left,t,kd)-j)<1e-12
    phase=0.04
    error_bound=(1+math.sin(phase))/math.cos(phase)
    def fmt(v):
        if isinstance(v,dict):
            return {k:fmt(val) for k,val in v.items()}
        if isinstance(v,list):
            return [fmt(val) for val in v]
        return float(f'{v:.9g}')
    return fmt(dict(geometrical_section_m2=math.pi*radius**2,example_speed_m_per_s=c2,
                    quarter_wave_offset_m=d, endpoint_competitors=examples,
                    worst_noise_gain_near_quarter_if_known_phase=error_bound,
                    damped_example_known_complex_kd=dict(recovered_real=j.real,recovered_imag=j.imag)))


if __name__ == '__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--check',action='store_true')
    args=parser.parse_args()
    root=Path(__file__).resolve().parent
    target=root/'independent_results.json'
    data=run()
    body=json.dumps(data,indent=2)+'\n'
    if args.check:
        assert data==json.loads(target.read_text(encoding='utf-8'))
    else:
        target.write_text(body,encoding='utf-8')
    print('2586 independent',hashlib.sha256(body.encode()).hexdigest()[:12])
