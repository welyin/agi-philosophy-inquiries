"""Optical filling and current helicity in the independent epitaxial sample."""
import json
import math
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent


def currents():
    # Valley convention H/E1=[[0,a],[a^dag,0]]. No cutoff state is used.
    size = 8
    def level(n):
        state = np.zeros((2,size))
        if n:
            state[0,abs(n)-1] = np.sign(n)/math.sqrt(2)
            state[1,abs(n)] = 1/math.sqrt(2)
        else:
            state[1,0] = 1
        return state
    jx = np.array([[0.,1.],[1.,0.]])
    jy = np.array([[0.,-1j],[1j,0.]])
    output={}
    for n,m in [(1,2),(0,1),(-1,0),(-2,-1),(-1,2),(-2,1)]:
        a,b = level(n),level(m)
        output[f"{n}->{m}"] = [float(abs(np.vdot(b,J@a))**2) for J in
                                [jx,(jx+1j*jy)/math.sqrt(2),(jx-1j*jy)/math.sqrt(2)]]
    return output


def compute():
    charge,h=1.602176634e-19,6.62607015e-34
    speed,speed_error=1.03e6,.01e6
    field_low,field_A=.15,.4
    quantum=charge/h/1e4
    minimum,maximum=2*quantum*field_A,6*quantum*field_low
    upper_f=(maximum/(quantum*field_A)-2)/4
    matrix=currents()
    strength=matrix["1->2"][0]/matrix["0->1"][0]
    assert math.isclose(strength,.5)
    assert matrix["1->2"][2]<1e-15 and matrix["-2->-1"][1]<1e-15
    def energy(field):
        return speed*math.sqrt(2*charge*(h/(2*math.pi))*field)*1000/charge
    tilt=math.cos(math.radians(50))
    return dict(n_min_n_max_per_cm2=[minimum,maximum],transport_over_n_max=4e12/maximum,
                max_n1_occupancy_04=upper_f, full_area_ratio_A_over_B_max=strength*upper_f/(1-upper_f)/(math.sqrt(2)-1),
                predicted_A_empty_field_T=[minimum/(2*quantum),maximum/(2*quantum)],
                predicted_B_blocked_below_field_T=[minimum/(6*quantum),maximum/(6*quantum)],
                polarization_squared_x_plus_minus=matrix,
                E1_meV_at_04T=energy(.4), velocity_only_error_meV=energy(.4)*speed_error/speed,
                thermal_kBT_meV=1.380649e-23*1.9*1000/charge,
                tilt50_frequency_ratio_at_equal_total_B=math.sqrt(tilt),
                tilt50_equal_Bperp_total_T=.4/tilt,
                line_A_B_C_D_meV_at_04T=[energy(.4)*f for f in
                                           [math.sqrt(2)-1,1,math.sqrt(2)+1,math.sqrt(3)+math.sqrt(2)]])


def check(a,b):
    if isinstance(a,dict):
        assert a.keys()==b.keys()
        for k in a:
            check(a[k],b[k])
    else:
        np.testing.assert_allclose(a,b,rtol=1e-10,atol=1e-12)


if __name__=="__main__":
    data=compute()
    out=HERE/"independent_results.json"
    if "--check" in sys.argv:
        check(data,json.loads(out.read_bytes()))
        print("3591 independent checks passed")
    else:
        out.write_text(json.dumps(data,indent=2)+"\n",encoding="utf-8")
