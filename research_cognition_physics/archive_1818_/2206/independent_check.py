"""Check the independent Jacobi coordinate against two-nucleon halo measurements."""
import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np

A = 11
C = 9
Z = 3
BWIN = 1.42
DB = .18
R9, S9 = 2.44, .06
R11, S11 = 3.71, .20
X_CH, S_CH = 35.7, 2.6
X_E1, S_E1 = 27.2, 3.5
FAC = 3/(4*math.pi)*(2*Z/A)**2


def nn_square(r11, r9, x):
    return 2*A*r11**2-2*C*r9**2-4*C/A*x


def root_nonnegative(square):
    return math.sqrt(max(0.,square))


def bounds(scales, x, sx):
    return [root_nonnegative(nn_square(R11-scales*S11,R9+scales*S9,x+scales*sx)),
            root_nonnegative(nn_square(R11+scales*S11,R9-scales*S9,x-scales*sx))]


def finite_spectral_check():
    # R/y radial nodes. D between even and odd blocks retains the same y wave.
    r=np.repeat([2.,4.,8.],3)
    y=np.tile([1.,3.,6.],3)
    even=np.diag(.1*r**2+.03*y**2+.002*r*y)
    for n in range(9):
        for step,hopping in ((1,-.6),(3,-.8)):
            if n+step<9 and (step==3 or n%3!=2):
                even[n,n+step]=even[n+step,n]=hopping
    odd=even+np.diag(2/r**2+.1)
    u=np.eye(9)
    angle=.6
    for n in (0,3):
        u[n:n+2,n:n+2]=[[math.cos(angle),-math.sin(angle)],
                           [math.sin(angle),math.cos(angle)]]
    def measure(hplus,hminus):
        eps,phi=np.linalg.eigh(hplus)
        eff,psi=np.linalg.eigh(hminus)
        state=phi[:,0]
        amplitudes=psi.T@(r*state)
        return eff-eps[0],amplitudes**2, float(np.sum((r*state)**2)),float(4*np.sum((y*state)**2))
    orig=measure(even,odd)
    changed=measure(u@even@u.T,u@odd@u.T)
    assert np.max(abs(orig[0]-changed[0]))<2e-12
    assert np.max(abs(orig[1]-changed[1]))<2e-12
    assert abs(orig[2]-changed[2])<2e-12
    assert abs(orig[3]-changed[3])>2.
    assert abs(sum(orig[1])-orig[2])<2e-12
    return {
        "all_nine_E1_lines_equal":True,
        "equal_X_fm2":orig[2],
        "nn_mean_square_before_after_fm2":[orig[3],changed[3]],
        "normalized_matter_radius_square_change_fm2":(changed[3]-orig[3])/(2*A)}


def calculate():
    central_y=math.sqrt(nn_square(R11,R9,X_CH))
    nearest_if_nn_zero=math.sqrt(C/A*R9**2+2*C/A**2*X_CH)
    zero_upper=math.sqrt(C/A*(R9+S9)**2+2*C/A**2*(X_CH+S_CH))
    assert zero_upper <R11-S11
    return {
      "schema":"2206.independent.v1",
      "Bwin_e2fm2":BWIN,"jacobi_cluster_coefficient":FAC,
      "X_lower_from_window_fm2":{"central":BWIN/FAC,"one_width_low":(BWIN-DB)/FAC},
      "X_from_Esbensen_table_II_fm2":{"revised_charge":[X_CH,S_CH],"scaled_breakup":[X_E1,S_E1]},
      "matter_radii_fm":{"Li9":[R9,S9],"Li11":[R11,S11]},
      "r_nn_from_charge_and_matter_fm":{"central":central_y,"one_width":bounds(1,X_CH,S_CH),"two_width":bounds(2,X_CH,S_CH)},
      "r_nn_from_scaled_E1_and_matter_fm":{"central":math.sqrt(nn_square(R11,R9,X_E1)),"one_width":bounds(1,X_E1,S_E1)},
      "upper_r_nn_using_window_and_matter_only_fm":{"central":math.sqrt(nn_square(R11,R9,BWIN/FAC)),
          "one_width_outer":math.sqrt(nn_square(R11+S11,R9-S9,(BWIN-DB)/FAC))},
      "coincident_neutrons_predicted_R11_fm":{"central":nearest_if_nn_zero,"one_width_upper":zero_upper,"heldout_one_width_low":R11-S11},
      "finite_Jacobi_test":finite_spectral_check()}


def clean(o):
    if isinstance(o,float):
        return float(format(o,'.10g'))
    if isinstance(o,dict):
        return {k:clean(v) for k,v in o.items()}
    if isinstance(o,list):
        return [clean(v) for v in o]
    return o


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    args=parser.parse_args()
    out=clean(calculate())
    text=json.dumps(out,indent=2,sort_keys=True)+"\n"
    if args.check:
        assert json.loads(Path(__file__).with_name("independent_results.json").read_text(encoding="utf-8-sig"))==out
        print("2206 independent OK",hashlib.sha256(text.encode()).hexdigest()[:12])
    else:
        print(text,end="")

