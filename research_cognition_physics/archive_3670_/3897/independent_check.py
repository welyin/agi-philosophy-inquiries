"""Two signed mechanical quadratures after a drive step, using published oscillator poles."""
import argparse
import cmath
import hashlib
import itertools
import json
import math
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent


def transfer(f0, damping, drive_hz):
    w, gamma, drive = [2*math.pi*f for f in (f0,damping,drive_hz)]
    wd = math.sqrt(w*w-gamma*gamma)
    den = math.hypot(w*w-drive*drive,2*gamma*drive)
    # Rows are equivalent-impulse cosine and sine quadratures, phase measured from force susceptibility.
    quad = np.array([[-wd,0],[-gamma,drive]])/den
    gain = np.linalg.svd(quad,compute_uv=False)
    four_phases = [np.linalg.norm(quad @ np.array([math.cos(p),math.sin(p)]))
                   for p in [0,math.pi/2,math.pi,3*math.pi/2]]
    rms = math.hypot(*four_phases)/2
    assert math.isclose(rms,math.sqrt((w*w+drive*drive)/2)/den)
    assert np.allclose(gain, [math.sqrt((w*w+drive*drive+s*den)/2)/den for s in (1,-1)])
    return gain[1], gain[0], rms


def run(cfg):
    drive1,drive2=cfg["drive_frequencies_Hz"]
    force_in_momentum_units = cfg["example_step_force_elementary_charges_times_V_m"]*cfg["c_m_s"]/1e6
    axes = {}
    for i,axis in enumerate(cfg["axes"]):
        f0 = cfg["f0_Hz"][i]
        damping = cfg["gamma_over_2pi_Hz"][i]
        w,gamma = 2*math.pi*f0,2*math.pi*damping
        wd = math.sqrt(w*w-gamma*gamma)
        duration = cfg["strong_pulse_width_s"]
        s = complex(-gamma,wd)*duration
        end_gain = abs((cmath.exp(s)-1)/s)
        midpoint_gain = abs(2*cmath.sinh(s/2)/s)
        assert math.isclose(end_gain,math.exp(-gamma*duration/2)*midpoint_gain)
        # Independent real-time quadrature of the finite square impulse.
        times = (np.arange(1024)+0.5)/1024
        assert abs(abs(np.mean(np.exp(s*times)))-end_gain) < 3e-7
        transfer_rows = {}
        for f in (drive1,drive2):
            v = np.array(transfer(f0,damping,f))*force_in_momentum_units
            transfer_rows[str(f)] = dict(zip(("minimum","maximum","four_phase_rms"),v.tolist()))
        ratio = transfer_rows[str(drive2)]["four_phase_rms"]/transfer_rows[str(drive1)]["four_phase_rms"]
        corner_ratios = []
        for a,b in itertools.product([-1,1],repeat=2):
            fr=f0+a*cfg["f0_width_Hz"][i]
            gm=damping+b*cfg["gamma_over_2pi_width_Hz"][i]
            corner_ratios.append(transfer(fr,gm,drive2)[-1]/transfer(fr,gm,drive1)[-1])
        axes[axis]={"rectangle_end_over_ideal_impulse_at_end":end_gain,"rectangle_over_ideal_impulse_at_midpoint":midpoint_gain,
                    "signed_oscillator_damped_Hz":wd/(2*math.pi),
                    "equivalent_oscillation_MeV_over_c":transfer_rows,"rms_ratio_151_111":ratio,
                    "ratio_at_four_printed_width_corners":corner_ratios}
    matrix=np.array(cfg["measured_cross_imaging_rows_readout_cols_excited_mode"])
    readout=np.array([-matrix[1,0],1.,0.])
    extra=readout@matrix
    assert extra[0] == 0. and extra[1] > 0
    return {"axes":axes,"cancel_x_in_y":{"coefficients_for_readouts":readout.tolist(),"responses_to_modes":extra.tolist()},
            "later_switch_time_missing_drive_upper_MeV_over_c":force_in_momentum_units*cfg["example_drive_timing_error_s"]}


def compare(a,b):
    if isinstance(a,dict):
        return a.keys()==b.keys() and all(compare(a[k],b[k]) for k in a)
    if isinstance(a,list):
        return len(a)==len(b) and all(compare(x,y) for x,y in zip(a,b))
    return math.isclose(a,b,rel_tol=3e-12,abs_tol=2e-14)


if __name__ == "__main__":
    parser=argparse.ArgumentParser()
    group=parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--write",action="store_true")
    group.add_argument("--check",action="store_true")
    parser.add_argument("--notebook",type=Path)
    args=parser.parse_args()
    cfg=json.loads((HERE/"independent_inputs.json").read_text(encoding="utf8"))
    if args.notebook:
        data=args.notebook.read_bytes()
        assert hashlib.sha256(data).hexdigest()==cfg["notebook_sha256"]
        cell=json.loads(data)["cells"][29]
        raw=next("".join(o["text"]) for o in cell["outputs"] if o.get("name")=="stdout")
        values=np.fromstring(raw.replace("[","").replace("]",""),sep=" ").reshape(3,3)
        assert np.array_equal(values,cfg["measured_cross_imaging_rows_readout_cols_excited_mode"])
    out=run(cfg)
    receipt=HERE/"independent_results.json"
    if args.write:
        receipt.write_text(json.dumps(out,indent=2)+"\n",encoding="utf8")
    else:
        assert compare(out,json.loads(receipt.read_text(encoding="utf8")))
        print("3897 independent OK")
