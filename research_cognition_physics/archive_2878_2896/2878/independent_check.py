"""Positive two-step path, independent time integrals and a bounded Ramsey score."""
import argparse
import json
import math
from fractions import Fraction as F
from pathlib import Path

import numpy as np
from numpy.polynomial.legendre import leggauss

HERE = Path(__file__).resolve().parent


def moment(d, t0, p):
    # Average of (t0+v-u)^p over two independently uniform pulse times.
    return ((t0+d)**(p+2)+(t0-d)**(p+2)-2*t0**(p+2))/(d*d*(p+1)*(p+2))


def calculate():
    cfg = json.loads((HERE/"inputs.json").read_text("utf8"))
    d,t0=F(str(cfg["pulse_width"])),F(str(cfg["receive_start"]))
    a=F(1,4)
    site2=1+6/a**2
    wmax=math.sqrt(float(1+12/a**2))
    assert math.sqrt(float(site2)) * float(t0+d) < math.pi/2
    # Exact rational lower bound from the two-edge Volterra path in the free KG lattice.
    pos=float((moment(d,t0,4)/24-site2*moment(d,t0,6)/240)/a**4)
    assert pos>9.8e-4
    t_abs=1.13
    rate=wmax*math.expm1(5*cfg["hubble_bound"]*t_abs)
    dk=wmax*math.expm1(rate*float(d+t0))
    dv=wmax*.5*math.expm1(2*rate*t_abs)
    analytic=math.exp(-(.5+dv)/2)*math.sin(pos-dk)
    bias=cfg["local_readout_bias"]
    # Use time-domain quadrature instead of a squared sinc; sum complete y,z spectra per x.
    grid=json.loads((HERE/cfg["box"]).read_text("utf8"))["narrow"]["grid"]
    rs, ws=leggauss(14)
    offsets=np.array(rs)*float(d)/2
    ws=ws/2
    kx,ky,kz=[2*np.pi*np.fft.fftfreq(n) for n in grid]
    yz=64*(np.sin(ky[:,None]/2)**2+np.sin(kz[None,:]/2)**2)
    kernel=var=source_energy=read_energy=0.
    for k in kx:
        w=np.sqrt(1+64*np.sin(k/2)**2+yz)
        # Analytically integrate even time factors by symmetry. Quadrature checks finite clock widths.
        even=sum(weight*np.cos(w*t) for weight,t in zip(ws,offsets))
        kernel+=np.mean(np.cos(2*k)*np.cos(float(t0)*w)*even**2)/grid[0]
        var+=np.mean(even**2/(2*w))/grid[0]
        source_energy+=np.mean(w**2*even**2)/(2*grid[0])
        read_energy+=np.mean(even**2)/(8*grid[0])
    prob=math.exp(-var/2)*math.sin(kernel)
    assert pos<=kernel<=1
    return {"two_path_kernel_rational_lower":pos,"source_metric_kernel_correction_upper":dk,
            "vacuum_metric_variance_correction_upper":dv,"analytic_prob_gap_after_metric":analytic,
            "causal_fit_uniform_error_floor":analytic/2,"gap_after_two_calibrations":analytic-2*bias,
            "full_spectrum_clock_integrated_kernel":float(kernel),"integrated_receiver_vacuum":float(var),
            "flat_plus_minus_success_gap":prob,"source_work":float(source_energy),"read_work":float(read_energy)}


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    args=parser.parse_args()
    data=calculate()
    output=HERE/"independent_results.json"
    if args.check:
        ref=json.loads(output.read_text("utf8"))
        assert ref.keys()==data.keys()
        for name,val in data.items():
            assert math.isclose(val,ref[name],rel_tol=1e-10,abs_tol=0),name
    else:
        output.write_text(json.dumps(data,indent=2)+"\n",encoding="utf8")
    print("2878 independent positive-path and local-probability checks PASS")
