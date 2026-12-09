"""Axial strain derivative of the directional two-photon line ratio of a Wilson pole."""
import argparse
import json
from pathlib import Path

import numpy as np
from numpy.polynomial.legendre import leggauss

HERE = Path(__file__).resolve().parent


def vertex(mass, hopping, wilson, omega, strain, stretch_axis, speed, order):
    # Relabel axes cyclically so photon 1 is always along +z, polarized in x.
    ti = np.full(3, hopping)
    ri = np.full(3, wilson)
    ti[stretch_axis] *= np.exp(-strain)
    ri[stretch_axis] *= np.exp(-strain)
    q = 2*np.arcsin(omega/(2*speed))
    qhat = 2*np.sin(q/2)
    nodes, weights = leggauss(order)
    knots = (nodes+1)*np.pi/2
    x, y = knots[:,None,None], knots[None,:,None]
    z = np.concatenate((-knots,knots))[None,None,:]
    weight = weights[:,None,None]*weights[None,:,None]*np.tile(weights,2)[None,None,:]/16
    cx, cy, cz = np.cos(x), np.cos(y), np.cos(z)
    sx, sy, sz = np.sin(x), np.sin(y), np.sin(z)
    base = mass+3*wilson-ri[0]*cx-ri[1]*cy
    mz = base-ri[2]*cz
    exy = (ti[0]*sx)**2+(ti[1]*sy)**2
    energy = np.sqrt(exy+(ti[2]*sz)**2+mz**2)
    assert np.min(energy) > omega
    shifted = np.sqrt(exy+(ti[2]*np.sin(z+q))**2+(base-ri[2]*np.cos(z+q))**2)
    cm, sm = np.cos(z+q/2), np.sin(z+q/2)
    det = np.prod(ti)*(cx*cy*cm*mz-ri[0]*sx**2*cy*cm
                        -ri[1]*sy**2*cx*cm-ri[2]*sz*sm*cx*cy)
    a, b, c = energy-omega, energy+omega, shifted
    freq = (a+b+c)/(2*a*b*c*(a+b)*(a+c)*(b+c))
    return float(16*omega*qhat*np.sum(weight*det*freq))


def calculate():
    args = json.loads((HERE/"inputs.json").read_bytes())
    def read(key):
        return json.loads((HERE/args[key]).read_bytes())
    m = read("spectrum_inputs")["mass_rest_gap_half"]
    t, r = read("spectrum_calibration")["calibrated_hopping_and_wilson"]
    omega = read("pole_results")["integration_orders"]["48"]["qz_in_pi"]["0.0"]["omega"]/2
    assert read("strain_calibration")["axial_log_bond_decay_per_strain"] == 1.
    step = args["strain_step"]
    def run(c, fraction, n, slope, opt_slope=0.):
        # stretch_axis=2 for longitudinal photons, =0 for transverse photons (cyclic frame)
        def log_ratio(strain):
            w = omega*fraction + strain*slope
            longitudinal = vertex(m,t,r,w,strain,2,c*np.exp(opt_slope*strain),n)
            transverse = vertex(m,t,r,w,strain,0,c,n)
            return 2*np.log(abs(longitudinal/transverse))
        return (log_ratio(step)-log_ratio(-step))/(2*step)

    result = {"pole_half_energy":omega, "grid":{}}
    for n in (18,26,34):
        main = run(args["fixed_comoving_speed"],1.,n,0.)
        result["grid"][str(n)] = {
            "undeformed_K": vertex(m,t,r,omega,0.,2,1.,n),
            "dlog_Ilong_over_Itrans": main,
            "same_with_domega_de_0p35":run(1.,1.,n,.35),
            "at_half_speed":run(args["alternate_speed"],1.,n,0.),
            "at_half_frequency":run(1.,.5,n,0.),
            "at_1_percent_frequency":run(1.,.01,n,0.),
            "laboratory_speed_fixed_comoving_longitudinal_c_slopes_minus_one":run(1.,1.,n,0.,-1.)}
    final = result["grid"]["34"]
    np.testing.assert_allclose(final["dlog_Ilong_over_Itrans"],
                               result["grid"]["26"]["dlog_Ilong_over_Itrans"],atol=5e-7)
    np.testing.assert_allclose(final["dlog_Ilong_over_Itrans"],final["same_with_domega_de_0p35"],atol=3e-6)
    np.testing.assert_allclose(final["undeformed_K"],.005062858874,rtol=1e-7)
    return result


def compare(a,b):
    for k,v in a.items():
        if isinstance(v,dict):
            compare(v,b[k])
        else:
            np.testing.assert_allclose(v,b[k],atol=4e-9,rtol=1e-8)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check",action="store_true")
    result = calculate()
    path = HERE/"results.json"
    if parser.parse_args().check:
        compare(result,json.loads(path.read_bytes()))
        print("3276 axial strain, two-photon anisotropy and optical calibration checked")
    else:
        path.write_text(json.dumps(result,indent=2)+"\n",encoding="utf8")
