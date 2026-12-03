"""Self-equilibrated three-dimensional stress: eigenstrain work and exterior tidal readout."""
import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np
from numpy.polynomial.legendre import leggauss

HERE=Path(__file__).resolve().parent
POWER=5
BULK=40000.0
MU=15000.0


def rounded(value):
    x=round(float(value),11)
    return x if x else 0.0


def material(rad,cosine,mode):
    """Eigenvalues of T^ij/P at azimuth zero; rotate them together around z."""
    z=rad*cosine
    x2=rad**2-z**2
    u=1-rad**2
    m=POWER
    base=-2*m*u**(m-1)
    extra=4*m*(m-1)*u**(m-2)
    if mode=="quadrupole":
        return base+0*x2,base+extra*x2,0*x2
    if mode=="octupole":
        db=extra*z
        dx=-8*m*(m-1)*(m-2)*u**(m-3)*z*x2
        return db,db+dx,0*x2
    # For isotropic stress potential, use the radial and two tangential eigenvalues.
    return 2*base+0*x2,2*base+extra*rad**2+0*x2,2*base+extra*rad**2+0*x2


def quadrature(n):
    roots,weights=leggauss(n)
    rad=(roots[:,None]+1)/2
    cos=roots[None,:]
    measure=2*math.pi*rad**2*weights[:,None]*weights[None,:]/2
    integrate=lambda x: float(np.sum(measure*x))
    f0=integrate((1-rad**2)**POWER)
    fields={}
    for mode in ("quadrupole","octupole","isotropic"):
        principal=material(rad,cos,mode)
        trace=sum(principal)
        dev2=sum((part-trace/3)**2 for part in principal)
        elastic=integrate(trace**2/(18*BULK)+dev2/(4*MU))
        linear=integrate(trace*rad*cos)
        uniform=integrate(trace)
        r2=rad**2*(3*cos**2-1)/2
        r3=rad**3*(5*cos**3-3*cos)/2
        # Physical finite readout in separately prepared plus/minus cells at fixed strain.
        # T^ij=-sigma, so positive reference strain increases U by +trace(T) delta.
        amplitude=1e-5
        def work(w):
            gain_plus=integrate(amplitude*trace*w+(9/2)*BULK*(amplitude*w)**2)
            gain_minus=integrate(-amplitude*trace*w+(9/2)*BULK*(amplitude*w)**2)
            return (gain_plus-gain_minus)/amplitude
        dq,do=work(1+r2),work(1+r3)
        assert abs(uniform)<1e-10 and abs(linear)<1e-10
        assert abs(dq-(-4*f0 if mode=="quadrupole" else 0))<1e-9
        assert abs(do-(12*f0 if mode=="octupole" else 0))<1e-9
        data={}
        for radius in (2.,3.,4.):
            z0=radius-rad*cos
            distance2=radius**2+rad**2-2*radius*rad*cos
            kernel=(3*z0**2-distance2)/distance2**2.5
            tidal=-2*integrate(trace*kernel)
            analytic={"quadrupole":48*f0/radius**5,"octupole":-240*f0/radius**6,"isotropic":0}[mode]
            via_both=-12*dq/radius**5-20*do/radius**6
            assert abs(analytic-tidal)<2e-9 and abs(tidal-via_both)<2e-9
            data[str(int(radius))]={"direct_stress_integral":rounded(tidal),
                                    "from_patterned_work":rounded(via_both),
                                    "analytic":rounded(analytic)}
        fields[mode]={"energy_each_member_in_Pa3":rounded(elastic),
                      "uniform_pair_work_derivative":rounded(2*uniform),
                      "quadratic_pattern_work_derivative_pair_in_Pa3":rounded(dq),
                      "cubic_pattern_work_derivative_pair_in_Pa3":rounded(do),
                      "bound_pair_work_error_per_unit_profile_error_in_Pa3":rounded(2*math.sqrt(18*BULK*4*math.pi/3*elastic)),
                      "axial_tidal_difference_in_G_P_over_c2":data}
    return f0,fields


def run():
    f0,fields=quadrature(48)
    alt,other=quadrature(64)
    assert abs(f0-alt)<1e-13
    assert all(abs(fields[m]["axial_tidal_difference_in_G_P_over_c2"]["2"]["analytic"]-
                   other[m]["axial_tidal_difference_in_G_P_over_c2"]["2"]["direct_stress_integral"])<2e-9 for m in fields)
    analytic_mass=2*math.pi*math.gamma(1.5)*math.factorial(POWER)/math.gamma(POWER+2.5)
    assert abs(f0-analytic_mass)<1e-12
    P,a,G,c=1e6,0.1,6.67430e-11,299792458.0
    return {"status":"leading static weak-gravity and small-strain conditional predictions", "radial_F0_in_Pa5":rounded(f0),
            "stress_profiles":fields,"example_parameters":{"pressure_Pa":P,"radius_m":a,"bulk_modulus_Pa":BULK*P,"shear_modulus_Pa":MU*P},
            "example_quadrupole_at_R_3a_tide_s_inverse_squared":float(format(48*f0/3**5*G*P/c**2,".9g")),
            "example_quadratic_pair_delta_energy_at_amplitude_1e_minus_5_J":rounded(-4*f0*P*a**3*1e-5),
            "ratios_R_4a_to_R_2a":{"quadrupole":1/32,"octupole":1/64}}


if __name__=="__main__":
    command=argparse.ArgumentParser()
    command.add_argument("--check",action="store_true")
    args=command.parse_args()
    value=run()
    body=json.dumps(value,sort_keys=True,indent=2)+"\n"
    fn=HERE/"results.json"
    if args.check:
        if value!=json.loads(fn.read_text(encoding="utf-8")):
            raise SystemExit("2601 cross-readout prediction changed")
    else:
        fn.write_text(body,encoding="utf-8")
    print("2601 primary",hashlib.sha256(body.encode()).hexdigest()[:12])
