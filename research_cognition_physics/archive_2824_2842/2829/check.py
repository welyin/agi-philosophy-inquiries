import argparse
import json
import math
from pathlib import Path

import numpy as np


q=Path(__file__).resolve().parent
read=lambda f:json.loads(f.read_text(encoding="utf8"))


def run():
    cfg=read(q/"inputs.json")
    row=read(q/cfg["flavor_source"])["same_two_tensor_mixed_type_I_and_II"][cfg["case"]]
    low=row["low"]
    m=np.array(low["masses_eV"])
    aa,s213,a,b=row["low_ratio_A13_solar_atmospheric"]
    x13=(1-math.sqrt(1-s213))/2
    c12,c23,c13=np.sqrt(1-np.array([a,b,x13]))
    s12,s23,s13=np.sqrt([a,b,x13])
    ph=np.exp(1j*np.deg2rad(low["delta_deg"]))
    v=np.array([[c12*c13,s12*c13,s13/ph],
        [-s12*c23-c12*s23*s13*ph,c12*c23-s12*s23*s13*ph,s23*c13],
        [s12*s23-c12*c23*s13*ph,-c12*s23-s12*c23*s13*ph,c23*c13]])
    h=(v*m)@v.conj().T
    j=float((v[0,0]*v[1,1]*v[0,1].conjugate()*v[1,0].conjugate()).imag)
    np.testing.assert_allclose(j,low["J_CP"],atol=4e-13)
    np.testing.assert_allclose(np.linalg.eigvalsh(h),m,atol=1e-15)
    normal=(v*m**2)@v.conj().T
    np.testing.assert_allclose(h@h.conj().T,normal,atol=1e-16)
    mbb_key=next(k for k in low if "bb" in k.lower() and isinstance(low[k],float))
    mee=low[mbb_key]
    virtual_q=cfg["spacelike_virtual_momentum_eV"]
    # No unknown Majorana phases enter this upper bound on the
    # difference between the finite-Q electron kernel and m_beta_beta.
    energy_error=m.max()**3/virtual_q**2
    t0=np.pi*cfg["central_time_times_mmax_over_pi"]/m.max()
    tmin=t0*(1-cfg["relative_clock_error"])
    emax=math.hypot(m.max(),cfg["max_abs_momentum_over_lightest"]*m.min())
    assert t0*(1+cfg["relative_clock_error"])*emax<math.pi/2
    eigen_floor=4*(m.min()*tmin/math.pi)**2
    e=cfg["absolute_old_thermal_probability_error"]
    ep=cfg["absolute_reference_population_error"]
    margins=[]
    for hist in read(q/cfg["old_heat"])["rows"]:
        p=hist["population"]
        entry=(e+ep)/(abs(1-2*p)-2*ep)
        op=(1+4*math.sqrt(2))*entry
        margins.append(float(eigen_floor-2*op))
    assert min(margins)>.0005 and mee-energy_error>0
    return dict(light_neutral_masses_eV=m.tolist(),signed_jarlskog=j,rank_lower_all_packets=eigen_floor,
        dirac_full_rank_gap_after_two_tomography_errors=margins,abs_ee_anomalous_mass_eV=mee,
        finite_spacelike_mass_kernel_correction_upper_eV=energy_error,
        inverted_pole_input_ratio=float(m.max()/m.min()),rank_probe_time_eV_inverse=t0)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    args=parser.parse_args()
    d=run()
    f=q/"results.json"
    if args.check:
        old=read(f)
        for k in d:np.testing.assert_allclose(d[k],old[k],rtol=2e-12,atol=2e-22)
    else:f.write_text(json.dumps(d,indent=2)+"\n",encoding="utf8")
    print("2829: one charged-basis 1799 spectrum, matching normal and separated anomalous kernels")
