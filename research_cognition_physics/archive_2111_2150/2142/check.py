"""What the independent instruments' energy and spatial scales determine."""
import argparse
import hashlib
import importlib.util
from itertools import product
import json
from math import isclose, pi, sqrt
from pathlib import Path


HERE=Path(__file__).resolve().parent
CFG=json.loads((HERE/"inputs.json").read_bytes())


def clean(x):
    return float(f"{x:.12g}")


def box(values):
    return [clean(min(values)),clean(max(values))]


def evaluate():
    base=json.loads((HERE/CFG["shared"]).read_bytes())
    module=importlib.util.spec_from_file_location("airy",HERE/CFG["checked_airy_solver"])
    airy=importlib.util.module_from_spec(module)
    module.loader.exec_module(airy)
    a=airy.airy_zeros(base)
    h=base["planck_J_s"]
    hbar=h/(2*pi)
    freq,df=base["2021_reported_16_Hz_and_width"]
    mn=base["neutron_inertial_mass_kg"]
    gc=base["corner_cube_g_m_s2"]
    dm=CFG["CODATA_mass_width_kg"]
    dg=CFG["corner_cube_width_m_s2"]
    z=CFG["2005_z1_z2_um"]
    sysw=CFG["2005_systematic_width_um"]
    stat=CFG["2005_statistical_width_um"]
    total=[sw+st for sw,st in zip(sysw,stat)]
    for zi,raw,correction in zip(z,CFG["2005_before_resolution_correction_um"],
                                  CFG["2005_resolution_correction_um"]):
        assert isclose(zi,raw+correction)
    d12=a[1]-a[0]
    d16=a[5]-a[0]
    def quantities(length_um,nu):
        length=length_um*1e-6
        energy=h*nu/d16
        mass=hbar*hbar/(2*energy*length**2)
        force=energy/length
        acceleration=force/mass
        assert isclose((hbar**2*force**2/(2*mass))**(1/3),energy,rel_tol=2e-13)
        return mass,force,acceleration
    def length_from_mass(nu,mass):
        return 1e6*hbar/sqrt(2*mass*h*nu/d16)
    def length_from_acceleration(nu,g):
        return 1e6*g*hbar**2/(2*(h*nu/d16)**2)
    um_from_m=length_from_mass(freq,mn)
    um_from_g=length_from_acceleration(freq,gc)
    space_m=[d12*length_from_mass(n,m) for n,m in product([freq-df,freq+df],[mn-dm,mn+dm])]
    space_g=[d12*length_from_acceleration(n,g) for n,g in product([freq-df,freq+df],[gc-dg,gc+dg])]
    sep=min(space_m)-max(space_g)
    assert sep>0
    ell=(z[1]-z[0])/d12
    offset=z[0]-ell*a[0]
    assert isclose(offset+ell*a[1],z[1])
    corners=[(z1,z2,n) for z1,z2,n in product(
        [z[0]-total[0],z[0]+total[0]],[z[1]-total[1],z[1]+total[1]],[freq-df,freq+df])]
    lengths=[(z2-z1)/d12 for z1,z2,_ in corners]
    estimates=[quantities((z2-z1)/d12,n) for z1,z2,n in corners]
    zcal=[max((z[i]-total[i])/a[i] for i in range(2)),
          min((z[i]+total[i])/a[i] for i in range(2))]
    prop=a[1]/a[0]
    # Combined entered component widths taken as deterministic budgets, independent of correlations.
    e0=h*freq/d16
    mass,force,g=quantities(ell,freq)
    res=[z2-prop*z1 for z1,z2,_ in corners]
    # Affine scale ambiguity: same frequency and two apparent heights for arbitrarily changed physics.
    for c in [0.5,1.7]:
        mm,ff,gg=quantities(ell*c,freq)
        assert isclose(mm*c*c,mass) and isclose(ff*c,force) and isclose(gg/c,g)
        assert isclose(offset+(1/c)*c*ell*a[1],z[1])
    return {
        "temporal_E0_J":clean(e0),"spacing_um_observed":clean(z[1]-z[0]),
        "prediction_using_time_and_reference_mass_um":{
            "ell":clean(um_from_m),"heights":list(map(clean,[aa*um_from_m for aa in a[:2]])),
            "spacing":clean(d12*um_from_m),"spacing_width_box":box(space_m)},
        "prediction_using_time_and_corner_cube_um":{
            "ell":clean(um_from_g),"heights":list(map(clean,[aa*um_from_g for aa in a[:2]])),
            "spacing":clean(d12*um_from_g),"spacing_width_box":box(space_g)},
        "mass_cube_central_spacing_difference_nm":clean(1000*d12*(um_from_m-um_from_g)),
        "closest_two_prediction_boxes_distance_nm":clean(1000*sep),
        "additional_spacing_halfwidth_for_disjoint_prediction_boxes_nm":clean(500*sep),
        "forward_shape_z2_from_z1_um":clean(prop*z[0]),"shape_residual_um":clean(z[1]-prop*z[0]),
        "shape_residual_component_box_um":box(res),
        "height_scale_um_allowing_common_offset":clean(ell),
        "common_offset_um":clean(offset),
        "calibrated_zero_length_interval_um":list(map(clean,zcal)),
        "arbitrary_common_offset_spacing_interval_um":box([z2-z1 for z1,z2,_ in corners]),
        "arbitrary_common_offset_length_interval_um":box(lengths),
        "inverse_from_time_and_measured_spacing":{
            "mass_kg":clean(mass),"mass_in_reference_units":clean(mass/mn),
            "downward_force_N":clean(force),"acceleration_m_s2":clean(g),
            "component_box_mass_kg":box([x[0] for x in estimates]),
            "component_box_force_N":box([x[1] for x in estimates]),
            "component_box_acceleration_m_s2":box([x[2] for x in estimates])},
        "equal_reference_mass_and_acceleration_predict_frequency_Hz":clean(d16*(hbar*hbar*(mn*gc)**2/(2*mn))**(1/3)/h)}


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check",action="store_true")
    checking=parser.parse_args().check
    raw=(json.dumps(evaluate(),indent=2)+"\n").encode()
    out=HERE/"results.json"
    if checking:
        if out.read_bytes()!=raw:
            raise ValueError("Published height/line or Airy inversion changed")
    else:
        out.write_bytes(raw)
    print(hashlib.sha256(raw).hexdigest()[:12])
