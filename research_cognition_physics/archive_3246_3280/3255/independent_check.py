"""Bade 2018 distorted-field stress test vs the historical 1059 recoil comparison."""
import argparse
import itertools
import json
import math
from decimal import Decimal
from pathlib import Path

HERE=Path(__file__).resolve().parent


def calculate():
    previous=HERE.parent.parent/"archive_1046_1062/1059/public_inputs.json"
    alpha=json.loads(previous.read_bytes())["alpha_inverse"]
    cd,rd=Decimal(alpha["Cs2018"]["value"]),Decimal(alpha["Rb2020"]["value"])
    cw,rw=Decimal(alpha["Cs2018"]["u"]),Decimal(alpha["Rb2020"]["u"])
    p=Decimal(10)**9
    required=float(p*((cd/rd)**2-1))
    corners=[float(p*(((cd+i*cw)/(rd+j*rw))**2-1))
             for i,j in itertools.product([-1,1],repeat=2)]
    wavelength=780e-9
    ell=100e-6
    rms_i=.05
    mass=86.9091805310*1.66053906660e-27
    k=2*math.pi/wavelength
    scale=rms_i/(k*ell)**2
    rms=math.sqrt(2)*scale
    sigma_v=math.sqrt(1.380649e-23*4e-6/mass)
    def attenuation(t):
        return (1+2*(sigma_v*t/ell)**2)**(-2)
    half=math.sqrt((math.sqrt(2)-1)/2)*ell/sigma_v
    assert math.isclose(attenuation(half),.5)
    # A Gaussian integral independently checks the correlation and Laplacian factors.
    import numpy as np
    nodes,weights=np.polynomial.laguerre.laggauss(32)
    for t in [.001,half,.005]:
        y=2*(sigma_v*t/ell)**2*nodes
        assert abs(np.sum(weights*(1-y)*np.exp(-y))-attenuation(t)) < 1e-10
    cut=1/(1+(required/(rms*1e9))**2)
    recoil=6.62607015e-34/(mass*wavelength)
    launch=2*250*recoil
    hz_per_unit=2*launch/wavelength
    return {"round":3255,"Rb_vs_Cs_recoil_product_residual_ppb":required,
            "same_fractional_residual_in_each_k_ppb":float(p*(cd/rd-1)),
            "individual_printed_width_corners_ppb":[min(corners),max(corners)],
            "illustrative_sigma_i_over_kl2_ppb":scale*1e9,"illustrative_local_k_rms_ppb":rms*1e9,
            "published_fitted_unclipped_scale_ppb":80,
            "published_positive_recoil_lower_ppb":40,
            "minimum_rejected_fraction_for_selection_only":1-cut,
            "one_component_transverse_rms_m_s":sigma_v,"correlation_half_time_s":half,
            "field_response_after_free_flight":
                {str(ms):attenuation(ms*1e-3) for ms in [1,2,5]},
            "single_recoil_m_s":recoil,"250_BO_speed_m_s":launch,
            "raman_doppler_Hz_at_Bade_velocity":hz_per_unit,
            "positive_40ppb_doppler_lower_Hz":40e-9*hz_per_unit,
            "required_wave_number_product_at_Bade_velocity_Hz":required*1e-9*hz_per_unit}


def stable(x):
    if isinstance(x,dict):
        return {k:stable(v) for k,v in x.items()}
    if isinstance(x,list):
        return [stable(v) for v in x]
    if isinstance(x,float):
        return float(format(x,".11g"))
    return x


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    check=parser.parse_args().check
    out=HERE/"independent_results.json"
    result=stable(calculate())
    if check:
        assert json.loads(out.read_bytes())==result
        print("3255 independent OK")
    else:
        out.write_text(json.dumps(result,indent=2)+"\n",encoding="utf8")
