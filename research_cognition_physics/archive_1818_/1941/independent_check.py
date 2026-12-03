"""Closed Earth orbits, recoil and a separated Rb clock read in the two-mass test model."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


HERE=Path(__file__).resolve().parent


def calculate():
    h,c,amu=6.62607015e-34,299792458.,1.66053906892e-27
    nu,mass=6834682610.9043,86.9091805310*amu
    f=h*nu/(mass*c*c)
    # Illustrative orbit; not the three experimental OSVs or their time series.
    gm,a,e=3.986004418e14,26560e3,.02
    anomaly=(np.arange(16384)+.5)*2*np.pi/16384
    weight=1-e*np.cos(anomaly)  # dt/dE in units of 1/n
    radius=a*weight
    potential=-gm/radius
    kinetic=gm*(1/radius-1/(2*a))  # v^2/2
    def demean(x):
        return x-np.average(x,weights=weight)
    dp,dk=demean(potential),demean(kinetic)
    assert np.max(abs(dp+dk))<1e-7
    date_coordinate=demean(radius)
    dt=900.
    def publication_slope_factor(gravity, inertia):
        y=(gravity*dp-inertia*dk)*dt/c**2
        slope=np.average(date_coordinate*y,weights=weight)/np.average(date_coordinate**2,weights=weight)
        apogee=a*(1+e)
        ref=2*(gm/a-gm/apogee)*dt/c**2
        return slope*(2*a*e)/(2*ref)
    pure=publication_slope_factor(1,0)
    assert np.isclose(pure,(1+e)/(2*(1-e**2/2)))
    assert np.isclose(pure,publication_slope_factor(0,1))
    # Common diagonal benchmark and the opposite-shift alternative.
    G,I=1.25,.75
    def eta(g,inertial):
        return -2*f*(g-inertial)/(2+f*(g+inertial))
    eta_competitor=eta(G,I)
    assert np.max(abs(demean(G*potential-I*kinetic)-demean(potential-kinetic)))<1e-7
    tower_height,g0=450.,9.81
    delta_nu=(G-1)*nu*g0*tower_height/c**2
    # Rosi n=3 applies 2n single-photon momenta; average opposite
    # transfer energies to cancel the initial Doppler term for a shared v.
    optical_wavelength=780.24e-9
    impulse=6*h/optical_wavelength
    recoil=impulse**2/(2*mass*h)
    def recoil_difference(inertial):
        return recoil*f*inertial/(1+f*inertial)
    return {
        "GPS_published_three_clock_days":[2310,2080,2250],
        "GPS_published_alpha_and_one_sigma":[.23e-3,1.34e-3],
        "Rosi_published_second_eta12_and_one_uncertainty":[1e-9,1.4e-9],
        "Rb_hfs_frequency_Hz":nu,"Rb_mass_kg":mass,"fraction_internal_gap_over_rest":f,
        "example_G_I":[G,I],"Eotvos_G125_I075":eta_competitor,
        "fall_difference_GI_corresponding_to_one_Rosi_width":1.4e-9/f,
        "ideal_Kepler_example_eccentricity":e,
        "ideal_slope_eq3_4_per_unit_G_or_I_departure":pure,
        "ideal_slope_eq3_4_per_both_unit_departures":2*pure,
        "orbital_centered_waveform_difference_fractional_bound":1e-7/c**2,
        "independent_stationary_height_m":tower_height,
        "example_stationary_clock_fractional_difference":(G-1)*g0*tower_height/c**2,
        "example_stationary_clock_difference_Hz":delta_nu,
        "alternative_same_height_signed_specific_work_J_per_kg":1000.,
        "alternative_common_clock_fractional_residual":.25*1000/c**2,
        "n3_recoil_energy_divided_by_h_Hz":recoil,
        "recoil_lower_minus_upper_ordinary_Hz":recoil_difference(1),
        "recoil_lower_minus_upper_competitor_Hz":recoil_difference(I)
    }


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    args=parser.parse_args()
    result=calculate()
    result={k:float(f"{v:.12g}") if isinstance(v,(float,np.floating)) else v for k,v in result.items()}
    data=json.dumps(result,sort_keys=True,indent=2)+"\n"
    output=HERE/"independent_results.json"
    if args.check:
        if json.loads(output.read_text(encoding="utf-8"))!=result:
            raise SystemExit("Stored independent results differ")
    else:
        output.write_text(data,encoding="utf-8")
    print("1941 Rb orbit and recoil check OK",hashlib.sha256(data.encode()).hexdigest()[:12])
