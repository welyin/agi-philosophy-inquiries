"""Read Scherg et al.'s two published non-interacting PSD columns and predict their peak."""
import argparse
import json
import math
from pathlib import Path

HERE=Path(__file__).resolve().parent
# Figure2 sheet, Q5:Q43 and AC5:AC43, CC BY 4.0, rounded to 7 decimals.
POWER=[[0.0091447,0.0028943,0.0053803,0.0206225,0.0030953,0.0159106,0.0262724,0.0679307,0.1440635,0.0177521,0.0096938,0.0020937,0.0089297,0.0266038,0.1089505,0.2441626,1,0.3322547,0.0982391,0.0195766,0.0079651,0.0097775,0.0088872,0.0533957,0.1427438,0.1639493,0.0823006,0.0383317,0.0301648,0.0236462,0.012045,0.0162002,0.012296,0.0323964,0.0296932,0.0289811,0.0120615,0.0089757,0.008318],[0.0006771,0.0021222,0.0016735,0.0016844,0.0014677,0.0058595,0.0067719,0.0076979,0.0014913,0.0137014,0.034311,0.0881651,1,0.1177579,0.0310062,0.0082584,0.0111216,0.0064786,0.0074432,0.0041068,0.000513,0.0011186,0.0011713,0.0007947,0.0047628,0.0175541,0.011364,0.0056665,0.0047773,0.0012501,0.0045263,0.000082,0.0038827,0.0028666,0.0003026,0.0059744,0.0024824,0.0014675,0.0000058]]
SPACING=[0.117043085274,0.0774785386011]
TILT_OVER_J=[1.22,2.96]
J_OVER_H_KHZ=[0.88,0.54]


def bessel_n(n,x):
    term=(x/2)**n/math.factorial(n)
    value=term
    for m in range(1,80):
        term*=-x*x/(4*m*(m+n))
        value+=term
        if abs(term)<1.e-17:
            break
    return value


def run():
    result=[]
    for powers,spacing,tilt,jh in zip(POWER,SPACING,TILT_OVER_J,J_OVER_H_KHZ,strict=True):
        z=4/tilt
        # Coefficient amplitude is 2*J_n(z)^2. Remove the common factor in the PSD.
        harmonics=[bessel_n(n,z)**4 for n in range(1,17)]
        peak=1+harmonics.index(max(harmonics))
        index=powers.index(max(powers))
        observed=(index+1)*spacing
        assert abs(peak-observed) < spacing/2
        near=[int(math.floor(n/spacing+0.5))-1 for n in (1,2)]
        result.append({"tilt_over_J":tilt,"predominant_nonzero_harmonic":peak,
          "predicted_frequency_kHz":peak*tilt*jh,
          "published_peak_bin_in_Bloch_frequency":observed,
          "difference_as_bin_fraction":abs(peak-observed)/spacing,
          "ratio_power_n2_over_n1_ideal":harmonics[1]/harmonics[0],
          "nearest_two_published_bin_power_ratio":powers[near[1]]/powers[near[0]],
          "publication_workbook_row_of_peak":5+index})
    return {"round":3064,"primary_Doi":"10.1038/s41467-021-24726-0",
            "source_workbook_md5":"552b90ccc1da1d978fe0cf2d6341cc9f",
            "published_noninteracting_spectrum":result,"curve_refit":False}


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    check=parser.parse_args().check
    data=run()
    path=HERE/"independent_results.json"
    if check:
        if data!=json.loads(path.read_text(encoding="utf8")):
            raise SystemExit("Stored 3064 check differs.")
        print("3064 independent spectra verified")
    else:
        path.write_text(json.dumps(data,indent=2)+"\n",encoding="utf8")
