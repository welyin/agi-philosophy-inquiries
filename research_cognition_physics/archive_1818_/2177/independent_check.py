"""An external motional sideband predicts one held-out internal Sr carrier shift."""
import argparse
import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
H = 6.62607015e-34
C = 299792458.
MASS_U = (86.9088775, 0.0000012)
U_KG = (1.66053906892e-27, 0.00000000052e-27)
WS_HZ = (1729.,2.)
LAM_NM = (813.4,0.05)  # half a printed digit, separately bounded below
L_CM = (1.00,0.01)    # length along lattice, no second tilt correction
OBS = (-11.96,2.93)   # (1,5), in 10^-19


def shift(w, length, wavelength, m, u):
    return -H*w*length*1e-2/(m*u*wavelength*1e-9*C**2)*1e19


def corners(widths):
    def ends(x):
        return [x[0]-widths*x[1], x[0]+widths*x[1]]
    # The wavelength is known only to its printed precision in this calculation.
    a=[shift(w,l,la,m,u) for w in ends(WS_HZ) for l in ends(L_CM)
       for la in (LAM_NM[0]-LAM_NM[1],LAM_NM[0]+LAM_NM[1])
       for m in ends(MASS_U) for u in ends(U_KG)]
    return min(a),max(a)


def run():
    pred=shift(WS_HZ[0],L_CM[0],LAM_NM[0],MASS_U[0],U_KG[0])
    lo,hi=corners(2)
    oblo,obhi=OBS[0]-2*OBS[1],OBS[0]+2*OBS[1]
    ratios=[x/y for x in (oblo,obhi) for y in (lo,hi)]
    assert oblo < lo < pred < hi < obhi < 0
    assert min(ratios)<1<max(ratios)
    return {"energy_method_effective_acceleration_m_s2":round(H*WS_HZ[0]/
            (MASS_U[0]*U_KG[0]*LAM_NM[0]*1e-9),7),
            "pair_15_fractional_units_1e_minus19":{
            "predicted":round(pred,7),"measurement":list(OBS),
            "prediction_two_input_width_box":list(map(lambda v:round(v,7),(lo,hi))),
            "observed_two_marginal_widths":[round(oblo,7),round(obhi,7)],
            "difference_in_observation_widths":round((OBS[0]-pred)/OBS[1],7),
            "zero_distance_in_reported_pair_widths":round(abs(OBS[0])/OBS[1],7)},
            "clock_response_div_motional_response":{
            "central":round(OBS[0]/pred,7),
            "two_width_outer_range_without_covariance":list(map(lambda v:round(v,7),(min(ratios),max(ratios))))}}


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    arg=parser.parse_args()
    data=(json.dumps(run(),indent=2,sort_keys=True)+"\n").encode()
    path=HERE/"independent_results.json"
    if arg.check:
        if path.read_bytes()!=data:
            raise SystemExit("result mismatch")
    else:
        path.write_bytes(data)
    print(hashlib.sha256(data).hexdigest()[:12])
