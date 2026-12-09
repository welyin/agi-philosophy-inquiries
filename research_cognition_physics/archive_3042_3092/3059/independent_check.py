"""Finite optical paths for the two scalar spatial strain tensors; no waveform fitted."""
import argparse
import json
import math
from datetime import datetime
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
OLD = HERE.parents[1] / "archive_2305_2345" / "2329" / "inputs.json"


def transfer(mu, phase):
    a, b = phase*(1-mu)/2, phase*(1+mu)/2
    return (np.exp(1j*a)*np.sinc(a/np.pi)
            + np.exp(1j*(2*a+b))*np.sinc(b/np.pi))/2


def quadrature(mu, phase):
    s = (np.arange(512)+0.5)/512
    forward = np.exp(1j*phase*(1-mu)*s)
    inward = np.exp(1j*phase*((1-mu)+(1+mu)*s))
    return (np.mean(forward)+np.mean(inward))/2


def direction(cfg):
    hours, mins, seconds = cfg["swope_ra_hms"]
    rd, rm, rs = cfg["swope_dec_minus_dms"]
    dec = -math.radians(rd+rm/60+rs/3600)
    epoch = datetime.fromisoformat(cfg["utc"]).timestamp()/86400 - 10957.5
    centuries = epoch/36525
    gmst_deg = (280.46061837+360.98564736629*epoch
                +0.000387933*centuries**2-centuries**3/38710000)
    lon = math.radians(15*(hours+mins/60+seconds/3600)-gmst_deg)
    return -np.array([math.cos(dec)*math.cos(lon),math.cos(dec)*math.sin(lon),math.sin(dec)])


def run():
    cfg = json.loads(OLD.read_text(encoding="utf8"))
    k = direction(cfg)
    arms = [np.asarray(cfg["ecef_unit_"+axis+"_arms"]) for axis in ("x","y")]
    mu, mv = [np.dot(unit / np.linalg.norm(unit,axis=1)[:,None], k) for unit in arms]
    lengths_m = np.array([4000,4000,3000])
    c = 299792458
    records = {}
    for freq in (0, 30, 100, 300, 1000):
        phase = 2*np.pi*freq*lengths_m/c
        tu,tv = transfer(mu,phase),transfer(mv,phase)
        for m, x, expected in zip(np.r_[mu,mv], np.r_[phase,phase], np.r_[tu,tv],strict=True):
            assert abs(quadrature(m,x)-expected) < 5e-8
        long = (tu*mu**2-tv*mv**2)/2
        breath = (tu*(1-mu**2)-tv*(1-mv**2))/2
        scalar = np.column_stack((breath,long))
        singular = np.linalg.svd(scalar,compute_uv=False)
        trace = (tu-tv)/2
        assert np.max(abs(breath+long-trace)) < 3e-16
        if freq:
            assert 0 < singular[1]/singular[0] < 0.1
        else:
            assert singular[1] < 2e-15
        records[str(freq)]={
            "abs_breath_plus_long_H_L_V":abs(trace).tolist(),
            "equal_noise_singular_values":singular.tolist(),
            "smaller_over_larger":float(singular[1]/singular[0]),
        }
    return {"round":3059,"geometry_round":2329,"event_for_geometry":"GW170817",
            "arm_lengths_m":lengths_m.tolist(),"scalar_basis":"I-kk and kk",
            "direction_basis":"Earth-fixed propagation direction; UTC approximates UT1",
            "round_trip":records,"noise_psd_applied":False,"on_source_data_refit":False,
            "published_independent_event_check":{"event":"GW170814","fit":"H1 and L1 only",
            "test":"V1 within intersite light-travel time window","off_source_context_s":5000,
            "reported_empirical_noise_probability":0.003,"reported_Virgo_matched_filter_SNR":4.8,
            "source":"https://doi.org/10.1103/PhysRevLett.119.141101"}}


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    options=parser.parse_args()
    data=run()
    path=HERE/"independent_results.json"
    if options.check:
        old=json.loads(path.read_text(encoding="utf8"))
        for freq, row in data["round_trip"].items():
            for label, val in row.items():
                np.testing.assert_allclose(val,old["round_trip"][freq][label],rtol=1e-10,atol=1e-14)
        assert old["published_independent_event_check"]==data["published_independent_event_check"]
        print("3059 finite-arm and third-station references OK")
    else:
        path.write_text(json.dumps(data,indent=2)+"\n",encoding="utf8")
