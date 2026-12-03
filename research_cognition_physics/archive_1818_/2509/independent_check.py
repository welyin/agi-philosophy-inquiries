"""Exact two-arm optical moments for one collision and a finite-aperture stress test."""
import argparse
from fractions import Fraction as F
import hashlib
import json
from pathlib import Path


HERE = Path(__file__).resolve().parent
event = (F(2), F(5), F(3))


def boost_y(rest_frame_energy, px, py):
    return (F(5,4)*(rest_frame_energy+F(3,5)*py),px,
            F(5,4)*(py+F(3,5)*rest_frame_energy))


def read_cut(momentum, direction):
    tc,xc,yc = event
    e,px,py = momentum
    crossing = direction*(xc*e-px*tc)/(e-direction*px)
    y = yc+(crossing-tc)*py/e
    flux = e-direction*px
    return crossing,y,flux,y*flux


def collision(outgoing_p):
    before = [boost_y(F(5),p,F(0)) for p in (F(3),-F(3))]
    after = [boost_y(F(5),F(0),p) for p in (outgoing_p,-outgoing_p)]
    total = tuple(map(sum,zip(*before)))
    assert tuple(map(sum,zip(*after))) == total
    Dy = sum(e*event[2]-event[0]*py for e,_,py in before)
    J = sum(event[1]*py-event[2]*px for _,px,py in before)
    output={}
    for s in (-1,1):
        rows = []
        for prior,particles in ((True,before),(False,after)):
            for p in particles:
                record = read_cut(p,s)
                if (record[0] < event[0]) == prior:
                    rows.append(record)
        assert len(rows)==2
        area = sum(r[2] for r in rows)
        weighted = sum(r[3] for r in rows)
        assert area == total[0]-s*total[1] and weighted == Dy+s*J
        output[str(s)] = {"events_time_y_unsigned_flux_y_moment":rows, "total":area, "first":weighted,
                          "aperture_abs_y_le_4":sum(r[3] for r in rows if abs(r[1])<=4)}
    return {"D_y":Dy, "J_z":J,"cuts":output}


def missing_frame(speed, radius, energy):
    # Two independently tracked pieces at opposite transverse positions.
    candidates=[]
    for sign in (-1,1):
        parts=[(energy, sign*speed*energy, radius),(energy,-sign*speed*energy,-radius)]
        data={}
        for s in (-1,1):
            data[s]=[sum(e-s*px for e,px,y in parts),sum(y*(e-s*px) for e,px,y in parts)]
        j=(data[1][1]-data[-1][1])/2
        assert j == -2*sign*radius*speed*energy
        candidates.append(j)
    bound=2*radius*energy
    assert (max(candidates)-min(candidates))/(2*bound)==speed
    return {"speed":speed,"radius":radius,"unseen_null_energy_per_direction":2*energy,
            "two_possible_J":candidates,"half_width_bound":bound}


def fmt(item):
    if isinstance(item,F): return str(item)
    if isinstance(item,(list,tuple)): return [fmt(v) for v in item]
    if isinstance(item,dict): return {k:fmt(v) for k,v in item.items()}
    return item


def evaluate():
    cold,hot = collision(F(3)),collision(F(7,5))
    assert F(5)**2-F(3)**2 == F(4)**2
    assert F(5)**2-F(7,5)**2 == F(24,5)**2
    assert cold["cuts"]["1"]["aperture_abs_y_le_4"] != hot["cuts"]["1"]["aperture_abs_y_le_4"]
    # Common units c=1. The two intensity gains may differ between screens.
    screens=cold["cuts"]
    gains=[F(3,11),F(7,5)]
    centroids=[(g*screens[str(s)]["first"])/(g*screens[str(s)]["total"]) for s,g in zip((-1,1),gains)]
    assert (centroids[1]-centroids[0])/2 == cold["J_z"]/screens["1"]["total"]
    # Choose gain extrema 16/25 and 36/25 (ratio 9/4), so sqrt(r)=3/2.
    # Extremising prior fraction at the upper endpoint is 1/(1+sqrt(r)).
    high=F(2,5)
    new=9*high/(4*(1-high)+9*high)
    assert new-high == F(1,5)
    return {"unknown_gain_centroids_minus_plus":centroids,
            "sharp_full_screen_centroid_error_fraction_when_gain_ratio_9_over_4":new-high,
            "cold":cold,"extra_internal_energy_per_piece_in_its_rest_frame":F(4,5),"internal_excitation":hot,
            "untallied_cases":[missing_frame(v,F(100),F(1,100)) for v in (F(3,5),F(99,100))]}


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("--check",action="store_true")
    check=ap.parse_args().check
    payload=(json.dumps(fmt(evaluate()),indent=2)+"\n").encode()
    file=HERE/"independent_results.json"
    if check: assert file.read_bytes()==payload
    else: file.write_bytes(payload)
    print("2509 independent",hashlib.sha256(payload).hexdigest()[:12])
