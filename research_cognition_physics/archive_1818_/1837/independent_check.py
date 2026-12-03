"""Held-out face echoes for an energy-conserving probe of the actual shape."""

import argparse
import hashlib
import json
import math
import runpy
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
ACTIVE = HERE.parent
ROOT = ACTIVE.parent


def close(x, y):
    np.testing.assert_allclose(x,y,rtol=0,atol=2e-11)


def real_number(x):
    return round(float(np.real(x)),10)


def projection(v):
    return np.outer(v,v.conj())


def preparation_and_probe():
    gamma,live,field,gen,tstar,*_ = runpy.run_path(str(ACTIVE/"1836"/"check.py"))["prep"]()
    sigma=np.diag([.25]*2+[.1]*5)
    u,v = gen[2:7,7:9],gen[2:7,14:16]
    overlap=u.conj().T@v
    eig, directions=np.linalg.eigh(overlap)
    close(eig,[0,1])
    anti=directions[:,0]
    a,b=u@anti,v@anti
    close(np.vdot(a,b),0)
    # The fresh field starts in m=0 and the old field remains in the ledger.
    J = np.eye(21)[:,:7]
    V = field["unitary"](gen,math.pi/2)
    C = V@J
    effects=[]
    for sign in (1,-1):
        superposition=np.array([0,1,sign])/math.sqrt(2)
        four_anti=np.pad(anti,(0,5))
        probe=projection(np.kron(superposition,four_anti))
        e=np.zeros((7,7),dtype=complex)
        e[2:,2:]=projection((a+sign*b)/math.sqrt(2))
        # Intertwining, including uncompute, is stronger than a probability test.
        close(probe@C,C@e)
        close(V.conj().T@probe@C,J@e)
        effects.append(e)
    x = effects[0]-effects[1]
    p6=np.diag([0,0,1,1,1,1,1])
    close(x@p6,p6@x)
    before = np.eye(7,dtype=complex)
    for outcome in effects+[np.eye(7)-sum(effects)]:
        close(outcome@outcome,outcome)
        before -= outcome
    close(before,0)
    final = field["unitary"](gen,2*tstar)
    d = math.sin(math.pi/math.sqrt(2))**2/18
    answers={}
    for lam in (-1,0,1):
        rho=gamma+lam*(live-gamma)
        inp=np.kron(rho,sigma)
        output=final@inp@final.conj().T
        output4=output.reshape((3,7,3,7))
        B=np.trace(output4,axis1=0,axis2=2)
        source=np.trace(output4,axis1=1,axis2=3)
        close(np.trace((B-sigma)@p6),0)
        close(np.trace((source-rho)@np.diag([0,1,1])),0)
        close(np.trace(B@x),2*lam*d)
        answers[lam]=B
    return answers,x,p6


def shape(sign):
    radar=runpy.run_path(str(ACTIVE/"1828"/"check.py"))
    orig=np.array(radar["SPEC"]["survey_vertices"],dtype=float)
    s=1/3
    mat=np.eye(3)+sign*s*np.outer([1,0,0],[0,3/5,-4/5])
    close(np.linalg.det(mat),1)
    points=orig@mat.T
    previous,faces,six,chords,vol=radar["reconstruction"](points)
    # Both probes start from O or midpoint(O,B), each is calibrated using
    # that very same reciprocal baseline in its own clock units.
    o,b,c,_=points
    mb,mc,mbc=(o+b)/2,(o+c)/2,(b+c)/2
    contrast=[]
    for origin, target, end, clock, speed in ((o,mbc,mb,1.1,1.4),(mb,mc,o,1.7,2.1)):
        echo = 2*clock*np.linalg.norm(target-origin)/speed
        calibration = 2*clock*np.linalg.norm(end-origin)/speed
        contrast.append((echo/calibration)**2)
    ratio=(contrast[0]-contrast[1])/sum(contrast)
    close(ratio,sign*30/167)
    close(vol,4)
    return [previous,faces,six,chords,vol],ratio,contrast


def run():
    states,x,p6=preparation_and_probe()
    geom1,z1,echo1=shape(1)
    geom2,z2,echo2=shape(-1)
    for one,two in zip(geom1,geom2):
        close(one,two)
    close(z1,-z2)
    close(echo1,echo2[::-1])
    i=np.eye(7)
    rows={}
    for lam,B in states.items():
        plus=(i+x)/2
        q=np.trace(plus@B).real
        mean=(q*z1+(1-q)*z2)
        # Correlations with the assembly sector persist. Scalar reads still
        # agree even after conditioning on seam, because g+ and g- agree.
        mean_six=np.trace(p6@B)*geom1[2]+np.trace((i-p6)@B)*geom1[0]
        rows[str(lam)]={
            "probability_positive_latch":real_number(q),
            "signed_echo_mean":real_number(mean),
            "independent_fair_latch_competitor_mean":0,
            "radar_expected_area_by_chosen_seam":[real_number(z) for z in mean_six],
        }
    return {"four_shell_area_two_latches":real_number(geom1[0]),
            "four_face_areas_two_latches":[real_number(z) for z in geom1[1]],
            "volume_two_latches":real_number(geom1[4]),
            "all_old_to_new_chords_two_latches":[real_number(z) for z in geom1[3]],
            "positive_latch_normalized_squared_echoes":[real_number(z) for z in echo1],
            "negative_latch_normalized_squared_echoes":[real_number(z) for z in echo2],
            "shape_sign_response_by_source":rows,
            "absolute_mean_accuracy_sufficient_to_separate_opposite_sources":.0126}


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check",action="store_true")
    args=parser.parse_args()
    file=HERE/"independent_results.json"
    result=run()
    if args.check:
        if json.loads(file.read_bytes())!=result:
            raise SystemExit("Signed echo response differs.")
    else:
        file.write_text(json.dumps(result,indent=2)+"\n",encoding="utf-8")
    print("1837 independent",hashlib.sha256(file.read_bytes()).hexdigest()[:12])
