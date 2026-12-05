"""Check chiral matter arms in four spinor components and recover paid cargo tickets."""
import argparse
import json
import math
from pathlib import Path
import numpy as np

BASE=Path(__file__).resolve().parent
SIGMA=(np.array([[0,1],[1,0]],complex),np.array([[0,-1j],[1j,0]]),np.diag([1,-1]))


def ham(momentum,mass):
    spin=sum(k*s for k,s in zip(momentum,SIGMA))
    return np.block([[-spin,mass*np.eye(2)],[mass*np.eye(2),spin]])


def evolution(h,t):
    e,v=np.linalg.eigh(h)
    return (v*np.exp(-1j*t*e))@v.conj().T


def snapshot(p,m,normal):
    h=ham(p*normal,m)
    _,v=np.linalg.eigh(sum(a*s for a,s in zip(normal,SIGMA)))
    spin=v[:,-1]
    e=math.hypot(p,m)
    u=np.concatenate([m/math.sqrt(2*e*(e+p))*spin, math.sqrt((e+p)/(2*e))*spin])
    assert np.linalg.norm(h@u-e*u)<3e-13
    return h,u


def calculate():
    args=json.loads((BASE/"inputs.json").read_text(encoding="utf-8-sig"))
    h=args["higgs_holdout"]
    p=args["conversion_packet_centre"]
    t0=math.pi*args["conversion_time_over_pi"]
    dt=args["conversion_time_halfwidth"]
    z,w=np.polynomial.legendre.leggauss(32)
    normal=np.array([3,-4,12])/13
    rates=[]
    for seed in args["masses_at_unit_higgs"]:
        row=[]
        for j in (1,2):
            m=seed*h**j
            mat=ham(p*normal,m)
            rho=np.diag([.5,.5,0,0])
            pr=np.diag([0,0,1,1])
            # All spin polarisations in a fixed left input yield the same summed
            # right probability; use matrix propagation instead of scalar formula.
            rate=0.
            for a,weight in zip(z,w):
                u=evolution(mat,t0+a*dt)
                rate+=weight*np.trace(pr@u@rho@u.conj().T).real/2
            e=math.hypot(p,m)
            central=(m/e*math.sin(e*t0))**2
            radius=2*((t0+dt)*(args["conversion_packet_radius"]+h**j*args["mass_matrix_norm_tolerance"])+dt*e)+6*args["raw_probability_error"]
            assert abs(rate-central)<radius
            row.append((rate,central,radius))
        rates.append({"linear_rate_at_p0_time_averaged":row[0][0],
                      "quadratic_rate_at_p0_time_averaged":row[1][0],
                      "interval_gap":row[0][1]-row[0][2]-row[1][1]-row[1][2]})
    assert rates[0]["interval_gap"]>.0417 and rates[1]["interval_gap"]>.202
    gate=args["neutral_potential"]
    pl=np.diag([1,1,0,0])
    arm=[]
    for momentum in (7.999,8.,8.001):
        for mass in (.9989,1.,1.001):
            mat,source=snapshot(momentum,mass,normal)
            for phase in (math.pi-.02,math.pi,math.pi+.02):
                t=phase/gate
                free=evolution(mat,t)@source
                datum=[]
                for charge in (pl,np.eye(4)):
                    out=evolution(mat+gate*charge,t)@source
                    overlap=np.vdot(free,out)
                    datum.append(float(abs((1+overlap)/2)**2))
                arm.append(datum)
    arm=np.array(arm)
    p_lo=args["weak_packet_centre"]-args["weak_packet_radius"]
    max_m=1+args["mass_matrix_norm_tolerance"]
    omega=max_m/math.sqrt(2*math.hypot(p_lo,max_m)*(math.hypot(p_lo,max_m)+p_lo))
    s_lower=(1-((math.pi+.02)*omega)**2/4-.004)**2-.001
    v_upper=(math.sin(.01)+.004)**2+.001
    assert min(arm[:,0])>s_lower and max(arm[:,1])<v_upper and s_lower>.9718 and v_upper<.0012
    # XOR on an already measured, possibly biased flag; finite three-level
    # storage starts at one. Its final energy change cancels the cargo change.
    for first in (0,1):
        for q in (.19,.82):
            xor=0.
            for hit,weight in [(0,1-q),(1,q)]:
                second=first^hit
                purse=1+first-second
                assert purse in (0,1,2) and second + purse == first+1
                xor+=weight*(first!=second)
            assert abs(xor-q)<1e-15
    return {"conversion_windows":rates,"strict_chiral_lower":s_lower,"strict_vector_upper":v_upper,
            "heldout_exact_chiral_min":float(arm[:,0].min()),"heldout_exact_vector_max":float(arm[:,1].max()),
            "paid_flip_preserves_all_branches":True}


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("--write",action="store_true")
    ap.add_argument("--check",action="store_true")
    opts=ap.parse_args()
    out=calculate()
    if opts.write:
        with (BASE/"independent_results.json").open("x",encoding="utf-8") as f:
            json.dump(out,f,indent=2)
            f.write("\n")
    if opts.check or not opts.write:
        old=json.loads((BASE/"independent_results.json").read_text(encoding="utf-8"))
        for key in out:
            if key=="conversion_windows":
                for a,b in zip(out[key],old[key]):
                    for fld in a:
                        np.testing.assert_allclose(a[fld],b[fld],rtol=2e-11,atol=4e-14)
            else:
                np.testing.assert_allclose(out[key],old[key],rtol=2e-11,atol=4e-14)
    print("2820 independent PASS")
