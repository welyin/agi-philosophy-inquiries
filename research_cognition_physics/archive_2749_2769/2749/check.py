"""Free causal trajectories, actual downstream momentum receipts and finite acceptance."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np


def hit(energy,p,v,x,d):
    # Propagate in the stationary clock frame t using velocity p/E until t-z=d.
    vz=p[2]/energy
    dt=d/(1-vz)
    time=v+dt
    z=v+vz*dt
    xy=x+p[:2]*dt/energy
    assert np.isclose(time-z,d)
    return (time+z)/2,xy


def inverse_affine(energy,p,v,x,d,b0,bv,bxy):
    pm=energy-p[2]
    dp=energy+p[2]
    return pm*(b0+bv*v+bxy@x)-d*(bv*dp/2+bxy@p[:2])


def run():
    sp=json.loads(Path(__file__).with_name("inputs.json").read_text(encoding="utf-8"))
    d=sp["d"]
    rng=np.random.default_rng(2749)
    residual=0.
    cases=[]
    for sign in (1,-1):
        result=0.; impulses=[]
        for i,v0 in enumerate((1.,2.)):
            p=np.array([.8,0.,sign*((-1)**i)*.6])
            energy=1.
            vh,xh=hit(energy,p,v0,np.zeros(2),d)
            # Energy and momentum deposited in a recoiling, internally excitable calorimeter.
            before=np.array([5.,0,0,0])
            after=before+np.r_[energy,p]
            assert after[0]**2-after[1:]@after[1:]>25
            ev=after-before
            score=inverse_affine(ev[0],ev[1:],vh,xh,d,0.,1.,np.zeros(2))
            assert np.isclose(score,v0*(energy-p[2]))
            assert np.linalg.norm(xh)<3 and vh-v0<3
            result+=score
            impulses.append(ev)
        cases.append({"angular_schedule":sign,"total_four_momentum":np.sum(impulses,axis=0).round(8).tolist(),
                      "clock_weighted_null_flux":round(result,8)})
    assert np.allclose([t["clock_weighted_null_flux"] for t in cases],[3.6,2.4])
    for _ in range(700):
        direction=rng.normal(size=3)
        direction/=np.linalg.norm(direction)
        energy=rng.uniform(1.,5.)
        p=energy*rng.uniform(.03,1)*direction
        v0=rng.normal()
        x0=rng.normal(size=2)
        vh,xh=hit(energy,p,v0,x0,d)
        b0,bv=rng.normal(size=2); bxy=rng.normal(size=2)
        expected=(energy-p[2])*(b0+bv*v0+bxy@x0)
        residual=max(residual,abs(expected-inverse_affine(energy,p,vh,xh,d,b0,bv,bxy)))
    assert residual<1e-11
    tails=[]
    for radius,lag in sp["admission_windows"]:
        theorem=max(2*d*d/(d*d+radius**2),2*d/(d+2*lag))
        # Parametrize massless directions by transverse slope b=p_perp/pminus.
        # Start at the supporting boundary so moving outward really misses the array.
        cut=min(radius/d,np.sqrt(2*lag/d))
        near=np.nextafter(cut*(1+1e-8),np.inf)
        mu=(near*near-1)/(near*near+1)
        p=np.array([2*near/(1+near*near),0.,mu])
        vh,xh=hit(1.,p,0.,np.zeros(2),d)
        assert np.linalg.norm(xh)>radius or vh>lag
        assert abs((1-p[2])-theorem)<2e-8
        for b in np.linspace(0,8,205):
            for c in np.linspace(0,3,17):
                alpha=(b*b+c)/2
                denom=alpha+.5
                pminus=1/denom
                trans=d*b; wait=d*alpha
                if trans>radius or wait>lag:
                    assert pminus<=theorem+1e-12
        tails.append({"radius":radius,"lag":lag,"certified_max_missing_pminus_over_energy":round(theorem,9),
                      "actual_near_threshold_ratio":round(1-p[2],9)})
    return {"round":2749,"heldout":cases,"acceptance_witnesses":tails,
            "extra_massive_packet_affine_tests":700}


def main():
    parser=argparse.ArgumentParser();parser.add_argument("--check",action="store_true")
    args=parser.parse_args()
    raw=(json.dumps(run(),indent=2)+"\n").encode()
    p=Path(__file__).with_name("results.json")
    if args.check:
        assert raw==p.read_bytes()
    else:
        p.write_bytes(raw)
    print("2749 verified",hashlib.sha256(raw).hexdigest()[:12])


if __name__=="__main__":
    main()
