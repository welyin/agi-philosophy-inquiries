"""Two stationary targets in one elastic track, with position and recoil errors."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

HERE=Path(__file__).resolve().parent


def shell(four):
    return four[0]**2-np.dot(four[1:],four[1:])


def reconstruct(kicks,masses,direction):
    s=kicks[:,1:]@direction/kicks[:,0]
    momentum=sum(masses)/(s[1]-s[0])
    energy=masses[0]+s[0]*momentum
    return s, momentum, energy


def run():
    data=json.loads((HERE/"inputs.json").read_text(encoding="utf8"))
    M=data["target_mass"]
    energy=M
    t=data["first_kinetic"]
    kick1=np.array([t,np.sqrt(t*(2*M+t)),0,0])
    n=np.array([0.,0.,1.])
    rows=[]
    rng=np.random.default_rng(data["seed"])
    u,v,eta=(data[x] for x in ("energy_error","momentum_error","direction_error"))
    for k in data["intermediate_momenta"]:
        incoming_segment=np.r_[energy,k*n]
        s2=(energy+M)/k
        t2=2*M/(s2*s2-1)
        kicks=np.array([kick1,[t2,0,0,s2*t2]])
        m2=shell(incoming_segment)
        assert np.isclose(shell(incoming_segment+kicks[0]),m2)
        assert np.isclose(shell(incoming_segment-kicks[1]),m2)
        assert all(np.isclose(shell(np.array([M,0,0,0])+q),M*M) for q in kicks)
        slopes,k0,e0=reconstruct(kicks,(M,M),n)
        assert np.allclose([k0,e0],[k,energy])
        ratios=[]
        for _ in range(data["draws"]):
            observed=kicks.copy()
            observed[:,0]+=u*rng.uniform(-1,1,size=2)
            for row in observed:
                direction=rng.normal(size=3)
                row[1:]+=v*rng.uniform()*direction/np.linalg.norm(direction)
            theta=rng.uniform(-eta,eta)
            nread=np.array([np.sin(theta),0,np.cos(theta)])
            s,kh,eh=reconstruct(observed,(M,M),nread)
            bounds=(v+eta*np.linalg.norm(observed[:,1:],axis=1)+abs(s)*u)/(observed[:,0]-u)
            b=bounds.sum()
            dk=kh*b/(s[1]-s[0]-b)
            de=kh*bounds[0]+(abs(s[0])+bounds[0])*dk
            dm=(2*abs(eh)+de)*de+(2*abs(kh)+dk)*dk
            ratios.append(abs(eh**2-kh**2-m2)/dm)
            assert abs(kh-k)<=dk and abs(eh-energy)<=de and ratios[-1]<=1
        rows.append({"middle_energy":energy,"middle_momentum":k,"mass_squared":round(m2,8),
                     "second_energy_transfer":round(t2,8),"speed":round(k/energy,8),
                     "held_out_flight_time":round(data["distance"]*energy/k,8),
                     "largest_mass_error_over_certificate":round(max(ratios),7)})
    return {"round":2761,"identical_first_recoil":np.round(kick1,9).tolist(),"same_target_mass":M,"cases":rows}


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    args=parser.parse_args()
    payload=(json.dumps(run(),indent=2)+"\n").encode()
    output=HERE/"results.json"
    if args.check:
        assert output.read_bytes()==payload
    else:
        output.write_bytes(payload)
    print("2761 main",hashlib.sha256(payload).hexdigest()[:12])
