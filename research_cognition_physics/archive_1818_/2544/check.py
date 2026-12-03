"""Forward calorimeter closure and the geometric polarization of the same weak event."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
NORMAL = np.array([0.,1.,0.])


def packet(energy, momentum):
    return np.r_[energy,np.asarray(momentum, dtype=float)]


def tensor(packet, observer=NORMAL):
    return np.outer(packet[1:],packet[1:])/(packet[0]-observer@packet[1:])


def polarization(t):
    return np.array([t[2,2]-t[0,0], 2*t[0,2]])


def clean(v):
    return 0. if abs(v)<1e-12 else round(float(v),10)


def event(mass, energy, catcher, angle, mirror):
    rad=np.radians(angle)
    after=energy/(1+(energy/mass)*(1-np.cos(rad)))
    n_in=packet(energy,[0,0,energy])
    n_out=packet(after,after*np.array([mirror*np.sin(rad),0,np.cos(rad)]))
    q=n_in-n_out
    target=packet(mass,[0,0,0])
    box=packet(catcher,[0,0,0])
    moving=target+q
    final=box+moving
    assert np.isclose(moving[0]**2-moving[1:]@moving[1:],mass**2)
    total=mass+catcher
    heat=2*catcher*q[0]/(total+np.sqrt(total**2+2*catcher*q[0]))
    assert np.isclose((total+heat)**2,final[0]**2-final[1:]@final[1:])
    scatter=tensor(n_out)+tensor(moving)-tensor(n_in)-tensor(target)
    capture=tensor(final)-tensor(box)-tensor(moving)
    late=polarization(scatter+capture)
    assert np.allclose(late,polarization(tensor(n_out)-tensor(n_in)+tensor(final)))
    # Complete-event and independent elastic Ward matrices: columns nu,target,box,final.
    whole=np.column_stack((n_out-n_in,-target,-box,final))
    elastic=np.column_stack((n_out-n_in,moving-target,np.zeros(4),np.zeros(4)))
    assert np.linalg.matrix_rank(whole)==2
    assert np.linalg.matrix_rank(np.vstack([whole,elastic]))==3
    trial=np.array([1.,1.4,1.-0.4*mass/catcher,1.])
    assert np.allclose(whole@trial,0) and np.linalg.norm(elastic@trial)>0.01
    assert np.allclose(np.vstack([whole,elastic])@np.ones(4),0)
    if angle==90:
        ratio=abs(late[1]/late[0])
        assert np.isclose(ratio,2*energy*after/(total*(energy+after)))
    return q[0], after, heat, late, polarization(scatter)


def report():
    inp=json.loads((HERE/"inputs.json").read_text(encoding="utf-8"))
    m,e=inp["mass"],inp["incoming_energy"]
    rows=[]
    for M in inp["catcher_mass"]:
        for theta in inp["outgoing_angles"]:
            t,ep,h,late,early=event(m,e,M,theta,1)
            other=event(m,e,M,theta,-1)[3]
            assert np.allclose(other,late*np.array([1,-1]))
            row={"cool_receiver_mass":M,"outgoing_angle":theta,"recoil":clean(t),
                 "internal_rest_energy_gain":clean(h),"kinetic_energy_of_whole_receiver":clean(t-h),
                 "late_plus_cross":[clean(x) for x in late],"before_capture_plus_cross":[clean(x) for x in early]}
            if theta==90:
                plus,cross=abs(late)
                dp=inp["errors_90"]["plus_abs"]
                dx=inp["errors_90"]["cross_abs"]
                k=2*e*ep/(e+ep)
                ratio=cross/plus
                low=k*(plus-dp)/(cross+dx)
                high=k*(plus+dp)/(cross-dx)
                assert low<=M+m<=high
                row.update({"polarization_ratio":clean(ratio),"participant_mass_from_geometry":clean(k/ratio),
                            "mass_interval_given_readout_errors":[clean(low),clean(high)]})
            rows.append(row)
    return {"examples":rows,"soft_Ward_rank_whole":2,"with_separate_elastic_branch_rank":3,
            "rest_energy_is_heat_only_with_separate_thermal_evidence":True}


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    data=(json.dumps(report(),indent=2)+"\n").encode()
    path=HERE/"results.json"
    if parser.parse_args().check:
        assert path.read_bytes()==data
        print("2544 main",hashlib.sha256(data).hexdigest()[:12])
    else:
        path.write_bytes(data)
