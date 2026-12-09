"""Independent 8-coordinate integration and a rhombus-specific finite error bound."""
import argparse
import itertools
import json
import math
from pathlib import Path
import numpy as np


HERE=Path(__file__).resolve().parent
I=json.loads((HERE/"inputs.json").read_text(encoding="utf8"))
M,A=I["node_mass_kg"],I["side_m"]
C,H,S=I["calibration"],I["holdout"],I["source"]
B=np.zeros((6,4))
for i,(a,b) in enumerate(((0,1),(1,2),(2,3),(3,0),(0,2),(1,3))):
    B[i,a],B[i,b]=-1.,1.
R=A*np.array([[-.5,-.5],[.5,-.5],[.5,.5],[-.5,.5]])
L0=np.linalg.norm(B@R,axis=1)


def parameters(wr,wb,acc):
    return M*wr*wr/2, M*(wb*wb-wr*wr)/2,M*acc/2


def edge_data(r):
    dr=B@r
    length=np.linalg.norm(dr,axis=1)
    return length-L0,dr/length[:,None]


def measure(state,constants,kd,load):
    r,v=state[:4],state[4:]
    ext,_=edge_data(r)
    k,h,f=constants
    delta=ext[4]-ext[5]
    passive=.5*(k*sum(ext[:4]**2)+h*sum(ext[4:]**2)+kd*delta*delta)
    kinetic=.5*M*np.sum(v*v)
    return dict(D=delta,extension=ext[4],horizontal_width_change=(r[1,0]+r[2,0]-r[0,0]-r[3,0])/2-A,
                passive=passive,kinetic=kinetic,mechanical=passive+kinetic,
                active_energy_relative_to_initial=passive+kinetic-f*(load@ext))


def advance(state,t,constants,kd,load,steps):
    k,h,f=constants
    stiffness=np.r_[[k]*4,[h]*2]
    dt=t/steps
    def update(st):
        ext,unit=edge_data(st[:4])
        tension=stiffness*ext-f*load
        tension[4:]+=kd*(ext[4]-ext[5])*np.array([1.,-1.])
        return np.vstack((st[4:],-B.T@(unit*tension[:,None])/M))
    st=state.copy()
    for _ in range(steps):
        k1=update(st)
        k2=update(st+dt*k1/2)
        k3=update(st+dt*k2/2)
        k4=update(st+dt*k3)
        st+=dt*(k1+2*k2+2*k3+k4)/6
    assert np.linalg.norm(st[4:].sum(axis=0))<2e-13
    ang=np.sum(st[:4,0]*st[4:,1]-st[:4,1]*st[4:,0])
    assert abs(ang)<2e-14
    return st


def certificate(kd):
    dw=C["shared_frequency_halfwidth_rad_s"]
    da=C["accel_halfwidth_m_s2"]
    t0=H["clock_s"]
    dt=H["clock_halfwidth_s"]
    vals=[]
    guard=0.
    for signs in itertools.product((-1,1),repeat=4):
        wr=C["rectangle_rad_s"]+signs[0]*dw
        wb=C["breathing_rad_s"]+signs[1]*dw
        acc=C["initial_width_accel_m_s2"]+signs[2]*da
        t=t0+signs[3]*dt
        k,h,f=parameters(wr,wb,acc)
        w=math.sqrt((2*h+4*kd)/M)
        assert 0<w*t<2*math.pi
        vals.append(acc*(1-math.cos(w*t))/w**2)
        eta=f/h
        guard=max(guard,2*k/M*eta/(A-eta)*(1+math.sqrt(2))*eta*t/w)
    bound=guard+H["differential_ruler_halfwidth_m"]
    return dict(weak_interval_m=[min(vals),max(vals)],geometric_error_bound_m=guard,
                measured_interval_m=[min(vals)-bound,max(vals)+bound])


def run_case(kd,nsteps):
    constants=parameters(C["rectangle_rad_s"],C["breathing_rad_s"],C["initial_width_accel_m_s2"])
    k,h,f=constants
    begin=np.vstack((R,np.zeros_like(R)))
    load=np.array([0,0,0,0,1.,0])
    blank=np.zeros(6)
    snap=advance(begin,H["clock_s"],constants,kd,load,nsteps)
    obs=measure(snap,constants,kd,load)
    release=H["clock_s"] if obs["D"]>=H["decision_threshold_m"] else H["alternate_release_s"]
    st=snap if release==H["clock_s"] else advance(snap,release-H["clock_s"],constants,kd,load,nsteps//3)
    end=measure(st,constants,kd,load)
    assert abs(end["active_energy_relative_to_initial"])<2e-15
    net=f*end["extension"]
    assert abs(net-end["mechanical"])<2e-15
    off=advance(st,.8-release,constants,kd,blank,nsteps//2)
    after=measure(off,constants,kd,blank)
    assert abs(after["mechanical"]-net)<2e-15
    horiz=np.array([1.,0,1.,0,0,0])
    train=advance(begin,H["clock_s"],constants,kd,horiz,nsteps)
    check=measure(train,constants,kd,horiz)
    assert abs(check["D"])<1e-14
    return dict(calibration_width_at_half_second_m=check["horizontal_width_change"],
                diagonal_at_read_m=obs["D"],release_time_s=release,
                switched_active_extension_m=end["extension"],work_on_J=S["store_gap_J"],
                work_off_J=net-S["store_gap_J"],retained_J=net,
                release_kinetic_J=end["kinetic"],release_elastic_J=end["passive"],
                diagonal_at_point8_after_feedback_m=after["D"])


def compute():
    ks=parameters(C["rectangle_rad_s"],C["breathing_rad_s"],C["initial_width_accel_m_s2"])
    rows={}
    for kd in (0.,I["alternative"]["differential_stiffness_N_m"]):
        earlier=run_case(kd,160)
        later=run_case(kd,640)
        assert max(abs(earlier[key]-later[key]) for key in later)<3e-12
        rows[str(kd)]=dict(nonlinear=later,certificate=certificate(kd))
    assert abs(rows["0.0"]["nonlinear"]["calibration_width_at_half_second_m"]
               -rows["3.5"]["nonlinear"]["calibration_width_at_half_second_m"])<1e-14
    return dict(inferred_k_h_F_SI=ks,differential_couplers=rows)


def normalized(x):
    if isinstance(x,dict):
        return {k:normalized(v) for k,v in x.items()}
    if isinstance(x,(list,tuple)):
        return [normalized(v) for v in x]
    if isinstance(x,(np.floating,float)):
        return float(f"{x:.9g}")
    return x


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    args=parser.parse_args()
    data=normalized(compute())
    path=HERE/"independent_results.json"
    if args.check:
        if data!=json.loads(path.read_text(encoding="utf8")):
            raise SystemExit("3669 independent mismatch")
        print("3669 independent OK")
    else:
        path.write_text(json.dumps(data,indent=2)+"\n",encoding="utf8")

