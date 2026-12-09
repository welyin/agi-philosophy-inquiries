"""Equal two-port low-frequency calibration; different first accepted recoil."""
import json
import math
import sys
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
J = 40.0
OMEGA0 = 0.25
END_SPRINGS = J * OMEGA0**2 * np.array([2,18/7,18/7,2])
K = 1/sum(1/END_SPRINGS)   # rod length is one
I_ROD = J*(4/7+18/35+4/7)
PROFILES = {"uniform": np.ones(6), "layers": np.array([1,.72,1.84,.16,1.28,1.])}


def dynamic_stiffness(profile, omega):
    mat = np.eye(2)
    for density in profile*I_ROD:
        wave_number = omega*math.sqrt(density/K)
        angle = wave_number/len(profile)
        cs,sn = math.cos(angle),math.sin(angle)
        impedance = K*wave_number
        mat = np.array([[cs,sn/impedance],[-sn*impedance,cs]])@mat
    return np.array([[mat[0,0],-1],[-1,mat[1,1]]])/mat[0,1] - omega**2*J*np.eye(2)


def mass_matrix(profile):
    p,w = np.polynomial.legendre.leggauss(3)
    ends = J*np.eye(2)
    for i,density in enumerate(profile*I_ROD):
        x=(i+(1+p)/2)/len(profile)
        basis=np.array([1-x,x])
        ends += (basis*(w*density/(2*len(profile))))@basis.T
    return ends


def load(t,width):
    if t<=0 or t>=width:
        return 0.
    return (1-math.cos(2*math.pi*t/width))/width


def finite_chain(profile, n, end_time, width):
    # Finite volumes with half cells at the two inertial boundaries.
    h=1/n
    density=I_ROD*np.repeat(profile,n//len(profile))
    mass=np.zeros(n+1)
    mass[:-1]+=density*h/2
    mass[1:]+=density*h/2
    mass[[0,-1]]+=J
    dt_max=.87*h*math.sqrt(min(density)/K)
    steps=math.ceil(end_time/dt_max)
    dt=end_time/steps
    x=np.zeros(n+1)
    momentum=np.zeros(n+1)
    force=np.zeros(n+1)
    for i in range(steps):
        momentum+=.5*dt*force
        x+=dt*momentum/mass
        tensions=K*np.diff(x)/h
        force[0]=tensions[0]+load((i+1)*dt,width)
        force[1:-1]=np.diff(tensions)
        force[-1]=-tensions[-1]
        momentum+=.5*dt*force
    energy=.5*(sum(momentum**2/mass)+K*np.dot(np.diff(x),np.diff(x))/h)
    assert abs(sum(momentum)-1)<5e-5
    return [J*momentum[-1]/mass[-1],energy]


def compute():
    tau=math.sqrt(I_ROD/K)
    a=math.sqrt(I_ROD*K)/J
    measure=.98*tau
    width=.02*tau
    nodes,weights=np.polynomial.legendre.leggauss(64)
    s=(1+nodes)*width/2
    ds=weights*width/2
    pulse=np.array([load(t,width) for t in s])
    assert abs(ds@pulse-1)<1e-13
    # Work done before the first reflected wave returns to the driving end.
    work=0.
    for t,weight,torque in zip(s,ds,pulse):
        prev=(1+nodes)*t/2
        velocity=(weights*t/2)@(np.array([load(z,width) for z in prev])*np.exp(-a*(t-prev)))/J
        work+=weight*torque*velocity
    data={}
    zero=K*np.array([[1,-1],[-1,1]])
    equivalent=mass_matrix(PROFILES["uniform"])
    for name,profile in PROFILES.items():
        inertia=mass_matrix(profile)
        np.testing.assert_allclose(inertia,equivalent,atol=1e-12)
        omega=.0003
        finite=(zero-dynamic_stiffness(profile,omega))/omega**2
        np.testing.assert_allclose(finite,inertia,rtol=1.5e-6)
        z=np.sqrt(profile)
        front=tau*np.mean(z)
        initial_path=np.prod(2*z[:-1]/(z[:-1]+z[1:]))
        delay=max(measure-front,0.)
        assert delay<2*tau*min(z)/len(z)
        ideal=2*a*initial_path*delay*np.exp(-a*delay)
        ret=np.maximum(0,measure-front-s)
        smooth=ds@(pulse*2*a*initial_path*ret*np.exp(-a*ret))
        runs={str(n):finite_chain(profile,n,measure,width) for n in (768,1536,3072)}
        assert abs(runs["3072"][0]-smooth)<.0001
        assert abs(runs["3072"][1]-work)<1e-6
        data[name]=dict(front=front,direct_velocity_transmission=initial_path,
                        first_extra_path_delay_lower_bound=2*tau*min(z)/len(z),
                        differential_impulse_right=ideal,smooth_torque_right=smooth,
                        FE_right_and_total_energy=runs,
                        full_dynamic_stiffness_omega_point18=dynamic_stiffness(profile,.18).tolist())
    return dict(end_inertia=J,bulk_inertia=I_ROD,uniform_stiffness=K,
                end_mass_matrix=equivalent.tolist(),time=measure,drive_duration=width,
                work_smooth_drive=work,impulsive_work=1/(2*J),profiles=data)


def check(a,b):
    if isinstance(a,dict):
        assert a.keys()==b.keys()
        for key in a:
            check(a[key],b[key])
    elif isinstance(a,list):
        assert len(a)==len(b)
        for v,z in zip(a,b):
            check(v,z)
    else:
        assert math.isclose(a,b,rel_tol=5e-8,abs_tol=1e-12),(a,b)


if __name__=="__main__":
    v=compute()
    dest=HERE/"independent_results.json"
    if "--check" in sys.argv:
        check(v,json.loads(dest.read_bytes()))
        print("3610 independent checks passed")
    else:
        dest.write_text(json.dumps(v,indent=2)+"\n",encoding="utf8")
