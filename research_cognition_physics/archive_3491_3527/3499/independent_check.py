"""Independent phase-space calculation for the rotatable cavity."""
import argparse
import json
import math
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent


def hessians(c, b, strengths, angle):
    n = len(b) + 1
    g = strengths * np.cos(angle)
    gp = -strengths * np.sin(angle)
    h = np.diag(np.r_[c*c + g@g, b*b, np.ones(n)])
    dh = np.zeros_like(h)
    h[0, n+1:] = h[n+1:, 0] = -g
    dh[0, n+1:] = dh[n+1:, 0] = -gp
    dh[0, 0] = 2*(gp@g)
    return h, dh


class Flow:
    def __init__(self, h):
        n = len(h)//2
        j = np.zeros_like(h)
        j[:n, n:] = np.eye(n)
        j[n:, :n] = -np.eye(n)
        eig, v = np.linalg.eigh(h)
        assert min(eig) > 0
        root = (v*np.sqrt(eig))@v.T
        inverse = (v/np.sqrt(eig))@v.T
        self.freq, modes = np.linalg.eigh(1j*root@j@root)
        self.left = inverse@modes
        self.right = modes.conj().T@root
        self.generator = j@h
        self.n = n

    def propagate(self, t):
        return ((self.left*np.exp(-1j*t*self.freq))@self.right).real

    def covariance(self, temp):
        w = np.abs(self.freq)
        weight = w/2 if temp == 0 else w/(2*np.tanh(w/(2*temp)))
        return ((self.left*weight)@self.left.conj().T).real


def torque_components(cov, strengths, angle):
    n = len(cov)//2
    return -strengths*np.sin(angle)*(cov[0,n+1:]-strengths*np.cos(angle)*cov[0,0])


def equilibrium(params, theta, temps):
    c,b,g = params
    h,dh = hessians(*params, theta)
    flow = Flow(h)
    total = g@g
    sc = np.sin(theta)*np.cos(theta)
    leading = sc*total/12
    error = sc*(c*c*total+(g*g)@(b*b)+np.cos(theta)**2*total**2)/720
    data = []
    for temp in temps:
        cov = flow.covariance(temp)
        tau = torque_components(cov,g,theta)
        assert abs(tau.sum()+np.trace(dh@cov)/2)<1e-12
        row = dict(T=temp,torques=tau.tolist(),total=float(tau.sum()))
        if temp:
            lo = max(0., leading/temp-error/temp**3)
            hi = leading/temp
            assert lo < tau.sum() < hi
            row["bracket"] = [float(lo),float(hi)]
        data.append(row)
    return data


def pulse_test(params, theta):
    c,b,g = params
    h, _ = hessians(*params,theta)
    flow = Flow(h)
    points = np.array([1.,4.,7.])
    window = 24.
    error_read = 1e-4
    circle = np.eye(len(h))
    final = flow.propagate(window)
    rows = []
    for z in points:
        xi = np.sqrt(z)
        transform = np.linalg.solve(xi*circle-flow.generator,circle-np.exp(-xi*window)*final)
        finite = transform[0,flow.n]
        exact = 1/(z+c*c+z*np.sum((g*np.cos(theta))**2/(z+b*b)))
        tail = np.exp(-xi*window)*(window/xi+1/z)
        assert abs(finite-exact) < tail+1e-15

        def inverse_response(chi):
            return z*chi/(1-(c*c+z)*chi)

        uncertainty = error_read+tail
        assert 0<finite-uncertainty<finite+uncertainty<1/(c*c+z)
        rows.append(dict(z=z,window_response=finite,tail_bound=tail,
                         inverse=inverse_response(finite),
                         interval=[inverse_response(finite-uncertainty),inverse_response(finite+uncertainty)]))
    r1,r2,r3 = [r["inverse"] for r in rows]
    slope = (r2-r1)/(points[1]-points[0])
    one_g2, one_b2 = 1/slope, r1/slope-points[0]
    assert one_g2>0 and one_b2>0
    third = 2*r2-r1
    low = rows[0]["interval"][0]+rows[2]["interval"][0]-2*rows[1]["interval"][1]
    high = rows[0]["interval"][1]+rows[2]["interval"][1]-2*rows[1]["interval"][0]
    assert high<0
    return dict(window=window,input_error=error_read,points=rows,
                one_dipole_fit_coupled_g2=one_g2,one_dipole_fit_b2=one_b2,
                one_dipole_third=third,third_residual=r3-third,residual_interval=[low,high])


def ramp(params, target, temp, steps):
    # A stationary rail with an independently controlled projection amplitude.
    start = np.pi/2
    duration = .5
    angles = np.linspace(start,target,steps+1)
    h, _ = hessians(*params,start)
    cov = Flow(h).covariance(temp)
    energy0 = np.trace(h@cov)/2
    work = 0.
    for a,b in zip(angles[:-1],angles[1:]):
        middle,_ = hessians(*params,(a+b)/2)
        end,_ = hessians(*params,b)
        work += np.trace((middle-h)@cov)/2
        move = Flow(middle).propagate(duration/steps)
        cov = move@cov@move.T
        work += np.trace((end-middle)@cov)/2
        h = end
    assert abs(np.trace(h@cov)/2-energy0-work)<2e-9
    flow = Flow(h)

    def moment(t):
        u = flow.propagate(t)
        return torque_components(u@cov@u.T,params[2],target).sum()

    nodes,weights = np.polynomial.legendre.leggauss(48)
    hold = 2.
    impulse = hold/2*sum(w*moment(hold*(1+x)/2) for x,w in zip(nodes,weights))
    return np.array([work,moment(0.),moment(.5),moment(hold),impulse])


def rigid_ramp(params, target, temp, steps):
    # Charge coordinates are the actual rotating vectors x_j times the rail direction.
    start = np.pi/2
    duration = 2.
    timestep = duration/steps
    init,_ = hessians(*params,start)
    model = Flow(init)
    cov = model.covariance(temp)
    energy0 = np.trace(init@cov)/2
    n = model.n
    eye = np.eye(2*n)
    symp = np.block([[np.zeros((n,n)),np.eye(n)],[-np.eye(n),np.zeros((n,n))]])
    xs = np.arange(1,n)
    ps = n+xs
    work = 0.
    for i in range(steps):
        s = (i+.5)*np.pi/steps
        a = start+(target-start)*(1-np.cos(s))/2
        w = (target-start)*(np.pi/duration)*np.sin(s)/2
        acc = (target-start)*(np.pi/duration)**2*np.cos(s)/2
        h,_ = hessians(*params,a)
        gp = -params[2]*np.sin(a)
        g = params[2]*np.cos(a)
        h[xs,xs] -= w*w
        h[0,xs] = h[xs,0] = -gp*w
        half = timestep/4*(symp@h)
        u = np.linalg.solve(eye-half,eye+half)
        mid = u@cov@u.T
        shaft_force = np.sum(-gp*mid[n,xs]-acc*mid[xs,xs]
                             -2*w*(mid[xs,ps]-g*mid[xs,0]))
        work -= shaft_force*w*timestep
        cov = u@mid@u.T
    end,_ = hessians(*params,target)
    energy_gain = np.trace(end@cov)/2-energy0
    assert abs(work-energy_gain)<.00019
    flow = Flow(end)

    def held(t):
        u = flow.propagate(t)
        return u@cov@u.T

    gp = -params[2]*np.sin(target)

    def torque(t):
        return -gp@held(t)[n,xs]

    nodes,weights = np.polynomial.legendre.leggauss(48)
    # Hold duration two: map Gauss nodes from [-1,1] to [0,2].
    impulse = sum(w*torque(1+x) for x,w in zip(nodes,weights))
    frozen_impulse = sum(w*torque_components(held(1+x),params[2],target).sum()
                         for x,w in zip(nodes,weights))
    endpoint = gp@(held(2)[0,xs]-cov[0,xs])
    assert abs(impulse-(frozen_impulse-endpoint))<1e-10
    return np.array([energy_gain,work,torque(0),torque(.5),torque(2),impulse,frozen_impulse,endpoint])


def compute():
    device = json.loads((HERE/"inputs.json").read_text(encoding="utf8"))["device"]
    params = device["cavity"], np.array(device["bare_dipoles"]), np.array(device["maximal_couplings"])
    theta = device["angle"]
    histories = []
    rigid = []
    for temp in [.4,4.]:
        medium = ramp(params,theta,temp,256)
        fine = ramp(params,theta,temp,512)
        assert max(abs(medium-fine)) < 4e-5
        histories.append(dict(T=temp,work_by_driver=fine[0],hold_torque=fine[1:4].tolist(),
                              hold_impulse=fine[4],change_on_doubling=max(abs(medium-fine))))
        lower = rigid_ramp(params,theta,temp,512)
        upper = rigid_ramp(params,theta,temp,1024)
        assert max(abs(lower-upper)) < .0003
        rigid.append(dict(T=temp,energy_gain=upper[0],external_work=upper[1],
                          hold_torque=upper[2:5].tolist(),hold_impulse=upper[5],
                          frozen_derivative_integral=upper[6],endpoint_angular_momentum=upper[7],
                          change_on_doubling=max(abs(upper-lower))))
    return dict(equilibrium=equilibrium(params,theta,device["temperatures"]),
                cavity_impulse=pulse_test(params,theta),gain_drive=dict(ramp=.5,hold_times=[0,.5,2],rows=histories),
                rigid_rail=dict(cosine_ramp=2.,hold_times=[0,.5,2],rows=rigid))


def close(x,y):
    if isinstance(x,dict):
        return x.keys()==y.keys() and all(close(x[k],y[k]) for k in x)
    if isinstance(x,list):
        return len(x)==len(y) and all(close(a,b) for a,b in zip(x,y))
    return math.isclose(x,y,abs_tol=2e-10,rel_tol=3e-8)


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    result = compute()
    path = HERE/"independent_results.json"
    if parser.parse_args().check:
        assert close(result,json.loads(path.read_bytes()))
        print("3499 independent OK: oscillator covariances, finite cavity impulse and isolated mount")
    else:
        path.write_text(json.dumps(result,indent=2)+"\n",encoding="utf8")
