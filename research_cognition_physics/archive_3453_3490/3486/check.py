"""Two transverse clock gradients on the physical odd-hop lattice, without a postulated spin probe."""
import argparse
import json
import math
import os
from pathlib import Path

os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
import numpy as np


HERE = Path(__file__).resolve().parent


class Sample:
    def __init__(self, length, mass, angle):
        self.n = length
        self.m = mass
        self.a, self.b = math.cos(angle), math.sin(angle)
        self.c = 2*(self.a-3*self.b)
        self.q = 2*math.pi/length
        z = np.arange(length)
        coords = (z+length//2) % length - length//2
        self.x, self.y = coords[:,None], coords[None,:]
        self.sx = (-1.)**z[:,None]
        self.sy = (-1.)**z[None,:]
        self.beta = self.sx*self.sy
        self.profile = [np.sin(self.q*self.x)/self.q, np.sin(self.q*self.y)/self.q]
        p = 2*math.pi*np.fft.fftfreq(length)
        f = 2*(self.a*np.sin(p)-self.b*np.sin(3*p))
        self.energy = np.sqrt(mass**2+f[:,None]**2+f[None,:]**2)

    def kinetic(self, v):
        terms = []
        for j in (0,1):
            first = np.roll(v,-1,j)-np.roll(v,1,j)
            third = np.roll(v,-3,j)-np.roll(v,3,j)
            terms.append(-1j*(self.a*first-self.b*third))
        return terms[0] + self.sx*terms[1]

    def h(self, v):
        return self.kinetic(v)+self.m*self.beta*v

    def boost(self, v, axis):
        z = self.profile[axis]
        return (z*self.h(v)+self.h(z*v))/2

    def bracket(self, v):
        return 1j*(self.boost(self.boost(v,1),0)-self.boost(self.boost(v,0),1))

    def prepare(self, width, winding, spin):
        env = np.exp(-(self.x**2+self.y**2)/(4*width**2)).astype(complex)
        if winding:
            env *= (self.x+1j*winding*self.y)/width
        # In the folded basis |bx,by>, beta=Xx Xy, tau_x=Xx, Sigma_z=Yx Zy.
        even = (1+self.sx)*(1+self.sy)
        rotated = -1j*(1-self.sx)*(1-self.sy)
        pattern = even if spin=="transverse" else (even + spin*rotated)
        raw = env*pattern
        inverse_energy = np.fft.ifft2(np.fft.fft2(raw)/self.energy)
        v = (raw + self.h(inverse_energy))/2
        v /= np.linalg.norm(v)
        err = np.linalg.norm(self.h(v)-np.fft.ifft2(np.fft.fft2(v)*self.energy))
        assert err<1e-12
        return v

    def read_y(self, v):
        a = (np.roll(v,1,0)+np.roll(v,-1,0))/2
        return -(np.roll(a,1,1)+np.roll(a,-1,1))/2

    def edge_probability(self, v):
        mask=(np.abs(self.x)>=3*self.n/8) | (np.abs(self.y)>=3*self.n/8)
        return np.sum(abs(v[mask])**2)

    def registered_orbit(self, v):
        # Calibrated two-site translation preserves each of the four parity classes.
        px = (np.roll(v,-2,0)-np.roll(v,2,0))/(4j)
        py = (np.roll(v,-2,1)-np.roll(v,2,1))/(4j)
        return self.profile[0]*py - self.profile[1]*px

    def spin_meter(self, v):
        cy = (np.roll(v,1,1)+np.roll(v,-1,1))/2
        a = self.sx*cy
        return -1j*(np.roll(a,1,0)+np.roll(a,-1,0))/2

    def pulse(self, state, axis, time):
        # ||{z,H}/2|| <= ||H||/q. Chebyshev interpolation on the enclosing interval.
        radius = np.max(self.energy)/self.q
        a = state
        b = self.boost(state,axis)/radius
        m = math.ceil(1.25*abs(time)*radius)+49
        theta = 2*math.pi*np.arange(4*(m+1))/(4*(m+1))
        coeff = np.fft.fft(np.exp(-1j*time*radius*np.cos(theta)))/len(theta)
        out = coeff[0]*a+2*coeff[1]*b
        for n in range(2,m+1):
            a,b=b,2*self.boost(b,axis)/radius-a
            out += 2*coeff[n]*b
        assert 8*math.exp(.75*abs(time)*radius-m*math.log(2))<2e-13
        return out

    def loop(self, state, time, first):
        v=state
        for axis, step in [(first,time),(1-first,time),(first,-time),(1-first,-time)]:
            v=self.pulse(v,axis,step)
        assert abs(np.linalg.norm(v)-1)<2e-12
        return v


def record(sample, cfg, width):
    c2 = sample.c**2
    transverse = sample.prepare(width,0,"transverse")
    bracket = sample.bracket(transverse)
    oy = sample.read_y(transverse)
    slope = (1j*(np.vdot(bracket,oy)-np.vdot(oy,bracket))).real/c2
    result = dict(transverse_population_parity=np.vdot(transverse,sample.sx*transverse).real,
                  local_spin_slope=slope, vortex_bracket={}, registered_orbit_only={})
    orbit = sample.registered_orbit(transverse)
    result["orbital_generator_only_slope"] = (1j*(np.vdot(orbit,oy)-np.vdot(oy,orbit))).real
    half=np.roll(transverse,sample.n//2,axis=0)
    translated=sample.bracket(half)
    assert np.linalg.norm(translated+np.roll(bracket,sample.n//2,axis=0))<1e-10
    half_oy=sample.read_y(half)
    result["half_box_spin_slope"]=(1j*(np.vdot(translated,half_oy)-np.vdot(half_oy,translated))).real/c2
    for ell in cfg["orbital_windings"]:
        v = sample.prepare(width,ell,1)
        value = np.vdot(v,sample.bracket(v))/c2
        assert abs(value.imag)<1e-10
        result["vortex_bracket"][str(ell)] = value.real
        result["registered_orbit_only"][str(ell)] = np.vdot(v,sample.registered_orbit(v)).real
        if ell == 0:
            result["radial_measured_spin_half"] = np.vdot(v,sample.spin_meter(v)).real/2
    opposite = sample.prepare(width,0,-1)
    result["reversed_spin"] = np.vdot(opposite,sample.bracket(opposite)).real/c2
    assert abs(result["reversed_spin"]+result["vortex_bracket"]["0"])<1e-10
    if sample.n==cfg["pulse_box"]:
        controls=[]
        vortex=sample.prepare(width,1,1)
        for step in cfg["pulse_durations"]:
            forward,reverse=[sample.loop(transverse,step,j) for j in (0,1)]
            outputs=[np.vdot(v,sample.read_y(v)).real for v in (forward,reverse)]
            out=sample.loop(vortex,step,0)
            overlap=np.vdot(vortex,out)
            controls.append(dict(step=step, diagonal_port_order_and_reverse=outputs,
                slope_from_two_orders=(outputs[0]-outputs[1])/(2*step**2*c2),
                signed_vortex_phase=-np.angle(overlap), interference_visibility=abs(overlap),
                vortex_phase_over_c2_t2=-np.angle(overlap)/(step**2*c2),
                transverse_edge_prob_before_after=[sample.edge_probability(v) for v in (transverse,forward)],
                added_charge_work=np.vdot(forward,sample.h(forward)).real
                                  -np.vdot(transverse,sample.h(transverse)).real))
        result["finite_loops"]=controls
    return result


def run():
    cfg=json.loads((HERE/"inputs.json").read_bytes())
    inputs=json.loads((HERE/cfg["previous_gradient"]).read_bytes())
    assert inputs["band"]==cfg["calibrated_band"]
    band=json.loads((HERE/cfg["calibrated_band"]).read_bytes())[-1]["root"]
    angle=band["angle"]
    masses=sorted(band["masses"])
    c=2*(math.cos(angle)-3*math.sin(angle))
    rows=[]
    for length,width in cfg["boxes_and_packet_widths"]:
        samples=[Sample(length,m,angle) for m in masses]
        witness=samples[0].prepare(width,1,1)
        residual=np.linalg.norm(samples[0].bracket(witness)-samples[1].bracket(witness))
        assert residual<2e-11
        rows.append(dict(length=length,width=width,mass_cancellation_norm=residual,
                         light_heavy=[record(s,cfg,width) for s in samples]))
    k=np.array(cfg["off_axis_momentum"])
    fp=2*(math.cos(angle)*np.cos(k)-3*math.sin(angle)*np.cos(3*k))
    return dict(masses=masses,c_squared=c*c,off_axis_spin_coefficient_over_c2=np.prod(fp)/c**2,
                boxes=rows)


def close(x,y):
    if isinstance(x,dict):
        return x.keys()==y.keys() and all(close(x[k],y[k]) for k in x)
    if isinstance(x,list):
        return len(x)==len(y) and all(close(a,b) for a,b in zip(x,y))
    return math.isclose(x,y,rel_tol=5e-8,abs_tol=2e-9)


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("--check",action="store_true")
    args=ap.parse_args()
    data=run()
    path=HERE/"results.json"
    if args.check:
        if not close(data,json.loads(path.read_bytes())):
            raise SystemExit("3486 results mismatch")
        print("3486 check passed")
    else:
        path.write_text(json.dumps(data,indent=2)+"\n",encoding="utf8")
