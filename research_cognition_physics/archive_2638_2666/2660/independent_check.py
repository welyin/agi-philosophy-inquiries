"""Equal one-photon mean traction on the whole y wall, different interior null source."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
OLD = json.loads((HERE.parent/"2657"/"inputs.json").read_text(encoding="utf-8"))
RAYS = np.array([[1,0],[-1,0],[0,1],[0,-1],[1,1],[-1,-1],[1,-1],[-1,1]],float)
RAYS /= np.linalg.norm(RAYS,axis=1)[:,None]


def window(m,n,shear=False):
    w = 2*np.pi*OLD["null_segment_over_L"] * (RAYS @ [m,n])
    if shear:
        opt = json.loads((HERE.parent/"2659"/"inputs.json").read_text(encoding="utf-8"))
        other = 2*np.pi*opt["shear_length_over_L"]*np.array([m,-m,n,-n])
        w = np.concatenate([w,other])
    active = abs(w)>1e-9
    w = w[active]
    # Characteristic function of the triangular probability density 2(1-s), s in [0,1].
    modulus = 4*((1-np.cos(w))**2+(w-np.sin(w))**2)/w**4
    return np.prod(modulus)


def source(m,n,shear=False):
    x0,x1 = OLD["x_interval"]
    y0,y1 = OLD["y_interval"]
    k,l = 2*np.pi*m,2*np.pi*n
    axis_factor = (np.cos(k*x0)-np.cos(k*x1))/4
    transverse_average = (np.sin(l*y1)-np.sin(l*y0))/(l*(y1-y0))
    fraction = n*n/(m*m+n*n)
    return axis_factor*((1+fraction)*window(m,0,shear)-transverse_average*window(m,n,shear))


def cap_test():
    pairs = [(1,2),(2,3),(3,1)]
    reversed_pairs = [(n,m) for m,n in pairs]
    u = np.array([np.hypot(m,n) for m,n in pairs])
    p = u/np.array([(m*n)**2 for m,n in pairs])
    p /= p.sum()
    ncell = 13
    center = (np.arange(ncell)+.5)/ncell
    nodes,weights = np.polynomial.legendre.leggauss(6)
    maps = []
    cap_receipts = []
    source_pair = []
    source_pair_shear = []
    for pairs_current in [pairs,reversed_pairs]:
        cap = np.zeros((ncell,ncell))
        y_load = np.zeros(ncell)
        x_load = np.zeros(ncell)
        for (m,n),w in zip(pairs_current,p*u/np.sqrt(5)):
            b = n*n/(m*m+n*n)
            y_load += w*b*(1-np.cos(2*np.pi*m*center))
            x_load += w*(1-b)*(1-np.cos(2*np.pi*n*center))
            for i, wi in zip(nodes,weights):
                for j,wj in zip(nodes,weights):
                    x,y = np.meshgrid(center+i/(2*ncell),center+j/(2*ncell),indexing="ij")
                    X,Y = np.pi*m*x,np.pi*n*y
                    ez = np.sin(X)*np.sin(Y)
                    bx = np.sqrt(b)*np.sin(X)*np.cos(Y)
                    by = -np.sqrt(1-b)*np.cos(X)*np.sin(Y)
                    pressure = 2*w*(bx**2+by**2-ez**2)
                    density = 2*w*(ez**2+bx**2+by**2)
                    wall_y = w*b*(1-np.cos(2*X))
                    wall_x = w*(1-b)*(1-np.cos(2*Y))
                    assert np.max(abs(density-wall_y-wall_x))<2e-14
                    # Local source with the y-independent term projected out by opposite x faces.
                    assert np.max(abs((2*density-pressure)-(2*wall_y-pressure)-2*wall_x))<4e-14
                    cap += wi*wj*pressure/4
        X,Y = np.meshgrid(center,center,indexing="ij")
        def recover(m,n):
            noise_factor = np.sinc(m/ncell)*np.sinc(n/ncell)
            return -4*np.mean(cap*np.cos(2*np.pi*m*X)*np.cos(2*np.pi*n*Y))/noise_factor
        recovered = {(m,n):recover(m,n) for m in (1,2,3) for n in (1,2,3)}
        expected = dict(zip(pairs_current,p*u/np.sqrt(5)))
        assert max(abs(v-expected.get(key,0.)) for key,v in recovered.items()) < 2e-11
        maps.append(np.array([x_load,y_load]))
        cap_receipts.append(recovered[1,2])
        source_pair.append(sum(v*source(*key) for key,v in recovered.items()))
        source_pair_shear.append(sum(v*source(*key,shear=True) for key,v in recovered.items()))
    assert np.max(abs(maps[0]-maps[1])) < 2e-14
    assert abs(source_pair[1]-source_pair[0]) > .57
    return dict(three_cycle_probabilities=p, three_cycle_original_window=source_pair,
                three_cycle_shear_window=source_pair_shear, cap_12_modal_receipts=cap_receipts,
                measured_cells_per_axis=ncell)


def run():
    reference = json.loads((HERE.parent/"2657"/"results.json").read_text(encoding="utf-8"))
    for m,n in [(2,1),(1,2)]:
        assert abs(source(m,n)-reference[f"common_window_TM{m}{n}0"])<2e-9
    modes = np.arange(1,5)
    omega = np.hypot(1.,modes)
    photon_energy = omega/np.sqrt(5.)
    signed = np.array([x/np.prod(x-np.delete(omega,i)) for i,x in enumerate(omega)])
    signed /= signed[signed>0].sum()
    mixture = np.array([np.maximum(signed,0),np.maximum(-signed,0)])
    assert np.allclose(mixture.sum(axis=1),1)
    y_pressure_coeff = photon_energy*modes**2/omega**2
    x_pressure_coeff = photon_energy/omega**2
    assert abs(signed @ photon_energy)<1e-13
    assert abs(signed @ y_pressure_coeff)<1e-13
    spectra = photon_energy*np.array([source(1,n) for n in modes])
    prediction = mixture @ spectra
    gap = abs(np.diff(prediction)[0])
    first = -signed[0]*photon_energy[0]*2/np.pi
    third = -signed[2]*photon_energy[2]*2/(3*np.pi)
    lower_H13 = 1-(2/9)*OLD["null_segment_over_L"]**2*40*np.pi**2
    lower = (third*lower_H13-first)/4
    assert gap>lower>.04614
    strip = .04
    x_midpoint = mixture @ (x_pressure_coeff*(1-(-1.)**modes))
    x_strip = mixture @ (x_pressure_coeff*(1-(-1.)**modes*np.sinc(modes*strip)))
    assert x_strip[0]<.005 and x_strip[1]>.32
    # Explicit positive pair springs: odd harmonics get extra 4J, even harmonics zero.
    ratio = abs(source(1,2)/source(2,1))
    monotone_floor = .5*window(1,0)/window(2,0)
    j_over_k = (monotone_floor/ratio-1)/4
    assert j_over_k>0 and np.isclose(monotone_floor/(1+4*j_over_k),ratio)
    # Spectrum/force consistency independently checks traction obtained from Maxwell stress.
    eps = 1e-5
    energies = lambda length: np.hypot(1.,modes/length)/np.sqrt(5.)
    fd = -(energies(1+eps)-energies(1-eps))/(2*eps)
    assert np.max(abs(fd-y_pressure_coeff))<1e-9
    output = dict(mixture_support=[2,4,1,3], probabilities_n1_to_n4=mixture,
                  common_mean_energy_Delta=(mixture@photon_energy)[0],
                  common_y_pressure_coeff_Delta_over_volume=(mixture@y_pressure_coeff)[0],
                  common_integrated_x_pressure_coeff=(mixture@x_pressure_coeff)[0],
                  single_photon_source_n1_to_n4=spectra, mixture_sources=prediction,
                  absolute_source_gap=gap, analytic_gap_lower_bound=lower,
                  required_absolute_error_for_one_preparation_at_least=lower/2,
                  x_wall_point_pressures=x_midpoint, x_wall_strip_width=strip,
                  x_wall_strip_pressures=x_strip, monotone_two_mode_ratio_floor=monotone_floor,
                  matter_two_mode_ratio=ratio, half_length_spring_J_over_K=j_over_k)
    output.update(cap_test())
    return {k: np.round(v,10).tolist() for k,v in output.items()}


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    args=parser.parse_args()
    encoded=json.dumps(run(),indent=2)+"\n"
    target=HERE/"independent_results.json"
    if args.check:
        if json.loads(target.read_text(encoding="utf-8"))!=json.loads(encoded):
            raise SystemExit("stored results differ")
    else:
        target.write_text(encoded,encoding="utf-8")
    print("2660 independent PASS",hashlib.sha256(encoded.encode()).hexdigest()[:12])
