"""Absorber heat, causal polarization and actual propagated beacon centroids."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

HERE=Path(__file__).resolve().parent


def propagated_center(x, wave_numbers, offset, wave_number, strength, length):
    # A compact pulse samples just the independently registered quadratic inner plate.
    u=(x-offset)/.92
    packet=np.zeros_like(x)
    inside=abs(u)<1
    packet[inside]=np.exp(-1/(1-u[inside]**2))
    field=packet*np.exp(.5j*wave_number*strength*x**2)
    free_phase=np.exp(-.5j*length*wave_numbers**2/wave_number)
    downstream=np.fft.ifft(np.fft.fft(field)*free_phase)
    weights=abs(downstream)**2
    assert abs(sum(weights)/sum(packet**2)-1)<1e-12
    return float(x @ weights/sum(weights))


def run():
    data=json.loads((HERE/"inputs.json").read_text(encoding="utf8"))
    omega=np.array(data["gaps"],float)
    dipoles=np.array(data["dipole_squared"],float)
    amounts=np.array(data["total_populations"],float)
    pops=1/(1+np.exp(data["beta"]*omega))
    length=data["distance"]
    width=data["grid_width"]
    n=data["n_grid"]
    x=(np.arange(n)-n//2)*width/n
    wave_numbers=2*np.pi*np.fft.fftfreq(n,width/n)
    radius=data["disk_radius"]
    g=data["profile_coefficient"]
    curvature=g/(np.pi*radius**2*(1+g*radius**2/4))
    output=[]
    for freq in data["frequencies"]:
        k=freq/data["signal_speed"]
        coefficients=dipoles/(omega**2-freq**2)

        def screen(occupancies):
            susceptibility=2*omega*coefficients*(1-2*occupancies)
            lens_strength=curvature*(amounts @ susceptibility)/2
            centers=[propagated_center(x,wave_numbers,u,k,lens_strength,length) for u in (0,1)]
            height=centers[1]-centers[0]
            assert abs(height-(1+length*lens_strength))<2e-8,(centers,lens_strength)
            # (0,0), (1,0), (0,1) are individually tracked paraxial beams.
            return height, height**2/2

        before,area_before=screen(pops)
        entries=[]
        for i in range(len(omega)):
            after=pops.copy()
            after[i]+=data["loading"]/(amounts[i]*omega[i])
            measured_heat=(amounts*omega) @ (after-pops)
            height,area=screen(after)
            gain=(before-height)/(2*length*curvature*measured_heat)
            assert abs(gain-coefficients[i])<3e-7,(gain,coefficients)
            entries.append({"gap":omega[i],"heat":round(float(measured_heat),9),
                            "gain_from_three_centers":round(gain,7),
                            "triangle_area_change":round(area-area_before,10)})
        output.append({"frequency":freq,"baseline_area":round(area_before,9),"loads":entries})
    assert output[0]["loads"][0]["gain_from_three_centers"]==output[0]["loads"][1]["gain_from_three_centers"]
    ratio=output[1]["loads"][0]["gain_from_three_centers"]/output[1]["loads"][1]["gain_from_three_centers"]
    assert abs(ratio-1.4)<2e-6

    # Test periodic wrap-around independently of mesh spacing on the hardest carrier.
    f0=data["frequencies"][0]
    k0=f0/data["signal_speed"]
    alpha0=2*omega*dipoles*(1-2*pops)/(omega**2-f0**2)
    kappa=curvature*(amounts @ alpha0)/2
    guards=[]
    for factor in (.5,1.,2.):
        w=width*factor
        count=int(n*factor)
        grid=(np.arange(count)-count//2)*w/count
        momenta=2*np.pi*np.fft.fftfreq(count,w/count)
        b0=propagated_center(grid,momenta,1,k0,kappa,length)-propagated_center(grid,momenta,0,k0,kappa,length)
        guards.append({"width":w,"error":round(float(abs(b0-(1+length*kappa))),11)})
    assert guards[1]["error"]<2e-8 and guards[2]["error"]<2e-8
    return {"round":2748,"profile_curvature":round(float(curvature),10),"optical_tests":output,"screen_guard_convergence":guards,
            "predicted_second_frequency_gain_ratio":1.4}


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    args=parser.parse_args()
    payload=(json.dumps(run(),ensure_ascii=False,indent=2)+"\n").encode()
    path=HERE/"results.json"
    if args.check:
        assert path.read_bytes()==payload
    else:
        path.write_bytes(payload)
    print("2748 main",hashlib.sha256(payload).hexdigest()[:12])
