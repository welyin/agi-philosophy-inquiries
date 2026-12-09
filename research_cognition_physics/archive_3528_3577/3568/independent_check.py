"""What changes if every overlap in range is actually switched on in the same honeycomb?"""
import argparse
import json
from pathlib import Path

import numpy as np

HERE=Path(__file__).resolve().parent


def energy(a,mesh,mask_name):
    i,j=np.meshgrid(np.arange(-10,11),np.arange(-10,11),indexing="ij")
    x,y=np.sqrt(3)*(i+j/2),1+1.5*j
    base_r2=x*x+y*y
    r2=base_r2*a*a
    mask=base_r2<1.01 if mask_name=="three" else r2<=36
    field=np.exp((1-r2)/2)*mask
    vals=[]
    for axis in (x,y):
        orbital=a*axis*field
        radial_derivative=orbital*(1-r2)/a
        pair=[]
        for vector in (orbital,radial_derivative):
            cell=np.zeros((mesh,mesh))
            np.add.at(cell,(i.ravel()%mesh,j.ravel()%mesh),vector.ravel())
            pair.append(np.fft.fft2(cell))
        vals.append(pair)
    s=sum(abs(v[0])**2 for v in vals)
    ds=2*sum((v[0].conj()*v[1]).real for v in vals)
    energy=(1-np.sqrt(1+4*s))/2
    derivative=-ds/np.sqrt(1+4*s)
    return {"energy_per_cell":energy.mean(),"dilation_derivative":derivative.mean(),
            "active_edge_count_per_A":int(mask.sum())}


def compute():
    output={}
    for mode in ("three","all"):
        output[mode]={}
        for a in (.8,.9,1.,1.1):
            row=energy(a,128,mode)
            fine=energy(a,192,mode)
            for key in row:
                assert abs(row[key]-fine[key])<2e-9
            if a==1:
                h=1.e-5
                diff=(energy(a+h,128,mode)["energy_per_cell"]-
                      energy(a-h,128,mode)["energy_per_cell"])/(2*h)
                np.testing.assert_allclose(diff,row["dilation_derivative"],atol=4e-9)
            output[mode][str(a)]=row
    return output


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--check",action="store_true")
    data=compute()
    target=HERE/"independent_results.json"
    if p.parse_args().check:
        old=json.loads(target.read_bytes())
        for mode in data:
            for a,row in data[mode].items():
                for k,v in row.items():
                    np.testing.assert_allclose(v,old[mode][a][k],rtol=1e-8,atol=5e-11)
    else:
        target.write_text(json.dumps(data,indent=2)+"\n",encoding="utf8")
