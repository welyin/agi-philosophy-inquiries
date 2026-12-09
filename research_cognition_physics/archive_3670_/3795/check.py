"""Cross-flyby footprint enclosures on a sphere and spatially repeated radiometry."""
from pathlib import Path
from datetime import datetime
import argparse
import gzip
import hashlib
import json
import math
import xml.etree.ElementTree as ET
import numpy as np

HERE=Path(__file__).resolve().parent

def read(name):
    return json.loads((HERE/name).read_text(encoding="utf8"))

def columns(path):
    items=ET.parse(path).findall(".//{*}Field_Character")
    return {node.findtext("{*}name"):slice(int(node.findtext("{*}field_location"))-1,int(node.findtext("{*}field_location"))-1+int(node.findtext("{*}field_length"))) for node in items}

def extract_one(paths,cfg):
    tab,xml,geo,gxml=paths
    a,b=tab.read_text().splitlines(),geo.read_text().splitlines()[3:]
    assert len(a)==len(b)
    idx,jdx=columns(xml),columns(gxml)
    root=ET.parse(xml)
    out={"start":root.findtext('.//{*}start_date_time'),"stop":root.findtext('.//{*}stop_date_time'),
         "total_rows":len(a),"rays":[]}
    limits=[[],[],[]]
    scope=cfg["scope"]
    for u,v in zip(a,b):
        get=lambda k:float(u[idx[k]])
        geo_get=lambda k:float(v[jdx[k]])
        key=v[jdx["ADJUSTED_SCLK"]].strip().split("/")
        assert int(key[0])==int(get("ADJUSTED_RIM")) and float(key[1])==get("ADJUSTED_MOD91")
        sublat,sublon,dist=[geo_get(k) for k in ("SSCLAT","SSCLON","TRANGE")]
        for arr,x in zip(limits,[sublat,sublon,dist]):arr.append(x)
        if get("FILTER_POSITION")!=scope["filter"] or get("BOOM_CORRUPTED_FLAG")!=0:continue
        if geo_get("DLIMB")>0 or not (0<=geo_get("EMI")<=scope["max_emission_deg"] and scope["min_incidence_deg"]<=geo_get("INC")<=180):continue
        out["rays"].append([geo_get("LAT"),geo_get("LON"),sublat,sublon,dist,get("BRIGHTNESS_TEMPERATURE"),geo_get("SSOLAT"),geo_get("SSOLON")])
    out["spacecraft_bounds"]=[[min(a),max(a)] for a in limits]
    return out

def extract(args,cfg):
    old,new=args
    files=read(cfg["old_inputs"])["sha256"]
    for folder,hashes in ((old,files),(new,cfg["new_sha256"])):
        for nm,digest in hashes.items():
            assert hashlib.sha256((folder/nm).read_bytes()).hexdigest()==digest
    out={"I31":extract_one([old/k for k in ("GLOBAL01.TAB","GLOBAL01.xml","geometry_GLOBAL01.GEO","geometry_GLOBAL01.xml")],cfg)}
    for key in cfg["new_observations"]:
        out[key]=extract_one([new/(a+key+"."+b) for a,b in (("rdr_","TAB"),("rdr_","xml"),("geometry_","GEO"),("geometry_","xml"))],cfg)
    return out

def unit(lat,lon):
    lat,lon=np.deg2rad(lat),np.deg2rad(lon)
    lat,lon=np.broadcast_arrays(lat,lon)
    return np.stack((np.cos(lat)*np.cos(lon),np.cos(lat)*np.sin(lon),np.sin(lat)),axis=-1)

class Grid:
    def __init__(self,step):
        self.step=step
        self.lat=np.arange(-90+step/2,90,step)
        self.lon=np.arange(step/2,360,step)
        self.u=unit(self.lat[:,None],self.lon[None,:])
        self.weights=(np.sin(np.deg2rad(self.lat+step/2))-np.sin(np.deg2rad(self.lat-step/2)))*step/720
        assert abs(self.weights.sum()*len(self.lon)-1)<1e-12
        self.rad=math.radians(step) # Two segments of <=step/2 each suffice.

    def fraction(self,mask):
        return float(self.weights@mask.sum(axis=1))

    def horizon(self,bounds,radius):
        lat,lon,d=bounds
        assert lon[1]-lon[0]<180
        mid=unit(np.mean(lat),np.mean(lon))
        # Entire I31 visible union is contained in this enlarged cap.
        variation=math.radians((lat[1]-lat[0]+lon[1]-lon[0])/2)
        return self.u@mid >= math.cos(math.acos(radius/d[1])+variation+self.rad+1e-8)

    def masks(self,rays,cfg):
        radius=cfg["radius_km"]
        ap=cfg["half_aperture_mrad"]/1000
        modes=cfg["pointing_error_mrad"]
        masks={str(mode):tuple(np.zeros(self.u.shape[:2],bool) for _ in range(4)) for mode in modes}
        for lat,lon,slat,slon,dist,_,solat,solon in rays:
            p=unit(lat,lon)
            sc=unit(slat,slon)*dist
            ray=radius*p-sc
            intercept=np.linalg.norm(ray)
            ray=ray/intercept
            nadir=-sc/dist
            beta=math.acos(float(np.clip(ray@nadir,-1,1)))
            limb=math.asin(radius/dist)
            # A target cell may be touched even when its center is outside.
            # Locate all possibly touched target points first, then pad by one cell.
            widest=ap+max(modes)/1000+1e-10
            beta_lo=max(0.,beta-widest)
            beta_hi=min(limb,beta+widest)
            def distance(b):
                return dist*math.cos(b)-math.sqrt(max(0.,radius**2-(dist*math.sin(b))**2))
            chord=max(abs(distance(beta_lo)-intercept),abs(distance(beta_hi)-intercept))+2*intercept*math.sin(widest/2)
            cap=math.degrees(2*math.asin(min(1.,chord/(2*radius)))+self.rad)+1e-7
            row=np.where(abs(self.lat-lat)<=cap)[0]
            if abs(lat)+cap>=90:cols=np.arange(len(self.lon))
            else:
                bound=math.degrees(math.asin(min(1.,math.sin(math.radians(cap))/math.cos(math.radians(lat)))))
                cols=np.where(abs((self.lon-lon+180)%360-180)<=bound+1e-7)[0]
            if not len(cols) or not len(row):continue
            ix=np.ix_(row,cols)
            centers=self.u[ix]
            rays_to=radius*centers-sc
            dist_to=np.linalg.norm(rays_to,axis=2)
            cos_angle=(rays_to@ray)/dist_to
            # Normalizing vectors of lengths >=dist-radius converts the cell chord into this ray angle.
            delta=2*math.asin(radius*math.sin(self.rad/2)/(dist-radius))+1e-10
            central=centers@(sc/dist)
            horizon=math.acos(radius/dist)
            solar=centers@unit(solat,solon)
            for mode in modes:
                inner,outer,night_inner,night_outer=masks[str(mode)]
                lo=ap-mode/1000-delta
                if lo>0:
                    inner_tile=(cos_angle>=math.cos(lo))&(central>=math.cos(horizon-self.rad))
                    inner[ix]|=inner_tile
                    night_inner[ix]|=inner_tile&(solar<=-math.sin(self.rad))
                outer_tile=(cos_angle>=math.cos(ap+mode/1000+delta))&(central>=math.cos(horizon+self.rad))
                outer[ix]|=outer_tile
                night_outer[ix]|=outer_tile&(solar<=math.sin(self.rad))
        return masks

def repeated_bins(old_rays,new_rays,old_bounds,radius):
    def bins(rows):
        out={}
        for lat,lon,_,__,___,temp,____,_____ in rows:
            k=(math.floor((lat+90)/15),math.floor(lon/15))
            out.setdefault(k,[]).append(temp)
        return out
    a,b=bins(old_rays),bins(new_rays)
    common=a.keys()&b.keys()
    diffs=[np.median(b[k])-np.median(a[k]) for k in sorted(common)]
    lat,lon,dist=old_bounds
    normal=unit(np.mean(lat),np.mean(lon))
    angle=math.acos(radius/dist[1])+math.radians((lat[1]-lat[0]+lon[1]-lon[0])/2)
    hidden=[r[5] for r in new_rays if unit(r[0],r[1])@normal<math.cos(angle)-1e-9]
    summary=lambda x: np.quantile(x,[.1,.5,.9]).tolist() if len(x) else []
    return {"common_bins":len(common),"new_bins_relative_to_selected_centers":len(b.keys()-a.keys()),
            "old_bin_count":len(a),"new_bin_count":len(b),"bin_median_change_K_p10_median_p90":summary(diffs),
            "beyond_old_visibility_centers":len(hidden),"beyond_old_visibility_center_read_K_p10_median_p90":summary(hidden)}

def compute(cfg,obs):
    old=obs["I31"]["rays"]
    new=sum([obs[k]["rays"] for k in cfg["new_observations"]],[])
    out={"provenance":{k:{x:v[x] for x in ("start","stop","total_rows","spacecraft_bounds")}|{"eligible_rays":len(v["rays"])} for k,v in obs.items()},
         "brightness":repeated_bins(old,new,obs["I31"]["spacecraft_bounds"],cfg["radius_km"]),"area_bounds":{}}
    for step in cfg["grid_step_degrees"]:
        g=Grid(step)
        earlier=g.masks(old,cfg)
        later=g.masks(new,cfg)
        horizon=g.horizon(obs["I31"]["spacecraft_bounds"],cfg["radius_km"])
        bands={}
        for mode in earlier:
            a,A,_,_=earlier[mode];b,B,b_n,B_n=later[mode]
            categories={"I31_selected":(a,A),"I32_selected":(b,B),"common":(a&b,A&B),
                        "new_vs_selected":(b&~A,B&~a),
                        "new_vs_all_I31":(b&~horizon,B&~a),
                        "night_surface_new_vs_all_I31":(b_n&~horizon,B_n&~a)}
            bands[mode]={name:[g.fraction(lo),g.fraction(hi)] for name,(lo,hi) in categories.items()}
            assert all(x<=y+1e-12 for x,y in bands[mode].values())
        out["area_bounds"][str(step)]=bands
        if step==min(cfg["grid_step_degrees"]):
            bounds=obs["I31"]["spacecraft_bounds"]
            la,ln,dist=bounds
            mid=unit(np.mean(la),np.mean(ln))
            horiz_angle=math.acos(cfg["radius_km"]/dist[1])+math.radians((la[1]-la[0]+ln[1]-ln[0])/2)
            selected=[r for r in new if unit(r[0],r[1])@mid<math.cos(horiz_angle)-1e-9]
            checks={k:{"pure_new_certified":0,"entirely_outside_old_selected":[],"mixed_old_and_beyond_old_horizon_certified":0,"mixed_samples_temperature_K":[]} for k in earlier}
            for r in selected:
                pieces=g.masks([r],cfg)
                for mode,(l,h,l_n,h_n) in pieces.items():
                    if np.any(h) and not np.any(h&earlier[mode][1]):
                        checks[mode]["entirely_outside_old_selected"].append(r[5])
                    if np.any(h) and not np.any(h&horizon):
                        checks[mode]["pure_new_certified"]+=1
                    if np.any(l&earlier[mode][0]) and np.any(l_n&~horizon):
                        checks[mode]["mixed_old_and_beyond_old_horizon_certified"]+=1
                        checks[mode]["mixed_samples_temperature_K"].append(r[5])
            out["individual_horizon_selected_beams"]=checks

    # A cold or hot reservoir on a cap hidden on every exposure preserves all direct images.
    clat,clon,crad=cfg["unseen_counterexample_cap_deg"]
    center=unit(clat,clon)
    clearance=[]
    for obs_i in obs.values():
        la,lo,di=obs_i["spacecraft_bounds"]
        mid=unit(np.mean(la),np.mean(lo))
        margin=math.acos(float(center@mid))-math.radians((la[1]-la[0]+lo[1]-lo[0])/2+crad)-math.acos(cfg["radius_km"]/di[1])
        clearance.append(math.degrees(margin))
    assert min(clearance)>0
    frac=(1-math.cos(math.radians(crad)))/2
    dt=(datetime.fromisoformat(obs["DRKMAP02"]["stop"].replace("Z","+00:00"))-datetime.fromisoformat(obs["I31"]["start"].replace("Z","+00:00"))).total_seconds()
    da=cfg["unseen_extra_TW"]*1e12
    out["unseen_cap_counterexample"]={"area_fraction":frac,"minimum_visibility_clearance_deg":min(clearance),
        "extra_W_m2":da/(frac*4*np.pi*(cfg["radius_km"]*1000)**2),"window_days":dt/86400,
        "buffer_for_window_J":dt*da}
    return out

def matches(a,b):
    if isinstance(a,dict):return a.keys()==b.keys() and all(matches(a[k],b[k]) for k in a)
    if isinstance(a,list):return len(a)==len(b) and all(matches(x,y) for x,y in zip(a,b))
    if isinstance(a,str):return a==b
    return math.isclose(a,b,abs_tol=2e-9,rel_tol=1e-8)

if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("--check",action="store_true")
    ap.add_argument("--source-dirs",nargs=2,type=Path)
    args=ap.parse_args()
    cfg=read("inputs.json")
    features=HERE/cfg["features"]
    if args.source_dirs:
        obs=extract(args.source_dirs,cfg)
        if args.check:assert obs==json.loads(gzip.decompress(features.read_bytes()))
        else:features.write_bytes(gzip.compress(json.dumps(obs,separators=(",",":")).encode(),mtime=0))
    else:obs=json.loads(gzip.decompress(features.read_bytes()))
    result=compute(cfg,obs)
    if args.check:assert matches(result,read("results.json"))
    else:(HERE/"results.json").write_text(json.dumps(result,indent=2)+"\n",encoding="utf8")
    print(result["brightness"])
    print(result["area_bounds"]["0.5"])
