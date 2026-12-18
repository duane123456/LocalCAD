"""Match STEP shapes to CAD bodies, then measure the guide stock, pivot fits and mass properties."""
import json
from pathlib import Path
import numpy as np
from verify_interfaces import cq, read, measured_bounds,preview_pivots


def measure(d,density):
    plan=read(d/'proposal.json')
    bodies={b['name']:dict(volume_mm3=b['volume_mm3'],minmax_XYZ_mm=b['bbox']['min']+b['bbox']['max'])
            for b in read(d/'geometry.json')['bodies']}
    step=d/'result.step'
    r=preview_pivots(step,dict(bodies=bodies,pivots=plan['pivots']))
    for p in plan['pivots']:
        m=r['pivots'][p["mate"]+'/'+p["id"]]
        if m and (p['donor']!=m['pin'] or abs(m['pin_diameter_mm']-p['diameter_mm'])>.005 or abs(m['engagement_mm']-p['engagement_mm'])>.005):
            r['errors'].append('Measured pin differs from declared joint '+p['id'])
    (d/'pivot-report.json').write_text(json.dumps(r,indent=2))
    if r['errors']:raise ValueError(str(r['errors']))
    solids=cq.importers.importStep(str(step)).solids().vals()
    parts={};shapes={}
    for k,b in bodies.items():
        s,=[s for s in solids if abs(s.Volume()-b['volume_mm3'])<max(.01,s.Volume()*1e-5)
           and max(abs(measured_bounds(s)-b['minmax_XYZ_mm']))<.01]
        shapes[k]=s
        parts[k]=dict(mass=s.Volume()*1e-9*density,com=(np.array(s.Center().toTuple())*.001).tolist(),
                      inertia=(np.array(cq.Shape.matrixOfInertia(s))*1.e-15*density).tolist())
    guide_checks=[]
    base=shapes[plan['parts'][0]['id']]
    for g in plan['guides']:
        i='XY'.index(g['axis']);j=1-i
        block=g['plate'];shape=shapes[g['body']]
        def planar(s,coord,start,end,z0,z1):
            for f in s.Faces():
                if f.geomType()!='PLANE':continue
                bb=measured_bounds(f)
                if (bb[j+3]-bb[j]<1.e-5 and abs(bb[j]-coord)<.002 and bb[i]<=start+.002 and bb[i+3]>=end-.002
                    and bb[2]<=z0+.002 and bb[5]>=z1-.002):return float(bb[j])
            raise ValueError('No full planar guide face on '+g['body'])
        for side,coord in [(-1,block[j]),(1,block[j+3])]:
            face=planar(shape,coord,block[i],block[i+3],block[2],block[5])
            wall=planar(base,coord+side*g['gap'],block[i]+g['low'],block[i+3]+g['high'],block[2],block[5])
            gap=side*(wall-face)
            if abs(gap-g['gap'])>.002:raise ValueError('Guide play differs from design')
            guide_checks.append(dict(body=g['body'],side=side,gap_mm=gap))
    data=dict(parts=parts,joints=plan['joints'],guides=plan['guides'],density=density,measured_guides=guide_checks)
    (d/'measured.json').write_text(json.dumps(data,indent=2,allow_nan=False))
    print('mass kg',sum(r['mass'] for r in parts.values()),'guides',guide_checks)
if __name__=='__main__':
    import sys
    measure(Path(sys.argv[1]),float(sys.argv[2]))
