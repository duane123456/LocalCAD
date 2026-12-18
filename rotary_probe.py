"""Verify nominal positive-drive links with solid intersection tests."""
import math
from verify_interfaces import cq,measured_bounds

def test_path(data,groups,shapes):
    source=groups['rotating'][-1]
    height=data['axis_height'];base=(0,0,height);axis=(1,0,height)
    links=[];evidence=[];faults=[];access=[]
    for k in data['keys']:
        name=k['id'];src=k['src'] or source;hub=k['hub']
        key=shapes[name]
        # Straight insertion through this hub only. The union of every translated
        # position of a rectangular key along X is itself a rectangular prism.
        bb=measured_bounds(key); seat=measured_bounds(shapes[hub])
        sides=[]
        for a,b in ((seat[0]-.1,bb[3]),(bb[0],seat[3]+.1)):
            sweep=cq.Solid.makeBox(b-a,bb[4]-bb[1],bb[5]-bb[2],(a,bb[1],bb[2]))
            sides.append(abs(sweep.intersect(shapes[hub]).Volume()))
        access.append(dict(key=name,hub=hub,blocked_mm3=sides))
        if not any(v<.001 for v in sides):faults.append([name,hub,'key trapped from both ends'])
        for partner in (src,hub):
            p=shapes[partner]
            # Each side must resist relative twist in both directions.
            values=[abs(key.rotate(base,axis,a).intersect(p).Volume()) for a in (-.25,.25)]
            evidence.append(dict(key=name,partner=partner,rotation_deg=.25,blocked_mm3=values))
            if not all(math.isfinite(v) and v>1e-5 for v in values) or key.distance(p)>.001:
                faults.append([name,partner,'no bilateral form engagement'])
            else:links.append((name,partner))
    reached={source}
    for _ in groups['rotating']:
        for pair in links:
            if reached.intersection(pair):reached.update(pair)
    missing=sorted(set(groups['rotating'])-reached)
    if missing:faults.append(['no mechanical path from stock output',missing])
    return dict(insertion=access,probes=evidence,unreached=missing,errors=faults,source=source,
                scope='Nominal key engagement only. Strength, retention, tolerances and available motor torque unknown.')

def envelopes(data,groups,shapes):
    # At all angles each moving part stays inside a cylinder or union of cylinders.
    # The sole permitted zero gap is the artificial circular stock partition.
    z=data['axis_height'];fixed=groups['fixed'];vendor=fixed[-1]
    tip=groups['rotating'][-1];seam=data['output_port']['split']
    tests=[];errors=[];bounds={k:measured_bounds(shapes[k]) for k in fixed}
    def test(name,a,b,r):
        env=cq.Solid.makeCylinder(r,b-a,(a,0,z),(1,0,0))
        for f in fixed:
            bb=bounds[f]
            if f==vendor and name==tip:
                if abs(bb[3]-seam)>.002 or abs(measured_bounds(shapes[tip])[0]-seam)>.002:
                    errors.append([name,f,'stock partition moved'])
                continue
            gap=max(a-bb[3],bb[0]-b)
            if gap<=data['axial']+.01:gap=env.distance(shapes[f])
            tests.append([float(gap),name,f])
            if not gap>=min(data['radial'],data['axial'])-.002:errors.append([name,f,'swept clearance',gap])
        return env
    for k,mode,sections in data['rounds']:
        if mode=='rotating':
            for a,b,outer,_ in sections:test(k,a,b,outer/2)
    for entry in data['keys']:
        a,b=entry['span']
        test(entry['id'],a,b,math.hypot(entry['top'],entry['width']/2))
    bb=measured_bounds(shapes[tip])
    env=test(tip,seam,bb[3],data['connection']['journal_diameter']/2)
    if abs(shapes[tip].cut(env).Volume())>.0001:errors.append([tip,'outside output envelope'])
    return dict(errors=errors,minimum_mm=min(tests)[0],pairs=len(tests),closest=sorted(tests)[:8])
