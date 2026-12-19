"""Numerical checks of proposed assembly space before opening any CAD document."""
import math,re,sys,subprocess as sp,hashlib,itertools
from pathlib import Path
import numpy as np
from subsystem_cad import require,vec,num,frame,compile_unit


def size_limit(brief):
    match=re.search(r'(?i)\b(?:within|envelope|max(?:imum)?(?: size)?|fit(?:s)? (?:in|inside))\s*[:=]?\s*(\d+(?:\.\d+)?)\s*[x×]\s*(\d+(?:\.\d+)?)\s*[x×]\s*(\d+(?:\.\d+)?)\s*mm\b',brief)
    return list(map(float,match.groups())) if match else None

def stock_points(unit):
    raise ValueError('Stock catalogue is outside this standalone edition')

def distance(points,ops):
    # Signed distance sign is exact for the primitive set. Magnitude near
    # compound edges is a lower bound and never certifies a running fit.
    if isinstance(ops,dict):
        from face_placement import distances
        return distances(points,ops)
    dist=None
    for op,shape,x,y,z,a,b,c in ops:
        p=points-[x,y,z]
        if shape=='box':
            r=np.array([a,b,c])/2
            q=np.abs(p-r)-r
        else:
            k='XYZ'.index(c)
            q=np.column_stack((np.hypot(p[:,(k+1)%3],p[:,(k+2)%3])-a/2,np.abs(p[:,k]-b/2)-b/2))
        d=np.linalg.norm(q.clip(min=0),axis=1)+np.minimum(q.max(axis=1),0)
        if dist is None:dist=d
        elif op=='cut':dist=np.maximum(dist,-d)
        else:dist=np.minimum(dist,d)
    return dist

def samples(ops):
    out=[]
    for op,shape,x,y,z,a,b,c in ops:
        if shape=='box':
            grid=np.indices((9,9,9)).reshape(3,-1).T/8
            pts=grid*[a,b,c]
        else:
            axis='XYZ'.index(c)
            theta,r,h=np.indices((32,4,11)).reshape(3,-1)
            angle=theta*math.pi/16
            pts=np.roll(np.column_stack((h*b/10,r*a*np.cos(angle)/6,r*a*np.sin(angle)/6)),axis,axis=1)
        out.append(pts+[x,y,z])
    p=np.concatenate(out)
    d=distance(p,ops);inside=d< -1e-7
    edge=np.where(abs(d)<=1e-7)[0]
    # Coplanar through cuts can leave zero-thickness points in the sign field.
    if len(edge):
        ring=np.array(list(itertools.product((-1,1),repeat=3)))*.00005
        keep=np.zeros(len(edge),bool)
        for delta in ring:keep|=distance(p[edge]+delta,ops)<-1e-8
        inside[edge]=keep
    p=p[inside]
    require(len(p)>0,'Missing occupied volume')
    return p

def bounds(p):return np.r_[p.min(axis=0),p.max(axis=0)]
def clean(a):return np.asarray(a).round(4).tolist()
def summary(p):return clean(bounds(p))

def pair(a,b,ops_a,ops_b):
    lo=np.maximum(a.min(0),b.min(0));hi=np.minimum(a.max(0),b.max(0))
    separation=np.linalg.norm((lo-hi).clip(min=0))
    if separation>.0001:return separation,None
    least=math.inf
    for pts,ops in [(a,ops_b),(b,ops_a)]:
        if ops is None:continue
        subset=pts[((pts>=lo-.001)&(pts<=hi+.001)).all(1)]
        if not len(subset):continue
        values=distance(subset,ops)
        k=values.argmin()
        if values[k]<-.005:return 0,clean(subset[k])
        least=min(least,float(values[k]))
    if ops_a and ops_b and np.all(hi-lo>.005):
        grid=lo+(np.indices((7,7,7)).reshape(3,-1).T+.5)*(hi-lo)/7
        inside=grid[(distance(grid,ops_a)<-.002)&(distance(grid,ops_b)<-.002)]
        if len(inside):return 0,clean(inside[0])
    return max(0,least),None

def move(u,t):
    a=np.array(u['axis'],float);a/=np.linalg.norm(a)
    if u['kind']=='slider':
        delta=a*t
        return lambda pts:pts+delta,lambda pts:pts-delta
    x,y,z=a;skew=np.array([[0,-z,y],[z,0,-x],[-y,x,0]])
    angle=math.radians(t)
    rot=np.eye(3)+math.sin(angle)*skew+(1-math.cos(angle))*skew@skew
    pivot=np.array(u['pivot'])
    return lambda p:(p-pivot)@rot.T+pivot,lambda p:(p-pivot)@rot+pivot

def layout_design(u,bodies):
    # Map the model's assembly layout into a measured dependency frame, once.
    at=frame(u,bodies)
    def local(v):return [round(num(x)-offset,7) for x,offset in zip(vec(v),at)]
    part={'id':u['id']}
    if 'stock' in u:
        part.update(translation=local(u['translation']),rotation=u.get('rotation',[1,0,0,0,1,0,0,0,1]))
    else:
        require(0<len(u['ops'])<=48,'Need 1 to 48 layout primitives')
        part['ops']=[[r[0],r[1],*local(r[2:5]),*r[5:]] for r in u['ops']]
    d={'parts':[part]}
    if u['kind']!='base':
        d['reference']=next((k for k,v in bodies.items() if v['unit']==u['mate']),u['mate'])
    if u['kind'] in ('slider','revolute'):
        d.update(axis=vec(u['axis']),pivot=local(u['pivot']),travel=num(u['travel']))
    return d

def rotating_bounds(bounds, moving, pivot, angles, gap=0., min_step_deg=.125):
    """Check a rigid rotating group against static stock, in the same frame as move()."""
    from motion_trace import adaptive_sweep, planar_rotation
    fixed = set(bounds) - set(moving)
    radii = {}
    for k, v in bounds.items():
        if k in fixed:
            radii[k] = 0.
        elif len(v) == 5:
            radii[k] = math.dist(v[:2], pivot[:2])
        else:
            radii[k] = max(math.dist((x, y), pivot[:2])
                           for x in (v[0],v[3]) for y in (v[1],v[4]))
    def poses(t):
        turn = planar_rotation(t, pivot)
        return {k: np.eye(4) if k in fixed else turn for k in bounds}
    return adaptive_sweep(bounds, poses, angles, gap=gap, radii=radii,
                          pairs=itertools.product(sorted(moving), sorted(fixed)),
                          min_step_deg=min_step_deg)


def inspect(units,limit=None,*,min_step_deg=.125):
    adaptive=[]
    points={};ops={};errors=[];notes=[];prior={};by_id={}
    for u in units:
        k=u['id'];by_id[k]=u
        try:
            design=layout_design(u,prior)
            _,lnk=compile_unit(u,design,prior if u['kind']!='base' else {})
            if 'stock' in u:
                require(not u.get('ops'),'Use unmodified stock')
                pose=np.asarray(lnk['stock']['matrix']).reshape(3,4)
                p=stock_points(u)@pose[:,:3].T+pose[:,3]
                ops[k]=None
            elif 'pose' in u:
                from face_placement import points as placed_points
                ops[k]=u;p=placed_points(u)
            else:
                ops[k]=u['ops'];p=samples(ops[k])
            points[k]=p
            prior[k]=dict(unit=k,bounds=summary(p))
        except (ValueError,TypeError,KeyError,IndexError) as e:raise ValueError(k+' layout: '+str(e)) from e
    spans=bounds(np.concatenate(list(points.values())))
    extent=spans[3:]-spans[:3]
    swept=spans.copy()
    if limit is not None and np.any(extent>np.array(limit)+.01):
        # Report both endpoints. World zero need not be the bottom of the assembly.
        for k in np.flatnonzero(extent>np.array(limit)+.01):
            ends=[(float(pts[:,k].min()),float(pts[:,k].max()),name) for name,pts in points.items()]
            low,_,first=min(ends)
            _,high,last=max(ends,key=lambda row:row[1])
            errors.append(f'Overall size {"XYZ"[k]} from {first} {low:.3f} to {last} {high:.3f} = {extent[k]:.3f} mm exceeds {limit[k]} mm by {extent[k]-limit[k]:.3f} mm')
    for i,j in itertools.combinations(points,2):
        a,b=points[i],points[j]
        gap,hit=pair(a,b,ops[i],ops[j])
        if hit is not None:
            errors.append(f'{i}/{j} material overlap at XYZ {hit}')
        elif by_id[j].get('mate')==i:
            target=by_id[j].get('gap_mm',0)
            sep=np.linalg.norm((np.maximum(a.min(0),b.min(0))-np.minimum(a.max(0),b.max(0))).clip(min=0))
            if sep>target+.01:errors.append(f'{j} floats at least {sep:.3f} mm from {i}, intended {target}')
            elif gap+.01<target:errors.append(f'{j}/{i} clearance at most {gap:.3f}, requested {target}')
            elif gap>target+.01:notes.append(f'{j}/{i} contact unresolved, exact check required')
        if ops[i] is None and ops[j] is None:notes.append(f'{i}/{j} stock pair requires exact check')
    for u in units:
        if u['kind'] not in ('slider','revolute'):continue
        moving={u['id']}
        for c in units:
            if c.get('mate') in moving and c['kind']!='seat':moving.add(c['id'])
        # Only intact primitives here. A bounding box across a bore is not solid.
        if (u['kind']=='revolute' and np.allclose(u['axis'], [0,0,1])
                and 0 < u['travel'] <= 360):
            simple={}
            for name, rows in ops.items():
                if not isinstance(rows,list) or len(rows)!=1:
                    continue
                _,shape,x,y,z,a,b,c=rows[0]
                if shape=='box':
                    simple[name]=[x,y,z,x+a,y+b,z+c]
                elif shape=='cyl' and c=='Z':
                    simple[name]=[x,y,z,a/2,z+b]
            active=moving.intersection(simple)
            if active and set(simple)-active:
                grid=np.linspace(0,u['travel'],1+math.ceil(u['travel']/2))
                report=rotating_bounds(simple,active,u['pivot'],grid,
                    max(0.,u.get('gap_mm',0.)),min_step_deg)
                adaptive.append(report)
                errors.extend(str(f) for f in report['violations'])
        seen=set()
        for t in np.linspace(0,u['travel'],13)[1:]:
            forward,back=move(u,t)
            for i in sorted(moving):
                a=forward(points[i])
                if limit is not None:
                    bb=bounds(a)
                    swept[:3]=np.minimum(swept[:3],bb[:3])
                    swept[3:]=np.maximum(swept[3:],bb[3:])
                    travel_extent=swept[3:]-swept[:3]
                    for k in np.flatnonzero(travel_extent>np.maximum(np.array(limit),extent)+.01):
                        if ('axis',k) in seen:continue
                        unit='deg' if u['kind']=='revolute' else 'mm'
                        errors.append(f'Assembly swept size {"XYZ"[k]} reaches {travel_extent[k]:.3f} mm (limit {limit[k]} mm) during {u["id"]} motion at {t:g} {unit}')
                        seen.add(('axis',k))
                for j in points.keys()-moving:
                    if (i,j) in seen:continue
                    b=points[j]
                    if np.any(a.max(0)<b.min(0)) or np.any(a.min(0)>b.max(0)):continue
                    if (ops[j] and distance(a,ops[j]).min()<-.005) or (ops[i] and distance(back(b),ops[i]).min()<-.005):
                        unit='deg' if u['kind']=='revolute' else 'mm'
                        errors.append(f'{i}/{j} interference during {u["id"]} travel at {t:g} {unit}');seen.add((i,j))
    return dict(clear=not errors,errors=errors,notes=notes,adaptive=adaptive,extent=clean(extent),bounds={k:summary(p) for k,p in points.items()},scope='Sampled layout screen. Exact CAD and motion checks still required.')
