"""Face-relative frames for prismatic parts and flat circular ends. Millimetres, degrees."""
import math
import numpy as np
from subsystem_cad import num,require

def geometry(p):
    if 'frame' in p:
        return np.array(p['frame']),np.array(p['origin'])
    from connection_solver import basis
    R=basis(p['axis']).T
    return R,R@np.array([*p.get('outline_center',p['center'][:2]),p['minmax'][0]])

def describe(p):
    R,_=geometry(p)
    return dict(zip('UVW',R.T.round(5).tolist()))

def rot(t):
    c,s=math.cos(t),math.sin(t)
    return np.array([[c,0,s],[0,1,0],[-s,0,c]])

def anchor(choice,u,p,parent):
    from connection_solver import dimension
    require(p['shape'] in ('box','round'),'Choose a flat face on a custom part')
    allowed={'parent','id','shape','connect','side','angle_deg','tilt_deg','size','profile','offset_mm','joint'}
    require(not set(choice)-allowed and choice.get('joint','rigid')=='rigid','Use a fixed solid face attachment without additional fields')
    face=choice['side']
    require(isinstance(face,str) and face in ('U+','U-','V+','V-','W+','W-'),'Select a named local face')
    i='UVW'.index(face[0]);sign=1 if face[1]=='+' else -1
    require(i==2 or p['shape']=='box','Round parents have two flat W ends')
    require(not (p.get('slope') and face=='W-'),'The trimmed base is occupied')
    raw=choice.get('offset_mm',[0,0])
    require(isinstance(raw,list) and len(raw)==2,'Give two face offsets in mm')
    a,b=map(num,raw)
    angle=math.radians(num(choice.get('angle_deg',0)))
    tilt=num(choice.get('tilt_deg',0))
    require(abs(tilt)<=75,'Tilt must be between -75 and 75 degrees')
    if choice['shape']=='box':
        require('profile' not in choice,'Box requires size only')
        w,d,h=map(dimension,choice['size'])
    else:
        require(choice['shape']=='round' and 'size' not in choice and not tilt and 1<=len(choice['profile'])<=12,'Choose a box or 1 to 12 round sections without tilt')
        sections=[(dimension(dia),dimension(length)) for dia,length in choice['profile']]
        w=d=sections[0][0];h=dimension(sum(length for _,length in sections))
    R,origin=geometry(p)
    j,k=[v for v in range(3) if v!=i]
    t=np.array([0.,0.,p['size'][2]/2])
    t[i]+=sign*p['size'][i]/2;t[j]+=a;t[k]+=b
    centre=origin+R@t
    N=R[:,i]*sign;A=R[:,j];B=np.cross(N,A)
    U=A*math.cos(angle)+B*math.sin(angle)
    F=np.column_stack((U,np.cross(N,U),N))
    theta=math.radians(tilt);slope=math.tan(theta)
    require(h>w/2*abs(slope)+.01,'Increase length or reduce tilt for a full flat end')
    # Require an interior patch on both mating faces, including at edges and around holes.
    ring=min(w,d)*.001
    footprint=np.indices((11,11)).reshape(2,-1).T/10-.5
    if choice['shape']=='round':footprint=footprint[np.linalg.norm(footprint,axis=1)<.5]
    q=t+((footprint*[(w-2*ring)/math.cos(theta),d-2*ring])@F[:,:2].T)@R
    if p['shape']=='round':
        diameter=parent['ops'][0][5] if sign<0 else [r[5] for r in parent['ops'] if r[0]!='cut'][-1]
        ok=np.linalg.norm(q[:,:2],axis=1)<diameter/2-1e-6
    else:
        ok=np.ones(len(q),bool)
        for v in (j,k):
            if v==2:ok&=(q[:,2]>q[:,0]*p.get('slope',0)+1e-6)&(q[:,2]<p['size'][2]-1e-6)
            else:ok&=abs(q[:,v])<p['size'][v]/2-1e-6
    for op in parent['ops']:
        if op[0]=='cut':
            from layout_check import distance
            # Profile ops on a posed parent use the parent's local coordinates.
            points=q if 'pose' in parent else q@R.T+origin
            ok&=distance(points,[op])>1e-6
    require(ok.sum()*2>=len(ok),f'Less than half the footprint has sampled support. Face offsets are along {"UVW"[j]},{"UVW"[k]} about centre. Parent spans {p["size"][j]:g}, {p["size"][k]:g} mm')
    if p.get('pattern_count') is not None and p.get('bore') and i==2:
        opening=(R@np.array(p['center'])-centre)@F
        clearance=math.hypot(max(0,abs(opening[0])-w/2/math.cos(theta)),max(0,abs(opening[1])-d/2))
        require(clearance>p['bore']/2,'Footprint obstructs the mounting passage')
    pad=w*abs(slope)/2+1 if tilt else 0.
    op=(['new','box',-w/2,-d/2,-pad,w,d,h+pad] if choice['shape']=='box'
        else ['new','cyl',0.,0.,0.,w,h,'Z'])
    pose=dict(frame=F.tolist(),origin=centre.tolist(),tilt=tilt)
    ops=[op]
    if choice['shape']=='round':
        z=0;ops=[]
        for dia,length in sections:
            ops.append(['join' if ops else 'new','cyl',0.,0.,z,dia,length,'Z'])
            z+=length
        w=d=max(dia for dia,length in sections)
    u.update(ops=ops,connection='face',pose=pose)
    world=F@rot(theta)
    return u,dict(axis=p['axis'],frame=world.tolist(),origin=centre.tolist(),slope=slope,
                  shape=choice['shape'],size=[w,d,h],center=[0,0,0],minmax=[0,h],bore=0)

def place(emit,name,pose,op):
    F=np.array(pose['frame']);origin=np.array(pose['origin'])
    if pose['tilt']:
        tilt=rot(math.radians(pose['tilt']))
        emit('solid.move',bodies=[name],matrix=np.column_stack((tilt,np.zeros(3))).ravel().tolist())
        span=2*sum(op[5:])
        emit('solid.box',operation='cut',targets=[name],corner=[-span,-span,-span],length=2*span,width=2*span,height=span)
    matrix=np.column_stack((F,origin))
    require(np.isfinite(matrix).all() and np.max(abs(F.T@F-np.eye(3)))<1e-9 and np.linalg.det(F)>0,'Invalid face frame')
    emit('solid.move',bodies=[name],matrix=matrix.ravel().tolist())

def points(u):
    from layout_check import samples
    pose=u['pose'];op=u['ops'][0]
    F=np.array(pose['frame']);theta=math.radians(pose['tilt'])
    R=F@rot(theta)
    if op[1]=='box':
        xyz=np.indices((9,9,9)).reshape(3,-1).T/8
        xyz[:,:2]=(xyz[:,:2]-.5)*op[5:7]
        xyz[:,2]=xyz[:,2]*(op[7]+op[4])+(1-xyz[:,2])*xyz[:,0]*math.tan(theta)
    else:
        a=np.arctan2(R[:,1],R[:,0])
        vectors=np.column_stack((np.cos(a),np.sin(a),np.zeros(3)))
        rows=[samples(u['ops'])]
        for op in u['ops']:
            edge=vectors*op[5]/2
            for z in (op[4],op[4]+op[6]):rows.extend([edge+[0,0,z],-edge+[0,0,z]])
        xyz=np.vstack(rows)
    return xyz@R.T+pose['origin']

def distances(world,u):
    from layout_check import distance
    pose=u['pose']
    p=(world-pose['origin'])@np.array(pose['frame'])
    return np.maximum(-p[:,2],distance(p@rot(math.radians(pose['tilt'])),u['ops']))

def face_menu(p,unit,units,ports):
    # Prove coverage only by a convex, uncut block along the back of a new part.
    # Four corners bound even a circular footprint. An overhang remains selectable.
    R,origin=geometry(p)
    hidden=set()
    if 'pose' in unit:
        main=next(v for v in units if v['id']==unit['mate'])
        parent=ports[unit['mate']]
        if p.get('slope'):
            hidden.add('W-')
        elif parent['shape']=='box' and len(main.get('ops',[]))==1:
            A,base=geometry(parent)
            w,d,h=parent['size']
            if p['shape']=='round':
                w0=d0=unit['ops'][0][5]
            else:w0,d0=p['size'][:2]
            corners=np.array([[i*w0/2,j*d0/2,-.001] for i in (-1,1) for j in (-1,1)])
            pts=(origin-base+corners@R.T)@A
            if (np.all(abs(pts[:,:2])<=[w/2+1e-8,d/2+1e-8]) and np.all(pts[:,2]<=h+1e-8)
                    and np.all(pts[:,2]>=pts[:,0]*parent.get('slope',0)-1e-8)):
                hidden.add('W-')
    out={}
    for i,axis in enumerate('UVW'):
        if p['shape']=='round' and i!=2:continue
        for side,sign in (('+',1),('-',-1)):
            if axis+side in hidden:continue
            n=R[:,i]*sign
            index=int(np.argmax(abs(n)))
            out[axis+side]=('XYZ'[index]+('+' if n[index]>0 else '-') if abs(n[index])>1-1e-10 else n.round(5).tolist())
    return out

def ranges(p):
    size=p['size']
    return {a+'±':{'offset_axes':''.join('UVW'[j] for j in range(3) if j!=i),
            'face_extents_mm':[[round(-v/2,4),round(v/2,4)] for j,v in enumerate(size) if j!=i]}
            for i,a in enumerate('UVW') if i==2 or p['shape']=='box'}

def proposal(raw,task):
    if 'decision' not in raw and any(key in raw for key in ('connect','blocked','inspect','reference_query')):return raw
    if raw['decision']=='need_special_joint':return None
    if raw['decision']=='blocked':return dict(blocked='No feasible face placement reported')
    part=dict(id=task['id'],parent=task['parent'],connect='face',shape=raw['shape'],side=raw['side'],
         offset_mm=[raw['offset_a_mm'],raw['offset_b_mm']],angle_deg=raw.get('angle_deg',0),tilt_deg=raw.get('tilt_deg',0))
    if part['shape']=='round':
        require(raw['width_mm']==raw['depth_mm'],'A circular footprint has equal width and depth')
        part['profile']=[[raw['width_mm'],raw['reach_mm']]]+raw.get('steps',[])
    else:
        require(not raw.get('steps'),'A box uses an empty steps list')
        part['size']=[raw['width_mm'],raw['depth_mm'],raw['reach_mm']]
    return part
