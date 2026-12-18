"""Compile planar joint intent into physical features on two distinct bodies."""
from subsystem_cad import ident,num,require


def compile_joints(intent):
    parts={};stock={};links=[];pivots=[];occupied={}
    require(2<=len(intent['parts'])<=24,'Expected two to 24 bodies')
    for raw in intent['parts']:
        k=ident(raw['id'])
        require(k.lower() not in {v.lower() for v in parts},'Duplicate body '+k)
        rows=raw['boxes']
        require(1<=len(rows)<=24,'Check stock count on '+k)
        ops=[];stock[k]=[]
        for row in rows:
            x,y,z,X,Y,Z=map(num,row)
            require(x<X and y<Y and z<Z,k+' requires min and max coordinates in each axis')
            ops.append(['join' if ops else 'new','box',x,y,z,X-x,Y-y,Z-z])
            stock[k].append([x,y,z,X,Y,Z])
        parts[k]=dict(id=k,ops=ops)
        occupied[k]=[]
    require(1<=len(intent['joints'])<=48,'Check joint count')
    for row in intent['joints']:
        kind,a,b,*args=row
        require(a in parts and b in parts and a!=b,'Joint must name two distinct existing bodies')
        if kind=='slider':
            require(args in (['X'],['Y'],['Z']),'Choose a single axis for the slide')
            axis=[int(axis==args[0]) for axis in 'XYZ']
            links.append([kind,a,b,[0,0,0],axis])
            continue
        require(kind=='pin','Expected pin or slider')
        donor,x,y,d,g=args
        x,y,d,g=map(num,(x,y,d,g))
        require(donor in (a,b) and d>0 and g>0,'Specify a donor, diameter and radial clearance')
        receiver=b if donor==a else a
        def interval(k,r):
            hits=[]
            for l,v,z,h,w,Z in stock[k]:
                if min(h-x,x-l,w-y,y-v)>r:hits.append((z,Z))
                elif (max(l-x,0,x-h)**2+max(v-y,0,y-w)**2)<r*r:
                    raise ValueError(f'{k} edge breaks through joint at {(x,y)} radius {r:g}')
            require(len(hits)==1,f'{k} needs one full section at {(x,y)} radius {r:g}, found {hits}')
            for px,py,pr in occupied[k]:
                require((x-px)**2+(y-py)**2>(r+pr)**2,f'{k} pivot features conflict at {(x,y)}')
            occupied[k].append((x,y,r))
            return hits[0]
        lo,hi=interval(donor,d/2)
        L,H=interval(receiver,d/2+g)
        require(hi<L or H<lo,f'{donor} Z {lo:g}..{hi:g} overlaps or touches {receiver} Z {L:g}..{H:g}')
        start,end=(hi,H) if hi<L else (L,lo)
        parts[donor]['ops'].append(['join','cyl',x,y,start,d,end-start,'Z'])
        parts[receiver]['ops'].append(['cut','cyl',x,y,L-1,d+2*g,H-L+2,'Z'])
        axis=[0,0,1];pt=[x,y,(L+H)/2]
        links.append(['revolute',a,b,pt,axis])
        pivots.append(dict(id=b,mate=a,axis=axis,pivot=pt,gap_mm=g,donor=donor,engagement_mm=H-L,diameter_mm=d))
    return dict(parts=list(parts.values()),joints=links,pivots=pivots)
