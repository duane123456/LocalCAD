"""Generic orthogonal and coaxial mates. Dimensions mm, computational clearances only."""
from pathlib import Path
import numpy as np
import subprocess as sp, math, json
from engine import read
from layout_check import stock_points,inspect
from subsystem_cad import ident,require,num

AXES='XYZ'

def dimension(value):
    v=num(value)
    require(.01<=v<=100000,'Positive length in mm required')
    return v

def datum(stock,stamp):
    raise ValueError('Stock catalogue is outside this standalone edition')

def basis(axis):
    i=AXES.index(axis)
    return np.eye(3)[[(i+1)%3,(i+2)%3,i]]

def fit_clearance(d,requested=None):
    # A geometric design allowance, not an ISO fit or manufacturing recommendation.
    if requested is not None:return dimension(requested)
    return round(max(.1,min(.35,d*.01)),4)

def resolve(choice,units,ports,stock):
    name=ident(choice['id'])
    require(name.lower() not in [s.lower() for s in ports],'Use a new part ID')
    shape=choice['shape']
    u=dict(id=name,goal=name,kind='base',needs=[])
    attachment=choice.get('connect')
    if not units:
        require(not choice.get('parent') and attachment in (None,'root'),'Root has no parent')
        axis=choice.get('axis','Z')
        require(axis in tuple(AXES),'Choose X, Y or Z')
        x=y=z=0.
    else:
        parent=choice['parent']
        require(parent in ports,'Use a listed parent ID')
        p=ports[parent]
        u.update(mate=parent,kind='rigid',needs=[parent])
        axis=p['axis']
        x,y,z=p['center']
    if attachment=='face' and units:
        from face_placement import anchor
        return anchor(choice,u,p,next(old for old in units if old['id']==parent))
    require(not set(choice).intersection({'offset_mm','side','angle_deg','tilt_deg'}),'Use connect=face to set offsets or angles')
    require(not units or 'frame' not in p,'Use face to attach to a reoriented part')
    B=basis(axis)
    def xyz(x,y,z):return np.round(np.array([x,y,z])@B,7).tolist()
    def box(a,b,c,l,w,h):return ['new','box',*xyz(a,b,c),*xyz(l,w,h)]
    def cyl(op,a,b,c,d,h):return [op,'cyl',*xyz(a,b,c),d,h,axis]
    if attachment=='bridge' and units:
        from coaxial import bridge
        return bridge(choice,u,ports,units,cyl)
    if shape=='stock':
        require(not units,'Use imported stock as assembly datum')
        filename=choice['file'];require(filename in stock,'Choose listed file')
        record=stock[filename];src=record['datum']
        rot=B.T@np.diag([1,src['sign'],src['sign']])@basis(src['axis'])
        tr=-rot@np.array(src['face'])
        u.update(stock=filename,stock_sha=record['hash'],rotation=rot.ravel().tolist(),translation=tr.tolist())
        local=(stock_points(u)@rot.T+tr)@B.T
        holes=[[(np.array(pt)@rot.T@B.T)[:2].tolist(),d] for pt,d in src['holes']]
        return u,dict(axis=axis,center=[0,0,0],shape=shape,holes=holes,journal=src['journal'],steps=src['steps'],
                      size=np.ptp(local,axis=0).tolist(),minmax=[float(local[:,2].min()),float(local[:,2].max())])
    require(shape in ('box','round'),'Choose box or round')
    if shape=='box':
        l,w,h=map(dimension,choice['size'])
    else:
        segments=choice['profile']
        require(1<=len(segments)<=12,'Specify 1 to 12 outside [diameter,length] sections')
        profile=[(dimension(d),dimension(t)) for d,t in segments]
        l=w=max(d for d,t in profile);h=sum(t for d,t in profile)
    bore=num(choice.get('bore',choice.get('minimum_bore',0)))
    require(bore>=0,'Bore cannot be negative')
    holes=[];journal=None;extra={}
    offset=[0.,0.]
    if not units:
        pass
    elif attachment=='mount':
        require(p['shape']=='stock','Mount on the catalog part datum')
        require(not any(a.get('mate')==parent and a.get('connection')=='mount' for a in units),'Mounting face already occupied')
        if 'journal' in p:
            _,begin,end=p['journal']
            cap=(begin+end)/2
            require(h<=cap,'Thickness consumes most of journal. Keep mounting thickness at or below '+str(round(cap,3))+' mm for usable engagement')
        projections=[d for d,a,b in p['steps'] if a<h+.001 and b>0]
        if projections:
            d=max(projections);bore=max(bore,d+2*fit_clearance(d))
        if 'edge_datum' in choice:
            edge=choice['edge_datum'];face=edge['face']
            require(shape=='box' and face in ('U+','U-','V+','V-'),'Choose a transverse box edge')
            distance=dimension(edge['distance_mm']);k='UV'.index(face[0]);sign=1 if face[1]=='+' else -1
            # Keep the bore and pattern in datum coordinates. Only the outline moves.
            keep=[(0.,bore/2)]
            if choice.get('match_holes',True):
                keep.extend((uv[k],d/2+fit_clearance(d)) for uv,d in p['holes'])
            require(distance>max(sign*c+r for c,r in keep),'Specified edge crosses the bore or hole pattern')
            opposite=max(r-sign*c for c,r in keep)+1.
            span=[l,w]
            if edge.get('locked_span'):
                require(distance+opposite<=span[k],f'Offset too large for fixed span. Choose axis_height_mm at most {span[k]-opposite:.2f}')
            span[k]=dimension(max(span[k],distance+opposite))
            l,w=span;offset[k]=sign*(distance-span[k]/2)
            extra.update(outline_center=[x+offset[0],y+offset[1]],edge_datum=edge)
        if choice.get('match_holes',True):
            for (du,dv),d in p['holes']:
                dia=d+2*fit_clearance(d)
                margin=min(l/2-abs(du-offset[0]),w/2-abs(dv-offset[1])) if shape=='box' else min(s[0] for s in profile)/2-math.hypot(du,dv)
                require(margin>dia/2 and math.hypot(du,dv)>(bore+dia)/2,'Parent mounting pattern breaks through the edge. Increase face size or reduce bore.')
                holes.append(([du,dv],dia))
        extra.update(pattern_count=len(holes),center_opening=bore)
    elif attachment=='receiver':
        require(p['shape']!='stock','Select a structural member for the receiver')
        require(bore>0 and h>.3,'Receiver requires a positive bore and a usable depth')
        z=p['minmax'][1]
        extra['socket']=bore
        if p.get('on'):
            source=p['on']
            if 'journal' in ports[source]:
                d,start,stop=ports[source]['journal']
                if z<stop:
                    # Budget two radial fits around a wall. This is a CAD
                    # allowance only. Strength and process tolerances are unknown.
                    wall=dimension(choice.get('min_wall',max(1.,d*.1)))
                    extra['requested_min_bore']=bore
                    for _ in range(8):
                        clearance=fit_clearance(bore)
                        bore=round(max(bore,d+2*(wall+clearance+max(.1,clearance))),5)
                    extra.update(socket=bore,min_wall=wall)
                    extra['source']=source
    elif attachment=='insert' and choice.get('insert_mode'):
        from coaxial import locate
        z,extra=locate(choice,u,p,ports,units,l,h,bore,xyz)
    elif attachment=='insert':
        require('socket' in p and shape=='round','Insert a round profile into a declared receiver')
        relation=choice['joint']
        require(relation in ('revolute','slider','rigid'),'Select a joint')
        g=0 if relation=='rigid' else fit_clearance(p['socket'],choice.get('radial_clearance'))
        od=round(p['socket']-2*g,6)
        require(od>0,'Opening too small')
        travel=dimension(choice['travel']) if g else 0
        require(not (relation=='slider' and (p.get('source') or 'on' in ports[u['mate']])), 'Sliding insertion needs a clear rear face')
        z=p['minmax'][0]+max(.2,g)
        neck=p['size'][2]+(travel if relation=='slider' else 0)
        profile.insert(0,(od,neck))
        h+=neck;l=w=max(l,od)
        if p.get('source'):
            source=p['source']
            require(choice.get('over')==source,'Declare over='+source+' to clear coaxial projection')
            d,begin,stop=ports[source]['journal']
            bore=max(bore,d+2*max(.1,g))
            require(min(z+h,stop)>max(begin,z),'Insufficient engagement on shared axis')
            u['needs'].append(source)
            extra.update(on=source,end=z+h,radial_clearance=g,engagement=min(z+h,stop)-max(z,begin))
        extra['fit']={'bore':p['socket'],'od':od,'radial_gap':g,'length':p['size'][2]-max(.2,g)}
        require(extra['fit']['length']>0,'Socket too short')
        if g:
            u.update(kind=relation,gap_mm=g,axis=xyz(0,0,1),pivot=xyz(x,y,z),travel=travel)
            if relation=='slider':u['axis']=xyz(0,0,-1)
    elif attachment=='sleeve':
        require('journal' in p,'A sleeve needs an exposed journal')
        d,begin,end=p['journal']
        relation=choice['joint']
        require(relation in ('rigid','revolute','slider'),'Use rigid, slider or revolute')
        g=0 if relation=='rigid' else fit_clearance(d,choice.get('radial_clearance'))
        bore=d+2*g
        # Use the next free interval along this port, clearing earlier occupants.
        slots=[a['end'] for a in ports.values() if a.get('on')==parent]
        start=max([begin,*slots])+max(.2,g)
        require(start<end-.05,'No available journal length')
        if choice.get('center_interval'):
            require(not slots and p.get('auxiliary_fit') and relation=='rigid' and h<end-begin,'Choose a shorter sleeve within a free journal interval')
            start=(begin+end-h)/2
            extra['centered_on']=parent
        z=start
        extra.update(on=parent,end=z+h,engagement=min(h,end-start),radial_clearance=g)
        if relation!='rigid':
            travel=dimension(choice['travel'])
            if relation=='slider':require(z+travel<end,'Travel loses journal engagement')
            u.update(kind=relation,gap_mm=g,axis=xyz(0,0,1),pivot=xyz(x,y,z),travel=travel)
    elif attachment=='end':
        require(p['shape']!='stock','Select mount or sleeve for a catalog datum')
        z=p['minmax'][1]
        if p.get('on'):
            root=ports[p['on']]
            d,_,end=root['journal']
            if end>z:
                bore=max(bore,d+2*p.get('radial_clearance',0))
                extra.update(on=p['on'],end=z+h,radial_clearance=p.get('radial_clearance',0))
    elif attachment in ('top','bottom'):
        require(p['shape']!='stock','Select mount or sleeve for imported stock')
        pl,pw,ph=p['size']
        z=p['minmax'][1] if attachment=='top' else p['minmax'][0]-h
        if choice.get('annular_end'):
            require(p.get('centered_on') and shape=='round','Choose an annular end face')
            source=p['centered_on'];_,a,b=ports[source]['journal']
            require(z>a and z+h<b,'End feature crosses a supporting seat')
            bore=p['bore']
            extra.update(annular_contact=parent)
        # A free planar attachment may slide on the face. Reserve a through
        # corridor for any exposed journal instead of centring across it.
        ox,oy=p.get('outline_center',(x,y))
        edge=choice.get('edge','center')
        if p.get('pattern_count') is not None and edge=='center' and bore<p.get('bore',0) :
            lanes=['U-','U+','V-','V+']
            for lane in lanes:
                dx=ox-x+((pl-l)/2*(1 if lane=='U+' else -1) if lane[0]=='U' else 0)
                dy=oy-y+((pw-w)/2*(1 if lane=='V+' else -1) if lane[0]=='V' else 0)
                if max(abs(dx)-l/2,abs(dy)-w/2)<=p['bore']/2:continue
                if all(max(abs(x+dx-a['center'][0])-(a['size'][0]+l)/2,abs(y+dy-a['center'][1])-(a['size'][1]+w)/2)>.1
                       for a in ports.values() if a.get('lane_parent')==parent and a.get('lane_face',attachment)==attachment):
                    edge=lane;break
            require(edge!='center','No free area beside central passage')
        extra.update(lane_parent=parent,lane_face=attachment,edge=edge)
        require(edge in ('center','U+','U-','V+','V-'),'Unknown edge')
        if edge!='center':
            x,y=ox,oy
            sign=1 if edge.endswith('+') else -1
            if edge.startswith('U'):x+=sign*(pl-l)/2
            else:y+=sign*(pw-w)/2
        if p.get('pattern_count') is not None and p.get('bore',0)>0:
            centered=abs(x-p['center'][0])<1e-7 and abs(y-p['center'][1])<1e-7
            if not (centered and bore>=p['bore']):
                dx=max(0,abs(x-p['center'][0])-l/2)
                dy=max(0,abs(y-p['center'][1])-w/2)
                require(math.hypot(dx,dy)>p['bore']/2,f'Selected footprint obstructs opening diameter {p["bore"]} mm')
    elif attachment in ('U+','U-','V+','V-'):
        require(p['shape']=='box','Side attachment requires a box')
        x,y=p.get('outline_center',(x,y))
        pl,pw,ph=p['size'];sgn=1 if attachment.endswith('+') else -1
        if attachment[0]=='U':x+=sgn*(pl+l)/2
        else:y+=sgn*(pw+w)/2
        extension=h/2
        if 'rear_extension_mm' in choice:
            extension=dimension(choice['rear_extension_mm'])
            require(ph/2<=extension<=h-ph/2,'Contact footprint must fit the axial span')
        z=sum(p['minmax'])/2-extension
        if 'station_mm' in choice:
            require(shape=='box','Station requires a prismatic footprint')
            station=dimension(choice['station_mm'])
            require(h/2<=station<=ph-h/2,'Plate thickness exceeds usable station range')
            z=p['minmax'][0]+station-h/2
            for source in ports.values():
                if source['shape']!='stock':continue
                nearest=math.hypot(max(0,abs(x)-l/2),max(0,abs(y)-w/2))
                dims=[dia for dia,start,stop in source.get('steps',[]) if start<z+h and stop>z and nearest<dia/2+fit_clearance(dia)]
                if dims:
                    required=max(dims)+2*fit_clearance(max(dims))
                    require(bore>=required,'Station crosses catalogue projection requiring a bore of at least '+str(required))
            if bore:
                # Every imported datum journal runs through local U=V=0.
                require(abs(x)+bore/2<l/2 and abs(y)+bore/2<w/2,'Coaxial bore would cross an outside edge')
                offset=[x,y];extra['outline_center']=[x,y]
                x=y=0.
            if choice.get('declare_socket'):
                require(bore>0,'Socket requires an opening')
                extra.update(socket=bore,side_socket=True)
    else:raise ValueError('Use a valid attachment from the parent')
    require(bore<(min(l,w) if shape=='box' else min(d for d,t in profile)),'Outside size must exceed calculated opening '+str(round(bore,3)))
    if shape=='box':ops=[box(x+offset[0]-l/2,y+offset[1]-w/2,z,l,w,h)]
    else:
        cursor=z;ops=[]
        for d,t in profile:
            ops.append(cyl('join' if ops else 'new',x,y,cursor,d,t));cursor+=t
        if not bore and 'journal' not in extra:journal=[profile[-1][0],z+h-profile[-1][1],z+h]
    if bore:ops.append(cyl('cut',x,y,z-1,bore,h+2))
    for (du,dv),dia in holes:ops.append(cyl('cut',x+du,y+dv,z-1,dia,h+2))
    u.update(ops=ops,connection=attachment)
    if attachment=='mount':extra.update(on=parent,end=z+h)
    port=dict(axis=axis,center=[x,y,z],size=[l,w,h],minmax=[z,z+h],shape=shape,bore=bore,**extra)
    if journal:port['journal']=journal
    return u,port
