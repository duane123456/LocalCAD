"""Parametric rectangular plates, linear ways and analytical sweep bounds (mm)."""
import math
from pin_features import compile_joints
from subsystem_cad import require,ident,num


def radial_span(box, point, axis=2):
    """Distance range from a full axis line to an axis-aligned rectangular solid."""
    require(axis in range(3) and len(box)==6 and all(box[i]<box[i+3] for i in range(3)), 'Invalid bounds')
    near=[];far=[]
    for i in range(3):
        if i==axis:continue
        a=box[i]-point[i];b=box[i+3]-point[i]
        near.append(max(a,0,-b));far.append(max(abs(a),abs(b)))
    return math.hypot(*near),math.hypot(*far)


def swept_gap(stock, fixed, pivot, axis=2):
    """Exact gap for an uncut box swept through a full turn against a fixed box."""
    a,b=radial_span(stock,pivot,axis)
    c,d=radial_span(fixed,pivot,axis)
    axial=max(0,stock[axis]-fixed[axis+3],fixed[axis]-stock[axis+3])
    return math.hypot(axial,max(0,c-b,a-d))


def rail_gaps(plate,rails,axis,low,high):
    i='XY'.index(axis);j=1-i
    require(low<=0<=high and high>low and len(rails)==2,'Invalid travel limits')
    for rail in rails:
        require(rail[i]<=plate[i]+low+1e-6 and rail[i+3]>=plate[i+3]+high-1e-6,
                'Guide ends short of full travel')
        require(min(plate[5],rail[5])-max(plate[2],rail[2])>0,'No vertical guide engagement')
    return [plate[j]-rails[0][j+3],rails[1][j]-plate[j+3]]


def _assemble(design,face_gap=.5,minimum_gap=.2):
    require(0<num(minimum_gap)<=num(face_gap),'Invalid clearances')
    plates={};heights={};points={};ways=[];links=[]
    require(2<=len(design['plates'])<=24 and 1<=len(design['joints'])<=48,'Invalid counts')
    for name,level,h,mx,my in design['plates']:
        ident(name)
        require(name not in plates and type(level)==int and (level>0 if plates else level==0),'Unique plates, fixed first at zero')
        require(min(map(num,[h,mx,my]))>0,'Positive thickness and margins')
        plates[name]=(level,h,mx,my);points[name]=[]
        heights[level]=max(h,heights.get(level,0))
    ground=next(iter(plates));z={};top=0
    for level in sorted(heights):
        z[level]=top;top+=heights[level]+face_gap
    for row in design['joints']:
        kind,a,b,*args=row
        require(a in plates and b in plates and a!=b,'Unresolved joint')
        if kind=='pin':
            owner,x,y,diam,g=args
            for k in (a,b):points[k].append([num(x),num(y)])
            links.append(row)
        else:
            require(kind=='slider' and a==ground,'Guide must be on the fixed base')
            axis,lo,hi,g,w=args
            require(axis in ('X','Y') and num(lo)<=0<=num(hi) and hi>lo,'Invalid guide range')
            require(num(g)>=minimum_gap and num(w)>0,'Insufficient guide clearance or width')
            require(all(v['body']!=b for v in ways),'Conflicting guides')
            ways.append(dict(body=b,axis=axis,low=lo,high=hi,gap=g,width=w))
            links.append(row[:4])
    require(links[0][:2]==['pin',ground],'First joint must be a driven pin on the base')
    boxes={}
    def outline(key):
        level,h,mx,my=plates[key]
        require(points[key],key+' has no location datum')
        X,Y=zip(*points[key])
        return [min(X)-mx,min(Y)-my,z[level],max(X)+mx,max(Y)+my,z[level]+h]
    for k in plates:
        if k!=ground:boxes[k]=[outline(k)]
    rails=[]
    for guide in ways:
        k=guide['body'];box=boxes[k][0];i='XY'.index(guide['axis']);j=1-i
        g,w=guide['gap'],guide['width']
        pair=[]
        for start in (box[j]-g-w,box[j+3]+g):
            rail=box.copy()
            rail[i]+=guide['low'];rail[i+3]+=guide['high']
            rail[j]=start;rail[j+3]=start+w;rail[2]=heights[0]
            points[ground].extend([rail[:2],rail[3:5]])
            pair.append(rail)
        guide['rails']=pair;guide['plate']=box
        guide['measured_gaps']=rail_gaps(box,pair,guide['axis'],guide['low'],guide['high'])
        rails.extend(pair)
    boxes[ground]=[outline(ground),*rails]
    intent=dict(parts=[dict(id=k,boxes=boxes[k]) for k in plates],joints=links)
    plan=compile_joints(intent)
    turns=[];errors=[]
    for n in sorted({0,*design.get('full_turns',[])}):
        require(type(n)==int and 0<=n<len(links) and links[n][:2]==['pin',ground],'Full turns must be fixed pivots')
        _,_,k,owner,x,y,*_=links[n];p=[x,y,0]
        for body in boxes[k]:
            for obstacle in boxes[ground]:
                gap=swept_gap(body,obstacle,p)
                turns.append(dict(body=k,obstacle=obstacle,outer_radius=radial_span(body,p)[1],clearance=gap))
                if gap<minimum_gap-1e-7:
                    errors.append(f'{k} swept radius {radial_span(body,p)[1]:.3f} mm, obstacle begins at radius {radial_span(obstacle,p)[0]:.3f} mm. Need {minimum_gap} mm clearance to {obstacle}')
    # A fixed-axis plate sweeps an exact annulus. Only potential contacts
    # require intermediate poses to localize the fault.
    from layout_check import rotating_bounds
    reports=[]
    for n in sorted({0,*design.get('full_turns',[])}):
        _,_,k,_,x,y,*_=links[n]
        for i,box in enumerate(boxes[ground]):
            if min(box[5],boxes[k][0][5])<=max(box[2],boxes[k][0][2]):
                continue
            if swept_gap(boxes[k][0],box,[x,y,0]) >= minimum_gap:
                continue
            pair={k:boxes[k][0],ground+'#'+str(i):box}
            reports.append(rotating_bounds(pair,{k},[x,y],range(0,361,2),minimum_gap))
    plan['adaptive']=reports
    plan.update(guides=ways,sweep_bounds=turns,clearance_errors=errors,stock=boxes)
    return plan

def resolve_plates(design,face_gap=.5,minimum_gap=.2):
    """Move only explicitly free stations. Rebuild all affected spans from their joint positions."""
    from copy import deepcopy
    raw=deepcopy(design)
    plan=_assemble(raw,face_gap,minimum_gap)
    adjustable=raw.get('free_guides',[])
    ways={r['body']:r for r in plan['guides']}
    require(isinstance(adjustable,list) and len(adjustable)==len(set(adjustable)) and
            all(k in ways for k in adjustable),'Select existing independent guides')
    changes=[]
    turns={0,*raw.get('full_turns',[])}
    for k in adjustable:
        g=next(v for v in plan['guides'] if v['body']==k)
        i='XY'.index(g['axis'])
        box=g['rails'][0]
        low,high=box[i],box[i+3]
        offsets=[]
        for n in sorted(turns):
            _,ground,rotor,_,x,y,*_=raw['joints'][n]
            require(k!=rotor,'A guided body cannot be the fixed pivot rotor')
            c=[x,y][i]
            stock=plan['stock'][rotor][0]
            if stock[5]+minimum_gap<=box[2] or stock[2]>=box[5]+minimum_gap:continue
            if all(swept_gap(stock,r,[x,y,0])>=minimum_gap-1e-7 for r in g['rails']):continue
            radius=radial_span(stock,[x,y,0])[1]+minimum_gap
            if high<=c-radius or low>=c+radius:continue
            require(abs((high+low)/2-c)>1e-7,'Ambiguous guide side. Specify a starting side.')
            offsets.append(c+radius-low if high+low>2*c else c-radius-high)
        if offsets:
            require(min(offsets)*max(offsets)>0,'Conflicting clearance directions')
            shift=max(offsets,key=abs)
            shift=math.copysign(math.ceil(abs(shift)*100)/100,shift)
            affected=[]
            for idx,row in enumerate(raw['joints']):
                if row[0]=='pin' and k in row[1:3]:
                    require(row[1]!=ground and row[2]!=ground,'Guide position locked by a fixed pivot')
                    before=row[4+i]
                    row[4+i]+=shift
                    affected.append(dict(joint=idx,bodies=row[1:3],before=before,after=row[4+i]))
            changes.append(dict(body=k,axis=g['axis'],shift_mm=shift,relocated_pins=affected))
            plan=_assemble(raw,face_gap,minimum_gap)
    plan.update(adjustments=changes,resolved_design=raw)
    return plan
