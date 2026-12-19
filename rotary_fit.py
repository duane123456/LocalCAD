"""Resolve a horizontal shaft stack from ordered functional interfaces.
All allowances are nominal CAD clearances in mm. No manufacturing fit class.
"""
from copy import deepcopy
from subsystem_cad import require,ident,num

def positive(v):
    require(num(v)>0,'Positive dimension required')
    return v

def resolve(raw,stock,radial=.6,axial=1.,preferred_height=None,upright_height=None):
    positive(radial);positive(axial)
    length,width,thick=map(positive,raw['base'])
    shaft,dia=raw['shaft'];positive(dia)
    mount,t,w,h=raw['mount']
    if upright_height is not None:h=positive(upright_height)
    for n in (t,w,h):positive(n)
    dim=stock['dimensions']
    require(dim['axis']=='X' and w<=width,'Incompatible stock axis or mount width')
    lo,tip=dim['minmax']
    journal,start,end=dim['journal']
    split=max(t,tip)+axial
    bore=max(d for d,_,_ in dim['steps'])+2*radial
    plates=[[mount,0,t,w,h,bore,True]]
    rounds=[];patterns={};seats=[]
    names={'base','stock'}
    def mark(k):
        require(ident(k).lower() not in names,'Duplicate or reserved part name '+k)
        names.add(k.lower())
    mark(mount);mark(shaft)
    x=split;coupling=None
    if raw['connection'] is not None:
        key,outer,stock_grip,grip=raw['connection'];mark(key)
        positive(stock_grip);positive(grip)
        require(num(outer)>max(dia,journal+2*radial),'Sleeve has no wall material')
        first=max(t+axial,start,end-stock_grip)
        require(all(d<=journal or b+axial<=first for d,a,b in dim['steps']),'Sleeve interferes with larger stock step')
        require(end-first>=stock_grip-1e-6,'Insufficient accessible journal length for selected engagement')
        x+=grip
        rounds.append([key,'rotating',[[first,split,outer,journal+2*radial],[split,x,outer,dia]]])
        coupling=dict(id=key,journal_start=first,journal_end=end,journal_diameter=journal,engagement_mm=end-first,shaft_engagement_mm=grip,tip_gap_mm=split-tip)
    chain=deepcopy(raw['chain'])
    require(isinstance(chain,list) and 0<len(chain)<=48 and all(isinstance(r,list) and r for r in chain),
            'Use up to 48 station and gap records')
    require(sum(r[0]!='space' for r in chain)<=12,'Select at most 12 physical stations')
    spans=[];gap=0;fixed=False
    for row in chain:
        kind=row[0]
        require(kind in ('lock','journal','space','pattern'),'Unknown connection '+str(kind))
        if kind=='space':
            _,g=row;gap+=positive(g);continue
        mark(row[1]);positive(row[2])
        if kind=='journal':
            _,k,tj,wj,hj,b,od=row;mark(b)
            if upright_height is not None:row[4]=hj=upright_height
            require(positive(wj)<=width and positive(hj)>positive(od) and wj>od and od>dia+2*radial,'Invalid insert wall, support or footprint')
        else:
            require(len(row)==(4 if kind=='lock' else 6) and positive(row[3])>dia,'Invalid locked part')
            if kind=='pattern':
                require(type(row[4])==int,'Hole count must be integer')
                patterns[row[1]]=[row[4],positive(row[5])]
        required=axial if fixed!=(kind=='journal') else 0
        spans.append((row,required,max(gap-required,0)))
        gap=0;fixed=kind=='journal'
    require(spans and any(row[0]=='journal' for row,_,_ in spans),'No stationary shaft support')
    require(gap==0,'Trailing space has no following part')
    slack=lo+length-x-axial-sum(row[2]+g for row,g,_ in spans)
    require(slack>=0,f'Stack exceeds footprint by {-slack:g} mm')
    winding=None
    if raw.get('winding'):
        from rotary_capacity import pack
        winding=pack(chain,raw['winding'],slack)
    slack=lo+length-x-axial-sum(row[2]+g for row,g,_ in spans)
    extra=sum(e for _,_,e in spans)
    factor=min(1,slack/extra) if extra else 1
    for row,required,space in spans:
        x+=required+factor*space
        kind,k,size=row[:3];to=x+size
        if kind=='journal':
            _,_,_,wid,ht,b,od=row
            plates.append([k,x,to,wid,ht,od,False])
            rounds.append([b,'fixed',[[x,to,od,dia+2*radial]]])
            seats.append([k,b])
        else:rounds.append([k,'rotating',[[x,to,row[3],dia]]])
        x=to
    rounds.append([shaft,'rotating',[[split,x+axial,dia,0]]])
    radius=max(section[2]/2 for _,_,sections in rounds for section in sections)
    low=max(radius,max(dim['size'][:2])/2,bore/2)+axial
    high=min(p[4]-p[5]/2-axial for p in plates)
    for (y,z),d in dim['holes']:
        low=max(low,d/2-z+axial)
        high=min(high,h-z-d/2-axial)
    require(low<=high,f'Cannot clear base and retain support material. Axis minimum {low:g}, maximum {high:g} mm')
    height=max(low,min(high,positive(preferred_height) if preferred_height is not None else h/2))
    from rotary_keys import engage
    result=dict(stock_sha=stock['unit']['stock_sha'],file=raw['file'],axis_height=height,base=[lo,lo+length,width,thick],
                plates=plates,rounds=rounds,patterns=patterns,winding=winding,
                holes=dim['holes'],connection=coupling,shaft=shaft,seats=seats,radial=radial,axial=axial,
                space_factor=factor,axis_bounds=[low,high])

    return engage(result,raw,dim)
