from subsystem_cad import require,num
def aligned(a,b):
    return (a['axis']==b['axis'] and abs(a['socket']-b['socket'])<1e-5 and
            all(abs(x-y)<1e-5 for x,y in zip(a['center'][:2],b['center'][:2])))

def consumed(units):
    return {k for u in units if u.get('connection')=='insert' for k in [u.get('mate'),*u.get('needs',[])] if k}

def locate(c,u,p,ports,units,d,h,bore,xyz):
    require(c['shape']=='round' and len(c['profile'])==1 and 'socket' in p and not p.get('source'),'Select a simple free cylindrical seat')
    used=consumed(units)
    require(c['parent'] not in used,'This seat already has an insert')
    x,y=p['center'][:2];a,b=p['minmax']
    if c['insert_mode']=='ring':
        require(p.get('side_socket') and c['joint']=='rigid' and 0<bore<d and abs(d-p['socket'])<1e-6,'Inner opening must fit inside the measured seat')
        z=(a+b-h)/2
        return z,dict(socket=bore,inner_seat=True,fit=dict(bore=d,od=d,radial_gap=0,length=min(b-a,h)))
    require(c['insert_mode']=='spindle' and c['joint']=='revolute' and not bore,'Select a solid rotating member')
    other=c['through'];q=ports[other]
    require(other!=c['parent'] and other not in used and p.get('inner_seat') and q.get('inner_seat') and aligned(p,q),'Need two distinct aligned free openings')
    first,last=sorted([p['minmax'],q['minmax']])
    require(first[1]<last[0],'Overlapping seats')
    left,right=map(num,c['overhang']);g=num(c['radial_clearance']);travel=num(c['travel'])
    require(left>=0 and right>=0 and g>0 and travel>0,'Use nonnegative overhangs and positive clearance and rotation')
    z=first[0]-left
    require(abs(d+2*g-p['socket'])<1e-5 and abs(z+h-last[1]-right)<1e-5,'Profile disagrees with both seats')
    u['needs'].append(other)
    u.update(kind='revolute',gap_mm=g,axis=xyz(0,0,1),pivot=xyz(x,y,z),travel=travel)
    return z,dict(journal=[d,first[1],last[0]],fit=dict(bore=p['socket'],od=d,radial_gap=g,length=b-a),
                  auxiliary_fit=dict(parent=other,bore=q['socket'],od=d,radial_gap=g,length=q['size'][2]))

def bridge_options(parent,ports,units):
    p=ports[parent];out={}
    if not p.get('auxiliary_fit') or any(u.get('connection')=='bridge' and parent in u['needs'] for u in units):return out
    fixed={u['id']:u for u in units}
    if parent not in fixed:return out
    left=min(ports[k]['minmax'][0] for k in fixed[parent]['needs'])
    reach=p['minmax'][0]-0.2
    if left-p['minmax'][0]<=.2:return out
    for key,q in ports.items():
        if q['shape']!='stock' or 'journal' not in q or p['axis']!=q['axis'] or p['center'][:2]!=q['center'][:2]:continue
        d,a,b=q['journal']
        start=max([a]+[s['end'] for s in ports.values() if s.get('on')==key])
        if b-start<=.2 or q['minmax'][1]>=reach:continue
        out[key]=dict(source_diameter_mm=d,target_diameter_mm=p['journal'][0],
            max_source_overlap_mm=round(b-start-.2,5),
            max_target_overlap_mm=round(left-reach-.4,5),separation_mm=round(p['minmax'][0]-q['minmax'][1],5))
    return out

def bridge(c,u,ports,units,cyl):
    parent=c['parent'];key=c['source'];links=bridge_options(parent,ports,units)
    require(key in links,'Choose free facing journals')
    link=links[key];p=ports[parent];q=ports[key]
    from connection_solver import fit_clearance
    a,b,d=[num(c[t]) for t in ('left','right','diameter')]
    g=fit_clearance(link['source_diameter_mm'])
    if 'gap' in c:
        require(0<num(c['gap'])<=g,'Source gap exceeds geometric fit allowance')
        g=c['gap']
    require(0<a<=link['max_source_overlap_mm'] and 0<b<=link['max_target_overlap_mm'],'Engagement exceeds exposed journal')
    require(g>0 and g<link['separation_mm']/2,'Choose positive source clearance within gap')
    od1=link['source_diameter_mm']+2*g;od2=link['target_diameter_mm']
    require(d>max(od1,od2),'Recess breaks through outer wall')
    x,y=p['center'][:2]
    z=q['journal'][2]-a;end=p['minmax'][0]+b
    ops=[cyl('new',x,y,z,d,end-z),cyl('cut',x,y,z-1,od1,q['minmax'][1]+g-z+1),
         cyl('cut',x,y,p['minmax'][0],od2,b+1)]
    u.update(ops=ops,connection='bridge');u['needs'].append(key)
    return u,dict(axis=p['axis'],shape='round',size=[d,d,end-z],center=[x,y,z],minmax=[z,end],bore=0,
                  on=key,end=q['journal'][2],two_recesses=[od1,od2],radial_clearance=g,engagement=a,
                  target_engagement=b,drive_verified=False)
