"""Compile a local model's coaxial profile chain. Never adjust its dimensions."""
from subsystem_cad import ident,num,require
from layout_check import inspect,size_limit

def compile_chain(answer,brief,model,*,stroke,radial,stop_gap):
    from subsystems import validate_plan
    axis=answer['axis']
    require(axis in ('X','Y','Z'),'Choose X, Y or Z')
    i='XYZ'.index(axis)
    import re
    if re.search(r'(?i)\bhorizontal guide\b',brief):
        require(i!=2,'Guide must be horizontal')
    def xyz(h):
        v=[0,0,0];v[i]=num(h);return v
    require(num(stroke)>0 and num(radial)>0 and num(stop_gap)>=0,'Invalid fit targets')
    units=[];ports={};sections={};tasks=[];accepted=[]
    parts=answer['parts']
    require(isinstance(parts,list) and 2<=len(parts)<=24,'Expected 2 to 24 parts')
    for part in parts:
        k=ident(part['id']);parent=part.get('parent');kind=part['kind']
        require(k not in ports and (parent in ports if units else not parent),'Use unique IDs and earlier parents')
        start=s=num(part['start_mm']);b=num(part['bore_mm'])
        ops=[];profile=[]
        require(1<=len(part['profile'])<=47,'Expected a continuous profile')
        for diameter,length in part['profile']:
            require(num(diameter)>b>=0 and num(length)>0,'Invalid wall or length for '+k)
            ops.append(['join' if ops else 'new','cyl',*xyz(s),diameter,length,axis])
            profile.append((diameter,s,num(s+length)))
            s+=length
        if b:ops.append(['cut','cyl',*xyz(start-1),b,s-start+2,axis])
        od=max(row[0] for row in profile)
        ports[k]=dict(shape='round',axis=axis,center=xyz(start),minmax=[start,s],size=[od,od,s-start],bore=b)
        sections[k]=profile
        task=dict(id=k,parent=parent or None,function=part['function'])
        u=dict(id=k,goal=task['function'],needs=[parent] if parent else [],kind=kind,ops=ops)
        if parent:u.update(mate=parent,connection='end')
        if kind=='slider':
            require(abs(num(part['travel_mm'])-stroke)<1e-6,'Travel differs from requirement')
            fits=[r for r in sections[parent] if r[1]<=start+1e-6 and r[2]>=s+stroke-1e-6]
            require(len(fits)==1,f'{k} needs one constant guide surface from {start:g} to {s+stroke:g}')
            dia=fits[0][0]
            require(abs((b-dia)/2-radial)<1e-6,f'{k} measured radial gap {(b-dia)/2:g}')
            ports[parent]['journal']=list(fits[0]);ports[k]['engagement']=s-start
            u.update(axis=xyz(1),pivot=xyz(start),travel=stroke,gap_mm=radial,connection='sleeve',stop_gap_mm=stop_gap)
            task.update(motion=kind,travel=stroke)
        tasks.append(task);units.append(u);accepted.append(dict(choice=part,resolved=u))
    require(sum(u['kind']=='slider' for u in units)==1 and all(u['kind'] in ('base','slider','rigid') for u in units),'One slider required')
    require(not any(u.get('mate')==v['id'] for u in units for v in units if v['kind']=='slider'),'Only single-body carriages supported')
    # Exact annular intervals catch small gaps that the sampled layout screen tolerates.
    fixed=[u['id'] for u in units if u['kind']!='slider']
    for index,k in enumerate(fixed):
        for peer in fixed[:index]:
            for d,a,h in sections[k]:
                for e,c,f in sections[peer]:
                    if min(d,e)>max(ports[k]['bore'],ports[peer]['bore'])+1e-6:
                        require(min(h,f)-max(a,c)<=1e-6,f'{k} overlaps {peer}')
    for u in units[1:]:
        k,p=u['id'],u['mate']
        if u['kind']=='rigid':
            gaps=[]
            for d,a,h in sections[k]:
                for e,c,f in sections[p]:
                    dr=(max(ports[k]['bore'],ports[p]['bore'])-min(d,e))/2
                    dx=max(a,c)-min(h,f)
                    require(max(dx,dr)>=-1e-6,k+' intersects '+p)
                    if min(dx,dr)<-1e-6:gaps.append(max(dx,dr))
            require(gaps and min(gaps)<1e-6,k+' has no contacting face on '+p)
            continue
        # First material in either direction, including all other rigid components.
        left=[];right=[]
        for d,a,h in sections[k]:
            for q,rows in sections.items():
                if q==k:continue
                for e,c,f in rows:
                    if min(d,e)<=max(ports[k]['bore'],ports[q]['bore'])+1e-6:continue
                    if f<=a+1e-6:left.append(a-f)
                    elif c>=h+stroke-1e-6:right.append(c-h-stroke)
                    else:raise ValueError(f'{k} interferes with {q} during travel')
        for side,gaps in [('lower',left),('upper',right)]:
            require(gaps,f'{k} missing {side} physical stop. Required gap {stop_gap:g} mm')
            require(abs(min(gaps)-stop_gap)<1e-6,f'{k} {side} physical stop gap {min(gaps):g} mm, required {stop_gap:g} mm')
    limit=size_limit(brief)
    plan=dict(brief=brief,model=model,units=units,layout_version=2,maximum_xyz=limit,
              unverified=['Fastening, assembly sequence, loads and manufacturability unverified.'])
    validate_plan(plan)
    screen=plan['screen']=inspect(units,limit)
    require(screen['clear'],str(screen['errors']))
    return plan,dict(brief=brief,ports=ports,accepted=accepted),dict(brief=brief,tasks=tasks,unverified=plan['unverified'])
