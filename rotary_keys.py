"""Nominal keyed interfaces. These features provide geometric engagement only."""
from subsystem_cad import require,num
import math

def engage(result,raw,dim):
    spec=raw.get('drive')
    if not spec or spec.get('method')=='free':return result
    require(spec['method']=='parallel_key','Unsupported drive interface')
    port=dim.get('keyseat')
    c=result['connection']
    require(port and c,'Positive drive requires a compatible output and a bridge')
    members={k:segments for k,g,segments in result['rounds'] if g=='rotating'}
    ids=[k for k,_,_ in result['rounds']]+[p[0] for p in result['plates']]
    shaft=result['shaft'];coupler=c['id']
    targets=spec.get('targets',[k for k in members if k not in (shaft,coupler)])
    require(isinstance(targets,list) and targets and len(targets)==len(set(targets)) and
            set(targets)==set(members)-{shaft,coupler},'Each driven annulus needs a connection. List all and only lock/pattern IDs in targets')
    keys=[]
    def key(src,hub,a,b,width,floor,top,outer):
        name='DriveKey'+str(len(keys)+1)
        require(name.lower() not in [k.lower() for k in ids],'Key ID conflict')
        require(b-a>width/2 and width>0 and 0<floor<top,'Insufficient key engagement or invalid dimensions at '+hub)
        require(math.hypot(top,width/2)<outer/2,'Key escapes outer wall at '+hub)
        keys.append(dict(id=name,src=src,hub=hub,span=[a,b],width=width,bottom=floor,top=top))
    first,last=members[coupler]
    first[3]=dia=dim['journal'][0]
    a,b=port['straight']
    key(None,coupler,max(a,first[0])+.1,min(b,first[1])-.1,port['width'],port['floor'],dia-port['floor'],first[2])
    width=num(spec['width']);depth=num(spec['depth'])
    for hub in [coupler,*targets]:
        l,r,outer,inner=members[hub][-1]
        require(depth>0 and width>0 and math.hypot(inner/2-depth,width/2)<inner/2,'Custom key must seat inside shaft')
        key(shaft,hub,l+.25,r-.25,width,inner/2-depth,inner/2+depth,outer)
    # A hub must be able to slide over a seated key. A stepped bridge
    # is assembled from opposite ends. A single-bore hub is broached through.
    for k in keys:
        segments=members[k['hub']]
        if len(segments)==1:k['channel']=[segments[0][0]-.1,segments[0][1]+.1]
        elif k['src'] is None:k['channel']=[segments[0][0]-.1,k['span'][1]]
        else:k['channel']=[k['span'][0],segments[-1][1]+.1]
    require(len(members)+len(keys)<=16,'Too many keyed members for one group')
    result.update(keys=keys,output_port=port)
    return result

def box(k,z,op='new',side=None):
    a,b=k['channel'] if side=='hub' else k['span'];w=k['width']
    lo=k['bottom'] if side!='hub' else 0.
    hi=k['top'] if side!='src' else k['top']+.1
    return [op,'box',a,-w/2,z+lo,b-a,w,hi-lo]

def key_operations(design,name,z):
    for k in design.get('keys',[]):
        if name==k['hub']:yield box(k,z,'cut','hub')
        if name==k['src']:yield box(k,z,'cut','src')
