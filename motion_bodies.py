"""Track bodies by stable instance path. Parent occurrence motion alone is insufficient."""
import math
I=tuple(tuple(float(i==j) for j in range(4)) for i in range(4))
def world(state):
    links={o['id']:(c,o) for c in state['components'] for o in c['occurrences']}
    root=next(c for c in state['components'] if c['id']==0)
    rows={}
    def visit(c,path,pose,parents):
        if c['id'] in parents:raise ValueError('Cycle')
        for name in c.get('bodies',[]):
            key=(path,name)
            if key in rows:raise ValueError('Ambiguous instance path')
            rows[key]=pose
        for n in c['children']:
            child,o=links[n]
            local=list(zip(*o.get('transform',I)))
            actual=tuple(tuple(sum(pose[a][k]*local[k][b] for k in range(4)) for b in range(4)) for a in range(4))
            if not all(math.isfinite(x) for row in actual for x in row):raise ValueError('Invalid pose')
            visit(child,path+(n,),actual,parents|{c['id']})
    visit(root,(),I,set())
    return rows
def movement(before,after,ends=None):
    try:
        a,b=world(before),world(after)
        if a.keys()!=b.keys():return set()
        return {k for k in a if (not ends or set(k[0]).intersection(ends)) and
                any(abs(x-y)>1e-7 for r,s in zip(a[k],b[k]) for x,y in zip(r,s))}
    except (IndexError,KeyError,TypeError,StopIteration,ValueError):return set()
