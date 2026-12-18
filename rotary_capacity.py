"""Optional round-line storage capacity constraint for journals with wound media."""
import math
from subsystem_cad import require,num

INSTRUCTION="""For any request to store a specified length of flexible line the following field is REQUIRED, otherwise omit it. Put it BEFORE the chain. Field winding: [leftFlangeID,coreID,rightFlangeID,lineDiameter,lineLengthMetres] specifies a functional relationship between three consecutive locking stations. DEX may increase flange ODs and core length within available space to fit the requested round line with radial margin. Do not use for other functions."""


def positive(v):
    require(num(v)>0,'Positive dimension required')
    return v

def pack(chain,relationship,slack):
    left,middle,right,d,length=relationship
    positive(d);positive(length)
    ids=[item[1] for item in chain]
    i=ids.index(middle)
    require(0<i<len(chain)-1 and ids[i-1:i+2]==[left,middle,right] and
            all(item[0]=='lock' for item in chain[i-1:i+2]),'Winding requires three consecutive plain locked parts with no spaces')
    a,core,b=chain[i-1:i+2]
    diameter=core[3]
    choices=[]
    # Integer turns on a square grid. Reserve half a pitch at each end
    # and one full pitch radially beyond the outer layer.
    for layers in range(1,129):
        column=math.pi*layers*(diameter+layers*d)
        turns=math.ceil(length*1000/column)
        width=max(core[2],(turns+1)*d)
        rim=diameter+2*(layers+1)*d
        if width<=core[2]+slack and rim<=1e5:
            choices.append((max(rim,a[3],b[3]),width,layers,rim,turns,column))
    require(choices,'Line pack exceeds available axial space')
    _,width,n,rim,turns,column=min(choices)
    core[2]=width
    a[3]=max(rim,a[3]);b[3]=max(rim,b[3])
    return dict(layers=n,turns_per_layer=turns,ideal_metres=column*turns/1000,
                radial_reserve_mm=(min(a[3],b[3])-diameter)/2-n*d,
                end_reserve_mm=(width-turns*d)/2,request=relationship)
