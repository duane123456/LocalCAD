import math
import unittest
from copy import deepcopy

from adapter_fit import padded_targets
from rotary_evidence import filtered_candidate, paired, verify_poses


class EvidenceTest(unittest.TestCase):
    def test_unequal_sequence_lengths(self):
        batch = [("a",[10,11],[12,13]), ("b",[20,21,22,23],[24,25,26])]
        inputs, labels, keep = padded_targets(batch)
        self.assertEqual(keep,5)
        self.assertEqual(inputs,[[10,11,12,0,0,0],[20,21,22,23,24,25]])
        self.assertEqual(labels,[[12,13,-100,-100,-100],[-100,-100,24,25,26]])

    def test_matching_by_id(self):
        self.assertEqual(paired({"a":False,"b":True},{"b":True,"a":True}), {"gain":1,"both":1})
        with self.assertRaises(ValueError):
            paired({"a":True},{"b":True})
        with self.assertRaises(ValueError):
            paired({"a":None},{"a":False})

    def test_filter_is_conservative(self):
        a,b=["lock","A",4,15],["pattern","B",7,24,6,3]
        p={"chain":[a,["space",6],["lock","C",3,12],b]}
        inventory=[["lock",4,15],["pattern",7,24,6,3]]
        self.assertEqual(filtered_candidate(p,inventory)["chain"],[a,["space",6],b])
        self.assertEqual(len(p["chain"]),4)
        self.assertIsNone(filtered_candidate(p,inventory[::-1]))
        self.assertIsNone(filtered_candidate(p,inventory*2))
        self.assertIsNone(filtered_candidate({"chain":[a,a,b]},inventory))
        self.assertIsNone(filtered_candidate({"chain":[a,b]},inventory))
        self.assertIsNone(filtered_candidate(p,[["lock",5,15]]))

    def test_direct_drive_and_mutations(self):
        design=dict(axis_height=12,plates=[],rounds=[["Hub","rotating",[]]],keys=[])
        poses=[]
        for angle in range(0,361,6):
            a=math.radians(angle)
            s,c=math.sin(a),math.cos(a)
            moving=[[1,0,0,0],[0,c,-s,12*s],[0,s,c,12-12*c],[0,0,0,1]]
            fixed=[[int(i==j) for i in range(4)] for j in range(4)]
            poses.append(dict(angle=angle,transforms=dict(Base=fixed,Housing=fixed,Output=moving,Hub=moving)))
        verify_poses(design,poses)
        for name in ["Hub","Base","Output"]:
            copy=deepcopy(poses)
            m=copy[13]["transforms"]
            if name=="Hub":
                m[name]=m["Base"]
            else:
                m[name][0][3]+=0.1
            with self.assertRaises(ValueError):
                verify_poses(design,copy)
        poses[13]["angle"]=1
        with self.assertRaises(ValueError):
            verify_poses(design,poses)
