import unittest
import numpy as np
from motion_trace import check_cycle


class TraceTests(unittest.TestCase):
    def setUp(self):
        self.samples = []
        for deg in range(0, 361, 30):
            c, s = np.cos(np.deg2rad(deg)), np.sin(np.deg2rad(deg))
            drive, out, link = np.eye(4), np.eye(4), np.eye(4)
            drive[:2,:2] = [[c,-s],[s,c]]
            # A dimensionless synthetic linkage. Ground pin at origin.
            x = c + np.sqrt(9-s*s)
            out[0,3] = x-4
            link[:2,:2] = [[(x-c)/3,s/3],[-s/3,(x-c)/3]]
            link[:2,3] = [c,s]-link[:2,0]
            self.samples.append(dict(angle=deg,transforms=dict(
                ground=np.eye(4), rotor=drive, link=link, follower=out)))

    def verify(self, stroke=2):
        return check_cycle(self.samples,"ground","rotor","follower",[1,0,0],
            [("ground","rotor",[0,0,0]),("rotor","link",[1,0,0]),
             ("link","follower",[4,0,0])],stroke)

    def test_closed(self):
        self.assertAlmostEqual(self.verify(),2)

    def test_missing_frame_range(self):
        self.samples.pop()
        with self.assertRaisesRegex(ValueError,"Incomplete"):
            self.verify()

    def test_wrong_stroke(self):
        with self.assertRaisesRegex(ValueError,"stroke"):
            self.verify(1)

    def test_disconnected_output(self):
        self.samples[2]["transforms"]["follower"][0,3] += .1
        with self.assertRaisesRegex(ValueError,"Joint opens"):
            self.verify()

    def test_inclined_output(self):
        self.samples[2]["transforms"]["follower"][2,3] = .1
        with self.assertRaisesRegex(ValueError,"guide"):
            self.verify()
