import unittest
from planar_fit import swept_gap,radial_span,rail_gaps,resolve_plates


class TestPlanar(unittest.TestCase):
    def test_annular_gap(self):
        rotor=[3,0,0,4,3,2]
        self.assertEqual(radial_span(rotor,[0,0,0]),(3,5))
        self.assertEqual(swept_gap(rotor,[4.9,0,1,7,1,3],[0,0,0]),0)
        self.assertEqual(swept_gap(rotor,[4.9,0,3,7,1,4],[0,0,0]),1)
        self.assertGreater(swept_gap(rotor,[-1,-1,1,1,1,3],[0,0,0]),1.5)
        self.assertEqual(radial_span([1,3,0,2,4,3],[0,0,0],0),(3,5))

    def test_rail_engagement(self):
        plate=[0,0,5,6,8,9]
        rails=[[-5,-4,4,10,-1,8],[-5,10,4,10,12,8]]
        self.assertEqual(rail_gaps(plate,rails,'X',-5,4),[1,2])
        with self.assertRaises(ValueError):rail_gaps(plate,rails,'X',-6,4)
        rails[0][5]=5
        with self.assertRaises(ValueError):rail_gaps(plate,rails,'X',-5,4)

    def layout(self,axis,side):
        def xy(val):return [val*side,0] if axis=='X' else [0,val*side]
        return dict(plates=[['body',0,3,4,4],['input',1,4,4,4],['link',2,2,3,3],['slide',1,4,5,5]],
            joints=[['pin','body','input','input',0,0,3,.25],
                ['pin','input','link','link',10,0,3,.25],
                ['pin','link','slide','slide',*xy(35),3,.25],
                ['slider','body','slide',axis,*sorted([0,-20*side]),.3,2]])
    def test_locked_and_free(self):
        for axis in ('X','Y'):
            for side in (-1,1):
                d=self.layout(axis,side)
                self.assertTrue(resolve_plates(d)['clearance_errors'])
                got=resolve_plates(dict(d,free_guides=['slide']))
                self.assertFalse(got['clearance_errors'])
                self.assertGreater(got['adjustments'][0]['shift_mm']*side,0)
                self.assertTrue(resolve_plates(d)['clearance_errors'])
                for gap in got['guides'][0]['measured_gaps']:self.assertAlmostEqual(gap,.3)
    def test_reject_bad_limits(self):
        for col,val in [(4,1),(5,-3),(6,.01),(7,0)]:
            d=self.layout('X',1)
            d['joints'][-1][col]=val
            with self.assertRaises(ValueError):resolve_plates(d)

    def test_already_clear_lateral_offset(self):
        d=self.layout('X',1)
        d['joints'][2][5]=40
        got=resolve_plates(dict(d,free_guides=['slide']))
        self.assertFalse(got['clearance_errors'])
        self.assertFalse(got['adjustments'])

    def test_four_failures_request_feedback(self):
        from planar_tool import check_candidate
        from pathlib import Path
        import tempfile,json
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder)
            for i in range(4):(root/'planar-candidates'/str(i)).mkdir(parents=True)
            self.assertTrue(json.loads(check_candidate(root,{}))['paused'])
