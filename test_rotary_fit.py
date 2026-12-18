from copy import deepcopy
import unittest
from rotary_fit import resolve
from rotary_cad import compile_rotary

class TestFit(unittest.TestCase):
    def setUp(self):
        self.p=dict(file='test.step',base=[250,90,8],mount=['Stand',5,75,80],
            shaft=['Rod',10],connection=['Adaptor',21,8,14],
            chain=[['journal','J',8,65,80,'Insert',23],['space',20],['lock','Wheel',12,32],
                   ['space',23],['journal','K',10,65,80,'Sleeve',19]])
        self.s=dict(unit=dict(stock_sha='demo'),dimensions=dict(axis='X',minmax=[-42,19],journal=[6,2,18],
                    holes=[[[0,-14],3],[[0,14],3]],size=[36,36,61],steps=[[6,2,18],[10,0,2]]))
    def solve(self,**kw):return resolve(self.p,self.s,**kw)
    def test_plain(self):
        copy=deepcopy((self.p,self.s))
        r=self.solve()
        self.assertEqual((self.p,self.s),copy)
        self.assertIsNone(r['winding'])
        self.assertEqual(r['connection']['engagement_mm'],8)
        self.assertEqual(r['rounds'][1][2][0][3],11.2)
        self.assertEqual(r['rounds'][-1][2][0][2],10)
        self.assertEqual(r['rounds'][0][2][0],[10,20,21,7.2])
        self.assertEqual(r['rounds'][-1][2][0][1],r['plates'][-1][2]+1)
    def test_automatic_space(self):
        self.p['base'][0]=120
        r=self.solve()
        self.assertLess(r['space_factor'],1)
        self.assertAlmostEqual(r['rounds'][-1][2][0][1],r['base'][1])
    def test_cannot_fit(self):
        self.p['base'][0]=85
        with self.assertRaisesRegex(ValueError,'exceeds'):self.solve()
    def test_zero_bearing_wall(self):
        self.p['chain'][0][-1]=11
        with self.assertRaisesRegex(ValueError,'insert wall'):self.solve()
    def test_fixed_height(self):
        r=self.solve(upright_height=60,preferred_height=70)
        self.assertTrue(all(a[4]==60 for a in r['plates']))
        self.assertLess(r['axis_height'],60)
        with self.assertRaisesRegex(ValueError,'Cannot clear'):self.solve(upright_height=34)
    def test_short_stock(self):
        self.p['mount'][1]=12
        with self.assertRaisesRegex(ValueError,'Insufficient'):self.solve()
    def test_no_bridge(self):
        self.p['connection']=None
        self.assertIsNone(self.solve()['connection'])
    def test_unknown(self):
        self.p['chain'][2][0]='unverified'
        with self.assertRaisesRegex(ValueError,'Unknown'):self.solve()
    def test_evidence(self):
        self.p['chain'][2:3]=[['lock','DiskA',3,27],['lock','Axis',18,15],['lock','DiskB',3,27]]
        self.p['winding']=['DiskA','Axis','DiskB',3,6]
        r=self.solve()
        self.assertGreaterEqual(r['winding']['ideal_metres'],6)
        self.assertGreaterEqual(r['winding']['radial_reserve_mm'],3)
        self.p['chain'].insert(3,['space',1])
        with self.assertRaisesRegex(ValueError,'consecutive'):self.solve()
    def test_invalid_holes(self):
        self.p['chain'][2]=['pattern','Disk',14,35,18,12]
        with self.assertRaisesRegex(ValueError,'hole pattern'):compile_rotary(self.solve(),self.s)
    def test_bad_size(self):
        for bad in (0,-2,True,1e9,float('nan')):
            self.p['shaft'][1]=bad
            with self.assertRaises(ValueError):self.solve()
    def test_duplicate(self):
        self.p['chain'][2][1]='rod'
        with self.assertRaisesRegex(ValueError,'Duplicate'):self.solve()


class TestDrive(unittest.TestCase):
    solve=TestFit.solve
    def setUp(self):
        TestFit.setUp(self)
        self.s['dimensions']['keyseat']=dict(straight=[5,17],width=2,floor=2,split=3.5)
        self.p['drive']=dict(method='parallel_key',width=2,depth=1)
    def test_key_geometry(self):
        result=self.solve()
        self.assertEqual(result['keys'][0]['span'],[10.1,16.9])
        self.assertEqual(result['keys'][0]['bottom'],2)
        self.assertEqual(result['keys'][0]['top'],4)
        self.assertEqual([x['hub'] for x in result['keys']],['Adaptor','Adaptor','Wheel'])
        self.assertEqual(result['rounds'][0][2][0][3],6)
    def test_missing_keyseat(self):
        self.s['dimensions'].pop('keyseat')
        with self.assertRaisesRegex(ValueError,'compatible output'):self.solve()
    def test_short_keyseat(self):
        self.s['dimensions']['keyseat']['straight']=[5,9]
        with self.assertRaisesRegex(ValueError,'engagement'):self.solve()
    def test_too_deep(self):
        self.p['drive']['depth']=6
        with self.assertRaises(ValueError):self.solve()
    def test_missing_link(self):
        self.p['drive']['targets']=[]
        with self.assertRaisesRegex(ValueError,'connection'):self.solve()
    def test_no_wall(self):
        self.p['chain'][2][3]=11
        with self.assertRaisesRegex(ValueError,'outer wall'):self.solve()

    def test_reject_unverified_contact(self):
        from rotary_cad import verify_contact_scope
        with self.assertRaisesRegex(ValueError,'Unexpected initial'):
            verify_contact_scope(None,dict(touching_at_start=[['moving','stationary']]),{})
    def test_free(self):
        self.p['drive']={'method':'free'}
        self.assertNotIn('keys',self.solve())

    def test_key_insertion(self):
        result=self.solve()
        first,last,wheel=result['keys']
        self.assertLess(first['channel'][0],result['rounds'][0][2][0][0])
        self.assertGreater(last['channel'][1],result['rounds'][0][2][1][1])
        left,right,_,_=next(rs[0] for k,g,rs in result['rounds'] if k=='Wheel')
        self.assertLess(wheel['channel'][0],left)
        self.assertGreater(wheel['channel'][1],right)
