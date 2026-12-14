"""Small tests of integrity primitives; no data downloads, models, or artifacts."""
import unittest
import prepare as p
import finalize
import prepare_fast
import prepare_packed
import numpy as np
import random


class PreparationTests(unittest.TestCase):
    def test_comparison_views_preserve_equivalence(self):
        self.assertEqual(p.norm('Ａ B\n C'), p.norm('a b c'))
        self.assertEqual(p.canonical('A<br/>test &amp; MORE'), 'a test more')

    def test_group_closure_is_order_independent(self):
        roots = []
        for edges in ([('c','b'),('b','a')],[('b','a'),('c','b')]):
            g = p.Groups()
            for a,b in edges:
                g.union(a,b)
            roots.append([g.find(x) for x in ('a','b','c')])
        self.assertEqual(roots, [['a']*3]*2)

    def test_near_and_containment(self):
        a = p.shingles(' '.join('w'+str(i) for i in range(100)))
        b = p.shingles(' '.join('w'+str(i) for i in range(90)))
        unrelated = p.shingles(' '.join('other'+str(i) for i in range(100)))
        self.assertTrue(p.similar(a,b))
        self.assertFalse(p.similar(a,unrelated))
        self.assertFalse(p.similar(frozenset(),a))

    def test_language_is_heuristic_not_label(self):
        self.assertIsNone(p.language_reason('This is a movie I watched with my family yesterday.'))
        self.assertEqual(p.language_reason('Great!'), 'under_5_words')
        self.assertEqual(p.language_reason('這是一部我與家人一起觀看的電影 中文 電影 很好 喜歡'), 'non_latin_or_insufficient_english_evidence')

    def test_reviewer_purge_tie_prefers_final(self):
        rows = [{'unit':'a'},{'unit':'b'}]
        self.assertEqual(p.reviewer_role(rows,{'a':'calibration','b':'final_reviews'}),'final_reviews')
        self.assertEqual(p.reviewer_role(rows,{'a':'calibration','b':'calibration'}),'calibration')

    def test_priority_is_deterministic(self):
        self.assertEqual(sorted(['a','b','c'],key=p.priority),sorted(['c','b','a'],key=p.priority))

    def test_independent_identity_roles_do_not_follow_row_majority(self):
        reviewer='reviewer/person'
        expected=finalize.role_for(reviewer)
        products=['amazon/'+str(i) for i in range(1000)]
        kept=[x for x in products if finalize.role_for(x)==expected]
        self.assertTrue(kept)
        self.assertLess(len(kept),len(products))
        self.assertTrue(all(finalize.role_for(reviewer)==finalize.role_for(x) for x in kept))
        self.assertEqual(kept,list(reversed([x for x in reversed(products) if finalize.role_for(x)==expected])))

    def test_old_old_edges_do_not_change_new_record_protection(self):
        outcomes=[]
        for edges in ([('a','b'),('b','c'),('c','d')],[('b','c'),('c','d')]):
            g=prepare_fast.Groups()
            for a,b in edges:g.union(a,b)
            protected={g.find(x) for x in ('a','b')}
            outcomes.append({x for x in ('c','d','e') if g.find(x) in protected})
        self.assertEqual(outcomes,[{'c','d'},{'c','d'}])

    def test_packed_bounds_match_set_acceptance(self):
        rng=random.Random(42)
        cases=[(set(),set()),(set(range(100)),set(range(90))),
               (set(range(100)),set(range(89))), (set(range(47)),set(range(47))|set(range(100,200))),
               (set(range(48)),set(range(48))|set(range(100,200)))]
        for _ in range(500):
            a=set(rng.sample(range(3000),rng.randrange(1,600)))
            b=set(rng.sample(range(3000),rng.randrange(1,600)))
            cases.append((a,b))
            keep=set(rng.sample(list(a),int(len(a)*.91)))
            cases.append((a,keep|set(range(4000,4100))))
        for a,b in cases:
            aa=frozenset(x.to_bytes(8,'big') for x in a)
            bb=frozenset(x.to_bytes(8,'big') for x in b)
            self.assertEqual(prepare_packed.similar_packed(np.array(sorted(a),dtype=np.uint64),np.array(sorted(b),dtype=np.uint64)),p.similar(aa,bb))


if __name__ == '__main__':
    unittest.main()
