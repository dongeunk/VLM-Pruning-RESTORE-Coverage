# SPDX-License-Identifier: GPL-3.0-only
"""Synthetic-only checks for independently supplied evaluation blocks."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from scripts.aggregate import ARMS, BENCHMARKS, export, get_arrays, observations

def fixture():
    result=[]
    for b,count in zip(BENCHMARKS,(3,4,5)):
        for ordinal in range(10,10+2*count,2):
            for a in ARMS:
                if b=="POPE":
                    r=dict(n=4,score=3,tp=2,fp=1,fn=0,tn=1)
                else:
                    r=dict(n=2,score=1,tp=0,fp=0,fn=0,tn=0)
                result.append(dict(dataset=b,ordinal=ordinal,arm=a,**r))
    return result

class TestAggregate(unittest.TestCase):
    def setUp(self):
        temp=TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.path=Path(temp.name)/"blocks.csv"

    def test_dynamic_shapes_and_zero_deltas(self):
        export(self.path,fixture())
        self.assertEqual([len(a) for _,a in get_arrays(self.path,study=False)],[3,4,5])
        scores,tests=observations(self.path,study=False)
        self.assertEqual(len(scores),9)
        self.assertTrue(all(r["relative"]==100 for r in scores))
        self.assertEqual(len(tests),80)
        self.assertTrue(all(r["delta"]==r["low"]==r["high"]==0 for r in tests))
        self.assertEqual(sum(r.get("p_holm")==1 for r in tests),16)
        with self.assertRaisesRegex(ValueError,"study"):
            list(get_arrays(self.path))

    def test_bad_alignment_and_duplicates(self):
        rows=fixture()
        for variant,message in ((rows[:-1],"missing paired"),(rows+[rows[0]],"Duplicate")):
            with self.subTest(message=message):
                export(self.path,variant)
                with self.assertRaisesRegex(ValueError,message):
                    list(get_arrays(self.path,study=False))

    def test_inconsistent_image_labels_and_question_counts(self):
        for name,change,message in (("POPE",{"tp":1,"tn":2},"truth counts"),
                                    ("GQA",{"n":3},"question counts")):
            with self.subTest(benchmark=name):
                rows=fixture()
                next(r for r in rows if r["dataset"]==name).update(change)
                export(self.path,rows)
                with self.assertRaisesRegex(ValueError,message):
                    list(get_arrays(self.path,study=False))

    def test_zero_full_is_reported(self):
        rows=fixture()
        for row in rows:
            if row["dataset"]=="GQA" and row["arm"]=="M0":
                row["score"]=0
        export(self.path,rows)
        with self.assertRaisesRegex(ValueError,"zero Full score"):
            observations(self.path,study=False)

if __name__=="__main__":
    unittest.main()
