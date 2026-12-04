#!/usr/bin/env python3
"""Accounting, causality, split and resampling checks for the retail replication."""
import unittest
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).parent))
import numpy as np
import pandas as pd
from retail_replication import simulate,features,split_indices,mse_for_split,bootstrap_contrasts,protocol


class RetailProtocolTests(unittest.TestCase):
    def test_one_day_lead_once_only_and_terminal_order(self):
        # Initial 2 units. Today's order cannot fulfill today's demand of 3.
        path=simulate(np.array([[3],[1],[0]]),np.array([[5.],[0.],[4.]]),np.array([1.]),1.)
        np.testing.assert_array_equal(path['received_units'][:,0],[0,3,0])
        np.testing.assert_array_equal(path['order_units'][:,0],[3,0,2])
        np.testing.assert_array_equal(path['sold_units'][:,0],[2,1,0])
        np.testing.assert_array_equal(path['shortage_units'][:,0],[1,0,0])
        np.testing.assert_array_equal(path['ending_units'][:,0],[0,2,2])
        np.testing.assert_allclose(path['total_cost'][:,0],[1.1,.1,.2])
        self.assertEqual(path['final_pending_units'][0],2)
        self.assertEqual(path['final_units'][0],2)

    def test_integer_rounding_and_normalized_cost(self):
        path=simulate(np.array([[1]]),np.array([[2.5]]),np.array([1.3]),1.)
        self.assertEqual(path['initial_units'][0],3)
        self.assertEqual(path['order_units'][0,0],1)
        self.assertAlmostEqual(path['holding_cost'][0,0],.05*2/1.3)
        self.assertAlmostEqual(path['total_cost'][0,0],.05*2/1.3+.1)

    def test_state_and_charges_survive_fee_reweighting(self):
        sales=np.array([[4,1],[0,5],[4,0]])
        forecast=np.array([[6,3],[2,1],[2,3]],float)
        a=simulate(sales,forecast,np.array([2.,1.]),1.,fee=.1)
        b=simulate(sales,forecast,np.array([2.,1.]),1.,fee=1.)
        for key in ['order_units','received_units','sold_units','ending_units']:
            np.testing.assert_array_equal(a[key],b[key])
        np.testing.assert_allclose(b['total_cost']-a['total_cost'],.9*a['order_indicator'])

    def test_future_sales_cannot_change_current_feature(self):
        dates=pd.date_range('2009-12-01',periods=70)
        sales=np.arange(140).reshape(70,2)
        scale=np.array([2.,4.])
        original=features(sales,scale,dates,35,36)
        changed=sales.copy()
        changed[35:]+=9999
        np.testing.assert_array_equal(original,features(changed,scale,dates,35,36))
        changed[34]+=1
        self.assertFalse(np.array_equal(original,features(changed,scale,dates,35,36)))

    def test_split_labels_exclude_next_period(self):
        dates=pd.date_range('2009-12-01','2010-11-30')
        a,b=split_indices(dates,'2010-09-16','2010-09-30')
        self.assertEqual(b-a,15)
        sales=np.ones((len(dates),2),dtype=int)
        forecast=np.full_like(sales,2,dtype=float)
        self.assertEqual(mse_for_split(sales,forecast,np.ones(2),a,b),0)
        sales[b:]=100000
        self.assertEqual(mse_for_split(sales,forecast,np.ones(2),a,b),0)
        sales[b-1]=2
        self.assertGreater(mse_for_split(sales,forecast,np.ones(2),a,b),0)

    def test_shared_bootstrap_indices_and_zero_selection_difference(self):
        d=np.arange(61,dtype=float)-20
        rows,draws=bootstrap_contrasts(np.column_stack([d,np.zeros(61),-d]),samples=199)
        for block,boot in draws.items():
            np.testing.assert_array_equal(boot[:,1],0)
            np.testing.assert_allclose(boot[:,0],-boot[:,2])
        self.assertEqual(len(rows),6)
        for row in rows:
            if row['contrast']=='B':
                self.assertEqual(row['pointwise_low'],0)
                self.assertEqual(row['bonferroni_high'],0)
        _,repeat=bootstrap_contrasts(np.column_stack([d,np.zeros(61),-d]),samples=199)
        for block in draws:
            np.testing.assert_array_equal(draws[block],repeat[block])

    def test_protocol_locks_estimand_and_family(self):
        p=protocol()
        self.assertEqual(p['statistics']['bonferroni_family_size'],3)
        self.assertEqual(p['statistics']['bootstrap_samples'],19999)
        self.assertEqual(p['dates']['test'],['2010-10-01','2010-11-30'])
        self.assertFalse(p['statistics']['resimulate_after_resampling'])


if __name__=='__main__':
    unittest.main(verbosity=2)
