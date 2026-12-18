"""Numerical tests for the shared operator and label-free transport."""
import unittest
import numpy as np
from operator_model import shared_state, components, correction, control_map, transport


class OperatorTests(unittest.TestCase):
    def test_change_gene_order(self):
        rng = np.random.default_rng(27)
        y = rng.normal(size=(65,44))
        a,b,c = rng.normal(size=(3,17,44))
        target = rng.normal(size=(9,44))
        cis = np.full(9,-1)
        omega = np.linspace(0,2,44)
        q, _ = np.linalg.qr(rng.normal(size=(44,44)))
        blocks, f = components(y,omega,q)
        np.testing.assert_allclose(sum(z.T @ z for z in blocks), np.eye(44),atol=1e-12)
        np.testing.assert_allclose(f @ q, q/(1+omega**2),atol=1e-12)
        idx = rng.permutation(44)
        u,_ = shared_state(y,a,b,c,omega,q,target,cis)
        v,_ = shared_state(y[:,idx],a[:,idx],b[:,idx],c[:,idx],omega,q[idx],target[:,idx],cis)
        for k in u:
            np.testing.assert_allclose(u[k][:,idx],v[k],atol=1e-9)

    def test_mask_and_isolation(self):
        rng = np.random.default_rng(94)
        m, d = rng.normal(size=(12,15)), rng.normal(size=(12,15,6))
        cis = np.arange(4)
        truth = m[:4].copy()
        truth[cis,cis] += 1.e6
        p,w,_ = correction(m,d,truth,cis)
        np.testing.assert_array_equal(w,np.zeros_like(w))
        np.testing.assert_array_equal(p,m[4:])
        truth += 0.2
        p,w,drop = correction(m,d,truth,cis)
        self.assertGreater(drop,0)
        d[-1] += 100.
        p2,w2,_ = correction(m,d,truth,cis)
        np.testing.assert_allclose(w,w2)
        np.testing.assert_allclose(p[:-1],p2[:-1])

    def test_identity_and_cis_removal(self):
        rng = np.random.default_rng(2)
        c = rng.normal(size=(36,11))
        A,lam = control_map(c,c)
        np.testing.assert_allclose(A,np.eye(11))
        self.assertGreater(lam,0)
        target = rng.normal(size=c.shape)
        A,lam = control_map(c,target)
        np.testing.assert_allclose(c.T@(c@A-target)+lam*(A-np.eye(11)),0.,atol=1.e-11)
        cols = np.arange(11)
        rows = np.arange(36)
        cis = rows % len(cols)
        x = c.copy()
        x[rows,cis] = 10000
        fields = lambda a: dict(wb_coreg512=a,res_coreg512=a)
        B,_ = transport(fields(x),fields(c),rows,rows,cols,cols,cis)
        np.testing.assert_allclose(B,np.eye(11))
