"""PRBench kernel router with exactly 50 PC inputs per request."""
import numpy as np
from scipy.linalg import solve
from scipy.spatial.distance import cdist


class SameInputRouter:
    """Share GS labels across similar questions; learn a regularized PB correction."""
    def __init__(self, include_last_20=True, pb_effect='varying'):
        self.include_last_20 = include_last_20
        self.pb_effect = pb_effect

    def similarity(self, left, right):
        for x in (left, right):
            if x.ndim != 2 or x.shape[1] != 50 or not np.isfinite(x).all():
                raise ValueError('Expected 50 finite PC features per row')
        settings = [(8,.07),(15,.10),(30,.15)]
        if self.include_last_20:
            settings.append((50,.18))
        result = np.zeros((len(left),len(right)))
        for d, width in settings:
            dist=cdist(left[:,:d],right[:,:d],'sqeuclidean')
            result+=np.exp(-dist/width)
        return result/len(settings)

    @staticmethod
    def ridge(kernel, targets, penalty):
        matrix=kernel.copy()
        matrix.flat[::len(matrix)+1]+=penalty
        inv_y,inv_one=solve(matrix,np.column_stack([targets,np.ones(len(targets))]),
                            assume_a='pos').T
        intercept=inv_y.sum()/inv_one.sum()
        return intercept,inv_y-intercept*inv_one

    def gold_kernel(self, semantic, centered_pb):
        if self.pb_effect=='off':
            return semantic
        pb_pair=np.outer(centered_pb,self.gs_pb_)
        if self.pb_effect=='constant':
            return semantic+5*pb_pair
        if self.pb_effect=='varying':
            return semantic+5*pb_pair*(1+semantic)
        raise ValueError('Unknown PB effect')

    def fit(self, gs_pcs, gs_gl, pb_pcs, pb_labels):
        self.pref_=pb_pcs
        self.gs_=gs_pcs
        self.pb_bias_,self.pb_coef_=self.ridge(self.similarity(pb_pcs,pb_pcs),pb_labels,2.)
        fitted_pb=self.predict_pb(gs_pcs)
        self.pb_mean_=fitted_pb.mean()
        self.gs_pb_=fitted_pb-self.pb_mean_
        targets=np.asarray(gs_gl)
        if len(targets)<=50:
            targets=.5*targets+.5*np.clip(targets,*np.quantile(targets,[.05,.95]))
        kernel=self.gold_kernel(self.similarity(gs_pcs,gs_pcs),self.gs_pb_)
        self.bias_,self.weights_=self.ridge(kernel,targets,.5)
        return self

    def predict_pb(self, pcs):
        return self.pb_bias_+self.similarity(pcs,self.pref_)@self.pb_coef_

    def predict(self, pcs):
        centered_pb=self.predict_pb(pcs)-self.pb_mean_
        kernel=self.gold_kernel(self.similarity(pcs,self.gs_),centered_pb)
        return self.bias_+kernel@self.weights_
