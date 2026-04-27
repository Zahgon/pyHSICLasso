#!/usr/bin/env python
# coding: utf-8

from __future__ import (absolute_import, division, print_function,
                        unicode_literals)

import warnings
from builtins import int, open, range, str

from future import standard_library

import numpy as np
import scipy.spatial.distance as distance
from scipy.cluster.hierarchy import linkage
from six import string_types

from .hsic_lasso import hsic_lasso, compute_kernel
from .input_data import input_csv_file, input_matlab_file, input_tsv_file
from .nlars import nlars
from .plot_figure import plot_dendrogram, plot_heatmap, plot_path

standard_library.install_aliases()


class HSICLasso(object):
    def __init__(self):
        self.input_file = None
        self.X_in = None
        self.Y_in = None
        self.X = None
        self.Xty = None
        self.path = None
        self.beta = None
        self.A = None
        self.A_neighbors = None
        self.A_neighbors_score = None
        self.lam = None
        self.featname = None
        self.linkage_dist = None
        self.hclust_featname = None
        self.hclust_featnameindex = None
        self.max_neighbors = 10

    def input(self, *args, **_3to2kwargs):
        pass

    def regression(self, num_feat=5, B=20, M=3, discrete_x=False, max_neighbors=10, n_jobs=-1, covars = np.array([]),covars_kernel="Gaussian"):
        pass

    def classification(self, num_feat=5, B=20, M=3, discrete_x=False, max_neighbors=10, n_jobs=-1, covars = np.array([]),covars_kernel="Gaussian"):
        pass

    def _run_hsic_lasso(self, y_kernel, num_feat, B, M, discrete_x, max_neighbors, n_jobs, covars, covars_kernel):

        pass

    # For kernel Hierarchical Clustering
    def linkage(self, method="ward"):
        if self.A is None:
            raise UnboundLocalError("Run regression/classification first")
        # selected feature name
        featname_index = []
        featname_selected = []
        for i in range(len(self.A) - 1):
            for index in self.A_neighbors[i]:
                if index not in featname_index:
                    featname_index.append(index)
                    featname_selected.append(self.featname[index])
        self.hclust_featname = featname_selected
        self.hclust_featnameindex = featname_index
        sim = np.dot(self.X[:, featname_index].transpose(),
                     self.X[:, featname_index])
        dist = 1 - sim
        dist = np.maximum(0, dist - np.diag(np.diag(dist)))
        dist_sym = (dist + dist.transpose()) / 2.0
        self.linkage_dist = linkage(distance.squareform(dist_sym), method)

        return True

    def dump(self):
        pass

        #print("===== HSICLasso : Path ======")
        # for i in range(len(self.A)):
        #    print(self.path[self.A[i], 1:])
        # return True

    def plot_heatmap(self, filepath = 'heatmap.png'):
        if self.linkage_dist is None or self.hclust_featname is None or self.hclust_featnameindex is None:
            raise UnboundLocalError("Input your data")
        plot_heatmap(self.X_in[self.hclust_featnameindex, :],
                     self.linkage_dist, self.hclust_featname,
                     filepath)
        return True

    def plot_dendrogram(self, filepath = 'dendrogram.png'):
        if self.linkage_dist is None or self.hclust_featname is None:
            raise UnboundLocalError("Input your data")
        plot_dendrogram(self.linkage_dist, self.hclust_featname, filepath)
        return True

    def plot_path(self, filepath = 'path.png'):
        if self.path is None or self.beta is None or self.A is None:
            raise UnboundLocalError("Input your data")
        plot_path(self.path, self.beta, self.A, filepath)
        return True

    def get_features(self):
        pass

    def get_features_neighbors(self, feat_index=0, num_neighbors=5):
        pass

    def get_index(self):
        pass

    def get_index_score(self):
        pass

    def get_index_neighbors(self, feat_index=0, num_neighbors=5):
        pass

    def get_index_neighbors_score(self, feat_index=0, num_neighbors=5):
        pass

    def save_HSICmatrix(self, filename='HSICmatrix.csv'):
        pass

    def save_score(self, filename='aggregated_score.csv'):
        pass

    def save_param(self, filename='param.csv'):
        # Save parameters
        pass

    # ========================================

    def _check_args(self, args):
        pass

    def _input_data_file(self, file_name, output_list):
        pass

    def _input_data_list(self, X_in, Y_in):
        pass

    def _input_data_ndarray(self, X_in, Y_in, featname = None):
        pass

    def _check_shape(self):
        pass

    def _permute_data(self, seed=None):
        pass
