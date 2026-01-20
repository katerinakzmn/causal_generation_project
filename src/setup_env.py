# ===============================
# Core
# ===============================
import numpy as np
import pandas as pd
import os
import glob
import warnings
from pathlib import Path
from itertools import combinations
import networkx as nx

warnings.filterwarnings("ignore")

# random seed
RND = 42
np.random.seed(RND)

# ===============================
# Visualization
# ===============================
import matplotlib.pyplot as plt
import seaborn as sns

# ===============================
# ML / Stats
# ===============================
import sklearn
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import (
    LabelEncoder,
    StandardScaler,
    KBinsDiscretizer,
)
from sklearn.metrics import (
    accuracy_score,
    mean_squared_error,
    r2_score,
)
from sklearn.feature_selection import mutual_info_regression
from sklearn.neighbors import NearestNeighbors
from sklearn.cluster import KMeans

# scipy
from scipy.stats import (
    chi2_contingency,
    chi2,
    combine_pvalues,
    pearsonr,
    spearmanr,
    kendalltau,
    ks_2samp,
)

# statsmodels
import statsmodels.api as sm
from statsmodels.formula.api import ols

# ===============================
# Torch
# ===============================
import torch

# ===============================
# Optuna
# ===============================
import optuna
from optuna.samplers import TPESampler
from optuna.pruners import MedianPruner

# ===============================
# Synthetic data (SDV)
# ===============================
from sdv.single_table import CTGANSynthesizer, TVAESynthesizer
from sdv.metadata import SingleTableMetadata

# ===============================
# Bayesian Networks
# ===============================
from pgmpy.estimators import (
    HillClimbSearch,
    BIC,
    MaximumLikelihoodEstimator,
)
from pgmpy.models import (
    BayesianNetwork,
    DiscreteBayesianNetwork,
)
from pgmpy.sampling import BayesianModelSampling

# ===============================
# Causal discovery
# ===============================
from causallearn.search.ConstraintBased.PC import pc
from causallearn.search.ScoreBased.GES import ges
#from causallearn.search.FCMBased import ges
from causallearn.search.FCMBased import lingam
from lingam import DirectLiNGAM
from causallearn.graph.GraphClass import CausalGraph
from causallearn.utils.GraphUtils import GraphUtils
from causallearn.utils.cit import fisherz, chisq, gsq

# ===============================
# Public API (what notebooks see)
# ===============================
__all__ = [
    # core
    "np", "pd", "os", "glob", "Path", "combinations", "RND", "nx",
    # viz
    "plt", "sns",
    # sklearn / stats
    "sklearn", "train_test_split", "LabelEncoder", "StandardScaler",
    "KBinsDiscretizer", "accuracy_score", "mean_squared_error", "r2_score",
    "mutual_info_regression", "NearestNeighbors", "KMeans",
    # scipy
    "chi2_contingency", "chi2", "combine_pvalues",
    "pearsonr", "spearmanr", "kendalltau", "ks_2samp",
    # statsmodels
    "sm", "ols",
    # torch
    "torch",
    # optuna
    "optuna", "TPESampler", "MedianPruner",
    # synthetic
    "CTGANSynthesizer", "TVAESynthesizer", "SingleTableMetadata",
    # bayesian networks
    "HillClimbSearch", "BIC", "MaximumLikelihoodEstimator",
    "BayesianNetwork", "DiscreteBayesianNetwork", "BayesianModelSampling",
    # causal discovery
    "pc", "ges", "DirectLiNGAM",
    "CausalGraph", "GraphUtils",
    "fisherz", "chisq", "gsq",
]