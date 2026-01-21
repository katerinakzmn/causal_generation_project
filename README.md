Project: A Study of Causal Methods for Evaluating the Quality of Synthetic Data 

Scientific Problem: Evaluation of synthetic data's structural fidelity without a ground-truth DAG. 

Methodology:

• Exp 1: Establishes a benchmark ranking by checking CI rules from a ground-truth DAG against synthetic data.

• Exp 2: Replaces the ground-truth DAG with structure learning algorithms (PC, GES, LiNGAM) applied to a real-world test set. 

Key Result: Demonstrated that the relative ranking of generative models (BN > TVAE > CTGAN) remains identical regardless of whether a ground-truth graph is available. This proves that structure learning is a reliable proxy for causal quality assessment
