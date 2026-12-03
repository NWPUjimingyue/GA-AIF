"""GA-AIF method and comparators.

assessor   hierarchical generative model, belief update (Lemma 1) and expected free energy probing
vaegan     AC-VAEGAN that learns the passive likelihood from scarce records
attacker   generative masquerade attacker on a differentiable surrogate loop
theory     closed-form probe separation (Lemma 3)
baselines  discriminative comparators (XGBoost, random forest, TCN)
metrics    attribution, presence and delay metrics
"""
