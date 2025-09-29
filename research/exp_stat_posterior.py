# بسم الله الرحمن الرحیم

import TSA

Project = "TSA_J1_T10"
TSA.setup_proj(Project)

EXP = "BasicStatistical"

def perform(k_fold: int, ):
    for subject in range(1, 10):
        TSA.iterate_posterior(subject, None, 9, 5, 2, 250, 0.6, False, True, True, cv_k=k_fold, exp_name=EXP)
    TSA.checkpoint_model_save("prior/op2/i_excluded_None-9-5-2", "Pr2[F]", k_fold, EXP)

import sys

k_fold = int(sys.argv[1])

print("Performing for kfold: %d" % k_fold)
perform(k_fold)
