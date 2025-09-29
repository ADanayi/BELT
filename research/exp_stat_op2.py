# بسم الله الرحمن الرحیم

import TSA

Project = "TSA_J1_T10"
TSA.setup_proj(Project)

EXP = "BasicStatistical"

def perform(k_fold: int, ):
    TSA.iterate_prior_op2(None, 9, 5, 2, 20, 2, 1, cv_k=k_fold, exp_name=EXP, val_split=0.6)
    TSA.checkpoint_model_save("prior/op2/i_excluded_None-9-5-2", "Pr2[F]", k_fold, EXP)

import sys

k_fold = int(sys.argv[1])

print("Performing for kfold: %d" % k_fold)
perform(k_fold)
