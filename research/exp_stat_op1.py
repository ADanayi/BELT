# بسم الله الرحمن الرحیم

import TSA

Project = "TSA_J1_T10"
TSA.setup_proj(Project)

EXP = "BasicStatistical"

def perform(k_fold: int, ):
    TSA.iterate_prior_op1(None, 9, 5, 2, 60, cv_k=k_fold, exp_name=EXP)
    TSA.checkpoint_model_save("prior/op1/i_excluded_None-9-5-2", "Pr1[F]", k_fold, EXP)

import sys

k_fold = int(sys.argv[1])

print("Performing for kfold: %d" % k_fold)
perform(k_fold)
