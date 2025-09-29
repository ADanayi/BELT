# بسم الله الرحمن الرحیم

import TSA

Project = "TSA_J1_T10"
TSA.setup_proj(Project)

EXP = "BasicStatistical"

def perform(k_fold: int):
    TSA.iterate_initial(None, 600, verbose=False, learning_rate=1e-5, val_split=0.6, cv_k=k_fold, exp_name=EXP)
    TSA.checkpoint_model_save("initial/excluded_None", "Dec[F]", k_fold, EXP)

import sys

k_fold = int(sys.argv[1])

print("Performing for kfold: %d" % k_fold)
perform(k_fold)
