"""
* author: Abolfazl Danayi
* created on 01-01-2026-07h-48m
* copyright 2026
"""

import tools
import numpy as np
from keras import models as KM
from keras import layers as KL
from keras import backend as KB
from keras import optimizers as KO
import numpy as np
import tensorflow as tf
import os

# import analysis as A
import importlib

from traceback import print_exc
import random


def set_seeds(seed=2025):
    print("All random seeds set to %d" % seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    tf.random.set_seed(seed)


set_seeds(2025)
__AllSegments = None


PROJ_ROOT = None
CV_N_FOLDS = 10
CV_TE_SPLIT = 0.1

CV_DATA_PATH_FOLDER = None

from tensorflow.keras.layers import Layer
from keras.saving import register_keras_serializable


@register_keras_serializable()
class NTBSquareLayer(Layer):
    def call(self, x):
        return tf.square(x)


@register_keras_serializable()
class NTBLogLayer(Layer):
    def call(self, x):
        return tf.math.log(x + 1e-8)

def setup_proj(proj_name: str, dataset: str, good_gpu: bool = True, ignore_folds: bool = False):
    """This function must be called to setup k-folds and global variables used in path string"""
    global PROJ_ROOT, __AllSegments
    PROJ_ROOT = proj_name
    if good_gpu:
        gpus = tf.config.list_physical_devices("GPU")
        if gpus:
            try:
                for gpu in gpus:
                    tf.config.experimental.set_memory_growth(gpu, True)
            except RuntimeError as e:
                print(e)

    if ignore_folds:
        return

    for k in range(0, CV_N_FOLDS):
        CV_DATA_PATH = cv_select_k_fold(k, False)
        if not os.path.exists(CV_DATA_PATH):
            print("Generating data of k=%d" % (k,))
            os.makedirs(CV_DATA_PATH_FOLDER, exist_ok=True)
            if __AllSegments is None:
                __AllSegments = tools.load_segments(
                    dataset, shuffle=True, multiplex_subjects=True
                )
            __fold_segmetns = tools.split_segments(
                __AllSegments, CV_TE_SPLIT, CV_N_FOLDS, k, CV_DATA_PATH
            )
        else:
            print("Data of k=%d already exists at %s" % (k, CV_DATA_PATH))

    cv_select_k_fold(0)

    # __SubSplitSegments = tools.load_segments(
    #     dataset, splitSegments=CV_DATA_PATH, multiplex_subjects=True
    # )
    # for subject in range(1, 10):
    #     N_tr = len(__SubSplitSegments["tr"][subject])
    #     N_te = len(__SubSplitSegments["te"][subject])
    #     N_val = len(__SubSplitSegments["val"][subject])
    #     N = N_tr + N_te + N_val
    #     print(
    #         f"{subject}\t{N_tr}\t{N_te}\t{N_val}\t{N_tr/N*100:.1f}%\t{N_te/N*100:.1f}%\t{N_val/N*100:.1f}%"
    #     )



def pepath(cv_k: int, exp_name: str, full: bool = False) -> str:
    """Use this function to get the path inside Output/Models folder"""
    ret = f"{PROJ_ROOT}/{cv_k}/{exp_name}"
    if full:
        ret = "./Output/Models/" + ret
    return ret


def cv_select_k_fold(k: int, verbose: bool = True) -> str:
    """Use this function to focus on specific k-fold"""
    global CV_DATA_PATH_FOLDER
    if k >= CV_N_FOLDS or k < 0:
        raise Exception("Bad fold!")
    CV_K = k
    CV_DATA_PATH_FOLDER = f"./Output/Models/{PROJ_ROOT}/{CV_K}/__data"
    CV_DATA_PATH = f"{CV_DATA_PATH_FOLDER}/segments"
    return CV_DATA_PATH

def checkpoint_model_save(model_path_part, save_as_name, cv_k: int, exp_name: str):
    ROOT = pepath(cv_k, exp_name)
    FROOT = f"./Output/Models/{ROOT}"
    import shutil

    if os.path.exists(f"{FROOT}/Saved/{save_as_name}"):
        shutil.rmtree(f"{FROOT}/Saved/{save_as_name}")
    shutil.copytree(f"{FROOT}/{model_path_part}", f"./{FROOT}/Saved/{save_as_name}")


def checkpoint_model_load(saved_name, load_to_path_part, cv_k: int, exp_name: str):
    ROOT = pepath(cv_k, exp_name)
    FROOT = f"./Output/Models/{ROOT}"
    import shutil

    if os.path.exists(f"{FROOT}/{load_to_path_part}"):
        shutil.rmtree(f"{FROOT}/{load_to_path_part}")
    shutil.copytree(f"{FROOT}/Saved/{saved_name}", f"./{FROOT}/{load_to_path_part}")


def checkpoint_save_all(save_as_name, cv_k: int, exp_name: str):
    ROOT = pepath(cv_k, exp_name)
    FROOT = f"./Output/Models/{ROOT}"
    import shutil

    if os.path.exists(f"{FROOT}/SavedAllCtx/{save_as_name}"):
        shutil.rmtree(f"{FROOT}/SavedAllCtx/{save_as_name}")
    for mod in ("initial", "prior", "posterior"):
        shutil.copytree(f"{FROOT}/{mod}", f"./{FROOT}/SavedAllCtx/{save_as_name}/{mod}")


def checkpoint_model_read(saved_name, cv_k: int, exp_name: str):
    ROOT = pepath(cv_k, exp_name)
    FROOT = f"./Output/Models/{ROOT}"
    return tools.load_context(f"{ROOT}/Saved/{saved_name}")


def checkpoint_model_write(
    save_as_name, model, cv_k: int, exp_name: str, *args, **kwargs
):
    ROOT = pepath(cv_k, exp_name)
    FROOT = f"./Output/Models/{ROOT}"
    return tools.save_context(
        model, *args, **kwargs, project_name=f"{ROOT}/Saved/{save_as_name}"
    )
