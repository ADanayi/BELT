#
# بسم الله الرحمن الرحیم
# اللهم صل علی محمد و آل محمد
# ---------------------------
# Created on Mon Dec 23 2024
#
# Copyright (c) 2024 Abolfazl Danayi
# adanayidet@gmail.com
#

from matplotlib import pyplot as plt
from matplotlib import rc
import numpy as np
import tools
import typing as T
from keras import backend as KB
import tensorflow as tf
import os
import pickle

# Use 'Computer Modern'
rc("font", family="serif")
rc("text", usetex=True)

def read_model_training_acc_history(model_path: str) -> dict:
    """returns the dict of {'tr', 'te', 'val'} of training history"""
    with open(os.path.join(".", "Output", "Models", model_path, "context.dat"), "rb") as file:
        ctx = pickle.load(file)
    R = {
        "tr": None,
        "te": None,
        "val": None
    }
    R["tr"] = ctx["history"]["tr"]
    R["te"] = ctx["history"]["ev"]
    if 'val' in ctx['history']:
        R["val"] = ctx["history"]["val"]
    return R

def plot_training_acc_history(
    tr: np.ndarray,
    te: np.ndarray,
    val: np.ndarray = None,
    save_to: str = None,
    title: str = "Training Accuracy"
):
    plt.figure(figsize=(10, 5))
    plt.plot(tr, label="train")
    plt.plot(te, label="test")
    if val is not None:
        plt.plot(val, label="validation")
    plt.legend()
    plt.title(title)
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy")
    if save_to is not None:
        plt.savefig(save_to)
    plt.show()


def calc_per_subject_acc(
    model,
    verbose: bool = True,
    splitSegments: T.Union[str, dict, None] = None,
    use_trte_val_split: bool = True,
):
    SubSegsAll = tools.load_segments(
        multiplex_subjects=True, splitSegments=splitSegments, verbose=verbose
    )
    SubXTr = {}
    SubYTr = {}
    SubXTe = {}
    SubYTe = {}

    for subject in range(1, 10):
        if not use_trte_val_split:
            dx, dy = tools.seg2XY(SubSegsAll["tr"][subject])
            SubXTr[subject] = dx
            SubYTr[subject] = dy
            dx, dy = tools.seg2XY(SubSegsAll["te"][subject])
            SubXTe[subject] = dx
            SubYTe[subject] = dy
        else:
            dss = SubSegsAll["tr"][subject]
            dss.extend(SubSegsAll["te"][subject])
            dx, dy = tools.seg2XY(SubSegsAll["tr"][subject])
            SubXTr[subject] = dx
            SubYTr[subject] = dy
            dx, dy = tools.seg2XY(SubSegsAll["val"][subject])
            SubXTe[subject] = dx
            SubYTe[subject] = dy

    Tr = {}
    Te = {}

    for subject in range(1, 10):
        acc_tr = tools.measure_classification_acc_onehot(
            model, SubXTr[subject], SubYTr[subject]
        )
        acc_te = tools.measure_classification_acc_onehot(
            model, SubXTe[subject], SubYTe[subject]
        )
        Tr[str(subject)] = acc_tr
        Te[str(subject)] = acc_te
        if verbose:
            print(model.name, subject, "tr", acc_tr, "te", acc_te)

    tr_avg_ps = np.mean(list(Tr.values()))
    te_avg_ps = np.mean(list(Te.values()))

    tr_std_ps = np.std(list(Tr.values()))
    te_std_ps = np.std(list(Te.values()))

    for target, tname in ((Tr, "tr"), (Te, "te")):
        accs = []
        ws = []
        for subject in range(1, 10):
            accs.append(target[str(subject)])
            ws.append(len(SubSegsAll[tname][subject]))
        target["avg_full"] = np.average(accs, weights=ws)

    if verbose:
        print("================")
        print("Average (per subject):")
        print(model.name, "tr", tr_avg_ps, "te", te_avg_ps)
        print("St.d. (per subject):")
        print(model.name, "tr", tr_std_ps, "te", te_std_ps)
        print("Average (full):")
        print(model.name, "tr", Tr["avg_full"], "te", Te["avg_full"])
        print("================\n")

    Tr["avg_ps"] = tr_avg_ps
    Te["avg_ps"] = te_avg_ps
    Tr["std_ps"] = tr_std_ps
    Te["std_ps"] = te_std_ps

    if not use_trte_val_split:
        return {"tr": Tr, "te": Te, "model_name": model.name}
    else:
        return {"trte": Tr, "val": Te, "model_name": model.name}


def save_per_subject_acc_csv(
    PSAs: list,
    path: T.Optional[str],
    fields=T.Optional[T.Iterable],
    tetr: T.Optional[str] = "te",
) -> str:
    """PSAs: list of calculated per subject accs of models
    path: output path which can also be None
    fields: which fields do you want in the output? If None, it includes all fields of first psa
    tetr: Which data do you want to report? If None, both te and tr are included"""
    if tetr is None:
        tabs = [
            save_per_subject_acc_csv(PSAs, None, fields, "te"),
            save_per_subject_acc_csv(PSAs, None, fields, "tr").split("\n", 1)[1],
        ]
        out = tabs[0] + tabs[1]
    else:
        if fields == None:
            fields = sorted(tuple(PSAs[0]["tr"].keys()))
        out = ""
        header = ",".join(["", *(psa["model_name"] for psa in PSAs)])
        out += header
        out += "\n"
        for field in fields:
            line = field + " (%s)" % tetr
            for psa in PSAs:
                line += ","
                line += str(psa[tetr][field])
            out += line
            out += "\n"
    if path != None:
        with open(path, "w") as out_file:
            out_file.write(out)
    return out


def load_all_posterior_contexts(
    path_fmt: str, MXXNames: tuple = ("M1", "M2", "M11", "M12", "M21", "M22")
):
    PostCTX = {mxxname: {} for mxxname in MXXNames}
    for subject in range(1, 10):
        for mxx in MXXNames:
            posterior_path = path_fmt.format(mxx=mxx, subject=subject)
            _, posterior_ctx = tools.load_context(posterior_path)
            PostCTX[mxx][subject] = posterior_ctx
    KB.clear_session()
    return PostCTX


def calc_posterior_best_accs(PostCTX: dict):
    MXXNames = list(PostCTX.keys())
    # BestAccs = {
    #     dtype: {mxxname: {} for mxxname in MXXNames}
    #     for dtype in ("tr", "tr-i", "te", "te-i")
    # }
    BestAccs = {
        dtype: {mxxname: {} for mxxname in MXXNames}
        for dtype in ("val", "val_i")
    }
    for dtype in BestAccs.keys():
        for mxxname in MXXNames:
            for subject in range(1, 10):
                pctx = PostCTX[mxxname][subject]
                lkey = "Acc"
                lkey += "_Regen" if not "-i" in dtype else "_Raw"
                #lkey += "_Te" if dtype.startswith("te") else "_Tr"
                lkey += "_Val"# "_Te" if dtype.startswith("te") else "_Tr"
                lval = np.max(pctx[lkey])
                BestAccs[dtype][mxxname][subject] = lval
    return BestAccs


def save_posterior_best_accs(BestAccs: dict, path: str = None) -> str:
    MXXNames = list(BestAccs["te"].keys())
    out = "item," + ",".join(MXXNames) + "\n"
    for dtype in ("te", "te-i", "tr", "tr-i"):
        for subject in range(1, 10):
            item = f"{subject} ({dtype})"
            line = f"{item},"
            line += ",".join(
                [str(BestAccs[dtype][mxxname][subject]) for mxxname in MXXNames]
            )
            line += "\n"
            out += line
    if path != None:
        with open(path, "w") as out_file:
            out_file.write(out)
    return out
