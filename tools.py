"""
* author: Abolfazl Danayi
* created on 01-01-2026-07h-03m
* copyright 2026
"""

GLOBAL_MUTE = True
import typing as T
import numpy as np
import keras
import pickle
import os

DEFAULT_Projects_Dir = "./Output/Models"
def log(msg: str):
    print(msg, flush=True)


def imp_log(msg: str):
    print("**** IMPORTANT *****", msg, flush=True)


def load_segments(
    dataset: str,
    filter_invalids: bool = True,
    multiplex_subjects: bool = False,
    shuffle: bool = False,
    filter_subjects: list = None,
    splitSegments: T.Union[str, dict, list, tuple, None] = None,
    verbose: bool = False,
):
    if dataset is not None and len(dataset) > 1:
        RET = load_segments(
            dataset[0],
            filter_invalids,
            multiplex_subjects,
            shuffle,
            filter_subjects,
            splitSegments,
            verbose,
        )
        for ds in dataset[1:]:
            part = load_segments(
                ds,
                filter_invalids,
                multiplex_subjects,
                shuffle,
                filter_subjects,
                splitSegments,
                verbose,
            )
            if type(RET) == list:
                RET.extend(part)
            elif type(RET) == dict:
                RET = {**RET, **part}
        return RET

    def vprint(*args, **kwargs):
        if verbose and not GLOBAL_MUTE:
            kwargs["flush"] = True
            print(*args, **kwargs)

    if splitSegments is None:
        vprint("Loading dataset file: ", end="", flush=True)
        with open(f"Dataset/BCI_COMP_IV_2{dataset}/segments.dat", "rb") as ofile:
            Segments = pickle.load(ofile)
        vprint("[done]")
    elif type(splitSegments) in (list, tuple):
        Segments = splitSegments
    elif type(splitSegments) == str:
        with open(splitSegments, "rb") as ofile:
            splitSegments = pickle.load(ofile)
        return load_segments(
            dataset=None,
            filter_invalids=filter_invalids,
            multiplex_subjects=multiplex_subjects,
            shuffle=shuffle,
            filter_subjects=filter_subjects,
            splitSegments=splitSegments,
            verbose=verbose,
        )
    elif type(splitSegments) == dict:
        Output = {"tr": None, "te": None, "val": None}
        for item in ("tr", "te", "val"):
            Output[item] = load_segments(
                dataset=None,
                filter_invalids=filter_invalids,
                multiplex_subjects=multiplex_subjects,
                shuffle=shuffle,
                filter_subjects=filter_subjects,
                splitSegments=splitSegments[item],
                verbose=verbose,
            )
        return Output
    if filter_invalids:
        vprint("Filtering invalid segments: ", end="", flush=True)
        allSegments = Segments
        Segments = []
        for segment in allSegments:
            if segment["is_valid"]:
                Segments.append(segment)
        vprint("[done]")
    if shuffle:
        vprint("Shuffling: ", end="", flush=True)
        import random

        random.shuffle(Segments)
        vprint("[done]")
    if filter_subjects is not None:
        vprint("Filtering subjects: ", end="", flush=True)
        allSegments = Segments
        Segments = []
        N_filtered = 0
        for segment in allSegments:
            sid = segment["global_subject_id"]
            if sid in filter_subjects:
                Segments.append(segment)
            else:
                N_filtered += 1
        vprint(f"[done, #filtered: {N_filtered}]")
    if multiplex_subjects:
        vprint("Multiplexing subjects: ", end="", flush=True)
        allSegments = Segments
        Segments = {}
        for segment in allSegments:
            sid = segment["global_subject_id"]
            if sid in Segments:
                Segments[sid].append(segment)
            else:
                Segments[sid] = [segment]
        vprint("[done]")
    return Segments


def seg2XY(
    Segments: T.Union[list, dict],
    N_classes: int = 2,
    Fs: int = 250,
    X_t_start: float = 3,
    X_t_end: float = 7,
) -> T.Tuple[np.array, np.array]:
    """Assumes segment['y'] is an integer in range(1, 2, N_classes).
        Then maps the last one (N_classes) to 0,
        and finally one-hot encodes Y

    Note: If Segments is a SplitSegments (dict), then the output will be also another dict
    """
    if type(Segments) == dict:
        R = {}
        for kw, val in Segments.items():
            if len(val) == 0:
                R[kw] = [], []
            else:
                R[kw] = seg2XY(val, N_classes, Fs, X_t_start, X_t_end)
        return R

    ind_start = int(X_t_start * Fs)
    ind_end = int(X_t_end * Fs)
    X = []
    Y = []

    for segment in Segments:
        x = segment["X_{EEG}"][ind_start:ind_end, :]
        x = x / np.max(np.abs(x))
        X.append(x)
        Y.append(segment["y"])

    X = np.array(X)
    Y = np.array(Y)
    Y[Y == -1] = 0

    Y = keras.utils.to_categorical(Y)
    return X, Y


def split_segments(
    SubjectSegments: dict,
    te_split: float,
    N_Folds: int,
    k_fold: int,
    save_to: str = None,
) -> dict:
    """
    Splits data into training, validation, and test segments for cross-validation.

    Args:
        SubjectSegments (dict): Dictionary where keys are subject IDs (1 to 9-18) and values are lists of segments.
        te_split (float): Test split ratio from the remaining data after validation split.
        N_Folds (int): Total number of folds for cross-validation.
        k_fold (int): Current fold index (0-based).
        save_to (str, optional): Path to save the resulting split dictionary. Defaults to None.

    Returns:
        dict: Dictionary with keys 'tr', 'te', and 'val', each containing lists of segments.
    """
    all_tr, all_te, all_val = [], [], []

    for subject_id, segments in SubjectSegments.items():
        # Calculate fold size for validation
        fold_size = len(segments) // N_Folds

        # Define validation indices for the current fold
        val_start = k_fold * fold_size
        val_end = val_start + fold_size if k_fold < N_Folds - 1 else len(segments)

        # Extract validation segments
        val_segments = segments[val_start:val_end]
        remaining_segments = segments[:val_start] + segments[val_end:]

        # Split remaining data into training and test
        num_test = int(len(remaining_segments) * te_split)
        test_segments = remaining_segments[:num_test]
        train_segments = remaining_segments[num_test:]

        # Combine segments into the final lists
        all_tr.extend(train_segments)
        all_te.extend(test_segments)
        all_val.extend(val_segments)

    result = {"tr": all_tr, "te": all_te, "val": all_val}

    # Save to file if a path is provided
    if save_to:
        with open(save_to, "wb") as f:
            pickle.dump(result, f)

    return result


def save_context(
    model: keras.models.Model,
    tr_hist: list = [0],
    ev_hist: list = [0],
    project_name: str = None,
    X=None,
    Y=None,
    projects_dir: str = DEFAULT_Projects_Dir,
    monitor: bool = True,
    val_hist: list = None,
    **kwargs,
):
    import os
    import pickle

    if project_name is None:
        print(
            "tools.save_context WARNING: project_name is not provided. Uses UNNAMED_PROJECT and will replace if already exists!"
        )
        project_name = "UNNAMED_PROJECT"

    os.makedirs(os.path.join(projects_dir, project_name), exist_ok=True)

    def ppath(path: str) -> str:
        return os.path.join(projects_dir, project_name, path)

    model.save(ppath("model.keras"))
    context = {
        "history": {"tr": tr_hist, "ev": ev_hist, "val": val_hist},
        "dataset": {"X": X, "Y": Y},
        **kwargs,
    }
    with open(ppath("context.dat"), "wb") as file:
        pickle.dump(context, file)

    if monitor:
        monitor_training_history(
            tr_hist, ev_hist, ppath("training.png"), ppath("training.txt"), val=val_hist
        )


def write_notes(
    note_name: str,
    lines: T.List[str],
    project_name,
    projects_dir: str = DEFAULT_Projects_Dir,
    rewrite: bool = True,
):
    import os

    os.makedirs(os.path.join(projects_dir, project_name), exist_ok=True)

    def ppath(path: str) -> str:
        return os.path.join(projects_dir, project_name, path)

    if not "." in note_name:
        note_name = note_name + ".note"

    if rewrite:
        mode = "w"
    else:
        mode = "a"

    with open(ppath(note_name), mode) as file:
        for line in lines:
            file.write(line)
            if line[-1] != "\n":
                file.write("\n")


def load_context(
    project_name, projects_dir=DEFAULT_Projects_Dir, verbose: bool = True
) -> T.Tuple[keras.models.Model, dict]:
    """returns (model, context)"""
    if verbose:
        print(f"Loading context of {project_name}: ", flush=True, end="")
    import pickle

    def ppath(path: str) -> str:
        return os.path.join(projects_dir, project_name, path)

    model = keras.models.load_model(ppath("model.keras"), safe_mode=False)
    with open(ppath("context.dat"), "rb") as file:
        context = pickle.load(file)
    if verbose:
        print("[done]")
    return model, context

def monitor_training_history(
    tr, ev, plot_file=None, text_file=None, mea=None, val=None, stype="accuracy"
):
    Acc_Tr = tr
    Acc_Ev = ev
    from matplotlib import pyplot as plt
    import numpy as np

    plt.plot(Acc_Tr, label=f"Train {stype}", color="b")
    plt.plot(Acc_Ev, label=f"Test {stype}", color="r")
    if mea is not None:
        plt.plot(mea, label=f"MEA {stype}", color="black")
    if val is not None:
        plt.plot(val, label=f"Validation {stype}", color="green")
    plt.legend()
    if plot_file != None:
        plt.savefig(plot_file)
        plt.close()
    else:
        plt.show()

    TXT = []
    if stype == "accuracy":
        bAccInd = np.argmax(Acc_Ev)
        accDiv = Acc_Tr[bAccInd] - Acc_Ev[bAccInd]
        TXT = [
            "The best test accuracy: %.2f%%" % (max(Acc_Ev) * 100),
            "Accuracy division: %.2f%%" % (accDiv * 100),
            "%.2f%% @ %.2f%% @ %d" % (max(Acc_Ev) * 100, accDiv * 100, bAccInd + 1),
        ]
        if mea is not None:
            TXT.append("The best MEA accuracy: %.2f%%" % (max(mea) * 100))

    if text_file is not None and len(TXT) > 0:
        with open(text_file, "a") as file:
            for txt in TXT:
                file.write(txt + "\n")
    else:
        for txt in TXT:
            print(txt)
