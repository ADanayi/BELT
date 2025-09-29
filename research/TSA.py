PROJ_ROOT = None


import tools
import numpy as np
from keras import models as KM
from keras import layers as KL
from keras import backend as KB
from keras import optimizers as KO
import numpy as np
import tensorflow as tf
import os
import analysis as A
import importlib

from traceback import print_exc


def pepath(cv_k: int, exp_name: str, full: bool = False) -> str:
    ret = f"{PROJ_ROOT}/{cv_k}/{exp_name}"
    if full:
        ret = "./Output/Models/" + ret
    return ret


CV_N_FOLDS = 10
CV_TE_SPLIT = 0.1

CV_DATA_PATH_FOLDER = None


def cv_select_k_fold(k: int, verbose: bool = True):
    global CV_DATA_PATH_FOLDER
    if k >= CV_N_FOLDS or k < 0:
        raise Exception("Bad fold!")
    CV_K = k
    CV_DATA_PATH_FOLDER = f"./Output/Models/{PROJ_ROOT}/{CV_K}/__data"
    CV_DATA_PATH = f"{CV_DATA_PATH_FOLDER}/segments"
    return CV_DATA_PATH


import random

random.seed(313)
__AllSegments = None


def setup_proj(proj_name: str, good_gpu: bool = True, ignore_folds: bool = False):
    global PROJ_ROOT, __AllSegments
    PROJ_ROOT = proj_name
    if good_gpu:
        gpus = tf.config.list_physical_devices('GPU')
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
                    shuffle=True, multiplex_subjects=True
                )
            __fold_segmetns = tools.split_segments(
                __AllSegments, CV_TE_SPLIT, CV_N_FOLDS, k, CV_DATA_PATH
            )
        else:
            print("Data of k=%d already exists at %s" % (k, CV_DATA_PATH))

    cv_select_k_fold(0)

    __SubSplitSegments = tools.load_segments(
        splitSegments=CV_DATA_PATH, multiplex_subjects=True
    )
    for subject in range(1, 10):
        N_tr = len(__SubSplitSegments["tr"][subject])
        N_te = len(__SubSplitSegments["te"][subject])
        N_val = len(__SubSplitSegments["val"][subject])
        N = N_tr + N_te + N_val
        print(
            f"{subject}\t{N_tr}\t{N_te}\t{N_val}\t{N_tr/N*100:.1f}%\t{N_te/N*100:.1f}%\t{N_val/N*100:.1f}%"
        )


def _get_det_model(model: KM.Model, compile: bool = True):
    if model is None:
        return None
    ncmodel = KM.Sequential(name=f"{model.name}_det")
    for layer in model.layers:
        if layer.name.startswith("enc") or layer.name.startswith("dec"):
            continue
        else:
            ncmodel.add(layer)
    ncmodel.build(input_shape=ncmodel.layers[0].input.shape)
    if compile:
        ncmodel.compile(
            optimizer="adam", loss="categorical_crossentropy", metrics=["accuracy"]
        )
    # ncmodel.summary()
    return ncmodel


def _get_preproc_model(model: KM.Model):
    if model is None:
        return None
    ncmodel = KM.Sequential(name=f"{model.name}_preproc")
    for layer in model.layers:
        if layer.name.startswith("enc") or layer.name.startswith("dec"):
            ncmodel.add(layer)
    ncmodel.build(input_shape=ncmodel.layers[0].input.shape)
    return ncmodel


def _serialize_models(
    model1: KM.Model, model2: KM.Model, name: str = None, copy: bool = True
):
    if model1 is None or model2 is None:
        smodel = model1 if model1 is not None else model2
        if name is not None:
            smodel._name = name
    else:
        name = f"{model1._name}_{model2._name}" if name is None else name

        # Connect model1's output to model2's input
        smodel = ncmodel = KM.Sequential(name=name)

        for layer in model1.layers:
            smodel.add(layer)
        for layer in model2.layers:
            smodel.add(layer)
        smodel.build(input_shape=smodel.layers[0].input.shape)
    return tools.copy_model(smodel) if copy else smodel


def _create_Posterior_MXX_models(
    prior_op1: KM.Model,
    prior_op2: KM.Model,
    compile: bool = True,
    optimizer: str = "adam",
) -> dict:
    Models = {}

    for preproc_candiate, n1 in ((None, ""), (prior_op1, "1"), (prior_op2, "2")):
        for det_candidate, n2 in ((prior_op1, "1"), (prior_op2, "2")):
            preproc = _get_preproc_model(preproc_candiate)
            det = _get_det_model(det_candidate)
            name = "Posterior-M" + n1 + n2
            model = _serialize_models(preproc, det, name)
            if compile:
                model.compile(
                    optimizer=optimizer,
                    loss="categorical_crossentropy",
                    metrics=["accuracy"],
                )
            Models[name.split("-")[1]] = model

    return Models


import numpy as np


def reshuffled_data_split(X, Y, validation_split=0.1):
    """
    Splits data into training and validation sets with reshuffling.

    Parameters:
    X (numpy array): Input data.
    Y (numpy array): Target data.
    validation_split (float): Fraction of the data to be used as validation.

    Returns:
    X_tr (numpy array): Training input data.
    Y_tr (numpy array): Training target data.
    X_val (numpy array): Validation input data.
    Y_val (numpy array): Validation target data.
    """
    # Ensure inputs are numpy arrays
    X, Y = np.array(X), np.array(Y)

    # Determine the number of validation samples
    n_samples = len(X)
    n_val_samples = int(n_samples * validation_split)

    # Generate a random permutation of indices
    indices = np.random.permutation(n_samples)

    # Split indices into training and validation
    val_indices = indices[:n_val_samples]
    train_indices = indices[n_val_samples:]

    # Create the training and validation splits
    X_val, Y_val = X[val_indices], Y[val_indices]
    X_tr, Y_tr = X[train_indices], Y[train_indices]

    return X_tr, Y_tr, X_val, Y_val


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


def iterate_initial(
    subject_to_eliminate: int,
    N_epochs: int,
    tag: str = "",
    subjects_for_training: list = None,
    init_model: KM.Model = None,
    init_LTI_BP_weights: np.ndarray = None,
    fix_LTI_BP_weights: bool = False,
    init_LTI_Spatial_weights: np.ndarray = None,
    fix_LTI_Spatial_weights: bool = False,
    init_BN1_weights: np.ndarray = None,
    fix_BN1_weights: bool = False,
    init_BN1_stats: bool = False,
    init_BN2_weights: np.ndarray = None,
    fix_BN2_weights: bool = False,
    init_BN2_stats: bool = False,
    init_Cfier_weights: list = None,
    fix_Cfier_weights: bool = False,
    verbose: bool = True,
    learning_rate: float = 0.001,
    val_split: float = 0.3,
    clone_model: KM.Model = None,
    cv_k: int = 0,
    exp_name: str = "unknown_exp",
    XY_trte_val: tuple = None,
    batch_size: int = 30
) -> KM.Model:
    if XY_trte_val is None:
        tools.log(f"Initial started\nsubject_to_eliminate: {subject_to_eliminate}")
        if subjects_for_training is None:
            subjects = [1, 2, 3, 4, 5, 6, 7, 8, 9]
        else:
            subjects = subjects_for_training.copy()
        if subject_to_eliminate is not None:
            subjects.remove(subject_to_eliminate)
        DATA_PATH = cv_select_k_fold(cv_k)
        Segments = tools.load_segments(
            "BCI_COMP_IV_2b",
            shuffle=True,
            filter_invalids=True,
            filter_subjects=subjects,
            splitSegments=DATA_PATH,
            verbose=verbose
        )
    
        SegmentsTrTe = Segments["tr"]
        SegmentsTrTe.extend(Segments["te"])
        # SegmentsTrTe.extend(Segments['val'])
        SegmentsVal = Segments["val"]
        Fs = 250
        if verbose:
            print("Total number of samples: ", len(Segments))
    
        # X_tr, Y_tr, X_te, Y_te = tools.TRTE_split(preSplit=tools.seg2XY(Segments))
        X_trte, Y_trte = tools.seg2XY(SegmentsTrTe)
        X_val, Y_val = tools.seg2XY(SegmentsVal)
    else:
        print("Info: Using external data! Watch out!")
        (X_trte, Y_trte), (X_val, Y_val) = XY_trte_val
        

    T = X_trte.shape[1]
    C = X_trte.shape[2]
    input_shape = (T, C)

    if clone_model is None:
        initial_model = KM.Sequential(
            [
                KL.Input(shape=(input_shape)),
                # Filts: LTI BP filters
                KL.Conv1D(
                    9,
                    kernel_size=25,
                    groups=3,
                    use_bias=False,
                    activation="linear",
                    padding="same",
                    name="LTI-BP-Filts",
                ),
                # Filts: Spatial filters
                KL.Conv1D(
                    16,
                    kernel_size=1,
                    strides=1,
                    use_bias=False,
                    activation="linear",
                    padding="valid",
                    name="LTI-Spatial-Filts",
                ),
                # NTB
                KL.BatchNormalization(),
                # KL.Lambda(lambda x: tf.square(x), name="NTB-square"),
                NTBSquareLayer(name="NTB-square"),
                KL.AveragePooling1D(20, strides=13, name="NTB-avg"),
                # KL.Lambda(lambda x: tf.math.log(x + 1e-8), name="NTB-log"),
                NTBLogLayer(name="NTB-log"),
                # Cfier
                KL.Flatten(),
                KL.BatchNormalization(),
                KL.Dense(
                    4,
                    activation="relu",
                    kernel_regularizer=tf.keras.regularizers.l2(0.01),
                    name="Cfier-l1",
                ),
                KL.Dropout(0.2),
                KL.Dense(2, activation="sigmoid", name="Cfier-lo"),
            ],
            name="initial",
        )
    else:
        initial_model = tools.copy_model(clone_model)

    if init_model is not None:
        if init_LTI_BP_weights is not None:
            print("init_LTI_BP_weights")
            initial_model.layers[0].set_weights(init_model.layers[0].get_weights())
            # initial_model.layers[0].bias.assign(init_model.layers[0].bias)
            if fix_LTI_BP_weights:
                print("\t[Fixed]")
                initial_model.layers[0].trainable = False

        if init_LTI_Spatial_weights is not None:
            print("init_LTI_Spatial_weights")
            initial_model.layers[1].set_weights(init_model.layers[1].get_weights())
            # initial_model.layers[1].bias.assign(init_model.layers[1].bias)
            if fix_LTI_Spatial_weights:
                print("\t[Fixed]")
                initial_model.layers[1].trainable = False

        if init_BN1_weights is not None:
            print("init_BN1_weights")
            initial_model.layers[2].set_weights(init_model.layers[2].get_weights())
            # initial_model.layers[2].bias.assign(init_model.layers[2].bias)
            if init_BN1_stats:
                print("init_BN1_stats")
                initial_model.layers[2].moving_mean.assign(
                    init_model.layers[2].moving_mean
                )
                initial_model.layers[2].moving_variance.assign(
                    init_model.layers[2].moving_variance
                )
            if fix_BN1_weights:
                print("\t[Fixed]")
                initial_model.layers[2].trainable = False

        if init_BN2_weights is not None:
            print("init_BN2_weights")
            initial_model.layers[7].set_weights(init_model.layers[7].get_weights())
            # initial_model.layers[7].bias.assign(init_model.layers[7].bias)
            if init_BN2_stats:
                print("init_BN2_stats")
                initial_model.layers[7].moving_mean.assign(
                    init_model.layers[7].moving_mean
                )
                initial_model.layers[7].moving_variance.assign(
                    init_model.layers[7].moving_variance
                )
            if fix_BN2_weights:
                print("\t[Fixed]")
                initial_model.layers[7].trainable = False

        if init_Cfier_weights is not None:
            print("init_Cfier_weights")
            initial_model.layers[8].set_weights(init_model.layers[8].get_weights())
            initial_model.layers[8].bias.assign(init_model.layers[8].bias)
            initial_model.layers[10].set_weights(init_model.layers[10].get_weights())
            initial_model.layers[10].bias.assign(init_model.layers[10].bias)
            if fix_Cfier_weights:
                print("\t[Fixed]")
                initial_model.layers[8].trainable = False
                initial_model.layers[10].trainable = False

    opt = KO.Adam(learning_rate=learning_rate)
    initial_model.compile(
        optimizer=opt, loss="categorical_crossentropy", metrics=["accuracy"]
    )
    if verbose:
        initial_model.summary()

    Acc_Tr = []
    Acc_Ev = []
    Acc_Val = []

    for i in range(N_epochs):
        X_tr, Y_tr, X_te, Y_te = reshuffled_data_split(X_trte, Y_trte, val_split)
        _v = 1 if verbose else 0
        if verbose:
            print(f"{i+1}/{N_epochs}", flush=True)
        else:
            print(f"\r                     \r{i+1}/{N_epochs}", flush=True, end="")
        dHist = initial_model.fit(
            X_tr,
            Y_tr,
            validation_data=(X_te, Y_te),
            epochs=1,
            batch_size=batch_size,
            shuffle=False,
            verbose=_v,
        )
        Acc_Val.append(
            tools.measure_classification_acc_onehot(initial_model, X_val, Y_val)
        )
        Acc_Tr.extend(dHist.history["accuracy"])
        Acc_Ev.extend(dHist.history["val_accuracy"])
    if not verbose:
        print()

    ROOT = pepath(cv_k, exp_name)
    opath = f"{ROOT}/initial/excluded_{subject_to_eliminate}"
    if tag != "":
        opath += "-tag_" + tag
    tools.save_context(initial_model, Acc_Tr, Acc_Ev, opath, val_hist=Acc_Val)
    tools.log(f"finished iteration")

    KB.clear_session()

    return initial_model

def iterate_prior_op1(
        eliminated_subject: int,\
        Latent_N_Channels: int,\
        Latent_T_Div_1: int,\
        Latent_T_Div_2: int,\
        N_epochs_task_aware_phase: int,\
        add_task_aware_loss: bool = False,\
        tag: str = '',\
        verbose: bool=True,\
        learning_rate: float = 0.001, \
        val_split: float = 0.3, \
        clone_model: KM.Model = None,
        cv_k: int = 0,
        exp_name: str = "unknown_exp"
    ):
    ROOT = pepath(cv_k, exp_name)
    subjects = [1, 2, 3, 4, 5, 6, 7, 8, 9]
    if eliminated_subject is not None:
        subjects.remove(eliminated_subject)
    
    ipath = f"{ROOT}/initial/excluded_{eliminated_subject}"
    if tag != '':
        ipath += ('-tag_' + tag)
    initial_model, ctx = tools.load_context(ipath)

    DATA_PATH = cv_select_k_fold(cv_k)
    Segments = tools.load_segments(
        "BCI_COMP_IV_2b",
        shuffle=True,
        filter_invalids=True,
        filter_subjects=subjects,
        splitSegments=DATA_PATH,
    )

    SegmentsTrTe = Segments["tr"]
    SegmentsTrTe.extend(Segments["te"])
    # SegmentsTrTe.extend(Segments['val'])
    SegmentsVal = Segments["val"]
        
    X_trte, Y_trte = tools.seg2XY(SegmentsTrTe)
    X_val, Y_val = tools.seg2XY(SegmentsVal)

    T = X_trte.shape[1]
    C = X_trte.shape[2]
    
    input_shape = (T, C)

    Latent_T_Div = Latent_T_Div_1 * Latent_T_Div_2
    
    autoencoder_model = KM.Sequential([
        KL.Input(shape=(input_shape)),
        KL.Conv1D(32, 3, strides=1, padding='same', name='enc_c1'),
        KL.Conv1D(16, 25, strides=int(Latent_T_Div_1), padding="same", name='enc_c2'),
        KL.Conv1D(Latent_N_Channels, int(Latent_T_Div_2*2), strides=int(Latent_T_Div_2), padding='same', name='enc_c3'),
        KL.Conv1DTranspose(32, Latent_T_Div*2, strides=Latent_T_Div, padding='same', name='dec_dc1'), # Filter size should change later!
        KL.Conv1DTranspose(3, 3, padding='same', name='dec_dc2')
        ], name="autoencoder"
    )

    if verbose:
        autoencoder_model.summary()

    ################# PRIOR MODEL #################
    prior_model = KM.Sequential(name="prior_op1")
    prior_model.add(KL.Input(shape=input_shape))
    
    for layer in autoencoder_model.layers:
        prior_model.add(layer)
    
    for layer in initial_model.layers:
        prior_model.add(layer)
    
    prior_model.summary()

    # Task-aware training
    # Train the model and gather accs
    Acc_Tr_task = []
    Acc_Ev_task = []
    #Acc_Val_task = []
    
    Loss_Tr_rep = []
    Loss_Ev_rep = []
    #Loss_Val_rep = []
    
    for layer in prior_model.layers:
        layer.trainable = ("enc" in layer.name or "dec" in layer.name)
        if verbose:
            print(layer.name, layer.trainable)

    REPR = True
    TASK = add_task_aware_loss

    if REPR:
        autoencoder_model.compile(optimizer='adam', loss='mse')
    if TASK:
        prior_model.compile(optimizer="adam", loss="categorical_crossentropy", metrics=['accuracy'])

    for i in range(N_epochs_task_aware_phase):
        if verbose:
            print(i)
        v = 1 if verbose else 0
        if REPR:
            dHist = autoencoder_model.fit(X_trte, X_trte, validation_split=val_split, batch_size=256, epochs=1, verbose=v)
            Loss_Tr_rep.extend(dHist.history['loss'])
            Loss_Ev_rep.extend(dHist.history['val_loss'])
    
        if TASK:
            dHist = prior_model.fit(X_trte, Y_trte, validation_split=val_split, batch_size=30, shuffle=True, epochs=1, verbose=v)
            Acc_Tr_task.extend(dHist.history["accuracy"])
            Acc_Ev_task.extend(dHist.history["val_accuracy"])

    pname = f"{ROOT}/prior/op1/i_excluded_{eliminated_subject}-{Latent_N_Channels}-{Latent_T_Div_1}-{Latent_T_Div_2}"
    if tag != '':
        pname += ('-tag_' + tag)
    tools.save_context(prior_model, {"REP": Loss_Tr_rep, "TASK": Acc_Tr_task}, {"REP": Loss_Ev_rep, "TASK": Acc_Ev_task}, pname, monitor=False)

    KB.clear_session()

    return

def iterate_prior_op2(
        eliminated_subject,\
        Latent_N_Channels,\
        Latent_Div_1,\
        Latent_Div_2,\
        N_epochs_fine_tune:int,\
        k_d:int=1,\
        k_det:int=1,\
        tag: str = '',\
        learning_rate: float = 0.001, \
        val_split: float = 0.3, \
        clone_model: KM.Model = None,
        cv_k: int = 0,
        exp_name: str = "unknown_exp"
        ):
    ROOT = pepath(cv_k, exp_name)
    subjects = [1, 2, 3, 4, 5, 6, 7, 8, 9]
    if eliminated_subject is not None:
        subjects.remove(eliminated_subject)
    
    DATA_PATH = cv_select_k_fold(cv_k)
    Segments = tools.load_segments('BCI_COMP_IV_2b', shuffle=True, filter_invalids=True, filter_subjects=subjects, splitSegments=DATA_PATH)
    Fs = 250
    print("Total number of samples: ", len(Segments))

    SegmentsTrTe = Segments['tr']
    SegmentsTrTe.extend(Segments['te'])
    SegmentsVal = Segments['val']
    
    X_trte, Y_trte = tools.seg2XY(SegmentsTrTe)
    X_val, Y_val = tools.seg2XY(SegmentsVal)
    
    T = X_trte.shape[1]
    C = X_trte.shape[2]
    input_shape = (T, C)

    ipath = f"{ROOT}/prior/op1/i_excluded_{eliminated_subject}-{Latent_N_Channels}-{Latent_Div_1}-{Latent_Div_2}"
    if tag != '':
        ipath += ('-tag_' + tag)
    prior_model, ctx = tools.load_context(ipath)
    prior_model._name = "prior_op2"

    # Create prior with only D part trainable
    if k_d > 0:
        prior_d_model = tools.refcopy_model(prior_model)
        for layer in prior_d_model.layers:
            if layer.name[0:3] in ("dec", "enc"):
                layer.trainable = True
            else:
                layer.trainable = False
        prior_d_model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])

    # Create prior with only Det part trainable
    if k_det > 0:
        prior_det_model = tools.refcopy_model(prior_model)
        for layer in prior_det_model.layers:
            if layer.name[0:3] in ("dec", "enc"):
                layer.trainable = False
            else:
                layer.trainable = True
        prior_det_model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])

    
    Acc_Tr_D = []
    Acc_Ev_D = []
    Acc_Tr_Det = []
    Acc_Ev_Det = []
    Acc_Val = []
    
    for i in range(N_epochs_fine_tune):
        print(f"Iteration {i+1}/{N_epochs_fine_tune}:")
        for _ in range(k_det):
            dHist = prior_det_model.fit(X_trte, Y_trte, validation_split=val_split, batch_size=30, shuffle=True, epochs=1)
            Acc_Tr_Det.extend(dHist.history["accuracy"])
            Acc_Ev_Det.extend(dHist.history["val_accuracy"])
            acc_val = tools.measure_classification_acc_onehot(prior_model, X_val, Y_val)
            Acc_Val.append(acc_val)
        for _ in range(k_d):
            dHist = prior_d_model.fit(X_trte, Y_trte, validation_split=val_split, batch_size=30, shuffle=True, epochs=1)
            Acc_Tr_D.extend(dHist.history["accuracy"])
            Acc_Ev_D.extend(dHist.history["val_accuracy"])
            acc_val = tools.measure_classification_acc_onehot(prior_model, X_val, Y_val)
            Acc_Val.append(acc_val)


    pname = f"{ROOT}/prior/op2/i_excluded_{eliminated_subject}-{Latent_N_Channels}-{Latent_Div_1}-{Latent_Div_2}"
    if tag != '':
        pname += ('-tag_' + tag)
    prior_model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])
    tools.save_context(prior_model, {"D": Acc_Tr_D, "Det": Acc_Tr_Det}, {"D": Acc_Ev_D, "Det": Acc_Ev_Det}, Acc_Val = Acc_Val, project_name=pname, monitor=False)

    print("Demod training history")
    if len(Acc_Tr_D) > 0:
        tools.monitor_training_history(Acc_Tr_D, Acc_Ev_D)

    print("Dec training history")
    if len(Acc_Tr_Det) > 0:
        tools.monitor_training_history(Acc_Tr_Det, Acc_Ev_Det)

    print("Validation acc")
    tools.monitor_training_history(Acc_Val, Acc_Val)
    
    KB.clear_session()

    return

def iterate_posterior(
        subject,
        eliminated_subject, 
        Latent_N_Channels, 
        Latent_Div_1, 
        Latent_Div_2, 
        N_epochs_finetune_cfier, 
        validation_split, 
        FT_LTI, 
        FT_Spatial, 
        FT_Cfier, 
        ideal_learning: bool = False, 
        tag: str = '', 
        MXXModels: list= None, 
        learning_rate: float = 5e-5,
        cv_k: int = 0,
        exp_name: str = "unknown_exp"
        ):
    tools.log(f"posterir iteration started for subject: {subject} / eliminated subject: {eliminated_subject} / cfier: {FT_Cfier} / lti: {FT_LTI} / spatial: {FT_Spatial}")
    ROOT = pepath(cv_k, exp_name)
    DATA_PATH = cv_select_k_fold(cv_k)
    preSplitPath = DATA_PATH
    SubSegmentsRaw = tools.load_segments('BCI_COMP_IV_2b', shuffle=True, filter_invalids=True, multiplex_subjects=True, splitSegments=preSplitPath)
    Fs = 250

    print(SubSegmentsRaw, flush=True)

    SubSegmentsRawTrTe = SubSegmentsRaw['tr'][subject]
    SubSegmentsRawTrTe.extend(SubSegmentsRaw['te'][subject])
    SubSegmentsRawVal = SubSegmentsRaw['val'][subject]

    # Load models
    prior_op1_path = f"{ROOT}/prior/op1/i_excluded_{eliminated_subject}-{Latent_N_Channels}-{Latent_Div_1}-{Latent_Div_2}"
    prior_op2_path = f"{ROOT}/prior/op2/i_excluded_{eliminated_subject}-{Latent_N_Channels}-{Latent_Div_1}-{Latent_Div_2}"
    if tag != '':
        prior_op1_path += ('-tag_' + tag)
        prior_op2_path += ('-tag_' + tag)
    if MXXModels is not None and len(MXXModels) == 1:
        if MXXModels[0] == "M1" or MXXModels[0] == "M11":
            prior_op2_path = prior_op1_path
        elif MXXModels[0] == "M2" or MXXModels[0] == "M22":
            prior_op1_path = prior_op2_path
    pr1, _ = tools.load_context(prior_op1_path)
    pr2, _ = tools.load_context(prior_op2_path)

    # Get the data regen model (the channel from edge device to cloud with data compression)
    if not ideal_learning:
        regen_model = _get_preproc_model(pr1)

    # Data reload
    X_raw_trte, Y_trte = tools.seg2XY(SubSegmentsRawTrTe)
    X_raw_val, Y_val = tools.seg2XY(SubSegmentsRawVal)

    # Regenrate data over to-cloud channel
    if not ideal_learning:
        X_regen_trte = regen_model.predict(X_raw_trte)
        X_regen_val = regen_model.predict(X_raw_val)
    else:
        X_regen_trte = X_raw_trte
        X_regen_val = X_raw_val

    MXXs = _create_Posterior_MXX_models(pr1, pr2, False)
    if MXXModels is None:
        MXXModels = list(MXXs.keys())
    for mxx, posterior_model in MXXs.items():
        if not mxx in MXXModels:
            continue
        opt = KO.Adam(learning_rate=learning_rate)
        print('---------------------------')
        print(f"Mxx model: {mxx}")
        # Setup the model's trainable layers
        for layer in posterior_model.layers:
            layer.trainable = False
            if layer.name.startswith("LTI-BP") and FT_LTI:
                layer.trainable = True
            if layer.name.startswith("LTI-Spatial") and FT_Spatial:
                layer.trainable = True
            if layer.name.startswith("Cfier") and FT_Cfier:
                layer.trainable = True
        posterior_model.compile(optimizer=opt, loss='categorical_crossentropy', metrics=['accuracy'])
        posterior_model.summary()
        
        # Fine-Tune and save history
        Acc_Regen_Tr = []
        Acc_Regen_Te = []
        Acc_Regen_Val = []
        Acc_Raw_Val = []
        for i in range(N_epochs_finetune_cfier):
            print("\r                        \r\t%d / %d" % (i, N_epochs_finetune_cfier), end='')
            dHist= posterior_model.fit(X_regen_trte, Y_trte, epochs=1, batch_size=30, validation_split=validation_split, shuffle=True, verbose=0)
            Acc_Regen_Tr.extend(dHist.history['accuracy'])
            Acc_Regen_Te.extend(dHist.history['val_accuracy'])
            acc_regen_val = tools.measure_classification_acc_onehot(posterior_model, X_regen_val, Y_val)
            acc_raw_val = tools.measure_classification_acc_onehot(posterior_model, X_raw_val, Y_val)
            Acc_Regen_Val.append(acc_regen_val)
            Acc_Raw_Val.append(acc_raw_val)
        posterior_path = f"{ROOT}/posterior/{mxx}/i_excluded_{eliminated_subject}-{Latent_N_Channels}-{Latent_Div_1}-{Latent_Div_2}_ft-{subject}-{FT_LTI}-{FT_Spatial}-{FT_Cfier}"
        if ideal_learning:
            posterior_path += "-idealLearning"
        if tag != '':
            posterior_path += ('-tag_' + tag)
        tools.save_context(posterior_model, Acc_Regen_Tr, Acc_Regen_Te, posterior_path, Acc_Raw_Val=Acc_Raw_Val, Acc_Regen_Val=Acc_Regen_Val)
        print("Performance on Regen Data")
        tools.monitor_training_history(Acc_Regen_Tr, Acc_Regen_Te)
        print("Performance on Val Data")
        tools.monitor_training_history(Acc_Raw_Val, Acc_Regen_Val)
    KB.clear_session()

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


tools._imp_send_sms = False  # False when I am in front of the screen!
#tools._log_send_messenger = False  # False when I don't have net

tools.imp_log("Alright!")
