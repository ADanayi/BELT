# BELT

This is the repository for the "Bayesian Edge Cloud Architecture" BELT. The repository is structured as follows:
1. If you want to run the codes that support the paper, start from the following section.

# Dataset
The dataset is available in GDF [Click here to open the link to the dataset](https://drive.google.com/file/d/1bbud31il9h6P1Dp5jG9wiTGbOcZ0Ox6S/view?usp=drive_link).


# Original paper experiments
**Step 1:** Use `segmentation.ipynb` notebook to parse Graz datasets (both) and create data segments. *If you want to parse data without understanding the method, just skip to `Dataset Preparation` section and execute the notebook from there.*

**Step 2:** As explained in the paper, we have used Generative Adversarial Networks (GAN) to provide data augmentation. To train the GAN, the `train_GAN.py` script should be executed. This script uses checkpoints. Consider the execution time is long.

**Step 3:** Prior model tests are given in `prior.ipynb`. This notebook also includes the part where we use different augmentation factor values.

**Step 4:** Posterior model tests are given in `posterior.ipynb`. It also includes partial tests (Frozen-LTI and Classifier-Only models.)

**Step 5:** Compressor tests are given in `compressor.ipynb`.

**Step 6:** Finally, model comparison with **EEGNET** is given in `model_comparison.ipynb`.

