import os
import tensorflow as tf
import numpy as np


DATA_DIR = "/kaggle/input/datasets/arunrk7/surface-crack-detection"
WORKING_DIR = '/kaggle/working'
SEVERITY_DIR = os.path.join(WORKING_DIR, 'severity_dataset')

IMG_SIZE = (224, 224)
NUM_CLASSES = 4

BATCH_SIZE = 32
EPOCHS = 30
LEARNING_RATE = 1e-4
SEED = 42

SEVERITY_CLASSES = {
    'no_crack': 0,
    'minor_crack': 1,
    'moderate_crack': 2,
    'severe_crack': 3
}

CLASS_NAMES = ['No Crack', 'Minor Crack', 'Moderate Crack', 'Severe Crack']

def init_seeds():
    tf.random.set_seed(SEED)
    np.random.seed(SEED)
