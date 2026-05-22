import os
import pickle
import numpy as np
from sklearn.utils.class_weight import compute_class_weight
from tensorflow import keras
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau, ModelCheckpoint

import config
from data_loader import get_generators
from loss import weighted_ordinal_loss
from model import build_multiscale_resnet

def run_training_pipeline():
    config.init_seeds()

    train_gen, val_gen = get_generators()

    class_weights_array = compute_class_weight(
        class_weight='balanced',
        classes=np.unique(train_gen.classes),
        y=train_gen.classes
    )
    class_weights = dict(enumerate(class_weights_array))

    model, base_model = build_multiscale_resnet(
        input_shape=(config.IMG_SIZE[0], config.IMG_SIZE[1], 3),
        num_classes=config.NUM_CLASSES
    )

    ordinal_loss = weighted_ordinal_loss(num_classes=config.NUM_CLASSES)

    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=config.LEARNING_RATE),
        loss=ordinal_loss,
        metrics=['accuracy', keras.metrics.Precision(name='precision'), keras.metrics.Recall(name='recall'), keras.metrics.AUC(name='auc')]
    )

    callbacks_p1 = [
        EarlyStopping(monitor='val_accuracy', patience=5, restore_best_weights=True, verbose=1),
        ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=3, min_lr=1e-7, verbose=1),
        ModelCheckpoint(os.path.join(config.WORKING_DIR, 'best_model_phase1.keras'), monitor='val_accuracy', save_best_only=True, verbose=1)
    ]

    history_p1 = model.fit(
        train_gen,
        steps_per_epoch=len(train_gen) // 2,
        epochs=10,
        validation_data=val_gen,
        validation_steps=len(val_gen) // 2,
        class_weight=class_weights,
        callbacks=callbacks_p1,
        verbose=1
    )

    with open(os.path.join(config.WORKING_DIR, 'history_phase1.pkl'), 'wb') as f:
        pickle.dump(history_p1.history, f)

    base_model.trainable = True
    for layer in base_model.layers[:-30]:
        layer.trainable = False

    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=config.LEARNING_RATE / 10),
        loss=ordinal_loss,
        metrics=['accuracy', keras.metrics.Precision(name='precision'), keras.metrics.Recall(name='recall'), keras.metrics.AUC(name='auc')]
    )

    callbacks_p2 = [
        EarlyStopping(monitor='val_accuracy', patience=5, restore_best_weights=True, verbose=1),
        ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=3, min_lr=1e-7, verbose=1),
        ModelCheckpoint(os.path.join(config.WORKING_DIR, 'best_model_phase2.keras'), monitor='val_accuracy', save_best_only=True, verbose=1)
    ]

    history_p2 = model.fit(
        train_gen,
        steps_per_epoch=len(train_gen) // 2,
        epochs=config.EPOCHS,
        validation_data=val_gen,
        validation_steps=len(val_gen) // 2,
        class_weight=class_weights,
        callbacks=callbacks_p2,
        verbose=1
    )

    with open(os.path.join(config.WORKING_DIR, 'history_phase2.pkl'), 'wb') as f:
        pickle.dump(history_p2.history, f)

    print("\nTraining completed. Best weights exported to runtime directories.")
    return model, val_gen

if __name__ == "__main__":
    run_training_pipeline()
