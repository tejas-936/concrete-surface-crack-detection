import os
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import classification_report, confusion_matrix, cohen_kappa_score
from tensorflow import keras

import config
from loss import weighted_ordinal_loss

def run_evaluation(model_path, val_generator):
    custom_objects = {'loss': weighted_ordinal_loss(num_classes=config.NUM_CLASSES)}
    model = keras.models.load_model(model_path, custom_objects=custom_objects)

    print("\nEvaluating model on target validation partition...")
    results = model.evaluate(val_generator, verbose=1)

    print(f"\nFinal Validation Summary:")
    print(f"  Accuracy  : {results[1]:.4f}")
    print(f"  Precision : {results[2]:.4f}")
    print(f"  Recall    : {results[3]:.4f}")
    print(f"  AUC       : {results[4]:.4f}")

    val_generator.reset()
    y_pred_probs = model.predict(val_generator, verbose=1)
    y_pred = np.argmax(y_pred_probs, axis=1)
    y_true = val_generator.classes

    class_labels = list(val_generator.class_indices.keys())

    print("\nDetailed Per-Class Performance:")
    print(classification_report(y_true, y_pred, target_names=class_labels))

    kappa = cohen_kappa_score(y_true, y_pred, weights='quadratic')
    print(f"Quadratic Weighted Kappa Score: {kappa:.4f}")

    cm = confusion_matrix(y_true, y_pred)
    cm_percent = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis] * 100

    fig, axes = plt.subplots(1, 2, figsize=(16, 6))

    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=class_labels, yticklabels=class_labels, ax=axes[0])
    axes[0].set_title('Confusion Matrix (Absolute Occurrences)', fontweight='bold')
    axes[0].set_ylabel('Ground Truth')
    axes[0].set_xlabel('Model Inferences')

    sns.heatmap(cm_percent, annot=True, fmt='.1f', cmap='Blues', xticklabels=class_labels, yticklabels=class_labels, ax=axes[1])
    axes[1].set_title('Confusion Matrix (Normalized Percentages)', fontweight='bold')
    axes[1].set_ylabel('Ground Truth')
    axes[1].set_xlabel('Model Inferences')

    plt.tight_layout()
    plt.savefig(os.path.join(config.WORKING_DIR, 'confusion_matrix_production.png'), dpi=150)
    print("Metrics plots saved to disk.")

if __name__ == "__main__":
    from data_loader import get_generators
    _, val_g = get_generators()
    target_model = os.path.join(config.WORKING_DIR, 'best_model_phase2.keras')
    if os.path.exists(target_model):
        run_evaluation(target_model, val_g)
    else:
        print("model file missing (train.py not run yet)")
