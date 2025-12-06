"""
Script para evaluar y extraer métricas de ambos modelos
Genera un archivo JSON con las métricas finales
"""

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras.preprocessing.image import ImageDataGenerator
import json
import numpy as np

# Configuración
IMG_SIZE = 224
BATCH_SIZE = 16


def evaluar_modelo(modelo_path, nombre_modelo):
    """Evalúa un modelo y retorna sus métricas"""

    print(f"\n{'=' * 50}")
    print(f"Evaluando: {nombre_modelo}")
    print('=' * 50)

    # Cargar modelo
    modelo = keras.models.load_model(modelo_path)

    # Preparar datos de validación
    val_datagen = ImageDataGenerator(rescale=1. / 255)
    val_generator = val_datagen.flow_from_directory(
        'dataset/validation',
        target_size=(IMG_SIZE, IMG_SIZE),
        batch_size=BATCH_SIZE,
        class_mode='categorical',
        shuffle=False
    )

    # Evaluar
    print("Evaluando en conjunto de validación...")
    loss, accuracy = modelo.evaluate(val_generator, verbose=0)

    # Predicciones para más métricas
    print("Generando predicciones...")
    y_pred = modelo.predict(val_generator, verbose=0)
    y_pred_classes = np.argmax(y_pred, axis=1)
    y_true = val_generator.classes

    # Calcular métricas adicionales
    from sklearn.metrics import precision_score, recall_score, f1_score, confusion_matrix

    precision = precision_score(y_true, y_pred_classes, average='weighted')
    recall = recall_score(y_true, y_pred_classes, average='weighted')
    f1 = f1_score(y_true, y_pred_classes, average='weighted')
    conf_matrix = confusion_matrix(y_true, y_pred_classes)

    # Calcular accuracy por clase
    accuracy_por_clase = {}
    class_names = list(val_generator.class_indices.keys())
    for i, clase in enumerate(class_names):
        mask = y_true == i
        if mask.sum() > 0:
            acc_clase = (y_pred_classes[mask] == i).sum() / mask.sum()
            accuracy_por_clase[clase] = float(acc_clase)

    metricas = {
        'modelo': nombre_modelo,
        'accuracy': float(accuracy),
        'loss': float(loss),
        'precision': float(precision),
        'recall': float(recall),
        'f1_score': float(f1),
        'accuracy_por_clase': accuracy_por_clase,
        'matriz_confusion': conf_matrix.tolist(),
        'total_muestras': len(y_true),
        'clases': class_names
    }

    # Mostrar resultados
    print(f"\n✓ Accuracy: {accuracy * 100:.2f}%")
    print(f"✓ Loss: {loss:.4f}")
    print(f"✓ Precision: {precision * 100:.2f}%")
    print(f"✓ Recall: {recall * 100:.2f}%")
    print(f"✓ F1-Score: {f1 * 100:.2f}%")
    print(f"\nAccuracy por clase:")
    for clase, acc in accuracy_por_clase.items():
        print(f"  • {clase}: {acc * 100:.2f}%")

    return metricas


def main():
    print("=" * 50)
    print("EXTRACCIÓN DE MÉTRICAS DE MODELOS")
    print("=" * 50)

    # Evaluar CNN
    metricas_cnn = evaluar_modelo(
        'modelos_entrenados/cnn_mejor_modelo.h5',
        'CNN Personalizada'
    )

    # Evaluar Transfer Learning
    metricas_transfer = evaluar_modelo(
        'modelos_entrenados/transfer_mejor_modelo.h5',
        'Transfer Learning (MobileNetV2)'
    )

    # Guardar métricas
    metricas_completas = {
        'cnn': metricas_cnn,
        'transfer': metricas_transfer
    }

    with open('modelos_entrenados/metricas.json', 'w', encoding='utf-8') as f:
        json.dump(metricas_completas, f, indent=2, ensure_ascii=False)

if __name__ == "__main__":
    main()