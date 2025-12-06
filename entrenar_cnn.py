"""
Modelo 1: CNN Personalizada desde cero
Arquitectura: 4 bloques convolucionales + Dropout + Dense layers
"""

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
from tensorflow.keras.preprocessing.image import ImageDataGenerator
import matplotlib.pyplot as plt
import numpy as np
import os
from pathlib import Path

# Configuración
IMG_SIZE = 224
BATCH_SIZE = 16
EPOCHS = 100
LEARNING_RATE = 0.001

def crear_modelo_cnn():
    """Crea una CNN personalizada con 4 bloques convolucionales"""

    model = keras.Sequential([
        # Bloque 1
        layers.Conv2D(32, (3, 3), activation='relu', input_shape=(IMG_SIZE, IMG_SIZE, 3)),
        layers.BatchNormalization(),
        layers.MaxPooling2D((2, 2)),
        layers.Dropout(0.2),

        # Bloque 2
        layers.Conv2D(64, (3, 3), activation='relu'),
        layers.BatchNormalization(),
        layers.MaxPooling2D((2, 2)),
        layers.Dropout(0.2),

        # Bloque 3
        layers.Conv2D(128, (3, 3), activation='relu'),
        layers.BatchNormalization(),
        layers.MaxPooling2D((2, 2)),
        layers.Dropout(0.3),

        # Bloque 4
        layers.Conv2D(256, (3, 3), activation='relu'),
        layers.BatchNormalization(),
        layers.MaxPooling2D((2, 2)),
        layers.Dropout(0.3),

        # Capas densas
        layers.Flatten(),
        layers.Dense(512, activation='relu'),
        layers.BatchNormalization(),
        layers.Dropout(0.5),
        layers.Dense(256, activation='relu'),
        layers.Dropout(0.4),
        layers.Dense(2, activation='softmax')  # 2 clases
    ])

    return model

def preparar_datos():
    """Prepara los generadores de datos con data augmentation"""

    train_dir = "dataset/train"
    val_dir = "dataset/validation"

    # Data augmentation para entrenamiento
    train_datagen = ImageDataGenerator(
        rescale=1./255,
        rotation_range=40,
        width_shift_range=0.2,
        height_shift_range=0.2,
        shear_range=0.2,
        zoom_range=0.2,
        horizontal_flip=True,
        vertical_flip=True,
        fill_mode='nearest'
    )

    # Solo rescalado para validación
    val_datagen = ImageDataGenerator(rescale=1./255)

    train_generator = train_datagen.flow_from_directory(
        train_dir,
        target_size=(IMG_SIZE, IMG_SIZE),
        batch_size=BATCH_SIZE,
        class_mode='categorical',
        shuffle=True
    )

    val_generator = val_datagen.flow_from_directory(
        val_dir,
        target_size=(IMG_SIZE, IMG_SIZE),
        batch_size=BATCH_SIZE,
        class_mode='categorical',
        shuffle=False
    )

    return train_generator, val_generator

def graficar_resultados(history, save_path="modelos_entrenados/cnn_history.png"):
    """Grafica accuracy y loss del entrenamiento"""

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

    # Accuracy
    ax1.plot(history.history['accuracy'], label='Train Accuracy', linewidth=2)
    ax1.plot(history.history['val_accuracy'], label='Val Accuracy', linewidth=2)
    ax1.set_title('Accuracy - CNN Personalizada', fontsize=14, fontweight='bold')
    ax1.set_xlabel('Época')
    ax1.set_ylabel('Accuracy')
    ax1.legend()
    ax1.grid(True, alpha=0.3)

    # Loss
    ax2.plot(history.history['loss'], label='Train Loss', linewidth=2)
    ax2.plot(history.history['val_loss'], label='Val Loss', linewidth=2)
    ax2.set_title('Loss - CNN Personalizada', fontsize=14, fontweight='bold')
    ax2.set_xlabel('Época')
    ax2.set_ylabel('Loss')
    ax2.legend()
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    print(f"📊 Gráficas guardadas en: {save_path}")
    plt.show()

def main():
    print("=" * 60)
    print("ENTRENAMIENTO: CNN PERSONALIZADA")
    print("=" * 60)

    # Crear carpeta para modelos
    Path("modelos_entrenados").mkdir(exist_ok=True)

    # Preparar datos
    print("\n📁 Cargando dataset...")
    train_gen, val_gen = preparar_datos()

    print(f"✓ Imágenes de entrenamiento: {train_gen.samples}")
    print(f"✓ Imágenes de validación: {val_gen.samples}")
    print(f"✓ Clases: {list(train_gen.class_indices.keys())}")

    # Crear modelo
    print("\n🏗️ Construyendo modelo CNN...")
    model = crear_modelo_cnn()

    # Compilar
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=LEARNING_RATE),
        loss='categorical_crossentropy',
        metrics=['accuracy']
    )

    # Mostrar arquitectura
    model.summary()

    # Callbacks
    callbacks = [
        keras.callbacks.EarlyStopping(
            monitor='val_accuracy',
            patience=10,
            restore_best_weights=True,
            verbose=1
        ),
        keras.callbacks.ReduceLROnPlateau(
            monitor='val_loss',
            factor=0.5,
            patience=5,
            min_lr=1e-7,
            verbose=1
        ),
        keras.callbacks.ModelCheckpoint(
            'modelos_entrenados/cnn_mejor_modelo.h5',
            monitor='val_accuracy',
            save_best_only=True,
            verbose=1
        )
    ]

    # Entrenar
    print(f"\n🚀 Iniciando entrenamiento ({EPOCHS} épocas)...")
    print("=" * 60)

    history = model.fit(
        train_gen,
        epochs=EPOCHS,
        validation_data=val_gen,
        callbacks=callbacks,
        verbose=1
    )

    # Guardar modelo final
    model.save('modelos_entrenados/cnn_modelo_final.h5')

    # Evaluación final
    print("\n" + "=" * 60)
    print("EVALUACIÓN FINAL")
    print("=" * 60)

    val_loss, val_acc = model.evaluate(val_gen, verbose=0)
    print(f"✓ Accuracy en Validación: {val_acc*100:.2f}%")
    print(f"✓ Loss en Validación: {val_loss:.4f}")

    # Graficar resultados
    graficar_resultados(history)


if __name__ == "__main__":
    main()