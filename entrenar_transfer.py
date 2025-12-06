"""
Modelo 2: Transfer Learning con MobileNetV2
Usa pesos pre-entrenados en ImageNet y fine-tuning
"""

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.preprocessing.image import ImageDataGenerator
import matplotlib.pyplot as plt
from pathlib import Path

# Configuración
IMG_SIZE = 224
BATCH_SIZE = 16
EPOCHS = 100
LEARNING_RATE = 0.0001


def crear_modelo_transfer():
    """Crea modelo usando Transfer Learning con MobileNetV2"""

    # Cargar MobileNetV2 pre-entrenado (sin la capa superior)
    base_model = MobileNetV2(
        input_shape=(IMG_SIZE, IMG_SIZE, 3),
        include_top=False,
        weights='imagenet'
    )

    # Congelar las capas base inicialmente
    base_model.trainable = False

    # Construir el modelo completo
    model = keras.Sequential([
        base_model,
        layers.GlobalAveragePooling2D(),
        layers.BatchNormalization(),
        layers.Dropout(0.5),
        layers.Dense(256, activation='relu'),
        layers.BatchNormalization(),
        layers.Dropout(0.3),
        layers.Dense(128, activation='relu'),
        layers.Dropout(0.2),
        layers.Dense(2, activation='softmax')
    ])

    return model, base_model


def preparar_datos():
    """Prepara los generadores de datos"""

    train_dir = "dataset/train"
    val_dir = "dataset/validation"

    # Data augmentation más agresivo
    train_datagen = ImageDataGenerator(
        rescale=1. / 255,
        rotation_range=45,
        width_shift_range=0.3,
        height_shift_range=0.3,
        shear_range=0.2,
        zoom_range=0.3,
        horizontal_flip=True,
        vertical_flip=True,
        brightness_range=[0.7, 1.3],
        fill_mode='nearest'
    )

    val_datagen = ImageDataGenerator(rescale=1. / 255)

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


def graficar_resultados(history, save_path="modelos_entrenados/transfer_history.png"):
    """Grafica resultados del entrenamiento"""

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

    # Accuracy
    ax1.plot(history.history['accuracy'], label='Train Accuracy', linewidth=2)
    ax1.plot(history.history['val_accuracy'], label='Val Accuracy', linewidth=2)
    ax1.set_title('Accuracy - Transfer Learning (MobileNetV2)', fontsize=14, fontweight='bold')
    ax1.set_xlabel('Época')
    ax1.set_ylabel('Accuracy')
    ax1.legend()
    ax1.grid(True, alpha=0.3)

    # Loss
    ax2.plot(history.history['loss'], label='Train Loss', linewidth=2)
    ax2.plot(history.history['val_loss'], label='Val Loss', linewidth=2)
    ax2.set_title('Loss - Transfer Learning (MobileNetV2)', fontsize=14, fontweight='bold')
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
    print("ENTRENAMIENTO: TRANSFER LEARNING (MobileNetV2)")
    print("=" * 60)

    Path("modelos_entrenados").mkdir(exist_ok=True)

    # Preparar datos
    print("\n📁 Cargando dataset...")
    train_gen, val_gen = preparar_datos()

    print(f"✓ Imágenes de entrenamiento: {train_gen.samples}")
    print(f"✓ Imágenes de validación: {val_gen.samples}")
    print(f"✓ Clases: {list(train_gen.class_indices.keys())}")

    # Crear modelo
    print("\n🏗️ Construyendo modelo Transfer Learning...")
    model, base_model = crear_modelo_transfer()

    # Fase 1: Entrenar solo las capas superiores
    print("\n📚 FASE 1: Entrenando capas superiores (base congelada)")
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=LEARNING_RATE),
        loss='categorical_crossentropy',
        metrics=['accuracy']
    )

    model.summary()

    callbacks_fase1 = [
        keras.callbacks.EarlyStopping(
            monitor='val_accuracy',
            patience=8,
            restore_best_weights=True,
            verbose=1
        ),
        keras.callbacks.ReduceLROnPlateau(
            monitor='val_loss',
            factor=0.5,
            patience=4,
            min_lr=1e-7,
            verbose=1
        )
    ]

    history_fase1 = model.fit(
        train_gen,
        epochs=20,
        validation_data=val_gen,
        callbacks=callbacks_fase1,
        verbose=1
    )

    # Fase 2: Fine-tuning (descongelar últimas capas)
    print("\n" + "=" * 60)
    print("📚 FASE 2: Fine-tuning (descongelando últimas 30 capas)")
    print("=" * 60)

    base_model.trainable = True
    # Congelar todas excepto las últimas 30 capas
    for layer in base_model.layers[:-30]:
        layer.trainable = False

    # Recompilar con learning rate más bajo
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=LEARNING_RATE / 10),
        loss='categorical_crossentropy',
        metrics=['accuracy']
    )

    callbacks_fase2 = [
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
            min_lr=1e-8,
            verbose=1
        ),
        keras.callbacks.ModelCheckpoint(
            'modelos_entrenados/transfer_mejor_modelo.h5',
            monitor='val_accuracy',
            save_best_only=True,
            verbose=1
        )
    ]

    history_fase2 = model.fit(
        train_gen,
        epochs=EPOCHS,
        validation_data=val_gen,
        callbacks=callbacks_fase2,
        verbose=1
    )

    # Guardar modelo final
    model.save('modelos_entrenados/transfer_modelo_final.h5')

    # Evaluación final
    print("\n" + "=" * 60)
    print("EVALUACIÓN FINAL")
    print("=" * 60)

    val_loss, val_acc = model.evaluate(val_gen, verbose=0)
    print(f"✓ Accuracy en Validación: {val_acc * 100:.2f}%")
    print(f"✓ Loss en Validación: {val_loss:.4f}")

    # Combinar historiales para graficar
    combined_history = keras.callbacks.History()
    combined_history.history = {}
    for key in history_fase1.history.keys():
        combined_history.history[key] = (history_fase1.history[key] +
                                         history_fase2.history[key])

    graficar_resultados(combined_history)



if __name__ == "__main__":
    main()