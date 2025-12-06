"""
Script para organizar el dataset en train/validation
Divide automáticamente 80% train, 20% validation
"""

import os
import shutil
from pathlib import Path
import random


def preparar_dataset(origen_planta1, origen_planta2, nombre_planta1="planta1", nombre_planta2="planta2"):
    """
    Organiza las imágenes en la estructura train/validation
    """

    # Crear estructura de carpetas
    base_dir = Path("dataset")
    train_dir = base_dir / "train"
    val_dir = base_dir / "validation"

    for directorio in [train_dir / nombre_planta1, train_dir / nombre_planta2,
                       val_dir / nombre_planta1, val_dir / nombre_planta2]:
        directorio.mkdir(parents=True, exist_ok=True)

    # Procesar cada planta
    for origen, nombre_clase in [(origen_planta1, nombre_planta1),
                                 (origen_planta2, nombre_planta2)]:

        # Obtener todas las imágenes
        imagenes = [f for f in os.listdir(origen)
                    if f.lower().endswith(('.jpg', '.jpeg', '.png', '.bmp'))]

        print(f"\n{nombre_clase}: {len(imagenes)} imágenes encontradas")

        # Mezclar aleatoriamente
        random.shuffle(imagenes)

        # Dividir 80-20
        split_idx = int(len(imagenes) * 0.8)
        train_imgs = imagenes[:split_idx]
        val_imgs = imagenes[split_idx:]

        # Copiar imágenes de entrenamiento
        for i, img in enumerate(train_imgs):
            src = os.path.join(origen, img)
            dst = train_dir / nombre_clase / f"{nombre_clase}_train_{i:03d}.jpg"
            shutil.copy2(src, dst)

        # Copiar imágenes de validación
        for i, img in enumerate(val_imgs):
            src = os.path.join(origen, img)
            dst = val_dir / nombre_clase / f"{nombre_clase}_val_{i:03d}.jpg"
            shutil.copy2(src, dst)

        print(f"  ✓ Train: {len(train_imgs)} imágenes")
        print(f"  ✓ Validation: {len(val_imgs)} imágenes")

    print(f"\n✅ Dataset preparado en: {base_dir.absolute()}")
    print(f"   Train: {train_dir}")
    print(f"   Validation: {val_dir}")


if __name__ == "__main__":
    # CONFIGURACIÓN: Ajusta estas rutas según tus carpetas

    # Opción 1: Si tienes carpetas separadas
    origen_planta1 = "planta1_fotos"  # Cambia por tu ruta
    origen_planta2 = "planta2_fotos"  # Cambia por tu ruta

    # Nombres de las clases (puedes personalizarlos)
    nombre_planta1 = "Amaranthus viridis"
    nombre_planta2 = "Lipandra Polysperma"

    print("=" * 50)
    print("PREPARACIÓN DE DATASET")
    print("=" * 50)

    # Verificar que existen las carpetas
    if not os.path.exists(origen_planta1):
        print(f"❌ ERROR: No se encuentra la carpeta '{origen_planta1}'")
        print(f"   Créala y pon ahí las fotos de la primera planta")
        exit(1)

    if not os.path.exists(origen_planta2):
        print(f"❌ ERROR: No se encuentra la carpeta '{origen_planta2}'")
        print(f"   Créala y pon ahí las fotos de la segunda planta")
        exit(1)

    # Ejecutar preparación
    preparar_dataset(origen_planta1, origen_planta2, nombre_planta1, nombre_planta2)
