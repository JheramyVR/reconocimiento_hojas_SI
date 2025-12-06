# 🌿 Programa: Reconocimiento de Hojas con Redes Neuronales

Sistema de clasificación de hojas usando dos arquitecturas de redes neuronales: CNN personalizada y Transfer Learning con MobileNetV2.

## 📋 Requisitos del Proyecto

- Dataset propio con mínimo 30 imágenes por clase (2 clases)
- 2 modelos diferentes de redes neuronales
- Evidencia fotográfica con integrante del equipo junto a cada planta
- Interfaz gráfica para pruebas

## 🚀 Instalación

1. **Instalar dependencias:**
```bash
pip install -r requirements.txt
```

## 📸 Preparación del Dataset

1. Crea dos carpetas con las fotos:
   - `planta1_fotos/` (30 imágenes)
   - `planta2_fotos/` (30 imágenes)

2. Ejecuta el script de preparación:
```bash
python preparar_dataset.py
```

Esto dividirá automáticamente las imágenes en 80% entrenamiento y 20% validación.

## 🧠 Entrenamiento de Modelos

### Modelo 1: CNN Personalizada

```bash
python entrenar_cnn.py
```

**Características:**
- 4 bloques convolucionales
- Batch Normalization y Dropout
- Data augmentation agresivo
- Early stopping y reducción de learning rate

### Modelo 2: Transfer Learning

```bash
python entrenar_transfer.py
```

**Características:**
- Base: MobileNetV2 pre-entrenada en ImageNet
- Fine-tuning en 2 fases
- Capas personalizadas superiores
- Learning rate adaptativo

## 🖥️ Interfaz Web

```bash
python app_dash.py
```

Abre tu navegador en: `http://127.0.0.1:8050`

**Funcionalidades:**
- Subir imágenes para clasificar
- Comparación lado a lado de ambos modelos
- Gráficos de confianza por clase
- Análisis de coincidencia entre modelos

## 📊 Resultados Esperados

Ambos modelos generan:
- Modelo entrenado (`.h5`)
- Métricas de validación

Típicamente Transfer Learning logra mejor accuracy debido a los pesos pre-entrenados.

## 🔍 Tecnologías Utilizadas

- **TensorFlow/Keras**: Desarrollo de modelos
- **MobileNetV2**: Transfer Learning
- **Dash**: Interfaz web interactiva
- **Plotly**: Visualizaciones
- **PIL/OpenCV**: Procesamiento de imágenes


## 👥 Autor

Jheramy Villanueva
