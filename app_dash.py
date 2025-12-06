"""
Interfaz Web con Dash para probar los modelos entrenados
Permite subir imágenes y comparar predicciones de ambos modelos
"""

import dash
from dash import dcc, html, Input, Output, State
import dash_bootstrap_components as dbc
import plotly.graph_objs as go
import base64
import io
from PIL import Image
import numpy as np
import tensorflow as tf
from tensorflow import keras
import json
from pathlib import Path

# Cargar modelos
print("Cargando modelos...")
try:
    modelo_cnn = keras.models.load_model('modelos_entrenados/cnn_mejor_modelo.h5')
    modelo_transfer = keras.models.load_model('modelos_entrenados/transfer_mejor_modelo.h5')
    print("✓ Modelos cargados correctamente")
except Exception as e:
    print(f"❌ Error al cargar modelos: {e}")
    print("Asegúrate de haber entrenado los modelos primero")
    exit(1)

# Cargar nombres de clases
train_dir = Path("dataset/train")
class_names = sorted([d.name for d in train_dir.iterdir() if d.is_dir()])
print(f"✓ Clases detectadas: {class_names}")

# Cargar métricas
metricas = None
try:
    with open('modelos_entrenados/metricas.json', 'r', encoding='utf-8') as f:
        metricas = json.load(f)
    print("✓ Métricas cargadas correctamente")
except:
    print("⚠️ No se encontraron métricas. Ejecuta 'python extraer_metricas.py' primero")

# Inicializar app
app = dash.Dash(__name__, external_stylesheets=[dbc.themes.BOOTSTRAP])
app.title = "Reconocimiento de Hojas"

# Layout
app.layout = dbc.Container([
    dbc.Row([
        dbc.Col([
            html.H1("🌿 Sistema de Reconocimiento de Hojas",
                   className="text-center text-success mb-3 mt-4"),
            html.H5("Comparación: CNN Personalizada vs Transfer Learning",
                   className="text-center text-muted mb-4")
        ])
    ]),

    # Sección de métricas
    dbc.Row([
        dbc.Col([
            dbc.Card([
                dbc.CardHeader(html.H5("📊 Métricas de los Modelos", className="text-white"),
                              style={"background-color": "#17a2b8"}),
                dbc.CardBody([
                    dbc.Row([
                        # CNN Personalizada
                        dbc.Col([
                            html.H5("🧠 CNN Personalizada", className="text-center mb-3",
                                   style={"color": "#17a2b8"}),
                            html.Div([
                                html.Table([
                                    html.Tbody([
                                        html.Tr([
                                            html.Td(html.Strong("Accuracy:"), style={"width": "50%"}),
                                            html.Td(f"{metricas['cnn']['accuracy']*100:.2f}%" if metricas else "N/A",
                                                   className="text-success fw-bold")
                                        ]),
                                        html.Tr([
                                            html.Td(html.Strong("Loss:")),
                                            html.Td(f"{metricas['cnn']['loss']:.4f}" if metricas else "N/A")
                                        ]),
                                        html.Tr([
                                            html.Td(html.Strong("Precision:")),
                                            html.Td(f"{metricas['cnn']['precision']*100:.2f}%" if metricas else "N/A")
                                        ]),
                                        html.Tr([
                                            html.Td(html.Strong("Recall:")),
                                            html.Td(f"{metricas['cnn']['recall']*100:.2f}%" if metricas else "N/A")
                                        ]),
                                        html.Tr([
                                            html.Td(html.Strong("F1-Score:")),
                                            html.Td(f"{metricas['cnn']['f1_score']*100:.2f}%" if metricas else "N/A")
                                        ])
                                    ])
                                ], className="table table-sm table-hover"),
                                html.Hr(),
                                html.P(html.Strong("Accuracy por Clase:"), className="mb-2"),
                                html.Ul([
                                    html.Li(f"{clase}: {acc*100:.2f}%")
                                    for clase, acc in (metricas['cnn']['accuracy_por_clase'].items() if metricas else [])
                                ] if metricas else [html.Li("Ejecuta extraer_metricas.py")])
                            ])
                        ], width=6),

                        # Transfer Learning
                        dbc.Col([
                            html.H5("🔄 Transfer Learning", className="text-center mb-3",
                                   style={"color": "#6f42c1"}),
                            html.Div([
                                html.Table([
                                    html.Tbody([
                                        html.Tr([
                                            html.Td(html.Strong("Accuracy:"), style={"width": "50%"}),
                                            html.Td(f"{metricas['transfer']['accuracy']*100:.2f}%" if metricas else "N/A",
                                                   className="text-success fw-bold")
                                        ]),
                                        html.Tr([
                                            html.Td(html.Strong("Loss:")),
                                            html.Td(f"{metricas['transfer']['loss']:.4f}" if metricas else "N/A")
                                        ]),
                                        html.Tr([
                                            html.Td(html.Strong("Precision:")),
                                            html.Td(f"{metricas['transfer']['precision']*100:.2f}%" if metricas else "N/A")
                                        ]),
                                        html.Tr([
                                            html.Td(html.Strong("Recall:")),
                                            html.Td(f"{metricas['transfer']['recall']*100:.2f}%" if metricas else "N/A")
                                        ]),
                                        html.Tr([
                                            html.Td(html.Strong("F1-Score:")),
                                            html.Td(f"{metricas['transfer']['f1_score']*100:.2f}%" if metricas else "N/A")
                                        ])
                                    ])
                                ], className="table table-sm table-hover"),
                                html.Hr(),
                                html.P(html.Strong("Accuracy por Clase:"), className="mb-2"),
                                html.Ul([
                                    html.Li(f"{clase}: {acc*100:.2f}%")
                                    for clase, acc in (metricas['transfer']['accuracy_por_clase'].items() if metricas else [])
                                ] if metricas else [html.Li("Ejecuta extraer_metricas.py")])
                            ])
                        ], width=6)
                    ])
                ])
            ])
        ], width=12)
    ], className="mb-4"),

    # Sección de subir imagen
    dbc.Row([
        dbc.Col([
            dbc.Card([
                dbc.CardHeader(html.H4("📤 Subir Imagen de Hoja", className="text-white"),
                              style={"background-color": "#28a745"}),
                dbc.CardBody([
                    dcc.Upload(
                        id='upload-image',
                        children=html.Div([
                            html.Div([
                                html.I(className="fas fa-cloud-upload-alt fa-3x mb-3"),
                                html.Br(),
                                html.Span('🖼️ Arrastra una imagen aquí o ', style={"fontSize": "16px"}),
                                html.A('haz clic para seleccionar',
                                      style={"color": "#28a745", "fontWeight": "bold", "fontSize": "16px"})
                            ], style={"paddingTop": "30px"})
                        ]),
                        style={
                            'width': '100%',
                            'height': '120px',
                            'borderWidth': '3px',
                            'borderStyle': 'dashed',
                            'borderRadius': '10px',
                            'textAlign': 'center',
                            'borderColor': '#28a745',
                            'cursor': 'pointer',
                            'backgroundColor': '#f8f9fa',
                            'display': 'flex',
                            'alignItems': 'center',
                            'justifyContent': 'center'
                        },
                        multiple=False
                    ),
                    html.Div(id='output-image-upload', className="mt-3")
                ])
            ])
        ], width=12)
    ], className="mb-4"),

    # Resultados de predicciones
    dbc.Row([
        dbc.Col([
            dbc.Card([
                dbc.CardHeader(html.H5("🧠 CNN Personalizada", className="text-white"),
                              style={"background-color": "#17a2b8"}),
                dbc.CardBody([
                    html.Div(id='prediccion-cnn', children=[
                        html.P("⏳ Esperando imagen...", className="text-muted text-center")
                    ], className="text-center"),
                    dcc.Graph(id='grafico-cnn', style={'display': 'none'})
                ])
            ])
        ], width=6),

        dbc.Col([
            dbc.Card([
                dbc.CardHeader(html.H5("🔄 Transfer Learning (MobileNetV2)", className="text-white"),
                              style={"background-color": "#6f42c1"}),
                dbc.CardBody([
                    html.Div(id='prediccion-transfer', children=[
                        html.P("⏳ Esperando imagen...", className="text-muted text-center")
                    ], className="text-center"),
                    dcc.Graph(id='grafico-transfer', style={'display': 'none'})
                ])
            ])
        ], width=6)
    ], className="mb-4"),

    # Comparación
    dbc.Row([
        dbc.Col([
            dbc.Card([
                dbc.CardHeader(html.H5("📊 Comparación de Modelos")),
                dbc.CardBody([
                    html.Div(id='comparacion', children=[
                        html.P("📥 Sube una imagen para ver la comparación", className="text-muted text-center")
                    ])
                ])
            ])
        ])
    ]),

    html.Footer([
        html.Hr(className="mt-4"),
        html.P("Proyecto de Redes Neuronales - Reconocimiento de Hojas 🌿",
              className="text-center text-muted mb-3")
    ])

], fluid=True, style={"maxWidth": "1400px"})

def procesar_imagen(contents):
    """Procesa la imagen subida y la convierte a array numpy"""
    content_type, content_string = contents.split(',')
    decoded = base64.b64decode(content_string)
    img = Image.open(io.BytesIO(decoded))

    # Convertir a RGB si es necesario
    if img.mode != 'RGB':
        img = img.convert('RGB')

    # Redimensionar
    img = img.resize((224, 224))

    # Convertir a array y normalizar
    img_array = np.array(img) / 255.0
    img_array = np.expand_dims(img_array, axis=0)

    return img, img_array

def crear_grafico_prediccion(predicciones, class_names):
    """Crea gráfico de barras con las predicciones"""
    colores = ['#28a745' if p == max(predicciones[0]) else '#6c757d' for p in predicciones[0]]

    fig = go.Figure(data=[
        go.Bar(
            x=class_names,
            y=predicciones[0] * 100,
            marker_color=colores,
            text=[f'{p*100:.2f}%' for p in predicciones[0]],
            textposition='auto',
            textfont=dict(size=14, color='white')
        )
    ])

    fig.update_layout(
        yaxis_title="Confianza (%)",
        xaxis_title="",
        height=280,
        margin=dict(l=20, r=20, t=30, b=60),
        showlegend=False,
        yaxis=dict(range=[0, 100]),
        plot_bgcolor='rgba(0,0,0,0)',
        paper_bgcolor='rgba(0,0,0,0)'
    )

    return fig

@app.callback(
    [Output('output-image-upload', 'children'),
     Output('prediccion-cnn', 'children'),
     Output('grafico-cnn', 'figure'),
     Output('grafico-cnn', 'style'),
     Output('prediccion-transfer', 'children'),
     Output('grafico-transfer', 'figure'),
     Output('grafico-transfer', 'style'),
     Output('comparacion', 'children')],
    [Input('upload-image', 'contents')]
)
def actualizar_predicciones(contents):
    if contents is None:
        empty_fig = go.Figure()
        return (
            html.Div("📭 Ninguna imagen cargada", className="text-muted text-center"),
            html.P("⏳ Esperando imagen...", className="text-muted"),
            empty_fig, {'display': 'none'},
            html.P("⏳ Esperando imagen...", className="text-muted"),
            empty_fig, {'display': 'none'},
            html.P("📥 Sube una imagen para ver la comparación", className="text-muted text-center")
        )

    try:
        # Procesar imagen
        img, img_array = procesar_imagen(contents)

        # Predicciones
        pred_cnn = modelo_cnn.predict(img_array, verbose=0)
        pred_transfer = modelo_transfer.predict(img_array, verbose=0)

        # Clase predicha
        clase_cnn = class_names[np.argmax(pred_cnn)]
        confianza_cnn = np.max(pred_cnn) * 100

        clase_transfer = class_names[np.argmax(pred_transfer)]
        confianza_transfer = np.max(pred_transfer) * 100

        # Mostrar imagen
        imagen_display = html.Div([
            html.Img(src=contents, style={
                'maxWidth': '100%',
                'maxHeight': '350px',
                'borderRadius': '10px',
                'boxShadow': '0 4px 8px rgba(0,0,0,0.2)',
                'border': '3px solid #28a745'
            })
        ], className="text-center")

        # Resultados CNN
        resultado_cnn = html.Div([
            html.H3(f"🌿 {clase_cnn}", className="text-success mb-2 mt-3"),
            html.H4(f"Confianza: {confianza_cnn:.2f}%",
                   className="mb-3",
                   style={"color": "#17a2b8"})
        ])

        # Resultados Transfer
        resultado_transfer = html.Div([
            html.H3(f"🌿 {clase_transfer}", className="text-success mb-2 mt-3"),
            html.H4(f"Confianza: {confianza_transfer:.2f}%",
                   className="mb-3",
                   style={"color": "#6f42c1"})
        ])

        # Gráficos
        grafico_cnn = crear_grafico_prediccion(pred_cnn, class_names)
        grafico_transfer = crear_grafico_prediccion(pred_transfer, class_names)

        # Comparación
        coinciden = clase_cnn == clase_transfer

        if coinciden:
            icono = "✅"
            mensaje = "Ambos modelos coinciden en la predicción"
            color = "success"
        else:
            icono = "⚠️"
            mensaje = "Los modelos difieren en su predicción"
            color = "warning"

        mejor_modelo = "CNN Personalizada" if confianza_cnn > confianza_transfer else "Transfer Learning"
        diferencia = abs(confianza_cnn - confianza_transfer)

        comparacion = dbc.Alert([
            html.H4(f"{icono} {mensaje}", className="alert-heading"),
            html.Hr(),
            dbc.Row([
                dbc.Col([
                    html.P([
                        html.Strong("🧠 CNN Personalizada:"),
                        html.Br(),
                        f"Predicción: {clase_cnn}",
                        html.Br(),
                        f"Confianza: {confianza_cnn:.2f}%"
                    ])
                ], width=6),
                dbc.Col([
                    html.P([
                        html.Strong("🔄 Transfer Learning:"),
                        html.Br(),
                        f"Predicción: {clase_transfer}",
                        html.Br(),
                        f"Confianza: {confianza_transfer:.2f}%"
                    ])
                ], width=6)
            ]),
            html.Hr(),
            html.P([
                html.Strong("🏆 Modelo con mayor confianza: "),
                html.Span(mejor_modelo, style={"color": "#28a745", "fontSize": "18px"}),
                html.Br(),
                html.Strong("📊 Diferencia de confianza: "),
                f"{diferencia:.2f}%"
            ], className="mb-0")
        ], color=color)

        return (imagen_display,
                resultado_cnn, grafico_cnn, {'display': 'block'},
                resultado_transfer, grafico_transfer, {'display': 'block'},
                comparacion)

    except Exception as e:
        error_msg = html.Div([
            html.H5("❌ Error al procesar la imagen", className="text-danger"),
            html.P(f"Detalle: {str(e)}", className="text-muted small")
        ])
        empty_fig = go.Figure()
        return (error_msg,
                html.P("Error", className="text-danger"), empty_fig, {'display': 'none'},
                html.P("Error", className="text-danger"), empty_fig, {'display': 'none'},
                html.P("Error al procesar", className="text-danger"))

if __name__ == '__main__':
    print("\n" + "=" * 60)
    print("🚀 INICIANDO APLICACIÓN WEB")
    print("=" * 60)
    print(f"✓ Modelos cargados: CNN y Transfer Learning")
    print(f"✓ Clases: {', '.join(class_names)}")
    print(f"\n📊 Ver métricas completas en:")
    print(f"   • modelos_entrenados/cnn_history.png")
    print(f"   • modelos_entrenados/transfer_history.png")
    print("\n📱 Abre tu navegador en: http://127.0.0.1:8050")
    print("=" * 60 + "\n")

    app.run(debug=True, host='127.0.0.1', port=8050)