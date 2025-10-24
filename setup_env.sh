#!/bin/bash

# --- Configuración ---
# Nombre del entorno virtual que se creará
VENV_NAME="env"

# Detener el script si cualquier comando falla
set -e

echo "--- 1. Creando entorno virtual '$VENV_NAME' ---"
python3 -m venv $VENV_NAME

echo "--- 2. Actualizando pip en el nuevo entorno ---"
# Usamos el pip de adentro del entorno para instalar todo
./$VENV_NAME/bin/pip install --upgrade pip

echo "--- 3. Instalando paquetes (esto puede tardar varios minutos) ---"

# Instalar TensorFlow optimizado para GPU de Mac (Metal)
./$VENV_NAME/bin/pip install tensorflow-macos tensorflow-metal

# Instalar el resto de las librerías
./$VENV_NAME/bin/pip install \
    jupyterlab \
    pandas \
    faker \
    scikit-learn \
    mlflow \
    langchain \
    langchain_community \
    ollama \
    streamlit

echo ""
echo "✅ ¡Entorno '$VENV_NAME' creado e instalado con éxito!"
echo ""
echo "--- Próximos pasos ---"
echo "Recuerda activar tu entorno para usarlo. Ejecuta:"
echo ""
echo "source $VENV_NAME/bin/activate"
echo ""