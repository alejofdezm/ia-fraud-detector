# doc/app.py

import streamlit as st
import pandas as pd
import agent  # Importa el módulo de agente
from datetime import datetime

# ==============================================================================
# CONFIGURACIÓN DE LA PÁGINA
# ==============================================================================
st.set_page_config(page_title="A.T.H.E.N.A. Command Center", page_icon="🛡️", layout="wide")

# ==============================================================================
# ESTADO DE LA SESIÓN
# ==============================================================================
if 'transaction_log' not in st.session_state:
    st.session_state.transaction_log = pd.DataFrame(columns=["Hora", "Cliente (hash)", "Monto", "Categoría", "Ubicación", "Estado"])
if 'last_analysis' not in st.session_state:
    st.session_state.last_analysis = ""
if 'last_mcp_case' not in st.session_state:
    st.session_state.last_mcp_case = None
if 'last_anomaly_data' not in st.session_state:
    st.session_state.last_anomaly_data = None
if 'full_dataset' not in st.session_state:
    try:
        st.session_state.full_dataset = pd.read_csv('data/transactions.csv')
    except FileNotFoundError:
        st.error("Error: 'data/transactions.csv' no encontrado. Ejecuta el notebook 01 para generarlo.")
        st.stop()

# ==============================================================================
# FUNCIONES AUXILIARES
# ==============================================================================
def generate_random_transaction(is_anomaly: bool):
    df = st.session_state.full_dataset
    subset = df[df['is_anomaly'] == int(is_anomaly)]
    random_transaction = subset.sample(n=1).to_dict('records')[0]
    random_transaction['timestamp'] = str(pd.to_datetime(random_transaction['timestamp']))
    return random_transaction

def add_to_log(transaction, status):
    log_entry = pd.DataFrame([{"Hora": datetime.now().strftime("%H:%M:%S"), "Cliente (hash)": transaction['client_id_hash'][:10] + "...", "Monto": f"${transaction['amount']:.2f}", "Categoría": transaction['merchant_category'], "Ubicación": transaction['location_category'], "Estado": status}])
    st.session_state.transaction_log = pd.concat([log_entry, st.session_state.transaction_log], ignore_index=True).head(10)

# ==============================================================================
# LAYOUT DE LA APLICACIÓN
# ==============================================================================
st.title("🛡️ A.T.H.E.N.A. Command Center")
st.caption("Análisis Transaccional Holístico para la Detección de Anomalías")

col1, col2 = st.columns([1, 1.2])

with col1:
    st.header("Simulador de Transacciones")
    c1, c2 = st.columns(2)
    # Botones sin el parámetro 'use_container_width' para evitar la advertencia
    normal_btn_clicked = c1.button("Generar Transacción Normal", type="secondary")
    anomaly_btn_clicked = c2.button("🔥 Generar Transacción Anómala", type="primary")
    st.markdown("---")
    st.subheader("Log de Transacciones en Tiempo Real")
    log_placeholder = st.empty()
    log_placeholder.dataframe(st.session_state.transaction_log, use_container_width=True)

with col2:
    st.header("Panel de Análisis de A.T.H.E.N.A.")
    title_placeholder = st.empty()
    analysis_placeholder = st.empty()
    charts_placeholder = st.container()
    mcp_placeholder = st.empty()
    with title_placeholder.container():
        st.info("Esperando nuevas transacciones... Todo en orden. ✅")

# ==============================================================================
# LÓGICA DE PROCESAMIENTO
# ==============================================================================
if normal_btn_clicked or anomaly_btn_clicked:
    is_anomaly = anomaly_btn_clicked
    transaction = generate_random_transaction(is_anomaly)
    
    title_placeholder.empty(); analysis_placeholder.empty(); charts_placeholder.empty(); mcp_placeholder.empty()

    with st.spinner(f"A.T.H.E.N.A. está analizando la transacción..."):
        result = agent.process_transaction(transaction)
        
        if "error" in result:
            st.error(f"Error del agente: {result['error']}")
            st.stop()

        st.session_state.last_analysis = result['final_analysis']
        st.session_state.last_mcp_case = result['full_mcp_case']

        if is_anomaly:
            st.session_state.last_anomaly_data = transaction
            add_to_log(transaction, "🚨 ANÓMALA")
        else:
            st.session_state.last_anomaly_data = None
            add_to_log(transaction, "✅ Verificada")
    st.rerun()

# ==============================================================================
# RENDERIZADO DINÁMICO DE LA UI
# ==============================================================================
log_placeholder.dataframe(st.session_state.transaction_log, use_container_width=True)

if st.session_state.last_analysis:
    if st.session_state.last_anomaly_data:
        title_placeholder.error("🚨 ¡Alerta de Anomalía Crítica Detectada!", icon="🔥")
        analysis_placeholder.markdown(st.session_state.last_analysis)
        
        with charts_placeholder:
            st.subheader("Visualización Comparativa")
            anomaly_data = st.session_state.last_anomaly_data
            client_hash = anomaly_data['client_id_hash']
            client_history = st.session_state.full_dataset[st.session_state.full_dataset['client_id_hash'] == client_hash]
            avg_amount = client_history['amount'].mean()
            chart_data = pd.DataFrame({
            "Tipo": ["Monto Promedio Histórico", "Monto de la Transacción Anómala"], 
            "Monto": [avg_amount, anomaly_data['amount']],
            "Color": ["#1f77b4", "#d62728"]  
            }) 
            st.bar_chart(chart_data, x="Tipo", y="Monto", color="Color")
            st.caption(f"La transacción de ${anomaly_data['amount']:.2f} es significativamente mayor que el promedio del cliente de ${avg_amount:.2f}.")
            
        mcp_placeholder.expander("Ver Vista en Vivo del MCP").json(st.session_state.last_mcp_case)
    else:
        title_placeholder.success("Transacción Verificada ✅", icon="🛡️")
        analysis_placeholder.markdown(st.session_state.last_analysis)
        mcp_placeholder.expander("Ver Vista en Vivo del MCP").json(st.session_state.last_mcp_case)