# doc/agent.py (VERSIÓN FINAL, ROBUSTA Y A PRUEBA DE PARSING)

import os, joblib, mlflow, json, numpy as np, pandas as pd
from typing import Dict, Any, Union
from langchain.agents import AgentExecutor, create_react_agent
from langchain_ollama import OllamaLLM
from langchain_core.prompts import PromptTemplate
from langchain.tools import tool
from datetime import datetime
MCP_CASES_DIR = "mcp_cases"
os.makedirs(MCP_CASES_DIR, exist_ok=True)

def _get_next_case_id() -> int:
    """Calcula el siguiente ID de caso basándose en los archivos existentes."""
    existing_cases = [f for f in os.listdir(MCP_CASES_DIR) if f.startswith("CASE-") and f.endswith(".json")]
    if not existing_cases:
        return 1
    max_id = 0
    for case_file in existing_cases:
        try:
            case_num = int(case_file.replace("CASE-", "").replace(".json", ""))
            if case_num > max_id:
                max_id = case_num
        except ValueError:
            continue
    return max_id + 1

def create_case(initial_alert_data: Dict[str, Any]) -> str:
    """Crea un nuevo expediente de caso como un archivo JSON y devuelve su ID."""
    case_id_num = _get_next_case_id()
    case_id = f"CASE-{case_id_num:04d}"
    
    case_data = {
        "case_id": case_id,
        "status": "OPEN",
        "created_at": datetime.now().isoformat(),
        "history": [f"Caso abierto a las {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}"],
        "initial_alert": initial_alert_data,
        "context_data": {}
    }
    
    file_path = os.path.join(MCP_CASES_DIR, f"{case_id}.json")
    with open(file_path, 'w') as f:
        json.dump(case_data, f, indent=4)
        
    print(f"MCP: Creado expediente {case_id}.json en disco.")
    return case_id

def update_case(case_id: str, new_info: Dict[str, Any], status: str, history_log: str):
    """Actualiza un expediente de caso en su archivo JSON."""
    file_path = os.path.join(MCP_CASES_DIR, f"{case_id}.json")
    try:
        with open(file_path, 'r+') as f:
            case_data = json.load(f)
            
            case_data["status"] = status
            case_data["context_data"].update(new_info)
            case_data["history"].append(f"{history_log} a las {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
            case_data["last_updated_at"] = datetime.now().isoformat()
            
            f.seek(0) # Rebobina el archivo para sobrescribir
            json.dump(case_data, f, indent=4)
            f.truncate() # Corta el archivo si el nuevo contenido es más corto
            
        print(f"MCP: Actualizado expediente {case_id}.json en disco.")
    except FileNotFoundError:
        print(f"MCP: Error - No se encontró el archivo para el caso {case_id}.")
    except Exception as e:
        print(f"MCP: Error al actualizar {case_id}.json: {e}")

def get_case(case_id: str) -> Dict[str, Any]:
    """Recupera la información completa de un caso desde su archivo JSON."""
    file_path = os.path.join(MCP_CASES_DIR, f"{case_id}.json")
    try:
        with open(file_path, 'r') as f:
            return json.load(f)
    except FileNotFoundError:
        return {"error": f"Caso {case_id} no encontrado."}

# ==============================================================================
# SECCIÓN 2: HERRAMIENTAS
# ==============================================================================
MLFLOW_TRACKING_URI="http://127.0.0.1:5000"; MODEL_NAME="athena-fraud-detector"; MODEL_ALIAS="production"
loaded_model,preprocessor,ANOMALY_THRESHOLD,DATASET=None,None,None,None
def load_artifacts():
    global loaded_model,preprocessor,ANOMALY_THRESHOLD,DATASET;
    if loaded_model is not None: return
    try:
        print("Cargando artefactos..."); mlflow.set_tracking_uri(MLFLOW_TRACKING_URI); model_uri=f"models:/{MODEL_NAME}@{MODEL_ALIAS}"; loaded_model=mlflow.keras.load_model(model_uri); client=mlflow.tracking.MlflowClient(); model_version_details=client.get_model_version_by_alias(name=MODEL_NAME,alias=MODEL_ALIAS); run_id=model_version_details.run_id; artifacts_dir="temp_artifacts"; preprocessor_path=os.path.join(artifacts_dir,"preprocessor");
        if not os.path.exists(preprocessor_path): os.makedirs(preprocessor_path)
        mlflow.artifacts.download_artifacts(run_id=run_id,artifact_path="preprocessor",dst_path=artifacts_dir); preprocessor=joblib.load(os.path.join(preprocessor_path,"preprocessor.joblib")); threshold_dict=mlflow.artifacts.load_dict(f"runs:/{run_id}/threshold.json"); ANOMALY_THRESHOLD=threshold_dict["anomaly_threshold"]; DATASET=pd.read_csv('data/transactions.csv',parse_dates=['timestamp']); print(f"Artefactos cargados con alias '{MODEL_ALIAS}'.")
    except Exception as e: print(f"ERROR FATAL al cargar artefactos. Revisa el alias. Error: {e}"); loaded_model,preprocessor,ANOMALY_THRESHOLD,DATASET=None,None,None,None

# === CAMBIO CLAVE: HERRAMIENTA INTELIGENTE A PRUEBA DE PARSING ===
@tool
def run_anomaly_check(transaction_data: Union[dict, str]) -> dict:
    """
    Analiza una única transacción para determinar si es anómala.
    El input debe ser un diccionario JSON con las claves: 'amount', 'merchant_category', 'location_category', 'timestamp'.
    """
    if not all([loaded_model,preprocessor,ANOMALY_THRESHOLD is not None]): return {"error": "Modelo no cargado."}

    # Bloque de normalización de input
    data = transaction_data
    print(f"run_anomaly_check: Recibido input: {data}")
    if isinstance(data, str):
        try:
            # El LLM a veces envuelve el JSON dentro de otro JSON. Lo extraemos.
            parsed_data = json.loads(data)
            if 'transaction_data' in parsed_data:
                data = parsed_data['transaction_data']
            else:
                data = parsed_data
        except (json.JSONDecodeError, TypeError):
            return {"error": f"El Action Input no es un JSON válido: {data}"}

    if not isinstance(data, dict):
        return {"error": "El input final para la herramienta no es un diccionario."}

    df=pd.DataFrame([data]); df['timestamp']=pd.to_datetime(df['timestamp']); df['hour_of_day']=df['timestamp'].dt.hour; df['day_of_week']=df['timestamp'].dt.dayofweek
    features_df=df[['amount','hour_of_day','day_of_week','merchant_category','location_category']]; processed_features=preprocessor.transform(features_df)
    reconstruction=loaded_model.predict(processed_features,verbose=0); error=np.mean(np.abs(processed_features-reconstruction),axis=1)[0]
    is_anomaly=error > ANOMALY_THRESHOLD
    return {"status":"Anómala" if is_anomaly else "Normal", "reconstruction_error":float(error),"anomaly_threshold":float(ANOMALY_THRESHOLD)}

@tool
def get_client_history(client_id_hash: str) -> dict:
    """Recupera el historial de un cliente. El input debe ser un string con el 'client_id_hash'."""
    print(f"get_client_history: Recibiendo historial para cliente {client_id_hash}")
    if DATASET is None: return {"error":"Dataset no disponible."}
    client_tx=DATASET[DATASET['client_id_hash']==client_id_hash];
    if client_tx.empty: return {"error":f"No se encontró historial para cliente {client_id_hash}"}
    return {"total_transactions":len(client_tx),"average_amount":round(client_tx['amount'].mean(),2),"max_amount":round(client_tx['amount'].max(),2),"most_frequent_merchant_category":client_tx['merchant_category'].mode()[0],"unique_locations":client_tx['location_category'].unique().tolist()}

# ==============================================================================
# SECCIÓN 3: AGENTE
# ==============================================================================
llm=None; agent_executor=None
def initialize_agent():
    global llm,agent_executor;
    if agent_executor is not None: return
    try: print("Inicializando agente..."); llm = llm = OllamaLLM(
    model="llama3.1:8b",
    base_url="http://127.0.0.1:11434",
    temperature=0.2,   
    top_p=0.95,       
    num_predict=512 ); llm.invoke("Hola"); print("Conexión con Ollama OK.")
    except Exception as e: print(f"ERROR: No se pudo conectar a Ollama. Error: {e}"); return
    tools=[run_anomaly_check,get_client_history]
    template = """You are a machine that follows instructions precisely. You have access to the following tools:
{tools}
Use the following format:
Question: the input question you must answer
Thought: you should always think about what to do
Action: the action to take, should be one of [{tool_names}]
Action Input: a JSON object with the arguments for the action. For `run_anomaly_check`, the key MUST be `transaction_data` and include {{"amount": float, "merchant_category": string, "location_category": string, "timestamp": string}}. For `get_client_history`, the key MUST be `client_id_hash` (string).
Observation: the result of the action
... (this Thought/Action/Action Input/Observation can repeat N times)
Thought: I now know the final answer
Final Answer: the final answer to the original input question, following the required format.

**REQUIRED PROCESS (FOLLOW STRICTLY TO AVOID ERRORS):**
1. Extract the transaction details ({{"amount", "merchant_category", "location_category", "timestamp", "client_id_hash"}}) from the input JSON. If any detail is missing, think about it and stop with an error in the Final Answer.
2. Use the `run_anomaly_check` tool with the transaction details in the format: {{"transaction_data": {{"amount": float, "merchant_category": string, "location_category": string, "timestamp": string}}}}.
3. Analyze the observation: If the result has an {{"error"}}, think about it and provide a Final Answer explaining the issue. If the status is {{"Normal"}}, confirm this and provide a detailed analysis of why it fits the normal pattern.
4. If the status is {{"Anómala"}}, you MUST use the `get_client_history` tool with the format: {{"client_id_hash": string}}. Do NOT skip this step, even if you think it's unnecessary.
5. Formulate your final answer based on ALL observations. Make the analysis interesting and robust: Include comparisons (e.g., monto vs. promedio histórico), possible reasons (e.g., fraude potencial, error de usuario), and quantitative metrics (error de reconstrucción vs. umbral). For normal transactions, highlight patterns habituales to make it engaging. For anomalies, emphasize risks and recommendations detalladas.

**EXAMPLE FOR NORMAL TRANSACTION:**
Question: Analiza esta transacción: {{"amount": 50.0, "merchant_category": "Groceries", "location_category": "Local", "timestamp": "2023-10-01 10:00:00", "client_id_hash": "def456"}}
Thought: I need to check if this transaction is anomalous.
Action: run_anomaly_check
Action Input: {{"transaction_data": {{"amount": 50.0, "merchant_category": "Groceries", "location_category": "Local", "timestamp": "2023-10-01 10:00:00"}}}}
Observation: {{"status": "Normal", "reconstruction_error": 0.1, "anomaly_threshold": 0.5}}
Thought: The transaction is normal. No need for history, but I'll confirm patterns in the analysis.
Final Answer: **VEREDICTO:** ✅ Transacción Verificada ✅
**ANÁLISIS:** Esta transacción de $50 en 'Groceries' en ubicación 'Local' se ajusta perfectamente al patrón normal del cliente. El error de reconstrucción (0.1) está muy por debajo del umbral (0.5), indicando que es consistente con comportamientos previos. Posibles razones: Compra rutinaria de alimentos, común en horarios matutinos. No hay indicios de irregularidades, lo que refuerza la confianza en la seguridad de la cuenta.
**ACCIÓN RECOMENDADA:** Continuar monitoreando, pero no requiere intervención inmediata. Sugerencia: Enviar notificación al cliente para confirmar.

**EXAMPLE FOR ANOMALOUS TRANSACTION:**
Question: Analiza esta transacción: {{"amount": 1000.0, "merchant_category": "Retail", "location_category": "Online", "timestamp": "2023-10-01 12:00:00", "client_id_hash": "abc123"}}
Thought: I need to check if this transaction is anomalous.
Action: run_anomaly_check
Action Input: {{"transaction_data": {{"amount": 1000.0, "merchant_category": "Retail", "location_category": "Online", "timestamp": "2023-10-01 12:00:00"}}}}
Observation: {{"status": "Anómala", "reconstruction_error": 0.75, "anomaly_threshold": 0.5}}
Thought: The transaction is anomalous. I must check the client's history for context.
Action: get_client_history
Action Input: {{"client_id_hash": "abc123"}}
Observation: {{"total_transactions": 10, "average_amount": 200.0, "max_amount": 500.0, "most_frequent_merchant_category": "Retail", "unique_locations": ["Online", "Local"]}}
Thought: I now know the final answer. The amount is way above average, making it suspicious.
Final Answer: **VEREDICTO:** 🚨 Alerta de Anomalía Crítica 🚨
**ANÁLISIS:** La transacción de $1000 en 'Retail' en línea es anómala, con un error de reconstrucción de 0.75 que supera el umbral de 0.5. Comparado con el historial del cliente (10 transacciones totales, promedio de $200, máximo histórico de $500), este monto representa un aumento del 400% sobre el promedio y duplica el máximo previo. Posibles razones: Fraude por robo de credenciales, compra impulsiva inusual o error en la ubicación/horario (mediodía en línea vs. patrones locales habituales). La categoría 'Retail' es común, pero combinada con el monto elevado, eleva el riesgo.
**ACCIÓN RECOMENDADA:** Bloquear temporalmente la cuenta, contactar al cliente para verificación y escalar a equipo de fraude para investigación profunda. Monitorear transacciones similares en el futuro.

**REQUIRED FINAL ANSWER FORMAT (IN SPANISH):**
**VEREDICTO:** 🚨 Alerta de Anomalía Crítica 🚨 (or ✅ Transacción Verificada ✅) - Basado estrictamente en el status de la herramienta; do not assume normality if anomalous.
**ANÁLISIS:** {{Análisis detallado, interesante y robusto en español, con comparaciones cuantitativas, posibles causas y contexto histórico}}
**ACCIÓN RECOMENDADA:** {{Sugerencia práctica y accionable en español}}

Begin!
Question: {input}
Thought:{agent_scratchpad}"""
    prompt=PromptTemplate.from_template(template)
    agent=create_react_agent(llm,tools,prompt)
    agent_executor = AgentExecutor(agent=agent, tools=tools, verbose=True, handle_parsing_errors=True, max_iterations=8, max_execution_time=None, return_intermediate_steps=True)
    print("Agente listo.")

# ==============================================================================
# SECCIÓN 4: ORQUESTACIÓN
# ==============================================================================
def process_transaction(transaction: dict) -> dict:
    load_artifacts()
    initialize_agent()
    if not agent_executor:
        return {"error": "Agente no operativo."}
    print("Transacción recibida:", transaction)  # Agrega este log
    agent_input = f"Analiza esta transacción y sigue el proceso: {json.dumps(transaction)}"
    case_id = create_case(initial_alert_data=transaction)
    try:
        response = agent_executor.invoke({"input": agent_input})
        print("Pasos intermedios:", response.get('intermediate_steps', []))
        analysis = response.get('output', 'Análisis no generado.')
        update_case(case_id, {"agent_final_analysis": analysis}, "ANALYSIS_COMPLETE", "Análisis completado.")
        return {"case_id": case_id, "final_analysis": analysis, "full_mcp_case": get_case(case_id)}
    except Exception as e:
        error_msg = f"Error inesperado del agente: {e}"
        print(error_msg)
        update_case(case_id, {"error": error_msg}, "AGENT_ERROR", "El agente falló.")
        return {"case_id": case_id, "error": error_msg, "full_mcp_case": get_case(case_id)}