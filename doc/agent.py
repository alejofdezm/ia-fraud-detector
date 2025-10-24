# doc/agent.py (VERSIÓN FINAL, ROBUSTA Y A PRUEBA DE PARSING)

import os, joblib, mlflow, json, numpy as np, pandas as pd
from typing import Dict, Any, Union
from langchain.agents import AgentExecutor, create_react_agent
from langchain_community.llms import Ollama
from langchain_core.prompts import PromptTemplate
from langchain.tools import tool

# ==============================================================================
# SECCIÓN 1: MCP
# ==============================================================================
_case_files: Dict[str, Dict[str, Any]] = {}; _next_case_id = 1
def create_case(initial_alert_data: Dict[str, Any]) -> str:
    global _next_case_id; case_id = f"CASE-{_next_case_id:04d}"; _next_case_id += 1; _case_files[case_id] = {"case_id": case_id, "status": "OPEN", "history": [f"Caso abierto"], "initial_alert": initial_alert_data, "context_data": {}}; print(f"MCP: Creado {case_id}"); return case_id
def update_case(case_id: str, new_info: Dict[str, Any], status: str, history_log: str):
    if case_id in _case_files: _case_files[case_id]["status"] = status; _case_files[case_id]["context_data"].update(new_info); _case_files[case_id]["history"].append(history_log); print(f"MCP: Actualizado {case_id} con estado '{status}'")
def get_case(case_id: str) -> Dict[str, Any]: return _case_files.get(case_id, {})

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
    try: print("Inicializando agente..."); llm=Ollama(model="llama3",base_url="http://localhost:11434"); llm.invoke("Hola"); print("Conexión con Ollama OK.")
    except Exception as e: print(f"ERROR: No se pudo conectar a Ollama. Error: {e}"); return
    tools=[run_anomaly_check,get_client_history]
    template="""You are a machine that follows instructions precisely. You have access to the following tools:
{tools}
Use the following format:
Question: the input question you must answer
Thought: you should always think about what to do
Action: the action to take, should be one of [{tool_names}]
Action Input: a JSON object with the arguments for the action. For `run_anomaly_check`, the key MUST be `transaction_data`. For `get_client_history`, the key MUST be `client_id_hash`.
Observation: the result of the action
... (this Thought/Action/Action Input/Observation can repeat N times)
Thought: I now know the final answer
Final Answer: the final answer to the original input question, following the required format.
**REQUIRED PROCESS:**
1. From the 'Question', extract the transaction details ('amount', 'merchant_category', 'location_category', 'timestamp', 'client_id_hash').
2. Use the `run_anomaly_check` tool with the required details.
3. If the result is 'Normal', your final answer confirms this.
4. If the result is 'Anómala', use the `get_client_history` tool with the 'client_id_hash'.
5. Formulate your final answer based on all observations.
**REQUIRED FINAL ANSWER FORMAT (IN SPANISH):**
**VEREDICTO:** 🚨 Alerta de Anomalía Crítica 🚨 (or ✅ Transacción Verificada ✅)
**ANÁLISIS:** {{Análisis detallado en español}}
**ACCIÓN RECOMENDADA:** {{Sugerencia en español}}
Begin!
Question: {input}
Thought:{agent_scratchpad}"""
    prompt=PromptTemplate.from_template(template)
    agent=create_react_agent(llm,tools,prompt)
    agent_executor=AgentExecutor(agent=agent,tools=tools,verbose=True,handle_parsing_errors=True, max_iterations=5)
    print("Agente listo.")

# ==============================================================================
# SECCIÓN 4: ORQUESTACIÓN
# ==============================================================================
def process_transaction(transaction: dict) -> dict:
    load_artifacts(); initialize_agent()
    if not agent_executor: return {"error":"Agente no operativo."}
    agent_input = f"Analiza esta transacción y sigue el proceso: {json.dumps(transaction)}"
    case_id=create_case(initial_alert_data=transaction)
    try:
        response=agent_executor.invoke({"input":agent_input})
        analysis=response.get('output','Análisis no generado.')
        update_case(case_id,{"agent_final_analysis":analysis},"ANALYSIS_COMPLETE","Análisis completado.")
        return {"case_id":case_id,"final_analysis":analysis,"full_mcp_case":get_case(case_id)}
    except Exception as e:
        error_msg=f"Error inesperado del agente: {e}"; print(error_msg); update_case(case_id,{"error":error_msg},"AGENT_ERROR","El agente falló.");
        return {"case_id":case_id,"error":error_msg,"full_mcp_case":get_case(case_id)}