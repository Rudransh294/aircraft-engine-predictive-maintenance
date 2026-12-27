# Aero Engine Predictive Maintenance System

This project predicts the Remaining Useful Life (RUL) of an aero engine using sensor readings and answers maintenance-related questions using a RAG chatbot. It combines a Temporal Convolutional Network (TCN) with Gemini and a searchable knowledge base of aviation maintenance and predictive maintenance documents.

## How the system works

1. The user asks a question or uploads engine sensor data through the web interface.
2. For engine predictions, the system checks the data, maps sensor columns and prepares the input for the trained TCN models.
3. The TCN predicts remaining operating cycles, uncertainty intervals and sensor trends. The system checks whether the input is similar to its training data.
4. The RAG system searches relevant documents using FAISS (meaning-based search) and BM25 (keyword search). Reciprocal Rank Fusion combines the results, and a cross-encoder reranks them.
5. Gemini uses the retrieved information and, when applicable, the TCN prediction to generate an explanation with source citations. General maintenance questions can go directly through RAG without a TCN prediction.
6. Conversation memory supports follow-up questions and uploaded documents. Verified feedback can be stored for future improvements.

## Project structure

```text
aero-engine/
├── tcn_optimized/          # TCN model and trained weights
├── tcn_rag_integration/    # Engine prediction and RAG connection
├── rag_improved/           # Document retrieval, chatbot and web interface
├── conversation_memory/    # Chat history and uploaded documents
├── self_learning/          # Feedback and verified corrections
├── requirements.txt        # Python dependencies
├── .env.example            # API key configuration template
├── .gitignore              # Files excluded from version control
└── README.md               # Project guide
```

## What each folder and file does

### `tcn_optimized/`

Predicts engine life using trained TCN models.

| File or folder | Purpose |
| --- | --- |
| `tcn_predictor.py` | Runs the TCN ensemble and calculates RUL, uncertainty and sensor trends. |
| `tcn_core.py` | Defines the TCN architecture and prepares sensor data for prediction. |
| `best_tcn_v2_config.json` | Stores model settings and input feature order. |
| `tcn_conformal_calibration_results.json` | Stores values used to calculate prediction intervals. |
| `tcn_final_test_predictions.csv` | Contains saved test predictions for comparison. |
| `models/` | Contains trained model weights (.pth) and fitted data scalers (.pkl) for the 40-cycle and 60-cycle models and the alternative single model. |
| `tests/test_tcn_optimized.py` | Checks the model and prediction calculations. |

### `tcn_rag_integration/`

Connects engine sensor data and TCN predictions to the chatbot.

| File or folder | Purpose |
| --- | --- |
| `custom_engine_inference.py` | Predicts RUL from uploaded CSV files or manually entered readings. |
| `custom_engine_ui.py` | Handles custom engine input through the web application. |
| `sensor_mapping.py` | Matches sensor names and converts units. |
| `engine_input_validator.py` | Checks whether the supplied sensor data is valid. |
| `distribution_validator.py` | Checks whether input data differs from the training data. |
| `fd001_training_distribution_stats.json` | Stores training data statistics for the distribution checks. |
| `tcn_xai.py` | Shows which sensors and time periods influence the prediction. |
| `query_builder.py` | Converts prediction results into maintenance-related search queries. |
| `tcn_rag_pipeline.py` | Connects TCN prediction, document retrieval and Gemini responses. |
| `engine_context_manager.py` | Keeps engine information available for follow-up questions. |
| `engine_input_template.csv` | Provides the required input format. |
| `sample_engine_input.csv` | Provides example sensor data. |
| `prompts/` | Contains instructions for explaining standard and custom engine predictions. |
| `custom_engine_tests.py` | Tests custom engine input and prediction. |
| `tests/test_tcn_rag_integration.py` | Tests the connection between TCN and RAG. |

### `rag_improved/`

Retrieves maintenance information and generates answers with citations.

| File or folder | Purpose |
| --- | --- |
| `web_chat.py` | Starts the Flask web application and connects the project modules. |
| `query_rag_improved.py` | Performs FAISS and BM25 retrieval, rank fusion and reranking. |
| `retriever_interface.py` | Provides a common interface for accessing the retrieval system. |
| `llm_gemini.py` | Generates answers using retrieved evidence and Gemini. |
| `gemini_client.py` | Handles Gemini API requests, retries and streaming recovery. |
| `citation_validator.py` | Checks and maps source citations in generated answers. |
| `combined_kb/` | Stores the combined FAA and predictive maintenance knowledge base. |
| `processed/` | Stores the original FAA-only knowledge base for comparison and rollback. |
| `configs/` | Stores active and alternative retrieval settings and a script to switch configurations. |
| `prompts/final_system_prompt.md` | Instructs Gemini how to answer using evidence. |
| `templates/chat.html` | Displays the main chatbot interface. |
| `templates/admin_learning.html` | Displays the feedback review dashboard. |
| `tests/` | Contains retrieval and citation validation tests. |

### `conversation_memory/`

Maintains chat history and context between questions.

| File or folder | Purpose |
| --- | --- |
| `database.py` | Sets up the SQLite database. |
| `conversation_models.py` | Defines the database tables. |
| `conversation_manager.py` | Creates, retrieves and manages conversations. |
| `memory_manager.py` | Selects relevant conversation context for the chatbot. |
| `conversation_summary.py` | Summarizes long conversations. |
| `contextual_query_rewriter.py` | Rewrites follow-up questions using earlier context. |
| `attachment_manager.py` | Manages uploaded documents and their isolated search indexes. |
| `prompts/conversational_memory_prompt.md` | Provides instructions for using conversation context. |
| `conversation_history_tests.py` | Tests chat history and memory. |
| `engine_reasoning_tests.py` | Tests engine-related follow-up reasoning. |

### `self_learning/`

Collects feedback and supports controlled improvements without automatically retraining the model on every response.

| File or folder | Purpose |
| --- | --- |
| `feedback_manager.py` | Collects and stores user feedback. |
| `feedback_validator.py` | Checks feedback before it is accepted. |
| `correction_memory.py` | Stores verified corrections for later retrieval. |
| `feedback_dataset_builder.py` | Prepares verified examples for possible reranker training. |
| `model_version_manager.py` | Manages model versions, evaluation and rollback. |
| `tcn_outcome_manager.py` | Stores verified engine outcomes. |
| `learning_analytics.py` | Summarizes feedback and learning statistics. |
| `admin_learning_ui.py` | Provides backend routes for the feedback review dashboard. |
| `self_learning_tests.py` | Tests the feedback and learning framework. |

### Other supporting files

- `__init__.py` files identify Python packages.
- Knowledge-base JSON files contain text chunks, metadata and retrieval settings; FAISS and BM25 index files make those chunks searchable.
- Model scaler files normalize sensor readings using training data statistics.

## Running the project

From the project folder:

```bash
pip install -r requirements.txt
cp .env.example .env
```

Add your Gemini API key to `.env`, then run:

```bash
python3 rag_improved/web_chat.py
```

Open `http://127.0.0.1:5050` in your browser.

The original NASA C-MAPSS dataset and source PDFs are not included. The trained models are included; knowledge-base assets are supplied separately in the private archive. Dataset-dependent features require the FD001 dataset and an updated `DATA_DIR` in `tcn_optimized/tcn_core.py`. Initial retrieval model downloads may require internet access.

This is an academic research prototype, not a certified aircraft maintenance or airworthiness decision system.
