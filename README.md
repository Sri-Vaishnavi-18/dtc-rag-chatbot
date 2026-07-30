# 🔧 Vehicle Diagnostic Trouble Code (DTC) RAG Troubleshooting Assistant

An enterprise-ready **Retrieval-Augmented Generation (RAG)** pipeline designed for connected vehicle fleets to match natural language fault descriptions and telematics logs against OEM service manuals using vector similarity search.

## 📌 Architecture & Features
1. **DTC Diagnostic Manual Knowledge Base:** Structured JSON repository mapping OBD-II fault codes (`P0300`, `C0035`, `U0100`, etc.) with root causes and repair actions.
2. **Dense Vector Embeddings:** Uses `SentenceTransformer (all-MiniLM-L6-v2)` to map technical symptom descriptions into 384-dimensional vector space.
3. **FAISS Vector Database:** Stores flat L2 vector indexes for sub-millisecond similarity search across complex telematics queries.
4. **Context Retrieval Engine:** Converts unstructured technician notes into precise, grounded OEM diagnostic steps without hallucination.

## 📊 Sample Execution
```text
❓ Technician Query: 'ABS light came on and traction control disabled on left front wheel'
🔍 Top Retrieved Match (L2 Vector Distance: 0.6124):
💡 Grounded Retrieval Context:
   DTC Code: C0035 | Title: Left Front Wheel Speed Sensor Circuit Malfunction | Severity: MEDIUM | System: Chassis / ABS & Traction Control | Symptoms: ABS warning light illuminated... | Required Repair Action: Inspect left front wheel hub wiring harness for resistance specs (1.0-1.5k ohms).