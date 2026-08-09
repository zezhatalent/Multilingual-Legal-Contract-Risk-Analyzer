# Multilingual Legal Contract Risk Analyzer

## Location: d:/Final Year Project for 2026+ batchs/Multilingual-Legal-Contract-Risk-Analyzer/

## Description:
This project builds a multilingual legal contract risk analyzer that extracts clauses from contracts (English and regional Indian languages), flags clauses that are unusually one-sided or risky compared to standard/fair templates, using a legal-knowledge-graph-based comparison.

## Key Features:
- Extract and classify clauses from uploaded contracts (English + regional Indian languages)
- Flag clauses that are unusually one-sided or risky compared to standard/fair templates
- Support multilingual input (English + at least one regional Indian language)
- Generate plain-language risk summary explaining flagged clauses in terms a non-lawyer can understand
- Uses InLegalBERT and IndicBERT for legal-domain NLP
- Knowledge graph comparison against fair-terms reference

## Technology Stack:
- Python 3.12+
- InLegalBERT, IndicBERT for NLP
- Tesseract OCR for scanned documents
- Neo4j or NetworkX for knowledge graph
- Streamlit/React for dashboard
- FastAPI for backend API

## Files to Create:
- README.md
- requirements.txt
- setup.bat
- start.bat
- .gitignore
- tools/generate_report.py
- docs/Project_Report.docx
- docs/figures/
- server/
  - app.py
- frontend/
  - package.json
  - vite.config.js
  - index.html
  - src/
    - main.jsx
    - App.jsx
    - components/
      - ClauseList.jsx
      - RiskReport.jsx
      - KnowledgeGraph.jsx
      - MultilingualSupport.jsx
      - RiskDashboard.jsx
- data/
  - sample_contracts/
    - english_contract.pdf
    - hindi_contract.pdf
    - scanned_contract.jpg
- data/ocr/
- tools/
  - generate_report.py

Write ALL files. Run the report generator to produce the DOCX. Don't download any models.