# GrievanceAI - Beginner Hackathon MVP

## Features
- Submit complaints
- Save complaints in SQLite
- Categorize complaints with starter keyword rules
- Find similar complaints using TF-IDF cosine similarity
- Show possible root causes and suggested actions
- Admin dashboard with complaint status and charts

## Requirements
- Python 3.10 or newer
- Internet connection for installing packages

## Run on Windows
1. Extract this ZIP file.
2. Open the extracted folder in VS Code.
3. Open Terminal in VS Code.
4. Run:

   ```bash
   python -m venv venv
   venv\Scripts\activate
   pip install -r requirements.txt
   streamlit run app.py
   ```

## Run on macOS / Linux
```bash
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```

Your browser should open the app automatically.

## Important
This is a functional prototype, not a production complaint system. Similarity matching uses TF-IDF and cosine similarity. Category detection and root-cause suggestions are rule-based starter logic, not a trained AI model. Validate all suggestions with a human administrator.
