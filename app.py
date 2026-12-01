import sqlite3
from datetime import datetime
from pathlib import Path

import streamlit as st
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

DB_PATH = Path(__file__).with_name("grievances.db")

st.set_page_config(page_title="GrievanceAI", page_icon="🧠", layout="wide")

# -------------------- DATABASE --------------------
def get_connection():
    return sqlite3.connect(DB_PATH)

def setup_database():
    with get_connection() as conn:
        conn.execute("""
            CREATE TABLE IF NOT EXISTS complaints (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                name TEXT,
                department TEXT,
                complaint TEXT NOT NULL,
                category TEXT NOT NULL,
                status TEXT DEFAULT 'Open',
                created_at TEXT NOT NULL
            )
        """)

def load_complaints():
    with get_connection() as conn:
        return pd.read_sql_query(
            "SELECT * FROM complaints ORDER BY id DESC", conn
        )

def save_complaint(name, department, complaint, category):
    with get_connection() as conn:
        conn.execute(
            """INSERT INTO complaints
               (name, department, complaint, category, status, created_at)
               VALUES (?, ?, ?, ?, 'Open', ?)""",
            (name, department, complaint, category,
             datetime.now().strftime("%Y-%m-%d %H:%M"))
        )

def update_status(complaint_id, status):
    with get_connection() as conn:
        conn.execute(
            "UPDATE complaints SET status = ? WHERE id = ?",
            (status, complaint_id)
        )

# -------------------- SIMPLE AI / NLP --------------------
CATEGORY_KEYWORDS = {
    "Internet / Wi-Fi": ["wifi", "wi-fi", "internet", "network", "connection", "online"],
    "Electricity": ["electricity", "power", " बिजली", "light", "electric", "fan"],
    "Cleanliness": ["clean", "dirty", "garbage", "dust", "washroom", "toilet"],
    "Water": ["water", "drinking", "tap", "leakage", "supply"],
    "Facilities": ["classroom", "library", "lab", "chair", "desk", "building"],
}

SOLUTIONS = {
    "Internet / Wi-Fi": "Ask the IT team to inspect the router, access point, internet connection and network capacity.",
    "Electricity": "Ask the maintenance team to inspect the power supply, wiring and affected equipment.",
    "Cleanliness": "Assign a cleaning inspection and verify the cleaning schedule for the reported area.",
    "Water": "Ask maintenance to inspect the water supply, taps, filters and plumbing.",
    "Facilities": "Inspect the reported room or facility and assign the issue to the responsible department.",
    "Other": "Review the complaint manually and assign it to the most relevant department."
}

def detect_category(text):
    text_lower = text.lower()
    scores = {}
    for category, words in CATEGORY_KEYWORDS.items():
        scores[category] = sum(1 for word in words if word in text_lower)
    best_category = max(scores, key=scores.get)
    if scores[best_category] == 0:
        return "Other"
    return best_category

def find_similar_complaints(new_text, existing_df, threshold=0.30):
    """Return similar complaint rows and their similarity scores."""
    if existing_df.empty:
        return []

    texts = existing_df["complaint"].fillna("").astype(str).tolist()
    all_texts = texts + [new_text]

    try:
        vectorizer = TfidfVectorizer(stop_words="english")
        matrix = vectorizer.fit_transform(all_texts)
        scores = cosine_similarity(matrix[-1], matrix[:-1]).flatten()
    except ValueError:
        return []

    matches = []
    for index, score in enumerate(scores):
        if score >= threshold:
            matches.append((existing_df.iloc[index], float(score)))
    return sorted(matches, key=lambda item: item[1], reverse=True)

def estimate_root_cause(category, complaint_text):
    # This is a transparent starter rule, not a definitive diagnosis.
    text = complaint_text.lower()
    if category == "Internet / Wi-Fi":
        if "slow" in text or "speed" in text:
            return "Possible low bandwidth, network congestion or weak Wi-Fi coverage."
        return "Possible router, access point, internet-provider or local network issue."
    if category == "Electricity":
        return "Possible power supply, wiring, switchboard or equipment issue."
    if category == "Cleanliness":
        return "Possible gap in cleaning frequency, staffing or waste collection."
    if category == "Water":
        return "Possible water supply, plumbing, tap or filtration issue."
    if category == "Facilities":
        return "Possible maintenance, repair or resource availability issue."
    return "Not enough information yet. An administrator should review the complaint."

# -------------------- APP --------------------
setup_database()

st.title("🧠 GrievanceAI")
st.caption("AI-assisted grievance analysis and repeat-complaint prevention")
st.info(
    "Demo note: AI suggestions are preliminary. An administrator should verify "
    "the root cause before taking action."
)

tab_submit, tab_dashboard, tab_analysis = st.tabs(
    ["📝 Submit Complaint", "📊 Admin Dashboard", "🔎 AI Analysis"]
)

with tab_submit:
    st.subheader("Register a new complaint")
    with st.form("complaint_form", clear_on_submit=True):
        name = st.text_input("Your name (optional)")
        department = st.selectbox(
            "Department / Area",
            ["IT", "Library", "Classroom", "Hostel", "Administration",
             "Maintenance", "Other"]
        )
        complaint_text = st.text_area(
            "Describe your complaint",
            placeholder="Example: College Wi-Fi is not working in the library..."
        )
        submitted = st.form_submit_button("Analyze and Submit", type="primary")

    if submitted:
        if len(complaint_text.strip()) < 8:
            st.error("Please enter a little more detail (at least 8 characters).")
        else:
            category = detect_category(complaint_text)
            current_df = load_complaints()
            similar = find_similar_complaints(complaint_text, current_df)

            save_complaint(name.strip(), department, complaint_text.strip(), category)

            st.success("Complaint submitted successfully!")
            st.write(f"**Detected category:** {category}")
            st.write(f"**Possible root cause:** {estimate_root_cause(category, complaint_text)}")
            st.write(f"**Suggested action:** {SOLUTIONS[category]}")

            if similar:
                st.warning(f"Found {len(similar)} potentially similar earlier complaint(s).")
                for row, score in similar[:3]:
                    st.write(
                        f"- Complaint #{int(row['id'])}: "
                        f"{row['complaint']} (similarity: {score:.0%})"
                    )
            else:
                st.write("No strong match was found among existing complaints.")

with tab_dashboard:
    st.subheader("Complaint overview")
    df = load_complaints()

    if df.empty:
        st.warning("No complaints yet. Submit a complaint or load demo data.")
    else:
        col1, col2, col3 = st.columns(3)
        col1.metric("Total complaints", len(df))
        col2.metric("Open complaints", int((df["status"] == "Open").sum()))
        col3.metric("Resolved complaints", int((df["status"] == "Resolved").sum()))

        left, right = st.columns(2)
        with left:
            st.write("**Complaints by category**")
            st.bar_chart(df["category"].value_counts())
        with right:
            st.write("**Complaint status**")
            st.bar_chart(df["status"].value_counts())

        st.write("**All complaints**")
        display_df = df[["id", "name", "department", "complaint",
                         "category", "status", "created_at"]].copy()
        st.dataframe(display_df, use_container_width=True, hide_index=True)

        st.write("**Update complaint status**")
        complaint_ids = df["id"].astype(int).tolist()
        selected_id = st.selectbox("Select complaint ID", complaint_ids)
        selected_status = st.selectbox("New status", ["Open", "In Progress", "Resolved"])
        if st.button("Update status"):
            update_status(int(selected_id), selected_status)
            st.success(f"Complaint #{selected_id} updated to {selected_status}.")
            st.rerun()

with tab_analysis:
    st.subheader("Repeat complaints and possible root causes")
    df = load_complaints()

    if df.empty:
        st.warning("Submit complaints first to see analysis.")
    else:
        category_counts = df["category"].value_counts()
        st.write("**Categories with the most complaints**")
        st.dataframe(
            category_counts.rename_axis("Category").reset_index(name="Complaint count"),
            use_container_width=True,
            hide_index=True
        )

        st.write("**Possible common issues**")
        for category, count in category_counts.items():
            if count >= 2:
                st.markdown(f"**{category}: {count} complaints**")
                st.write("Possible root cause:", estimate_root_cause(
                    category, " ".join(df.loc[df["category"] == category, "complaint"].tolist())
                ))
                st.write("Suggested action:", SOLUTIONS.get(category, SOLUTIONS["Other"]))

        st.caption(
            "Similarity uses TF-IDF text matching. Category and root-cause suggestions "
            "use starter keyword rules; they are not a trained diagnostic AI model."
        )

st.divider()
st.caption("GrievanceAI • Beginner hackathon MVP")
