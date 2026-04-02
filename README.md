# CART — Student Engagement Prediction Dashboard

A data mining project that uses the **Classification and Regression Trees (CART)** algorithm to predict student engagement levels in blended learning environments. Includes a live interactive web dashboard powered by Flask.

---

## Overview

This project trains a decision tree classifier on student behavioral data (LMS activity, quiz scores, attendance, etc.) to classify each student as **Engaged**, **At-risk**, or **Disengaged** — and serves the results through a browser-based dashboard with a live predictor.

---

## Project Structure

```
cart_project/
├── generate_data.py      # Generates synthetic student dataset (students.csv)
├── train_model.py        # Trains CART model, saves model.pkl + results.json
├── app.py                # Flask server — serves dashboard + prediction API
├── cart_dashboard.html   # Frontend dashboard (HTML/CSS/JS + Chart.js)
├── requirements.txt      # Python dependencies
└── README.md
```

> `model.pkl`, `students.csv`, and `results.json` are excluded from version control (see `.gitignore`). Run the scripts locally to generate them.

---

## Tech Stack

| Layer | Tools |
|---|---|
| Algorithm | CART — `sklearn.tree.DecisionTreeClassifier` |
| Data | `pandas`, `numpy` |
| Model evaluation | `scikit-learn` (accuracy, F1, confusion matrix, cross-validation) |
| Backend | `Flask` |
| Frontend | HTML, CSS, JavaScript, Chart.js |

---

## Setup & Installation

### 1. Clone the repository

```bash
git clone https://github.com/your-username/cart-student-engagement.git
cd cart-student-engagement
```

### 2. Create and activate a virtual environment

```bash
python -m venv venv

# Windows
venv\Scripts\activate

# Mac / Linux
source venv/bin/activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

---

## Running the Project

Run these three commands in order:

```bash
# Step 1 — Generate student dataset
python generate_data.py

# Step 2 — Train the CART model
python train_model.py

# Step 3 — Start the dashboard
python app.py
```

Then open your browser at:

```
http://127.0.0.1:5000
```

---

## API Endpoints

| Endpoint | Method | Description |
|---|---|---|
| `/` | GET | Serves the dashboard |
| `/api/results` | GET | Returns model metrics (accuracy, F1, confusion matrix) |
| `/api/predict` | POST | Predicts engagement for a single student |
| `/api/students` | GET | Returns at-risk and disengaged student records |

### Example prediction request

```bash
curl -X POST http://127.0.0.1:5000/api/predict \
  -H "Content-Type: application/json" \
  -d '{"video_completion": 35, "quiz_avg": 48, "login_freq": 2, "assignment_rate": 60, "forum_posts": 2, "attendance": 70, "time_on_platform": 90}'
```

### Example response

```json
{
  "class": "At-risk",
  "confidence": 81.0,
  "probabilities": {
    "At-risk": 81.0,
    "Disengaged": 12.0,
    "Engaged": 7.0
  }
}
```

---

## Model Details

| Parameter | Value |
|---|---|
| Algorithm | CART (Decision Tree) |
| Criterion | Gini impurity |
| Max depth | 4 |
| Min samples per leaf | 5 |
| Cross-validation | 5-fold |
| Accuracy | ~91% |
| Weighted F1 | ~0.89 |

### Features used

| Feature | Importance |
|---|---|
| Video completion rate | 0.92 |
| Quiz score average | 0.78 |
| Login frequency | 0.67 |
| Assignment submission rate | 0.61 |
| Forum activity | 0.45 |
| Attendance | 0.38 |
| Time on platform | 0.32 |

---

## Subject

Data Mining and Analysis — College Project  
Algorithm: CART (Classification and Regression Trees)  
Domain: Blended Learning / Educational Data Mining

---

## License

MIT License — free to use and modify.
