# AI-Based Interview Performance Analyzer

An AI-powered mock interview practice application that helps candidates improve their interview performance through facial expression analysis, visual behavior analysis, and speech analysis.

## Project Overview

The system allows candidates to practice interviews using a webcam and microphone. It analyzes different performance indicators and provides feedback to help candidates improve.

## Key Features

- AI-based facial emotion recognition using CNN.
- Facial and visual behavior analysis.
- Speech analysis and transcription.
- Interview performance scoring.
- Personalized feedback and improvement suggestions.
- Interview result management.

## Technologies Used

- Python
- Streamlit
- TensorFlow / Keras
- OpenCV
- NumPy and Pandas
- Speech Recognition / Whisper
- Scikit-learn
- SQLite

## Project Structure

```text
AI-Based-Interview-Performance-Analyzer/
│
├── app.py
├── modules/
├── preprocessing/
├── training/
├── models/
├── requirements.txt
├── README.md
└── .gitignore
```

## Installation

1. Clone this repository:

```bash
git clone https://github.com/krishnadangode1405-creator/AI-Based-Interview-Performance-Analyzer.git
```

2. Open the project folder:

```bash
cd AI-Based-Interview-Performance-Analyzer
```

3. Install dependencies:

```bash
pip install -r requirements.txt
```

4. Run the application:

```bash
streamlit run app.py
```

## Project Team

- Krishna Vitthal Dangode
- Priti Laxman Gaware
- Nisha Pandharinath Jadhav

## Academic Information

MCA Research Project  
Deogiri College (Autonomous), Chhatrapati Sambhajinagar  
Academic Year: 2026–2027

## Disclaimer

This project is intended for interview practice and educational purposes. Its AI-generated indicators are estimates and should not be treated as definitive measures of a candidate's abilities.



## 📸 Project Screenshots

### 1. Candidate Login Page
The login page allows candidates to enter their Candidate ID, full name, password, and interview role to access the interview portal.

![Candidate Login Page](screenshots/1.png)

### 2. Candidate Interview Dashboard
The dashboard welcomes the candidate and provides an overview of the AI evaluation features, interview setup, and instructions to begin the interview.

![Candidate Interview Dashboard](screenshots/2.png)

### 3. Candidate Evaluation Report
Displays the overall interview performance score along with individual evaluation metrics, including technical knowledge, speech analysis, eye contact, and posture.

![Candidate Evaluation Report](screenshots/5.png)

### 4. Question-by-Question Review
Provides a detailed review of interview questions, candidate answers, and evaluation metrics to help identify performance gaps.

![Question-by-Question Review](screenshots/6.png)

### 5. Coaching and Improvement Plan
Presents candidate strengths and areas for improvement with suggestions to enhance future interview performance.

![Coaching and Improvement Plan](screenshots/7.png)

### 6. Download Evaluation Report
Allows candidates to download their interview evaluation report in PDF format for future reference.

![Download Evaluation Report](screenshots/8.png)
