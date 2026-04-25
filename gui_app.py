import tkinter as tk
from tkinter import messagebox, ttk
import pandas as pd
import numpy as np
import joblib
import os
from PIL import Image, ImageTk
from tensorflow.keras.models import load_model
import nltk
from nltk.sentiment import SentimentIntensityAnalyzer

# ---------------- NLP SETUP ----------------
nltk.download('vader_lexicon')
sia = SentimentIntensityAnalyzer()

def get_sentiment_score(text):
    return sia.polarity_scores(text)['compound'] if text else 0.0

# ---------------- PATHS ----------------
LOGO_PATH = "logos"
BG_IMAGE_PATH = os.path.join(LOGO_PATH, "bg.jpeg")
DETAILS_FILE = "predictions.csv"

# ---------------- FONTS ----------------
APP_FONT = ("Times New Roman", 11, "bold")
HEADING_FONT = ("Futura-Maxi", 28, "bold")

# ---------------- LOAD DATA ----------------
matches = pd.read_csv("data/matches_laliga.csv")
clubs = pd.read_csv("data/club.csv")
clubs.rename(columns={'Club Name': 'team'}, inplace=True)

matches.fillna(0, inplace=True)
clubs.fillna(0, inplace=True)

team_stats = matches.groupby('team').agg(
    avg_gf=('gf', 'mean'),
    avg_ga=('ga', 'mean'),
    avg_sh=('sh', 'mean'),
    avg_sot=('sot', 'mean')
).reset_index()

team_stats = team_stats.merge(clubs, on='team', how='left')
team_stats.fillna(0, inplace=True)
team_stats.set_index('team', inplace=True)

# ---------------- LOAD MODELS ----------------
knn = joblib.load("models/knn.pkl")
nb = joblib.load("models/naive_bayes.pkl")
nn = load_model("models/neural_net.h5")

# ---------------- HELPERS ----------------
def load_logo(team, label):
    path = os.path.join(LOGO_PATH, f"{team}.png")
    if os.path.exists(path):
        img = Image.open(path).resize((60, 60))
        img = ImageTk.PhotoImage(img)
        label.config(image=img)
        label.image = img
    else:
        label.config(
            image="",
            text="No Logo",
            fg="black",
            font=APP_FONT,
            bg=label.master["bg"]
        )

def confidence_text(conf):
    if conf >= 0.6:
        return "🔥 Strong Confidence"
    elif conf >= 0.45:
        return "⚖️ Moderate Confidence"
    else:
        return "😐 Low Confidence"

# ---------------- SAVE DETAILS ----------------
def save_prediction(team1, team2, c1, c2, s1, s2, winner, conf):
    df = pd.DataFrame([{
        "Team1": team1,
        "Team2": team2,
        "Comment1": c1,
        "Comment2": c2,
        "Sentiment1": s1,
        "Sentiment2": s2,
        "Winner": winner,
        "Confidence": conf
    }])
    if os.path.exists(DETAILS_FILE):
        df.to_csv(DETAILS_FILE, mode="a", header=False, index=False)
    else:
        df.to_csv(DETAILS_FILE, index=False)

# ---------------- PREDICTION ----------------
def predict():
    try:
        team1 = entry_team1.get().strip()
        team2 = entry_team2.get().strip()

        c1 = text_team1.get("1.0", tk.END).strip()
        c2 = text_team2.get("1.0", tk.END).strip()

        if team1 not in team_stats.index or team2 not in team_stats.index:
            messagebox.showerror("Error", "Invalid team name")
            return

        t1 = team_stats.loc[team1]
        t2 = team_stats.loc[team2]

        s1 = get_sentiment_score(c1)
        s2 = get_sentiment_score(c2)

        features = np.array([[ 
            t1['avg_gf'] - t2['avg_gf'],
            t1['avg_ga'] - t2['avg_ga'],
            t1['avg_sh'] - t2['avg_sh'],
            t1['avg_sot'] - t2['avg_sot'],
            
            t1['Squad Size'] - t2['Squad Size'],
            t1['Average Age Of Players'] - t2['Average Age Of Players'],
            t1['Market Value Of Club In Millions(£)'] - t2['Market Value Of Club In Millions(£)'],
            
            s1, s2
        ]])

        prob = (
            knn.predict_proba(features) +
            nb.predict_proba(features) +
            nn.predict(features)
        ) / 3

        pred = np.argmax(prob)
        conf = float(np.max(prob))

        winner = team1 if pred == 2 else team2 if pred == 0 else "Draw"

        load_logo(team1, team1_logo)
        load_logo(team2, team2_logo)

        if winner != "Draw":
            load_logo(winner, result_logo)
        else:
            result_logo.config(text="🤝", fg="white", font=("Times New Roman", 40))

        result_text.config(
            text=f"🏆 Result: {winner}\n"
                 f"📊 Confidence: {conf:.2f}\n"
                 f"{confidence_text(conf)}",
            fg="white"
        )

        save_prediction(team1, team2, c1, c2, s1, s2, winner, conf)

    except Exception as e:
        messagebox.showerror("Prediction Error", str(e))

# ---------------- VIEW STATS ----------------
def view_details_popup():
    if not os.path.exists(DETAILS_FILE):
        messagebox.showinfo("Info", "No prediction details found.")
        return

    df = pd.read_csv(DETAILS_FILE)
    popup = tk.Toplevel(root)
    popup.title("Prediction Details")
    popup.geometry("900x400")

    tree = ttk.Treeview(popup, columns=list(df.columns), show="headings")
    for col in df.columns:
        tree.heading(col, text=col)
        tree.column(col, width=120, anchor="center")

    for _, row in df.iterrows():
        tree.insert("", "end", values=list(row))

    tree.pack(expand=True, fill="both")

# ---------------- GUI ----------------
root = tk.Tk()
root.title("SmartMatchPredictor - LaLiga")
root.geometry("735x550")  # increased height

canvas = tk.Canvas(root, highlightthickness=0)
canvas.pack(fill="both", expand=True)

bg_img = Image.open(BG_IMAGE_PATH).resize((735, 550))
bg_photo = ImageTk.PhotoImage(bg_img)
canvas.create_image(0, 0, image=bg_photo, anchor="nw")

# ---------- HEADER ----------
laliga_img = Image.open(os.path.join(LOGO_PATH, "laliga.png")).resize((90, 90))
laliga_photo = ImageTk.PhotoImage(laliga_img)
canvas.create_image(330, 55, image=laliga_photo)

# ---------- TEAM 1 ----------
canvas.create_text(120, 120, text="Team 1", font=APP_FONT, fill="white")
entry_team1 = tk.Entry(root, font=APP_FONT, width=25)
canvas.create_window(270, 120, window=entry_team1)

team1_logo = tk.Label(root, bg=None)
canvas.create_window(520, 145, window=team1_logo)

canvas.create_text(120, 155, text="Team 1 Comment", font=APP_FONT, fill="white")
text_team1 = tk.Text(root, height=2, width=30, font=APP_FONT)
canvas.create_window(320, 165, window=text_team1)

# ---------- TEAM 2 ----------
canvas.create_text(120, 235, text="Team 2", font=APP_FONT, fill="white")
entry_team2 = tk.Entry(root, font=APP_FONT, width=25)
canvas.create_window(270, 235, window=entry_team2)

team2_logo = tk.Label(root, bg=None)
canvas.create_window(520, 260, window=team2_logo)

canvas.create_text(120, 270, text="Team 2 Comment", font=APP_FONT, fill="white")
text_team2 = tk.Text(root, height=2, width=30, font=APP_FONT)
canvas.create_window(320, 280, window=text_team2)

# ---------- BUTTONS ----------
btn_predict = tk.Button(
    root, text="Predict Match Result",
    font=("Times New Roman", 12, "bold"),
    bg="#97B067", fg="white",
    command=predict
)
canvas.create_window(260, 360, window=btn_predict)

btn_stats = tk.Button(
    root, text="View Details / Stats",
    font=APP_FONT,
    bg="#2F5249", fg="white",
    command=view_details_popup
)
canvas.create_window(420, 360, window=btn_stats)

# ---------- RESULT LOGO ----------
result_logo = tk.Label(root, bg=root["bg"])
canvas.create_window(360, 430, window=result_logo)

# ---------- RESULT TEXT ----------
result_text = tk.Label(
    root,
    font=("Times New Roman", 12, "bold"),
    fg="white",
    bg="#000000",
    justify="center",
    padx=10,
    pady=6
)
canvas.create_window(360, 508, window=result_text)

root.mainloop()
