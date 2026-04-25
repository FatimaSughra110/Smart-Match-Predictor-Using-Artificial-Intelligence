# =====================================================
# SmartMatchPredictor with NLP Sentiment Analysis (Fixed)
# =====================================================

import pandas as pd
import numpy as np
import joblib
import nltk

from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, confusion_matrix
from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import GaussianNB

from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense

from nltk.sentiment import SentimentIntensityAnalyzer

# -----------------------------
# NLP Setup
# -----------------------------
nltk.download('vader_lexicon')
sia = SentimentIntensityAnalyzer()

def get_sentiment_score(text):
    """Returns compound sentiment score between -1 and +1"""
    return sia.polarity_scores(text)['compound'] if text else 0.0

# -----------------------------
# PHASE 1: Load Data
# -----------------------------
matches = pd.read_csv("data/matches_laliga.csv")
clubs = pd.read_csv("data/club.csv")

clubs.rename(columns={'Club Name': 'team'}, inplace=True)
clubs.fillna(0, inplace=True)
matches.fillna(0, inplace=True)

# -----------------------------
# PHASE 2: Match Result Label
# -----------------------------
def get_result(row):
    if row['gf'] > row['ga']:
        return 2   # Win
    elif row['gf'] == row['ga']:
        return 1   # Draw
    else:
        return 0   # Loss

matches['result'] = matches.apply(get_result, axis=1)

# -----------------------------
# PHASE 3: Team Statistics
# -----------------------------
team_stats = matches.groupby('team').agg(
    avg_gf=('gf', 'mean'),
    avg_ga=('ga', 'mean'),
    avg_sh=('sh', 'mean'),
    avg_sot=('sot', 'mean')
).reset_index()

team_stats = team_stats.merge(clubs, on='team', how='left')
team_stats.fillna(0, inplace=True)

# -----------------------------
# PHASE 4: Model Training
# -----------------------------
def train_models(save_models=True):

    feature_rows = []
    labels = []

    teams = team_stats['team'].values

    for team1 in teams:
        for team2 in teams:
            if team1 == team2:
                continue

            t1 = team_stats[team_stats['team'] == team1].iloc[0]
            t2 = team_stats[team_stats['team'] == team2].iloc[0]

            match = matches[
                (matches['team'] == team1) &
                (matches['opponent'] == team2)
            ]

            if not match.empty:
                # Only compute features if match exists
                features = [
                    t1['avg_gf'] - t2['avg_gf'],
                    t1['avg_ga'] - t2['avg_ga'],
                    t1['avg_sh'] - t2['avg_sh'],
                    t1['avg_sot'] - t2['avg_sot'],

                    t1['Squad Size'] - t2['Squad Size'],
                    t1['Average Age Of Players'] - t2['Average Age Of Players'],
                    t1['Market Value Of Club In Millions(£)'] - t2['Market Value Of Club In Millions(£)'],

                    0.0, 0.0  # Sentiment placeholders
                ]

                feature_rows.append(features)
                labels.append(match['result'].iloc[0])

    X = np.array(feature_rows)
    y = np.array(labels)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    # -----------------------------
    # KNN
    # -----------------------------
    knn = KNeighborsClassifier(n_neighbors=5)
    knn.fit(X_train, y_train)

    # -----------------------------
    # Naive Bayes
    # -----------------------------
    nb = GaussianNB()
    nb.fit(X_train, y_train)

    # -----------------------------
    # Neural Network
    # -----------------------------
    nn = Sequential([
        Dense(64, activation='relu', input_shape=(9,)),
        Dense(32, activation='relu'),
        Dense(3, activation='softmax')
    ])

    nn.compile(
        optimizer='adam',
        loss='sparse_categorical_crossentropy',
        metrics=['accuracy']
    )

    nn.fit(X_train, y_train, epochs=20, batch_size=16, verbose=0)

    # -----------------------------
    # Evaluation
    # -----------------------------
    pred_knn = knn.predict(X_test)
    pred_nb = nb.predict(X_test)
    pred_nn = np.argmax(nn.predict(X_test), axis=1)

    print("KNN Accuracy:", accuracy_score(y_test, pred_knn))
    print("Naive Bayes Accuracy:", accuracy_score(y_test, pred_nb))
    print("Neural Network Accuracy:", accuracy_score(y_test, pred_nn))
    print("\nConfusion Matrix (KNN):\n", confusion_matrix(y_test, pred_knn))

    # Ensemble
    prob_knn = knn.predict_proba(X_test)
    prob_nb = nb.predict_proba(X_test)
    prob_nn = nn.predict(X_test)

    ensemble_prob = (prob_knn + prob_nb + prob_nn) / 3
    ensemble_pred = np.argmax(ensemble_prob, axis=1)

    print("\nEnsemble Accuracy:", accuracy_score(y_test, ensemble_pred))

    # -----------------------------
    # Save Models
    # -----------------------------
    if save_models:
        joblib.dump(knn, "models/knn.pkl")
        joblib.dump(nb, "models/naive_bayes.pkl")
        nn.save("models/neural_net.h5")
        print("\nMODELS SAVED SUCCESSFULLY")

    return knn, nb, nn, team_stats.set_index('team')


# -----------------------------
# PHASE 5: Prediction with NLP
# -----------------------------
def predict_match(team1, team2, comment1, comment2, models, team_stats):
    knn, nb, nn = models

    t1 = team_stats.loc[team1]
    t2 = team_stats.loc[team2]

    s1 = get_sentiment_score(comment1)
    s2 = get_sentiment_score(comment2)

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

    prob_knn = knn.predict_proba(features)
    prob_nb = nb.predict_proba(features)
    prob_nn = nn.predict(features)

    final_prob = (prob_knn + prob_nb + prob_nn) / 3
    result_idx = np.argmax(final_prob)

    return ["LOSS", "DRAW", "WIN"][result_idx]


# -----------------------------
# MAIN
# -----------------------------
if __name__ == "__main__":
    knn_model, nb_model, nn_model, team_stats_indexed = train_models()
