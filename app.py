
from flask import Flask, render_template, request
import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

app = Flask(__name__)

# Wellness recommendation dataset
data = {
    "category": [
        "Fitness", "Fitness", "Fitness", "Fitness", "Fitness",
        "Nutrition", "Nutrition", "Nutrition", "Nutrition", "Nutrition",
        "Wellness", "Wellness", "Wellness", "Wellness", "Wellness"
    ],
    "name": [
        "Morning Walking", "Yoga", "Cycling", "Strength Training",
        "Stretching", "Fruit Bowl", "Vegetable Salad",
        "Balanced Breakfast", "Healthy Protein Meal", "Hydration Habit",
        "Meditation", "Reading", "Sleep Routine",
        "Deep Breathing", "Outdoor Relaxation"
    ],
    "goal": [
        "General Fitness", "Flexibility", "Weight Management",
        "Muscle Strength", "Flexibility", "Healthy Eating",
        "Healthy Eating", "Energy", "Muscle Strength", "Hydration",
        "Stress Management", "Mental Wellness", "Better Sleep",
        "Stress Management", "Mental Wellness"
    ],
    "description": [
        "A gentle walking activity for daily movement.",
        "A gentle yoga practice for flexibility and relaxation.",
        "Cycling for cardiovascular fitness and enjoyment.",
        "Strength exercises for building muscular fitness.",
        "Gentle stretching to improve mobility.",
        "A mix of fresh fruits for a nutritious snack.",
        "A colorful selection of vegetables for balanced eating.",
        "A nutritious breakfast to start the day.",
        "A balanced meal containing protein-rich foods.",
        "Build a regular water-drinking habit.",
        "A mindfulness practice for relaxation.",
        "Reading for learning and mental relaxation.",
        "Maintain a consistent sleep schedule.",
        "Slow breathing exercises for relaxation.",
        "Spend time outdoors in a relaxing environment."
    ],
    "interests": [
        "walking outdoor beginner", "yoga relaxation flexibility",
        "cycling outdoor fitness", "gym strength exercise",
        "flexibility beginner", "fruits vegetarian healthy",
        "vegetables vegetarian healthy", "breakfast energy vegetarian",
        "protein food nutrition", "water hydration healthy",
        "meditation mindfulness", "reading learning", "sleep relaxation",
        "breathing meditation relaxation", "nature outdoor relaxation"
    ]
}

wellness_df = pd.DataFrame(data)

wellness_df["combined_features"] = (
    wellness_df["category"] + " " +
    wellness_df["name"] + " " +
    wellness_df["goal"] + " " +
    wellness_df["description"] + " " +
    wellness_df["interests"]
)

tfidf = TfidfVectorizer(stop_words="english")
tfidf_matrix = tfidf.fit_transform(wellness_df["combined_features"])

def create_user_profile(name, age, fitness_goal, activity_level,
                        food_preference, interests):
    return {
        "name": name,
        "age": age,
        "fitness_goal": fitness_goal,
        "activity_level": activity_level,
        "food_preference": food_preference,
        "interests": interests
    }

def generate_user_preferences(user_profile):
    return (
        user_profile["fitness_goal"] + " " +
        user_profile["activity_level"] + " " +
        user_profile["food_preference"] + " " +
        user_profile["interests"]
    )

def recommend_by_category(user_profile, category, top_n=3):
    preferences = generate_user_preferences(user_profile)
    category_df = wellness_df[wellness_df["category"] == category]

    category_vectors = tfidf.transform(
        category_df["combined_features"]
    )
    user_vector = tfidf.transform([preferences])

    scores = cosine_similarity(user_vector, category_vectors)[0]
    top_indices = scores.argsort()[::-1][:top_n]

    results = category_df.iloc[top_indices][
        ["name", "goal", "description"]
    ].copy()

    results["match_score"] = (scores[top_indices] * 100).round(2)
    return results.reset_index(drop=True)

def explain_recommendation(user_profile, recommendation):
    explanations = []

    if user_profile["fitness_goal"].lower() in (
        recommendation["goal"].lower() + " " +
        recommendation["description"].lower()
    ):
        explanations.append("Matches your fitness goal.")

    if user_profile["food_preference"].lower() == "vegetarian":
        if "vegetarian" in recommendation["interests"].lower():
            explanations.append("Matches your food preference.")

    if not explanations:
        explanations.append("Selected based on preference similarity.")

    return " ".join(explanations)

@app.route("/")
def home():
    return render_template("index.html")

@app.route("/recommend", methods=["POST"])
def recommend():
    name = request.form.get("name", "").strip()
    age = int(request.form.get("age", 18))
    fitness_goal = request.form.get("fitness_goal", "General Fitness")
    activity_level = request.form.get("activity_level", "Beginner")
    food_preference = request.form.get("food_preference", "No Preference")
    interests = request.form.get("interests", "")

    if not name or age < 1 or age > 120:
        return "Please enter a valid name and age.", 400

    user_profile = create_user_profile(
        name, age, fitness_goal, activity_level,
        food_preference, interests
    )

    categories = {}

    for category in ["Fitness", "Nutrition", "Wellness"]:
        results = recommend_by_category(
            user_profile, category, top_n=3
        )

        recommendations = []

        for _, item in results.iterrows():
            original = wellness_df[
                wellness_df["name"] == item["name"]
            ].iloc[0]

            recommendations.append({
                "name": item["name"],
                "description": item["description"],
                "match_score": item["match_score"],
                "reason": explain_recommendation(
                    user_profile, original
                )
            })

        categories[category] = recommendations

    return render_template(
        "results.html",
        name=name,
        fitness_goal=fitness_goal,
        activity_level=activity_level,
        categories=categories
    )

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=10000)
