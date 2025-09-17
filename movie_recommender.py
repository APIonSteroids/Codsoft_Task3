import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# Dataset
movies_data = {
    "Title": [
        "Inception", "Interstellar", "The Dark Knight", "Avengers: Endgame",
        "Iron Man", "Doctor Strange", "Spider-Man: No Way Home",
        "Guardians of the Galaxy", "Thor: Ragnarok", "Black Panther",
        "The Batman", "Aquaman", "Joker", "Shang-Chi", "Eternals"
    ],
    "Genre": [
        "Sci-Fi Thriller", "Sci-Fi Adventure", "Action Crime", "Action Superhero",
        "Action Sci-Fi", "Fantasy Adventure", "Action Superhero",
        "Sci-Fi Comedy", "Fantasy Action", "Action Drama",
        "Action Mystery", "Fantasy Adventure", "Crime Drama",
        "Fantasy Martial-Arts", "Sci-Fi Action"
    ],
    "Summary": [
        "A thief enters dreams to steal corporate secrets and plants an idea.",
        "A team travels through a wormhole to find a new home for humanity.",
        "Batman fights Joker, who brings chaos and anarchy to Gotham City.",
        "The Avengers unite to stop Thanos and reverse his destruction.",
        "Tony Stark builds an advanced suit and becomes the superhero Iron Man.",
        "A surgeon masters mystical arts to protect the multiverse from evil.",
        "Spider-Man teams up with allies across the multiverse to fight villains.",
        "Misfit criminals form a team to save the galaxy from destruction.",
        "Thor faces his sister Hela to save Asgard from ultimate doom.",
        "T'Challa becomes king and fights to protect Wakanda from invaders.",
        "Batman faces Riddler, who exposes dark secrets in Gotham City.",
        "Aquaman claims his destiny as king of Atlantis while stopping a war.",
        "A failed comedian becomes the infamous criminal mastermind, Joker.",
        "Shang-Chi confronts his past and battles his powerful father.",
        "Eternals awaken to stop an ancient threat endangering Earth."
    ]
}

movie_df = pd.DataFrame(movies_data)

# Step 2: Prepare data features
movie_df["Features"] = movie_df["Genre"] + " " + movie_df["Summary"]

# Step 3: Convert text into numerical vectors
vectorizer = TfidfVectorizer(stop_words="english")
vector_matrix = vectorizer.fit_transform(movie_df["Features"])

# Step 4: Calculate similarity scores
similarity_scores = cosine_similarity(vector_matrix)

# Step 5: Movie recommendation function
def recommend_movies(movie_title):
    movie_title = movie_title.strip()
    if movie_title not in movie_df["Title"].values:
        print(f" Sorry, '{movie_title}' is not in our movie list.")
        return

    movie_index = movie_df[movie_df["Title"] == movie_title].index[0]
    scores = list(enumerate(similarity_scores[movie_index]))
    sorted_movies = sorted(scores, key=lambda x: x[1], reverse=True)

    print(f"\n Top 5 Movie Recommendations for '{movie_title}':\n")
    for idx, _ in sorted_movies[1:6]:
        print(f"- {movie_df['Title'][idx]}  ({movie_df['Genre'][idx]})")

# Step 6: Interactive user input
print("==============================================")
print("    Welcome to Tirth's Movie Recommender    ")
print("==============================================")
print("Type the name of a movie to get similar recommendations.")
print("\nAvailable Movies:\n")
print(", ".join(movie_df["Title"].values))

while True:
    user_input = input("\nEnter a movie name (or type 'exit' to quit): ")
    if user_input.lower() == "exit":
        print("\n Thank you for using Tirth's Movie Recommendation System! ")
        break
    recommend_movies(user_input)
