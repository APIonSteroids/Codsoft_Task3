# 🎬 Movie Recommendation System

A Python-based movie recommendation system that suggests similar movies based on genre and storyline summaries. It uses **TF-IDF Vectorization** and **Cosine Similarity** to analyze text data and provide relevant movie recommendations. The system offers an interactive command-line interface for users to explore movie suggestions easily.

## 📖 Overview
This project recommends movies by comparing their genre and summary with other movies in the dataset. When a user inputs a movie title, the system provides the top 5 similar movies from the predefined list based on content similarity.

## 🍿 Features
- Suggests top 5 similar movies based on genre and summary.
- Uses natural language processing techniques like TF-IDF and cosine similarity.
- Interactive CLI interface for users.
- Preloaded with popular superhero, action, and sci-fi movies.

## 🧰 Tools & Libraries Used
- Python 3.8+
- pandas
- scikit-learn (TfidfVectorizer, cosine_similarity)

## 🚀 How to Run
1. Make sure Python 3.8 or higher is installed.
2. Install required libraries:
   ```
   pip install -r requirements.txt
   ```
3. Run the Python script:
   ```
   python movie_recommender.py
   ```
4. Enter a movie name and explore recommendations.

## 📂 Dataset
The dataset includes movie titles, genres, and summary descriptions for each movie to help analyze similarity.

## 📟 How It Works
1. Combines genre and summary into a text feature.
2. Uses TF-IDF to vectorize the text data.
3. Calculates cosine similarity between movies.
4. Returns top 5 recommended movies based on similarity scores.

## 🎯 Example Usage
Enter a movie like "Inception" and get similar movies such as "Interstellar" and "Doctor Strange". Type 'exit' to quit the program.

## 📂 Future Improvements
- Expand the dataset with more movies.
- Add user ratings for personalized recommendations.
- Build a web-based interface for easier access.

## 📜 License
This project is licensed under the MIT License.
