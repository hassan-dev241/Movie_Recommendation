# Movie Recommender System

A movie recommendation project built on the **MovieLens (small)** dataset. It uses two classic approaches, both in a single Jupyter notebook ([movie_recomm.ipynb](movie_recomm.ipynb)):

1. **Item-based collaborative filtering** with K-Nearest Neighbours (KNN). It recommends movies that the *same users* rated in a similar way.
2. **Content-based filtering** with TF-IDF. It recommends movies with similar *genres and titles*, and also builds personalised recommendations for a given user.

---

## Dataset

The data lives in [data/](data/) and comes from MovieLens:

| File | Rows | Columns | Description |
|------|------|---------|-------------|
| `movies.csv`  | 9,742   | `movieId, title, genres` | Movie titles with pipe-separated genres (e.g. `Adventure\|Animation\|Comedy`) |
| `ratings.csv` | 100,836 | `userId, movieId, rating, timestamp` | Ratings from 610 users on a 0.5 to 5.0 star scale |
| `tags.csv`    | 3,683   | `userId, movieId, tag, timestamp` | Free-text tags users gave to movies (loaded but not used by the models yet) |

---

## Method 1: Item-based collaborative filtering (KNN)

**Idea:** two movies are similar if the same users gave them similar ratings. The model doesn't need to know anything about the movie's content.

### Steps

1. **Build the user–item matrix.** Pivot `ratings` into a matrix with one row per movie, one column per user, and the rating as the value. Missing ratings are filled with `0`.

2. **Filter out noise.** Movies or users with very few ratings give unreliable similarities, so:
   - keep only movies rated by **more than 10 users**
   - keep only users who rated **more than 50 movies**

   This shrinks the matrix from 9,724 × 610 to **2,121 movies × 378 users**. Scatter plots of votes per movie and votes per user, each with its threshold line, back up these cut-offs.

3. **Convert to a sparse matrix.** Most cells in the matrix are zero (unrated). Storing it as a `scipy.sparse.csr_matrix` keeps only the non-zero values, which saves memory and speeds up computation. The notebook uses a small toy example to show what sparsity means (73% zeros).

4. **Fit a KNN model.**
   ```python
   NearestNeighbors(metric='cosine', algorithm='brute', n_neighbors=20, n_jobs=-1)
   ```
   Cosine distance compares the *pattern* of ratings rather than their absolute size, so it works well for rating vectors.

5. **Recommend.** `get_movie_recommendation(movie_name, n_movies_to_recommend=10)`:
   - finds the movie by a case-insensitive title search
   - looks up its row in the filtered matrix
   - asks KNN for the `n + 1` nearest neighbours and drops the movie itself
   - returns the titles with their cosine distance (lower means more similar)

### Example: `get_movie_recommendation('Iron Man')`

| # | Title | Distance |
|---|-------|----------|
| 1 | Up (2009) | 0.369 |
| 2 | Guardians of the Galaxy (2014) | 0.369 |
| 3 | Watchmen (2009) | 0.369 |
| 4 | Star Trek (2009) | 0.366 |
| 5 | Batman Begins (2005) | 0.363 |
| 6 | Avatar (2009) | 0.311 |
| 7 | Iron Man 2 (2010) | 0.307 |
| 8 | WALL·E (2008) | 0.298 |
| 9 | Dark Knight, The (2008) | 0.286 |
| 10 | Avengers, The (2012) | 0.285 |

The list is printed from least to most similar, so the closest match is at the bottom.

**Limitations:** cold start (a new movie with no ratings can't be recommended), and only movies that pass the popularity filter are covered. The title search also takes the *first* match. For example, `'Avengers'` matches *The Avengers (1998)* rather than the 2012 Marvel film, which explains its unexpected results.

---

## Method 2: Content-based filtering (TF-IDF)

**Idea:** recommend movies that are *described* similarly. It uses only movie metadata (genres and title), so no ratings are needed and new movies have no cold-start problem. The trade-off is that it can only find what is literally written in the metadata.

### Steps

1. **Build a text document per movie.** Replace the `|` in genres with spaces and append the lower-cased title:
   ```
   "Adventure Animation Children Comedy Fantasy toy story (1995)"
   ```

2. **Vectorise with TF-IDF.**
   ```python
   TfidfVectorizer(stop_words='english', ngram_range=(1, 2), min_df=2)
   ```
   - **TF** (term frequency): how often a word appears in this movie's document.
   - **IDF** (inverse document frequency): how rare the word is across all movies.
   - Distinctive words (e.g. *animation*, *noir*) get boosted, and common words are suppressed.
   - `ngram_range=(1, 2)` also captures two-word phrases such as *science fiction*.

   Result: a **9,742 × 5,701** sparse TF-IDF matrix.

3. **Compute cosine similarity the memory-safe way.** Computing the full movie × movie similarity matrix would create a dense 9,742 × 9,742 float64 array (about 720 MB), which can freeze a laptop. Instead, `similarity_for(idx)` compares **one** movie's vector against all the others when it is needed, a cheap 1 × n operation.

4. **Find similar movies.** `get_similar_movies(movie_id, n=10)` ranks all movies by similarity to the given `movieId`, drops the movie itself, and returns the top `n` with their similarity scores.

5. **Make personalised recommendations.** `user_recommendations(user_id, n=10)` builds a **user profile** from the content of movies the user rated:
   - add up each rated movie's similarity vector, weighted by the user's rating
   - normalise by the sum of the weights
   - exclude movies the user has already watched
   - return the top `n` highest-scoring movies

   Example: `user_recommendations(173, 10)` returns Action | Adventure | Thriller titles such as *Cliffhanger*, *Goldfinger*, *Thunderball* and *The Rock*.

---

## Comparing the two approaches

| | Collaborative filtering (KNN) | Content-based (TF-IDF) |
|---|---|---|
| Uses | User ratings | Genres and title text |
| Finds | "Users who liked X also liked Y" | "Movies described like X" |
| Cold start for new movies | Yes, needs ratings | No |
| Surprising or diverse results | Yes | Limited to similar metadata |
| Coverage | Only movies with more than 10 ratings | All 9,742 movies |

---

## Getting started

### Requirements

- Python 3.8+
- `pandas`, `numpy`, `matplotlib`, `scipy`, `scikit-learn`, `jupyter`

```bash
pip install pandas numpy matplotlib scipy scikit-learn jupyter
```

### Run

```bash
git clone <this-repo-url>
cd AI_BUILDERS_MOVIE_RECOMMENDER
jupyter notebook movie_recomm.ipynb
```

Run the cells from top to bottom. The notebook expects the CSV files in `./data/`.

---

## Project structure

```
AI_BUILDERS_MOVIE_RECOMMENDER/
├── data/
│   ├── movies.csv
│   ├── ratings.csv
│   └── tags.csv
├── movie_recomm.ipynb   # all code: data loading, KNN CF, TF-IDF content-based
└── README.md
```

---

## Possible improvements

- Combine both methods into a **hybrid recommender** (e.g. a weighted blend of the KNN and TF-IDF scores).
- Use `tags.csv` as extra text in the content-based model.
- Pick the right movie when a title search matches several films (e.g. let the user choose).
- Evaluate the models with offline metrics such as precision@k and recall@k on a held-out set of ratings.
