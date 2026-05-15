import streamlit as st
import pandas as pd
import ast

from sklearn.feature_extraction.text import CountVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# =========================================================
# PAGE CONFIG
# =========================================================

st.set_page_config(
    page_title="CineMatch AI",
    layout="wide",
    initial_sidebar_state="expanded"
)

# =========================================================
# CUSTOM CSS
# =========================================================

st.markdown("""
<style>

/* =====================================================
APP BACKGROUND
===================================================== */

[data-testid="stAppViewContainer"] {
    background:
    linear-gradient(
        rgba(0,0,0,0.22),
        rgba(0,0,0,0.22)
    ),
    url("https://images.unsplash.com/photo-1489599849927-2ee91cede3ba?auto=format&fit=crop&w=2400&q=100");

    background-size: cover;       /* default responsive scaling */
    background-position: center center;
    background-repeat: no-repeat;
    background-attachment: fixed;

    width: 100%;
    min-height: 100vh;

    transition: background-size 0.3s ease, background-position 0.3s ease;
}

/* =====================================================
RESPONSIVE BACKGROUND BEHAVIOR
===================================================== */

/* On medium screens (sidebar open reduces viewport) → stretch */
@media (max-width: 1200px) {
    [data-testid="stAppViewContainer"] {
        background-size: 100% 100%;   /* fills viewport, may distort */
    }
}

/* On small screens → contain to avoid distortion */
@media (max-width: 768px) {
    [data-testid="stAppViewContainer"] {
        background-size: contain;     /* keeps proportions */
        background-repeat: no-repeat;
        background-color: #000;       /* fills gaps if any */
    }
}

/* When sidebar opens */
[data-testid="stAppViewContainer"] {
    background:
    linear-gradient(
        rgba(0,0,0,0.22),
        rgba(0,0,0,0.22)
    ),
    url("https://images.unsplash.com/photo-1489599849927-2ee91cede3ba?auto=format&fit=crop&w=2400&q=100");

    background-size: cover;       /* responsive scaling */
    background-position: center;  /* keeps centered */
    background-repeat: no-repeat;
    background-attachment: fixed;

    width: 100%;
    min-height: 100vh;

    transition: background-size 0.3s ease, background-position 0.3s ease;
}


/* =====================================================
TOP HEADER
===================================================== */

header[data-testid="stHeader"] {
    background: transparent !important;
}

/* Header Toolbar */

[data-testid="stToolbar"] {
    right: 1rem;
}

/* Sidebar Toggle Button */

button[kind="header"] {
    background: transparent !important;
    color: white !important;
    border: none !important;
}

/* Sidebar Icon */

button[kind="header"] svg {
    fill: white !important;
    color: white !important;
    width: 1.5rem !important;
    height: 1.5rem !important;
}

/* =====================================================
HIDE STREAMLIT BRANDING
===================================================== */

#MainMenu {
    visibility: hidden;
}

footer {
    visibility: hidden;
}

/* =====================================================
MAIN CONTAINER
===================================================== */

.main .block-container {
    padding-top: 2rem;
    padding-left: 4rem;
    padding-right: 4rem;
    padding-bottom: 2rem;
}

/* =====================================================
SIDEBAR
===================================================== */

section[data-testid="stSidebar"] {
    background: rgba(10, 15, 30, 0.72) !important;
    backdrop-filter: blur(14px);
    border-right: 1px solid rgba(255,255,255,0.08);

    transition: all 0.3s ease-in-out;
}

/* Sidebar Text */

section[data-testid="stSidebar"] * {
    color: white !important;
}

/* =====================================================
MAIN TITLE
===================================================== */

.main-title {
    text-align: center;
    font-size: 82px;
    font-weight: 800;
    color: #ff4b4b;
    margin-top: 20px;
    letter-spacing: 2px;

    text-shadow:
        0px 0px 20px rgba(255,75,75,0.6),
        2px 2px 15px rgba(0,0,0,0.9);
}

/* =====================================================
SUBTITLE
===================================================== */

.subtitle {
    text-align: center;
    color: #ffffff;
    font-size: 23px;
    line-height: 1.9;

    margin-top: 10px;
    margin-bottom: 50px;

    padding-left: 120px;
    padding-right: 120px;

    text-shadow:
        1px 1px 8px rgba(0,0,0,0.9);
}

/* =====================================================
CARDS
===================================================== */

.card {
    background: rgba(12,12,12,0.58);

    padding: 38px;

    border-radius: 24px;

    margin-bottom: 30px;

    border: 1px solid rgba(255,255,255,0.08);

    box-shadow:
        0px 8px 30px rgba(0,0,0,0.45);

    backdrop-filter: blur(8px);

    transition: 0.3s;
}

.card:hover {
    transform: translateY(-3px);
}

/* =====================================================
BUTTONS
===================================================== */

.stButton > button {

    background:
    linear-gradient(
        90deg,
        #ff512f,
        #dd2476
    );

    color: white;

    border-radius: 14px;

    border: none;

    padding: 15px 28px;

    font-size: 18px;

    font-weight: 700;

    width: 100%;

    transition: 0.3s;
}

.stButton > button:hover {

    transform: scale(1.02);

    box-shadow:
        0px 0px 20px rgba(255,75,75,0.65);
}

/* =====================================================
SELECT BOX
===================================================== */

div[data-baseweb="select"] {

    background: rgba(28,31,38,0.95);

    border-radius: 12px;
}

/* =====================================================
MOVIE CARDS
===================================================== */

.movie-card {

    background: rgba(15,15,15,0.72);

    padding: 24px;

    border-radius: 18px;

    margin-bottom: 18px;

    border-left: 5px solid #ff4b4b;

    backdrop-filter: blur(8px);

    transition: 0.3s;
}

.movie-card:hover {

    transform: translateY(-4px);

    box-shadow:
        0px 0px 20px rgba(255,75,75,0.35);
}

/* =====================================================
FOOTER
===================================================== */

.footer {

    text-align: center;

    color: #f0f0f0;

    margin-top: 45px;

    font-size: 15px;

    text-shadow:
        1px 1px 5px rgba(0,0,0,0.9);
}

/* =====================================================
RESPONSIVE DESIGN
===================================================== */

@media (max-width: 992px) {

    .main-title {
        font-size: 58px;
    }

    .subtitle {
        font-size: 18px;
        padding-left: 25px;
        padding-right: 25px;
    }

    .main .block-container {
        padding-left: 1.5rem;
        padding-right: 1.5rem;
    }
}

@media (max-width: 600px) {

    .main-title {
        font-size: 44px;
    }

    .subtitle {
        font-size: 16px;
        line-height: 1.7;
    }

    .card {
        padding: 22px;
    }
}

</style>
""", unsafe_allow_html=True)

# =========================================================
# SIDEBAR
# =========================================================

st.sidebar.title("🎬 CineMatch AI")

st.sidebar.markdown("---")

st.sidebar.write("🎯 AI Recommendation Engine")
st.sidebar.success("System Active ✅")

st.sidebar.markdown("---")

st.sidebar.write("🎥 Personalized Movie Discovery")
st.sidebar.write("🍿 Smart Recommendation Technology")
st.sidebar.write("⚡ Powered by Machine Learning")

# =========================================================
# LOAD DATA
# =========================================================

@st.cache_data
def load_data():

    movies = pd.read_csv("tmdb_5000_movies.csv")
    credits = pd.read_csv("tmdb_5000_credits.zip")

    movies = movies.merge(credits, on='title')

    return movies

movies = load_data()

# =========================================================
# DATA CLEANING
# =========================================================

movies = movies[
    ['movie_id', 'title', 'overview',
     'genres', 'keywords', 'cast', 'crew']
]

movies.dropna(inplace=True)

# =========================================================
# HELPER FUNCTIONS
# =========================================================

def convert(text):

    L = []

    for i in ast.literal_eval(text):
        L.append(i['name'])

    return L

movies['genres'] = movies['genres'].apply(convert)
movies['keywords'] = movies['keywords'].apply(convert)

# =========================================================
# CAST CLEANING
# =========================================================

def convert_cast(text):

    L = []

    counter = 0

    for i in ast.literal_eval(text):

        if counter != 3:
            L.append(i['name'])
            counter += 1

        else:
            break

    return L

movies['cast'] = movies['cast'].apply(convert_cast)

# =========================================================
# DIRECTOR EXTRACTION
# =========================================================

def fetch_director(text):

    L = []

    for i in ast.literal_eval(text):

        if i['job'] == 'Director':
            L.append(i['name'])

    return L

movies['crew'] = movies['crew'].apply(fetch_director)

# =========================================================
# TEXT PREPROCESSING
# =========================================================

movies['overview'] = movies['overview'].apply(
    lambda x: x.split()
)

movies['genres'] = movies['genres'].apply(
    lambda x: [i.replace(" ", "") for i in x]
)

movies['keywords'] = movies['keywords'].apply(
    lambda x: [i.replace(" ", "") for i in x]
)

movies['cast'] = movies['cast'].apply(
    lambda x: [i.replace(" ", "") for i in x]
)

movies['crew'] = movies['crew'].apply(
    lambda x: [i.replace(" ", "") for i in x]
)

# =========================================================
# CREATE TAGS
# =========================================================

movies['tags'] = (
    movies['overview'] +
    movies['genres'] +
    movies['keywords'] +
    movies['cast'] +
    movies['crew']
)

new_df = movies[['movie_id', 'title', 'tags']]

new_df['tags'] = new_df['tags'].apply(
    lambda x: " ".join(x)
)

new_df['tags'] = new_df['tags'].apply(
    lambda x: x.lower()
)

# =========================================================
# VECTORIZATION
# =========================================================

cv = CountVectorizer(
    max_features=5000,
    stop_words='english'
)

vectors = cv.fit_transform(
    new_df['tags']
).toarray()

# =========================================================
# COSINE SIMILARITY
# =========================================================

similarity = cosine_similarity(vectors)

# =========================================================
# RECOMMENDATION FUNCTION
# =========================================================

def recommend(movie):

    movie_index = new_df[
        new_df['title'] == movie
    ].index[0]

    distances = similarity[movie_index]

    movies_list = sorted(
        list(enumerate(distances)),
        reverse=True,
        key=lambda x: x[1]
    )[1:6]

    recommended_movies = []

    for i in movies_list:

        recommended_movies.append(
            new_df.iloc[i[0]].title
        )

    return recommended_movies

# =========================================================
# HEADER
# =========================================================

st.markdown("""
<div class='main-title'>
🎬 CineMatch AI
</div>
""", unsafe_allow_html=True)

st.markdown("""
<div class='subtitle'>

A Machine Learning-powered recommendation system that analyzes movie metadata, genres, cast, keywords, and user interests to suggest films viewers are likely to enjoy 🎥🍿

</div>
""", unsafe_allow_html=True)

# =========================================================
# HERO SECTION
# =========================================================

st.markdown("""
<div class='card'>

<h2 style='text-align:center; color:white; font-size:48px;'>
🍿 Discover Your Next Favorite Movie
</h2>

<p style='text-align:center; color:#f0f0f0; font-size:20px;'>

Get personalized movie recommendations powered by AI and content-based filtering technology.

</p>

</div>
""", unsafe_allow_html=True)

# =========================================================
# RECOMMENDATION SECTION
# =========================================================

st.markdown('<div class="card">', unsafe_allow_html=True)

st.subheader("🎥 Select a Movie")

selected_movie_name = st.selectbox(
    "Choose a movie",
    ["Choose a movie"] + list(new_df['title'].values),
    label_visibility="collapsed"
)

if st.button("🚀 Generate Recommendations"):

    if selected_movie_name == "Choose a movie":

        st.warning("⚠️ Please select a movie first")

    else:

        with st.spinner(
            "🍿 Analyzing movie patterns and finding recommendations..."
        ):

            recommendations = recommend(
                selected_movie_name
            )

        st.subheader("✨ Recommended For You")

        for movie in recommendations:

            st.markdown(f"""
            <div class="movie-card">

            <h3>🎬 {movie}</h3>

            <p style='color:#f0f0f0; font-size:16px;'>

            Recommended based on similar genres,
            cast members, story patterns,
            and cinematic themes.

            </p>

            ⭐ AI Match Score: Excellent

            </div>
            """, unsafe_allow_html=True)

st.markdown('</div>', unsafe_allow_html=True)

# =========================================================
# FOOTER
# =========================================================

st.markdown("""
<div class='footer'>

Built with ❤️ using Python, Streamlit,
Scikit-learn & Machine Learning

</div>
""", unsafe_allow_html=True)