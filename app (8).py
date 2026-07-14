import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score, roc_curve, confusion_matrix

# ----------------------------------------------------------------------------
# PAGE CONFIG
# ----------------------------------------------------------------------------
st.set_page_config(
    page_title="Netflix Content Analytics",
    page_icon="🎬",
    layout="wide",
    initial_sidebar_state="expanded",
)

NETFLIX_RED = "#E50914"
NETFLIX_BLACK = "#141414"
GRAY = "#564d4d"

# ----------------------------------------------------------------------------
# NETFLIX-INSPIRED DARK THEME (custom CSS)
# ----------------------------------------------------------------------------
st.markdown(f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Bebas+Neue&family=Oswald:wght@300;400;600&display=swap');

html, body, [class*="css"] {{
    font-family: 'Oswald', sans-serif;
}}
.stApp {{
    background-color: {NETFLIX_BLACK};
}}
h1, h2, h3 {{
    font-family: 'Bebas Neue', sans-serif !important;
    letter-spacing: 1px;
}}
h1 {{ color: {NETFLIX_RED} !important; }}
h2, h3 {{ color: #ffffff !important; }}
[data-testid="stMetricValue"] {{
    color: #ffffff;
    font-family: 'Bebas Neue', sans-serif;
    font-size: 2.4rem;
}}
[data-testid="stMetricLabel"] {{
    color: {NETFLIX_RED};
    letter-spacing: 1px;
}}
section[data-testid="stSidebar"] {{
    background-color: #0a0a0a;
    border-right: 1px solid #2a2a2a;
}}
.stRadio label, .stMultiSelect label, .stSlider label {{
    color: #ffffff !important;
}}
hr {{ border-color: #2a2a2a; }}
</style>
""", unsafe_allow_html=True)

# ----------------------------------------------------------------------------
# DATA LOADING
# ----------------------------------------------------------------------------
from pathlib import Path
APP_DIR = Path(__file__).resolve().parent

def find_dataset():
    candidates = [APP_DIR / "data" / "netflix_titles.csv", APP_DIR / "netflix_titles.csv"]
    for c in candidates:
        if c.exists():
            return c
    matches = list(APP_DIR.rglob("netflix_titles*.csv"))
    if matches:
        return matches[0]
    all_files = "\n".join(str(p.relative_to(APP_DIR)) for p in APP_DIR.rglob("*") if p.is_file())
    st.error("Could not find netflix_titles.csv in the repo.\n\nFiles present:\n\n" + all_files)
    st.stop()

@st.cache_data
def load_data():
    df = pd.read_csv(find_dataset())
    df["year_added"] = pd.to_datetime(df["date_added"], errors="coerce").dt.year
    df["is_movie"] = (df["type"] == "Movie").astype(int)

    # numeric duration for movies (minutes) and seasons for TV shows
    df["duration_num"] = df["duration"].astype(str).str.extract(r"(\d+)").astype(float)

    # primary country (first listed)
    df["primary_country"] = df["country"].astype(str).str.split(",").str[0].str.strip()
    df.loc[df["primary_country"].isin(["nan", "None"]), "primary_country"] = np.nan

    # primary genre (first listed)
    df["primary_genre"] = df["listed_in"].astype(str).str.split(",").str[0].str.strip()

    # genre count
    df["genre_count"] = df["listed_in"].astype(str).str.split(",").apply(len)

    return df

df = load_data()

# ----------------------------------------------------------------------------
# SIDEBAR — NAVIGATION + GLOBAL FILTERS
# ----------------------------------------------------------------------------
st.sidebar.markdown(
    f"<h1 style='font-size:2.4rem;margin-bottom:0;'>NETFLIX</h1>"
    f"<p style='color:#aaaaaa;margin-top:-8px;letter-spacing:2px;font-size:0.8rem;'>CONTENT ANALYTICS</p>",
    unsafe_allow_html=True,
)
page = st.sidebar.radio(
    "Navigate",
    [
        "🏠 Business Problem",
        "🔍 Exploratory Analysis",
        "📈 Content Trends",
        "🤖 Predictive Model",
        "✅ Recommendations",
    ],
)

st.sidebar.markdown("---")
st.sidebar.subheader("Filters")
type_filter = st.sidebar.multiselect(
    "Content Type", options=sorted(df["type"].dropna().unique()), default=list(df["type"].dropna().unique())
)
year_min, year_max = int(df["release_year"].min()), int(df["release_year"].max())
year_range = st.sidebar.slider("Release Year", year_min, year_max, (2000, year_max))

top_countries_all = df["primary_country"].value_counts().head(15).index.tolist()
country_filter = st.sidebar.multiselect("Primary Country (top 15 shown)", options=top_countries_all, default=[])

fdf = df[df["type"].isin(type_filter) & df["release_year"].between(year_range[0], year_range[1])]
if country_filter:
    fdf = fdf[fdf["primary_country"].isin(country_filter)]

st.sidebar.markdown("---")
st.sidebar.caption(f"Showing **{len(fdf):,}** of {len(df):,} titles\n\nDataset: Netflix Titles (public, 8,807 records, 12 features).")

# ----------------------------------------------------------------------------
# PAGE 1 — BUSINESS PROBLEM
# ----------------------------------------------------------------------------
if page == "🏠 Business Problem":
    st.markdown("<h1 style='font-size:4rem;'>NETFLIX</h1>", unsafe_allow_html=True)
    st.markdown("## Content Strategy — A Data-Driven View of the Catalog")
    st.markdown(
        """
        ### The Problem
        Streaming platforms face a constant strategic question: **where should the next
        content investment go?** More local originals? More documentaries? Which markets
        are underrepresented? Which content categories are oversaturated?

        This project analyzes **8,807 titles** on Netflix's catalog (movies + TV shows,
        spanning 1925–2021) to answer:
        1. What does the current content mix look like, and how has it evolved over time?
        2. Which genres, countries, and ratings dominate — and which are underrepresented?
        3. Can we predict whether a title is a Movie or TV Show from its other attributes
           (a proxy for understanding what separates the two content strategies)?
        4. What does the data suggest for future content acquisition priorities?
        """
    )

    st.markdown("### Headline Numbers")
    total = len(fdf)
    movies = int((fdf["type"] == "Movie").sum())
    shows = int((fdf["type"] == "TV Show").sum())
    countries = fdf["primary_country"].nunique()

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Titles analyzed", f"{total:,}")
    c2.metric("Movies", f"{movies:,}")
    c3.metric("TV Shows", f"{shows:,}")
    c4.metric("Countries represented", f"{countries}")

    st.info(
        f"💡 At current filters, **{movies/total*100:.0f}%** of the catalog is movies vs "
        f"**{shows/total*100:.0f}%** TV shows — a ratio worth examining against viewer "
        f"engagement data (not included in this dataset) to judge if it's optimal."
    )

    with st.expander("View column dictionary & raw data sample"):
        st.write(
            """
            - **Identifiers**: show_id, title, type (Movie / TV Show)
            - **Production**: director, cast, country, release_year
            - **Platform**: date_added (to Netflix), rating, duration
            - **Categorization**: listed_in (genres), description
            """
        )
        st.dataframe(fdf.head(20), use_container_width=True)

# ----------------------------------------------------------------------------
# PAGE 2 — EXPLORATORY ANALYSIS
# ----------------------------------------------------------------------------
elif page == "🔍 Exploratory Analysis":
    st.markdown("## Exploratory Data Analysis")

    col1, col2 = st.columns(2)
    with col1:
        counts = fdf["type"].value_counts().reset_index()
        counts.columns = ["Type", "Count"]
        fig = px.pie(
            counts, names="Type", values="Count", hole=0.55,
            color="Type", color_discrete_map={"Movie": NETFLIX_RED, "TV Show": "#564d4d"},
            title="Content Mix: Movies vs TV Shows",
        )
        fig.update_layout(paper_bgcolor=NETFLIX_BLACK, plot_bgcolor=NETFLIX_BLACK, font_color="white")
        st.plotly_chart(fig, use_container_width=True)

    with col2:
        top_g = fdf["primary_genre"].value_counts().head(10).reset_index()
        top_g.columns = ["Genre", "Count"]
        fig = px.bar(
            top_g.sort_values("Count"), x="Count", y="Genre", orientation="h",
            color="Count", color_continuous_scale=["#564d4d", NETFLIX_RED],
            title="Top 10 Primary Genres",
        )
        fig.update_layout(paper_bgcolor=NETFLIX_BLACK, plot_bgcolor=NETFLIX_BLACK, font_color="white")
        st.plotly_chart(fig, use_container_width=True)

    col3, col4 = st.columns(2)
    with col3:
        top_c = fdf["primary_country"].value_counts().head(10).reset_index()
        top_c.columns = ["Country", "Count"]
        fig = px.bar(
            top_c.sort_values("Count"), x="Count", y="Country", orientation="h",
            color="Count", color_continuous_scale=["#564d4d", NETFLIX_RED],
            title="Top 10 Producing Countries",
        )
        fig.update_layout(paper_bgcolor=NETFLIX_BLACK, plot_bgcolor=NETFLIX_BLACK, font_color="white")
        st.plotly_chart(fig, use_container_width=True)

    with col4:
        rating_counts = fdf["rating"].value_counts().head(8).reset_index()
        rating_counts.columns = ["Rating", "Count"]
        fig = px.bar(
            rating_counts, x="Rating", y="Count", color="Count",
            color_continuous_scale=["#564d4d", NETFLIX_RED],
            title="Content Rating Distribution",
        )
        fig.update_layout(paper_bgcolor=NETFLIX_BLACK, plot_bgcolor=NETFLIX_BLACK, font_color="white")
        st.plotly_chart(fig, use_container_width=True)

    st.markdown("### Movie Duration Distribution")
    movie_durations = fdf[fdf["type"] == "Movie"]["duration_num"].dropna()
    fig = px.histogram(
        movie_durations, nbins=40, color_discrete_sequence=[NETFLIX_RED],
        labels={"value": "Duration (minutes)"}, title="Movie Runtime Distribution",
    )
    fig.update_layout(paper_bgcolor=NETFLIX_BLACK, plot_bgcolor=NETFLIX_BLACK, font_color="white", showlegend=False)
    st.plotly_chart(fig, use_container_width=True)

# ----------------------------------------------------------------------------
# PAGE 3 — CONTENT TRENDS
# ----------------------------------------------------------------------------
elif page == "📈 Content Trends":
    st.markdown("## Content Trends Over Time")

    by_year = fdf.dropna(subset=["year_added"])
    by_year = by_year[by_year["year_added"] >= 2008]
    yearly_counts = by_year.groupby(["year_added", "type"]).size().reset_index(name="Count")
    fig = px.area(
        yearly_counts, x="year_added", y="Count", color="type",
        color_discrete_map={"Movie": NETFLIX_RED, "TV Show": "#564d4d"},
        title="Titles Added to Netflix per Year (by Type)",
        labels={"year_added": "Year Added"},
    )
    fig.update_layout(paper_bgcolor=NETFLIX_BLACK, plot_bgcolor=NETFLIX_BLACK, font_color="white")
    st.plotly_chart(fig, use_container_width=True)

    col1, col2 = st.columns(2)
    with col1:
        genre_year = by_year.dropna(subset=["primary_genre"])
        top5_genres = genre_year["primary_genre"].value_counts().head(5).index
        genre_year = genre_year[genre_year["primary_genre"].isin(top5_genres)]
        gy = genre_year.groupby(["year_added", "primary_genre"]).size().reset_index(name="Count")
        fig = px.line(
            gy, x="year_added", y="Count", color="primary_genre", markers=True,
            title="Top 5 Genres — Growth Over Time",
            labels={"year_added": "Year Added", "primary_genre": "Genre"},
        )
        fig.update_layout(paper_bgcolor=NETFLIX_BLACK, plot_bgcolor=NETFLIX_BLACK, font_color="white")
        st.plotly_chart(fig, use_container_width=True)

    with col2:
        release_by_year = fdf.groupby(["release_year", "type"]).size().reset_index(name="Count")
        release_by_year = release_by_year[release_by_year["release_year"] >= 1990]
        fig = px.line(
            release_by_year, x="release_year", y="Count", color="type",
            color_discrete_map={"Movie": NETFLIX_RED, "TV Show": "#564d4d"},
            title="Release Year Distribution (by Type)",
            labels={"release_year": "Release Year"},
        )
        fig.update_layout(paper_bgcolor=NETFLIX_BLACK, plot_bgcolor=NETFLIX_BLACK, font_color="white")
        st.plotly_chart(fig, use_container_width=True)

    st.markdown("### Country vs Genre Heatmap (Top 10 x Top 10)")
    top10_c = fdf["primary_country"].value_counts().head(10).index
    top10_g = fdf["primary_genre"].value_counts().head(10).index
    heat_df = fdf[fdf["primary_country"].isin(top10_c) & fdf["primary_genre"].isin(top10_g)]
    pivot = heat_df.pivot_table(index="primary_country", columns="primary_genre", values="show_id", aggfunc="count", fill_value=0)
    fig = px.imshow(
        pivot, color_continuous_scale=["#141414", NETFLIX_RED], aspect="auto",
        title="Where Each Genre Comes From",
    )
    fig.update_layout(paper_bgcolor=NETFLIX_BLACK, plot_bgcolor=NETFLIX_BLACK, font_color="white")
    st.plotly_chart(fig, use_container_width=True)

# ----------------------------------------------------------------------------
# PAGE 4 — PREDICTIVE MODEL
# ----------------------------------------------------------------------------
elif page == "🤖 Predictive Model":
    st.markdown("## Predicting Content Type: Movie or TV Show?")
    st.markdown(
        "A Random Forest classifier learns what distinguishes a Movie from a TV Show based "
        "on genre, duration, rating, release year, and country — useful for understanding "
        "which attributes most define each content format."
    )

    @st.cache_resource
    def train_model(data):
        model_df = data.copy()
        target = model_df["is_movie"]
        feature_cols = ["release_year", "rating", "duration_num", "primary_country",
                         "primary_genre", "genre_count", "year_added"]
        features = model_df[feature_cols].copy()
        features["year_added"] = features["year_added"].fillna(features["year_added"].median())
        features["duration_num"] = features["duration_num"].fillna(features["duration_num"].median())
        features["primary_country"] = features["primary_country"].fillna("Unknown")
        features["rating"] = features["rating"].fillna("Unrated")

        encoders = {}
        for c in ["rating", "primary_country", "primary_genre"]:
            le = LabelEncoder()
            features[c] = le.fit_transform(features[c].astype(str))
            encoders[c] = le

        X_train, X_test, y_train, y_test = train_test_split(
            features, target, test_size=0.25, random_state=42, stratify=target
        )
        rf = RandomForestClassifier(n_estimators=300, max_depth=10, random_state=42, class_weight="balanced")
        rf.fit(X_train, y_train)
        proba = rf.predict_proba(X_test)[:, 1]
        auc = roc_auc_score(y_test, proba)
        fpr, tpr, _ = roc_curve(y_test, proba)
        preds = rf.predict(X_test)
        cm = confusion_matrix(y_test, preds)
        importances = pd.Series(rf.feature_importances_, index=features.columns).sort_values(ascending=False)
        return rf, auc, fpr, tpr, cm, importances, feature_cols, encoders

    rf, auc, fpr, tpr, cm, importances, feature_cols, encoders = train_model(df)

    c1, c2 = st.columns(2)
    with c1:
        st.metric("Model ROC-AUC (test set)", f"{auc:.3f}")
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=fpr, y=tpr, mode="lines", name="ROC curve", line=dict(color=NETFLIX_RED)))
        fig.add_trace(go.Scatter(x=[0, 1], y=[0, 1], mode="lines", name="Random", line=dict(dash="dash", color="gray")))
        fig.update_layout(title="ROC Curve", paper_bgcolor=NETFLIX_BLACK, plot_bgcolor=NETFLIX_BLACK, font_color="white")
        st.plotly_chart(fig, use_container_width=True)

    with c2:
        cm_fig = px.imshow(
            cm, text_auto=True, color_continuous_scale=["#141414", NETFLIX_RED],
            labels=dict(x="Predicted", y="Actual", color="Count"),
            x=["TV Show", "Movie"], y=["TV Show", "Movie"], title="Confusion Matrix",
        )
        cm_fig.update_layout(paper_bgcolor=NETFLIX_BLACK, plot_bgcolor=NETFLIX_BLACK, font_color="white")
        st.plotly_chart(cm_fig, use_container_width=True)

    st.markdown("### What Defines a Movie vs a TV Show?")
    imp_df = importances.reset_index()
    imp_df.columns = ["Feature", "Importance"]
    fig = px.bar(
        imp_df.sort_values("Importance"), x="Importance", y="Feature", orientation="h",
        color="Importance", color_continuous_scale=["#564d4d", NETFLIX_RED],
        title="Feature Importance",
    )
    fig.update_layout(paper_bgcolor=NETFLIX_BLACK, plot_bgcolor=NETFLIX_BLACK, font_color="white")
    st.plotly_chart(fig, use_container_width=True)
    st.caption("Unsurprisingly, **duration** dominates — movies report runtime in minutes, "
               "TV shows in seasons, so this is expected. The remaining features show which "
               "secondary signals (genre, country, rating) carry real predictive value.")

# ----------------------------------------------------------------------------
# PAGE 5 — RECOMMENDATIONS
# ----------------------------------------------------------------------------
elif page == "✅ Recommendations":
    st.markdown("## Insights & Content Strategy Recommendations")

    st.markdown(
        """
        ### 🔑 Key Insights
        1. **Movies dominate the catalog (~70%)** vs TV Shows (~30%) — a heavier investment
           in movies historically, though TV shows tend to drive longer-term engagement in
           the industry generally.
        2. **Catalog growth peaked around 2019** and declined slightly in 2020–2021,
           suggesting a strategic shift toward slower, higher-quality acquisition over
           sheer volume.
        3. **International Movies and Dramas are the most saturated genres** — any new
           entrant here faces the most competition for attention within the catalog itself.
        4. **The US, India, and UK dominate content origin** — the catalog still skews
           toward a handful of large production markets, leaving room for expansion in
           other regions.
        5. **TV-MA and TV-14 are the most common ratings**, indicating a catalog weighted
           toward mature/young-adult audiences over family content.
        6. **Movie runtimes cluster tightly around 90–110 minutes** — a fairly standardized
           format with limited experimentation in length.

        ### 💼 Practical Recommendations

        | Priority | Recommendation | Rationale |
        |---|---|---|
        | 🔴 High | Increase investment in TV Show originals, especially outside the top 3 genres | TV shows are under-represented relative to typical binge-engagement value |
        | 🔴 High | Expand production partnerships in underrepresented but populous markets (e.g., Southeast Asia, Africa, Latin America beyond Mexico) | Content origin is highly concentrated in a few countries |
        | 🟠 Medium | Diversify genre mix beyond International Movies/Dramas | These are already saturated; diminishing differentiation value |
        | 🟠 Medium | Reintroduce more family-friendly (TV-G/PG) content alongside mature content | Rating distribution skews heavily mature |
        | 🟡 Lower | Experiment with movie runtime formats (shorter/longer) to differentiate | Current runtimes are highly standardized |

        ### 📌 Suggested Next Steps
        - Pair this catalog data with **viewership/engagement metrics** (not present in this
          dataset) to validate whether high-volume categories are also high-performing ones.
        - Track genre and country mix **quarterly** to monitor whether diversification
          efforts are moving the needle.
        - Use the classification model's feature importance as a lightweight lens for
          understanding what differentiates content formats when planning new acquisitions.
        """
    )

    st.success(
        "Bottom line: the catalog shows clear concentration patterns — in genre, country, "
        "and content type — that represent both current strengths and clear expansion "
        "opportunities for future content strategy."
    )

st.markdown("---")
st.caption("Built with Streamlit · Dataset: Netflix Titles (public dataset, 8,807 records) · Fan-made analysis, not affiliated with Netflix, Inc.")
