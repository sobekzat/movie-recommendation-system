import streamlit as st
import matplotlib.pyplot as plt
import pandas as pd
import numpy as np

from model import (
    movies,
    ratings,
    recommend_similar_movies,
    recommend_for_user,
    user_2d,
    user_clusters,
    uid_to_cluster,   
)

# ─────────────────────────────────────────────
# PAGE CONFIG
# ─────────────────────────────────────────────
st.set_page_config(
    page_title="🎬 Movie Recommender",
    page_icon="🎬",
    layout="wide",
)

PALETTE = [
    "#6366F1","#F59E0B","#10B981",
    "#EF4444","#3B82F6","#EC4899",
]

# ─────────────────────────────────────────────
# SIDEBAR
# ─────────────────────────────────────────────
st.sidebar.title("🎬 Movie Recommender")
menu = st.sidebar.selectbox(
    "Choose mode",
    ["Recommend by Movie", "Recommend by User", "Data Insights"],
)

# Genre filter (shared across pages)
all_genres = sorted(
    set(g for genres in movies["genres"].dropna()
        for g in genres.split("|") if g != "(no genres listed)")
)
selected_genre = st.sidebar.selectbox("Filter by Genre (optional)", ["All"] + all_genres)

st.sidebar.markdown("---")
st.sidebar.caption("Techniques: SVD · KMeans · Cosine Similarity")

# Helper: apply genre filter to a dataframe that has a 'genres' column
def filter_by_genre(df):
    if selected_genre == "All":
        return df
    return df[df["genres"].str.contains(selected_genre, na=False)]


# =========================================================
# 🎬 1. RECOMMEND BY MOVIE
# =========================================================
if menu == "Recommend by Movie":
    st.title("🎬 Find Similar Movies")
    st.write("Pick any movie and the model will find the most similar ones using **cosine similarity** in SVD latent space.")

    # Genre pre-filter for the dropdown
    filtered_movies = filter_by_genre(movies)
    movie_list = sorted(filtered_movies["title"].values)

    col1, col2 = st.columns([3, 1])
    with col1:
        selected_movie = st.selectbox("Choose a movie", movie_list)
    with col2:
        top_n = st.slider("How many recommendations?", 5, 20, 8)

    if st.button("🔍 Recommend", use_container_width=True):
        with st.spinner("Finding similar movies..."):
            recs = recommend_similar_movies(selected_movie, top_n=top_n)

        if recs is None or recs.empty:
            st.warning("No recommendations found. Try another movie.")
        else:
            st.success(f"Top {top_n} movies similar to **{selected_movie}**")

            # Metric cards for top 3
            top3 = recs.head(3)
            cols = st.columns(3)
            for i, (_, row) in enumerate(top3.iterrows()):
                with cols[i]:
                    st.metric(
                        label=row["title"][:35],
                        value=f"★ {row.get('avg_rating', '?')}",
                        delta=f"sim: {row.get('similarity', '?')}",
                    )

            # Full table
            st.dataframe(
                recs.style.background_gradient(subset=["similarity"], cmap="Blues"),
                use_container_width=True,
            )

            # Similarity bar chart
            st.subheader("Similarity Scores")
            fig, ax = plt.subplots(figsize=(8, 3))
            fig.patch.set_facecolor("#0F172A")
            ax.set_facecolor("#1E293B")
            bars = ax.barh(
                recs["title"].str[:35].iloc[::-1],
                recs["similarity"].iloc[::-1],
                color="#6366F1",
            )
            ax.tick_params(colors="#CBD5E1", labelsize=8)
            ax.set_xlabel("Cosine Similarity", color="#94A3B8")
            for sp in ax.spines.values():
                sp.set_edgecolor("#334155")
            st.pyplot(fig)


# =========================================================
# 👤 2. RECOMMEND BY USER
# =========================================================
elif menu == "Recommend by User":
    st.title("👤 Personalised Recommendations")
    st.write("Enter a User ID to get personalised picks based on their **latent taste profile**.")

    col1, col2 = st.columns([2, 1])
    with col1:
        user_id = st.number_input("Enter User ID (1–610)", min_value=1, max_value=610, value=1)
    with col2:
        top_n = st.slider("How many recommendations?", 5, 20, 10)

    if st.button("🎯 Get Recommendations", use_container_width=True):
        with st.spinner("Building your personalised list..."):
            recs = recommend_for_user(int(user_id), top_n=top_n)

        if recs is None or recs.empty:
            st.warning("No recommendations found for this user.")
        else:
            # ── BUG FIX: use uid_to_cluster dict, not array index ──
            cluster_id = uid_to_cluster.get(int(user_id), "Unknown")

            col_a, col_b, col_c = st.columns(3)
            col_a.metric("User ID", user_id)
            col_b.metric("Taste Cluster", f"#{cluster_id}")
            already_rated = ratings[ratings["userId"] == int(user_id)]["movieId"].nunique()
            col_c.metric("Movies Already Rated", already_rated)

            st.success(f"Top {top_n} recommended movies for User {user_id}")

            # Apply optional genre filter
            if selected_genre != "All" and "genres" in recs.columns:
                recs = recs[recs["genres"].str.contains(selected_genre, na=False)]
                if recs.empty:
                    st.info(f"No recommendations in genre '{selected_genre}' for this user.")
                    st.stop()

            st.dataframe(recs, use_container_width=True)

            # Genre breakdown of recommendations
            if "genres" in recs.columns:
                st.subheader("Genre Breakdown of Recommendations")
                genre_counts = (
                    recs["genres"].str.split("|").explode().value_counts().head(8)
                )
                fig, ax = plt.subplots(figsize=(7, 3))
                fig.patch.set_facecolor("#0F172A")
                ax.set_facecolor("#1E293B")
                ax.bar(genre_counts.index, genre_counts.values, color="#10B981")
                ax.tick_params(colors="#CBD5E1", labelsize=9)
                plt.xticks(rotation=35, ha="right")
                ax.set_ylabel("Count", color="#94A3B8")
                for sp in ax.spines.values():
                    sp.set_edgecolor("#334155")
                st.pyplot(fig)


# =========================================================
# 📊 3. DATA INSIGHTS
# =========================================================
elif menu == "Data Insights":
    st.title("📊 Dataset Insights")

    # ── Key metrics ──────────────────────────────────────
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("👥 Users",   ratings["userId"].nunique())
    c2.metric("🎬 Movies",  movies["movieId"].nunique())
    c3.metric("⭐ Ratings", f"{len(ratings):,}")
    c4.metric("★ Avg Rating", round(ratings["rating"].mean(), 2))

    st.markdown("---")

    # ── Ratings distribution ─────────────────────────────
    col1, col2 = st.columns(2)

    with col1:
        st.subheader("Ratings Distribution")
        fig, ax = plt.subplots(figsize=(5, 3))
        fig.patch.set_facecolor("#0F172A")
        ax.set_facecolor("#1E293B")
        ratings["rating"].value_counts().sort_index().plot(
            kind="bar", ax=ax, color="#6366F1", edgecolor="none"
        )
        ax.set_xlabel("Rating", color="#94A3B8")
        ax.set_ylabel("Count", color="#94A3B8")
        ax.tick_params(colors="#CBD5E1")
        for sp in ax.spines.values():
            sp.set_edgecolor("#334155")
        st.pyplot(fig)

    with col2:
        st.subheader("Top 10 Most Rated Movies")
        avg_r = ratings.groupby("movieId")["rating"].agg(["mean", "count"])
        # BUG FIX: merge properly and show both count AND avg rating
        popular = (
            avg_r.sort_values("count", ascending=False)
            .head(10)
            .reset_index()
            .merge(movies[["movieId", "title"]], on="movieId")
            [["title", "count", "mean"]]
            .rename(columns={"count": "# ratings", "mean": "avg ★"})
        )
        popular["avg ★"] = popular["avg ★"].round(2)
        st.dataframe(popular, use_container_width=True, hide_index=True)

    st.markdown("---")

    # ── Genre popularity ─────────────────────────────────
    st.subheader("Genre Popularity")
    genre_counts = (
        movies["genres"].str.split("|").explode()
        .value_counts()
        .drop("(no genres listed)", errors="ignore")
        .head(15)
    )
    fig, ax = plt.subplots(figsize=(10, 3))
    fig.patch.set_facecolor("#0F172A")
    ax.set_facecolor("#1E293B")
    ax.bar(genre_counts.index, genre_counts.values, color="#F59E0B")
    ax.tick_params(colors="#CBD5E1", labelsize=9)
    plt.xticks(rotation=35, ha="right")
    ax.set_ylabel("Number of Movies", color="#94A3B8")
    for sp in ax.spines.values():
        sp.set_edgecolor("#334155")
    st.pyplot(fig)

    st.markdown("---")

    # ── User clusters scatter ─────────────────────────────
    st.subheader("User Taste Clusters (SVD → PCA 2D)")
    fig, ax = plt.subplots(figsize=(8, 5))
    fig.patch.set_facecolor("#0F172A")
    ax.set_facecolor("#1E293B")
    K = len(np.unique(user_clusters))
    for c in range(K):
        mask = user_clusters == c
        ax.scatter(
            user_2d[mask, 0], user_2d[mask, 1],
            s=30, alpha=0.75, color=PALETTE[c % len(PALETTE)],
            label=f"Cluster {c}", edgecolors="none",
        )
    ax.legend(facecolor="#1E293B", labelcolor="#CBD5E1", fontsize=8)
    ax.tick_params(colors="#CBD5E1")
    ax.set_xlabel("PC1", color="#94A3B8")
    ax.set_ylabel("PC2", color="#94A3B8")
    for sp in ax.spines.values():
        sp.set_edgecolor("#334155")
    st.pyplot(fig)

    # ── Ratings over time ─────────────────────────────────
    st.subheader("Ratings Activity Over Time")
    ratings_time = ratings.copy()
    ratings_time["date"] = pd.to_datetime(ratings_time["timestamp"], unit="s")
    ratings_time["year"] = ratings_time["date"].dt.year
    per_year = ratings_time.groupby("year").size()

    fig, ax = plt.subplots(figsize=(10, 3))
    fig.patch.set_facecolor("#0F172A")
    ax.set_facecolor("#1E293B")
    ax.plot(per_year.index, per_year.values, color="#10B981", lw=2, marker="o", markersize=4)
    ax.fill_between(per_year.index, per_year.values, alpha=0.15, color="#10B981")
    ax.tick_params(colors="#CBD5E1")
    ax.set_xlabel("Year", color="#94A3B8")
    ax.set_ylabel("Number of Ratings", color="#94A3B8")
    for sp in ax.spines.values():
        sp.set_edgecolor("#334155")
    st.pyplot(fig)