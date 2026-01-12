import os
import sys
import pickle
import streamlit as st
import requests
import streamlit.components.v1 as components
import pandas as pd
import numpy as np
from movies_recommender_app_logger.logger import logging
from movies_recommender_app_configuration.configuration import AppConfiguration
from movies_recommender_app_exception.exception_handler import AppException

class Recommendation:
    def __init__(self,app_config = AppConfiguration()):
        try:
            self.recommendation_config= app_config.get_recommendation_config()
            self.movies =  pickle.load(open(self.recommendation_config.serialized_objects_file_path,'rb'))
            self.similarity = pickle.load(open(self.recommendation_config.trained_model_path,'rb'))

            # load cleaned data (if available) for mood-based recommendations
            try:
                dt_config = app_config.get_data_transformation_config()
                clean_path = dt_config.clean_data_file_path
                if os.path.exists(clean_path):
                    self.clean_df = pd.read_csv(clean_path)
                else:
                    self.clean_df = None
            except Exception:
                self.clean_df = None

            # load metadata (ingested movies) for industry/runtime filtering
            try:
                dv_config = app_config.get_data_validation_config()
                movies_csv = dv_config.movies_csv_file
                if os.path.exists(movies_csv):
                    self.meta_df = pd.read_csv(movies_csv)
                else:
                    self.meta_df = None
            except Exception:
                self.meta_df = None

        except Exception as e:
            raise AppException(e, sys) from e


    def fetch_poster(self,movie_id):
        try:
            poster_api = self.recommendation_config.poster_api
            url = poster_api.format(movie_id)
            data = requests.get(url, timeout=6)
            data = data.json()
            poster_path = data.get('poster_path') if isinstance(data, dict) else None
            if not poster_path:
                # fallback placeholder
                return "https://via.placeholder.com/500x750?text=No+Image"
            full_path = "https://image.tmdb.org/t/p/w500/" + poster_path
            return full_path
        except Exception:
            # network or parsing issue — return placeholder
            return "https://via.placeholder.com/500x750?text=No+Image"
        


    def recommend(self,movie):
        try:
            index = self.movies[self.movies['title'] == movie].index[0]
            distances = sorted(list(enumerate(self.similarity[index])), reverse=True, key=lambda x: x[1])
            recommended_movie_names = []
            recommended_movie_posters = []
            for i in distances[1:6]:
                # fetch the movie poster
                movie_id = self.movies.iloc[i[0]].movie_id
                recommended_movie_posters.append(self.fetch_poster(movie_id))
                recommended_movie_names.append(self.movies.iloc[i[0]].title)

            return recommended_movie_names,recommended_movie_posters
        except Exception as e:
            raise AppException(e, sys) from e



    
    def recommendations_engine(self,selected_movie):
        try:
            recommended_movie_names,recommended_movie_posters = self.recommend(selected_movie)
            html = ["<div class='grid'>"]
            for i, (name, poster) in enumerate(zip(recommended_movie_names, recommended_movie_posters)):
                card = f"<div class='poster-card' style='--i:{i}'><div class='poster-img-wrapper'><div class='poster-scale' style='--s:4'><img src='{poster}' alt='{name}'/></div></div><div class='poster-title-below'>{name}</div></div>"
                html.append(card)
            html.append("</div>")

            st.markdown('\n'.join(html), unsafe_allow_html=True)
        except Exception as e:
            raise AppException(e, sys) from e







    def recommend_by_mood(self, mood, top_n=5):
        try:
            mood_map = {
                "Happy": ['comedi','family','romanc'],
                "Sad": ['drama','music'],
                "Excited": ['action','adventur','thriller'],
                "Romantic": ['romanc','love','romant'],
                "Scary": ['horror','thriller'],
                "Calm": ['documentari','family','biograph']
            }
            keywords = mood_map.get(mood, [])
            if getattr(self, 'clean_df', None) is None or len(keywords) == 0:
                raise Exception("Mood-based recommendations unavailable")

            matches = self.clean_df[self.clean_df['tags'].apply(lambda x: any(k in x for k in keywords))]
            if matches.empty:
                raise Exception(f"No movies found for mood: {mood}")

            matched_titles = set(matches['title'].values)
            matched_indices = [i for i,t in enumerate(self.movies['title'].values) if t in matched_titles]
            if not matched_indices:
                raise Exception("No matching titles found in serialized objects")

            avg_sim = np.mean(self.similarity[:, matched_indices], axis=1)
            indices = np.argsort(avg_sim)[::-1]

            recommended_movie_names = []
            recommended_movie_posters = []
            for idx in indices:
                if len(recommended_movie_names) >= top_n:
                    break
                movie_id = self.movies.iloc[idx].movie_id
                recommended_movie_posters.append(self.fetch_poster(movie_id))
                recommended_movie_names.append(self.movies.iloc[idx].title)

            return recommended_movie_names, recommended_movie_posters
        except Exception as e:
            raise AppException(e, sys) from e


    # --- helper methods for industry / runtime filtering ---
    def _get_runtime(self, movie_id):
        try:
            if getattr(self, 'meta_df', None) is None:
                return None
            row = self.meta_df[self.meta_df['id'] == movie_id]
            if row.empty:
                return None
            return row['runtime'].values[0]
        except Exception:
            return None


    def _is_bollywood(self, movie_id, title=None):
        try:
            # first check the cleaned tags (most reliable for this dataset)
            if getattr(self, 'clean_df', None) is not None:
                row = self.clean_df[self.clean_df['movie_id'] == movie_id]
                if not row.empty:
                    tags = str(row['tags'].iloc[0]).lower()
                    if 'bollywood' in tags or 'india' in tags:
                        return True
            # fallback to metadata
            if getattr(self, 'meta_df', None) is not None:
                row = self.meta_df[self.meta_df['id'] == movie_id]
                if not row.empty:
                    combined = ' '.join([str(row.get(c,'')) for c in ['keywords','genres','production_countries','original_language']]).lower()
                    if 'bollywood' in combined or 'india' in combined or 'hi' in str(row['original_language'].iloc[0]).lower():
                        return True
            return False
        except Exception:
            return False


    def _is_hollywood(self, movie_id):
        try:
            if self._is_bollywood(movie_id):
                return False
            if getattr(self, 'meta_df', None) is None:
                return True  # assume Hollywood if unsure
            row = self.meta_df[self.meta_df['id'] == movie_id]
            if row.empty:
                return True
            prod_countries = str(row['production_countries'].iloc[0]).lower()
            lang = str(row['original_language'].iloc[0]).lower()
            if 'united states' in prod_countries or 'us' in prod_countries or lang == 'en':
                return True
            return False
        except Exception:
            return True


    def recommend_by_mood_with_filters(self, mood, industry='Any', length_pref='Any', top_n=5, candidate_pool=200):
        try:
            # get a larger candidate set and filter down
            candidate_names, candidate_posters = self.recommend_by_mood(mood, top_n=candidate_pool)
            filtered_names = []
            filtered_posters = []

            for name, poster in zip(candidate_names, candidate_posters):
                if len(filtered_names) >= top_n:
                    break
                # find movie id for this title
                rows = self.movies[self.movies['title'] == name]
                if rows.empty:
                    continue
                movie_id = rows.iloc[0].movie_id

                # industry filter
                if industry == 'Bollywood' and not self._is_bollywood(movie_id, name):
                    continue
                if industry == 'Hollywood' and not self._is_hollywood(movie_id):
                    continue

                # length filter
                runtime = self._get_runtime(movie_id)
                if length_pref == 'More than 2 hours' and runtime is not None and runtime < 120:
                    continue
                if length_pref == 'Less than 2 hours' and runtime is not None and runtime >= 120:
                    continue

                filtered_names.append(name)
                filtered_posters.append(poster)

            # if not enough matches, fall back to unfiltered (but prefer filtered)
            if len(filtered_names) == 0:
                return candidate_names[:top_n], candidate_posters[:top_n]

            # pad with unfiltered if fewer than top_n
            if len(filtered_names) < top_n:
                used = set(filtered_names)
                for n, p in zip(candidate_names, candidate_posters):
                    if len(filtered_names) >= top_n:
                        break
                    if n in used:
                        continue
                    filtered_names.append(n)
                    filtered_posters.append(p)

            return filtered_names[:top_n], filtered_posters[:top_n]
        except Exception as e:
            raise AppException(e, sys) from e


    def get_category_posters(self, category, value, top_n=5):
        """Return (titles, poster_urls) for a category preview.
        category: 'mood' | 'industry' | 'length'
        value: mood name or industry name or length preference string
        """
        try:
            titles = []
            posters = []
            if category == 'mood':
                try:
                    titles, posters = self.recommend_by_mood(value, top_n=top_n)
                except Exception:
                    pass

            elif category == 'industry':
                if getattr(self, 'meta_df', None) is None:
                    return [], []
                if value == 'Bollywood':
                    rows = self.meta_df[self.meta_df['production_countries'].astype(str).str.contains('India', case=False, na=False) | self.meta_df['keywords'].astype(str).str.contains('bollywood', case=False, na=False)]
                else:
                    rows = self.meta_df[self.meta_df['production_countries'].astype(str).str.contains('United States', case=False, na=False) | (self.meta_df['original_language'].astype(str).str.lower() == 'en')]
                ids = list(rows['id'].dropna().astype(int).unique())
                for m in ids[:top_n]:
                    try:
                        posters.append(self.fetch_poster(m))
                        trow = self.movies[self.movies['movie_id'] == m]
                        titles.append(trow.iloc[0].title if not trow.empty else str(m))
                    except Exception:
                        continue

            elif category == 'length':
                if getattr(self, 'meta_df', None) is None:
                    return [], []
                if value == 'More than 2 hours':
                    rows = self.meta_df[self.meta_df['runtime'] >= 120]
                else:
                    rows = self.meta_df[self.meta_df['runtime'] < 120]
                ids = list(rows['id'].dropna().astype(int).unique())
                for m in ids[:top_n]:
                    try:
                        posters.append(self.fetch_poster(m))
                        trow = self.movies[self.movies['movie_id'] == m]
                        titles.append(trow.iloc[0].title if not trow.empty else str(m))
                    except Exception:
                        continue

            return titles, posters
        except Exception:
            return [], []


    def recommendations_by_mood(self, selected_mood, selected_industry='Any', selected_length='Any'):
        try:
            with st.spinner('Finding movies that match your mood...'):
                if selected_industry != 'Any' or selected_length != 'Any':
                    recommended_movie_names, recommended_movie_posters = self.recommend_by_mood_with_filters(
                        selected_mood, selected_industry, selected_length, top_n=5
                    )
                else:
                    recommended_movie_names, recommended_movie_posters = self.recommend_by_mood(selected_mood, top_n=5)

            # Render a responsive grid of poster cards
            html = ["<div class='grid'>"]
            for i, (name, poster) in enumerate(zip(recommended_movie_names, recommended_movie_posters)):
                # inline CSS variable --i controls animation delay
                card = f"<div class='poster-card' style='--i:{i}'><div class='poster-img-wrapper'><div class='poster-scale' style='--s:4'><img src='{poster}' alt='{name}'/></div></div><div class='poster-title-below'>{name}</div></div>"
                html.append(card)
            html.append("</div>")

            st.markdown('\n'.join(html), unsafe_allow_html=True)

        except Exception as e:
            st.warning(f"Could not get mood recommendations: {e}")


if __name__ == "__main__":

    st.set_page_config(page_title="MOVIE RECOMMENDER SYSTEM", page_icon="🎬", layout="centered")

    # Simple CSS tweaks for buttons and spacing
    st.markdown("""
        <style>
            /* Theme colors and vars */
            :root { --primary: #1f6feb; --accent: #ff7a59; --muted: #6c757d; --card-bg: #0f1721 }

            /* Button style */
            div.stButton > button { background-color:var(--primary); color: white; border-radius: 10px; padding: 10px 18px; border: none; box-shadow: 0 6px 18px rgba(31,111,235,0.18); font-weight:600 }
            div.stButton > button:hover { transform: translateY(-1px) }

            /* Header */
            .particle-container{ position:relative; height:170px; margin-bottom:12px; overflow:hidden; border-radius:12px; background: linear-gradient(135deg,#071022,#0f1721); display:flex; align-items:center; justify-content:center }
            .big-title {font-size:72px; font-weight:900; text-align:center; margin-bottom:6px; animation: fadeInDown 0.8s ease both; position:relative; z-index:2; color:#ffffff !important; text-transform:uppercase; letter-spacing:1.5px; text-shadow: 0 2px 12px rgba(0,0,0,0.65)}
            .stCaption { color: var(--muted) }

            /* Grid layout (larger cards — ~4x area by doubling linear dims) */
            .grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(420px, 1fr)); gap:40px; align-items:start }

            /* larger breakpoints — fewer columns because each item is bigger */
            @media (min-width: 1200px) { .grid { grid-template-columns: repeat(2, 1fr); }}
            @media (min-width: 1600px) { .grid { grid-template-columns: repeat(3, 1fr); }} 

            /* Poster card (image on top, title below) */
            .poster-card { --delay: 0s; position:relative; border-radius:12px; overflow:visible; display:flex; flex-direction:column; gap:8px; background: transparent; padding:0; box-shadow: 0 10px 34px rgba(2,6,23,0.18); transform: translateY(12px); opacity:0; animation: fadeUp .55s cubic-bezier(.2,.8,.2,1) both; animation-delay: calc(var(--i) * 0.08s); }
            .poster-img-wrapper { width:100%; border-radius:12px; overflow:hidden; aspect-ratio: 1 / 1; background: linear-gradient(180deg, rgba(255,255,255,0.02), rgba(255,255,255,0.01)); display:block }
            .poster-img-wrapper img { width:100%; height:100%; object-fit:cover; display:block; transition: transform 0.35s ease, filter 0.35s ease; }
            .poster-img-wrapper:hover img { transform: scale(1.03); filter: brightness(1.02) }
            .poster-scale { display:block; width:100%; height:100%; transform: scale(var(--s,1)); transform-origin: top center; transition: transform 0.25s ease; }
            .poster-title-below { padding:6px 8px; color:#ffffff; font-weight:800; font-size:22px; text-align:center; line-height:1.1; }


            /* Animations */
            @keyframes fadeUp { from { transform: translateY(12px); opacity:0 } to { transform: translateY(0); opacity:1 } }
            @keyframes fadeInDown { from { transform: translateY(-8px); opacity:0 } to { transform: translateY(0); opacity:1 } }

            /* Skeleton loader */
            .skeleton { aspect-ratio:1/1; width:100%; border-radius:8px; background: linear-gradient(90deg, #e7edf7 25%, #f6f8fb 37%, #e7edf7 63%); background-size: 400% 100%; animation: shimmer 1.4s linear infinite; }
            @keyframes shimmer { 0%{ background-position:100% 0 } 100%{ background-position:-100% 0 } }

            /* Responsive tweaks (keep mobile layout practical) */
            @media (max-width: 768px) {
                .grid { grid-template-columns: repeat(auto-fit, minmax(400px, 1fr)); }
                .poster-card img { aspect-ratio:1/1 }
                .skeleton { aspect-ratio:1/1 }
                .big-title {font-size:48px}
            }
        </style>
    """, unsafe_allow_html=True)

    components.html("""
        <div class='particle-container'>
            <canvas id='particle-canvas' style='position:absolute; inset:0; width:100%; height:100%;'></canvas>
            <div style='position:absolute; inset:0; display:flex; align-items:center; justify-content:center;'>
                <div class='big-title' style='color:#ffffff !important;'>🎬 MOVIE RECOMMENDER SYSTEM</div>
            </div>
        </div>
        <script>
            const canvas = document.getElementById('particle-canvas');
            const ctx = canvas.getContext('2d');
            function resize(){ canvas.width = Math.min(window.innerWidth * 0.9, 1400); canvas.height = 140; }
            resize();
            window.addEventListener('resize', resize);
            const particles = [];
            for(let i=0;i<60;i++){
                particles.push({x:Math.random()*canvas.width, y:Math.random()*canvas.height, r: Math.random()*2+0.6, vx:(Math.random()-0.5)*0.6, vy:(Math.random()-0.5)*0.6});
            }
            function draw(){
                ctx.clearRect(0,0,canvas.width, canvas.height);
                for(let p of particles){
                    p.x += p.vx; p.y += p.vy;
                    if(p.x<0||p.x>canvas.width) p.vx *= -1;
                    if(p.y<0||p.y>canvas.height) p.vy *= -1;
                    ctx.beginPath(); ctx.fillStyle = 'rgba(255,255,255,0.65)'; ctx.arc(p.x,p.y,p.r,0,Math.PI*2); ctx.fill();
                }
                requestAnimationFrame(draw);
            }
            draw();
        </script>
    """, height=160)
    st.caption("A content-based recommender that suggests movies suited to your mood.")

    obj = Recommendation()


    st.markdown("---")

    # Mood-based recommendation
    st.subheader('Mood-based Recommendations')
    st.markdown("**How it works:** Select your mood and we'll recommend movies that fit that mood.")
    st.markdown("*Example mappings: Happy → Comedy/Family/Romance; Scary → Horror/Thriller; Calm → Documentary/Family*", unsafe_allow_html=True)

    # Category preview gallery: moods
    st.subheader('Explore mood categories')
    moods = ['Happy','Sad','Excited','Romantic','Scary','Calm']
    cols = st.columns(len(moods))
    for m, col in zip(moods, cols):
        with col:
            titles, posters = obj.get_category_posters('mood', m, top_n=3)
            if posters:
                try:
                    st.image(posters, width=120, caption=titles)
                except Exception:
                    st.image(posters[0], width=120)
            else:
                st.image('https://via.placeholder.com/120x180?text=No+Image', width=120)
            if st.button(f'Select {m}', key=f'sel_preview_{m}'):
                st.session_state.chosen_mood = m
                st.session_state.quiz_done = True
                st.experimental_rerun()

    # Industry previews
    st.subheader('Industry previews')
    i1, i2 = st.columns(2)
    with i1:
        titles_h, posters_h = obj.get_category_posters('industry', 'Hollywood', top_n=3)
        if posters_h:
            st.image(posters_h, width=220, caption=titles_h)
        else:
            st.image('https://via.placeholder.com/220x330?text=No+Image', width=220)
        if st.button('Select Hollywood', key='sel_ind_hol'):
            st.session_state.chosen_mood = st.session_state.get('chosen_mood','') or ''
            st.session_state.quiz_done = True
            st.session_state['industry_pref'] = 'Hollywood'
            st.experimental_rerun()
    with i2:
        titles_b, posters_b = obj.get_category_posters('industry', 'Bollywood', top_n=3)
        if posters_b:
            st.image(posters_b, width=220, caption=titles_b)
        else:
            st.image('https://via.placeholder.com/220x330?text=No+Image', width=220)
        if st.button('Select Bollywood', key='sel_ind_bol'):
            st.session_state.chosen_mood = st.session_state.get('chosen_mood','') or ''
            st.session_state.quiz_done = True
            st.session_state['industry_pref'] = 'Bollywood'
            st.experimental_rerun()

    # length previews
    st.subheader('Length previews')
    l1, l2 = st.columns(2)
    with l1:
        t1, p1 = obj.get_category_posters('length', 'More than 2 hours', top_n=3)
        if p1:
            st.image(p1, width=220, caption=t1)
        else:
            st.image('https://via.placeholder.com/220x330?text=No+Image', width=220)
        if st.button('> 2 hours', key='sel_len_long'):
            st.session_state.chosen_mood = st.session_state.get('chosen_mood','') or ''
            st.session_state.quiz_done = True
            st.session_state['length_pref'] = 'More than 2 hours'
            st.experimental_rerun()
    with l2:
        t2, p2 = obj.get_category_posters('length', 'Less than 2 hours', top_n=3)
        if p2:
            st.image(p2, width=220, caption=t2)
        else:
            st.image('https://via.placeholder.com/220x330?text=No+Image', width=220)
        if st.button('< 2 hours', key='sel_len_short'):
            st.session_state.chosen_mood = st.session_state.get('chosen_mood','') or ''
            st.session_state.quiz_done = True
            st.session_state['length_pref'] = 'Less than 2 hours'
            st.experimental_rerun()

    # center the selector and button using columns
    # session state flags to handle quiz flow and persistence
    if 'show_quiz' not in st.session_state:
        st.session_state.show_quiz = False
    if 'quiz_done' not in st.session_state:
        st.session_state.quiz_done = False
    if 'chosen_mood' not in st.session_state:
        st.session_state.chosen_mood = ''

    c1, c2, c3 = st.columns([1,3,1])
    with c2:
        options = ['', 'Happy','Sad','Excited','Romantic','Scary','Calm']
        default_index = options.index(st.session_state.chosen_mood) if st.session_state.chosen_mood in options else 0
        mood = st.selectbox('How are you feeling today?', options, index=default_index)

        # action buttons
        a_col, b_col = st.columns([1,1])
        with a_col:
            if st.button('Recommend for my mood') and mood:
                obj.recommendations_by_mood(mood)
        with b_col:
            if st.button('Not sure? Help me decide'):
                st.session_state.show_quiz = True
                st.session_state.quiz_done = False

        # Mood quiz (max 5 questions) to infer mood
        if st.session_state.show_quiz:
            st.info('I will ask up to 5 quick questions to infer your mood.')
            with st.form('mood_quiz'):
                q1 = st.radio("Do you want something light and funny?", ['Yes','No'], horizontal=True)
                q2 = st.radio("Prefer high-energy / action-packed film?", ['Yes','No'], horizontal=True)
                q3 = st.radio("Looking for romance or a love story?", ['Yes','No'], horizontal=True)
                q4 = st.radio("Prefer something intense / scary?", ['Yes','No'], horizontal=True)
                q5 = st.radio("Want calm / soothing / documentary-like content?", ['Yes','No'], horizontal=True)
                submitted = st.form_submit_button('Pick mood & continue')

            if submitted:
                scores = {'Happy':0,'Excited':0,'Romantic':0,'Scary':0,'Calm':0,'Sad':0}
                if q1 == 'Yes': scores['Happy'] += 1
                if q2 == 'Yes': scores['Excited'] += 1
                if q3 == 'Yes': scores['Romantic'] += 1
                if q4 == 'Yes': scores['Scary'] += 1
                if q5 == 'Yes': scores['Calm'] += 1

                # if no clear positive preference, default to 'Sad'
                if all(v == 0 for v in scores.values()):
                    chosen_mood = 'Sad'
                else:
                    chosen_mood = max(scores, key=lambda k: scores[k])

                st.session_state.chosen_mood = chosen_mood
                st.session_state.show_quiz = False
                st.session_state.quiz_done = True
                st.success(f"I think you're feeling **{chosen_mood}**.")

        # if quiz completed, persist chosen mood and show industry/length selectors
        if st.session_state.quiz_done:
            st.info(f"Detected mood: **{st.session_state.chosen_mood}**")
            industry = st.selectbox('Which industry would you prefer?', ['Any','Hollywood','Bollywood'], key='industry_pref')
            length_pref = st.selectbox('Preferred movie length?', ['Any','More than 2 hours','Less than 2 hours'], key='length_pref')

            rec_col, retake_col = st.columns([1,1])
            with rec_col:
                if st.button('Recommend based on my answers'):
                    obj.recommendations_by_mood(st.session_state.chosen_mood, selected_industry=st.session_state.get('industry_pref','Any'), selected_length=st.session_state.get('length_pref','Any'))
            with retake_col:
                if st.button('Retake quiz'):
                    st.session_state.show_quiz = True
                    st.session_state.quiz_done = False

    st.markdown("---")

