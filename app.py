"""SkillFinder - Streamlit web app (v3).

Run:  streamlit run app.py
Needs the files created by train_model.py (model/*.joblib, dataset/internship_clean.csv).
"""
import streamlit as st

from recommender import load_artifacts, recommend

st.set_page_config(page_title="SkillFinder", page_icon="🎯")


@st.cache_resource
def get_artifacts():
    return load_artifacts()


art = get_artifacts()
ui_skills, data = art[3], art[4]

st.title("🎯 SkillFinder")
st.write("Pilih skill yang kamu kuasai, lalu sistem merekomendasikan bidang magang "
         "dan tempat magang yang paling cocok.")

chosen = st.multiselect("Skill kamu (minimal 2):", ui_skills)
city = st.selectbox("Kota:", ["Semua kota"] + sorted(data["City"].unique()))

if st.button("Cari tempat magang"):
    res = recommend(chosen, art, city)

    if res["status"] == "kurang":
        st.warning("Pilih minimal 2 skill supaya rekomendasinya bermakna.")
    elif res["status"] == "kosong":
        st.info("Kombinasi skill ini belum cocok dengan data yang kami punya. "
                "Coba tambah atau ganti skill.")
    else:
        proba = res["proba"]
        if res["confident"]:
            st.success(f"Bidang magang yang paling cocok: **{res['field']}** "
                       f"({res['conf']:.0%})")
        else:
            st.warning(f"Belum yakin. Kemungkinan terbesar: **{proba.index[0]}** "
                       f"({proba.iloc[0]:.0%}) atau **{proba.index[1]}** "
                       f"({proba.iloc[1]:.0%}).")
        st.bar_chart(proba)

        st.subheader("Rekomendasi tempat magang")
        top = res["rows"]
        if top.empty:
            st.info("Tidak ada tempat yang cocok di kota ini. "
                    "Coba pilih 'Semua kota'.")
        for _, row in top.iterrows():
            url = str(row.get("Website_URL", ""))
            link = f"[Website / profil]({url})" if url.startswith("http") else ""
            st.markdown(
                f"**{row['Company_Name']}** — {row['City']} · {row['Internship_Field']}  \n"
                f"Kecocokan: {row['Kecocokan']:.0%}  \n"
                f"✅ Skill cocok: {', '.join(row['Skill cocok']) or '-'}  \n"
                f"📚 Perlu dipelajari: {', '.join(row['Perlu dipelajari']) or '-'}  \n"
                f"{link}")
            st.divider()

        st.caption("Catatan: skill pada data bersifat estimasi tim, dan status lowongan "
                   "bisa berubah. Cek tautan sebelum melamar.")