"""Streamlit demo for the cinsiyet_yas_analizi face-analysis repository.

Run from the repository root after copying this folder's files into it:
    streamlit run app.py
"""
from __future__ import annotations

import io
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.integration import FacePipeline, quality_summary, robustness_variants

st.set_page_config(page_title="Yüz Analizi | cinsiyet_yas_analizi", page_icon="🔎", layout="wide")
st.title("Yüz Görüntülerinde Yaş ve Cinsiyet Analizi")
st.caption("Proje ve eğitim amaçlı demo. Çıktılar kimlik tespiti veya gerçek hayat kararları için kullanılamaz.")
st.warning("Yüz görüntüsü kişisel veridir. Yalnızca işleme izniniz olan görselleri seçin. Bu demo görseli diske kaydetmez.")

uploaded = st.file_uploader("Bir yüz görüntüsü yükleyin", type=["jpg", "jpeg", "png", "webp"])
backend = st.selectbox("Model", ["Klasik HOG/LBP modeli", "DeepFace (opsiyonel)"])
run_robustness = st.checkbox("Işık, açı ve kalite değişimlerinde tutarlılık deneyi", value=False)
run_landmarks = st.checkbox("Landmark/geometri ölçümü (MediaPipe kurulumu gerekir)", value=False)

if uploaded:
    pil = Image.open(uploaded).convert("RGB")
    image = np.asarray(pil, dtype=np.uint8)
    left, right = st.columns([1, 1.3])
    with left:
        st.image(image, caption="Yüklenen görüntü", use_container_width=True)
        st.dataframe(pd.DataFrame([quality_summary(image)]), hide_index=True, use_container_width=True)
    try:
        pipeline = FacePipeline()
        prepared, face_box, alignment = pipeline.prepare(image)
        with right:
            st.image(prepared, caption=f"Model girişi · hizalama: {alignment}", use_container_width=True)
            st.caption(f"Yüz kutusu (x, y, genişlik, yükseklik): {face_box}")
            if run_landmarks:
                try:
                    from src.landmarks import measure_face
                    st.subheader("Yüz geometrisi")
                    st.json(measure_face(image))
                    st.caption("Ölçümler yalnızca görüntü işleme kararlılığı deneyidir.")
                except Exception as exc:
                    st.info(f"Landmark ölçümü kullanılamıyor: {exc}")
        if st.button("Analiz et", type="primary"):
            if backend.startswith("Klasik"):
                result = pipeline.predict_classical(prepared)
                gender = "Kadın" if int(result["gender"]) == 1 else "Erkek"
                st.subheader("Klasik model tahmini")
                c1, c2 = st.columns(2)
                c1.metric("Cinsiyet sınıfı", gender)
                c2.metric("Yaş tahmini", f'{float(result["age"]):.1f}')
                st.caption(f'Cinsiyet sınıfı 1 olasılığı: {float(result["gender_prob"]):.3f}')
            else:
                result = pipeline.predict_deepface(image)
                st.subheader("DeepFace tahmini")
                st.json(result)
            if run_robustness:
                st.subheader("Koşul değişimlerinde tutarlılık")
                rows = []
                for name, altered in robustness_variants(image):
                    try:
                        prepared_alt, _, method = pipeline.prepare(altered)
                        if backend.startswith("Klasik"):
                            pred = pipeline.predict_classical(prepared_alt)
                            rows.append({"Koşul": name, "Hizalama": method,
                                         "Yaş": round(float(pred["age"]), 1),
                                         "Cinsiyet": "Kadın" if int(pred["gender"]) == 1 else "Erkek"})
                        else:
                            pred = pipeline.predict_deepface(altered)
                            rows.append({"Koşul": name, "Hizalama": method,
                                         "Yaş": pred.get("age"), "Cinsiyet": pred.get("dominant_gender")})
                    except Exception as exc:
                        rows.append({"Koşul": name, "Hata": str(exc)})
                frame = pd.DataFrame(rows)
                st.dataframe(frame, hide_index=True, use_container_width=True)
                st.download_button("Deney tablosunu CSV indir", frame.to_csv(index=False).encode("utf-8-sig"),
                                   "dayaniklilik_deneyi.csv", "text/csv")
                st.info("Bu tablo tutarlılık kontrolüdür; etiketli test kümesi olmadan doğruluk ölçümü değildir.")
    except Exception as exc:
        st.error(f"Görüntü hazırlama başarısız: {exc}")

st.divider()
st.caption("Derin öğrenme backend'i ve landmark ölçümleri için README'deki opsiyonel kurulum adımlarını izleyin.")
