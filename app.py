  
import streamlit as st
import numpy as np
import pandas as pd
import plotly.express as px
import cv2

from PIL import Image
from deepface import DeepFace

# ==========================================
# PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="AI Facial Emotion Detection",
    page_icon="😊",
    layout="wide"
)

# ==========================================
# CUSTOM CSS
# ==========================================

st.markdown("""
<style>
.main-title {
    text-align: center;
    font-size: 38px;
    font-weight: bold;
    color: #2563eb;
}

.subtitle {
    text-align: center;
    color: gray;
    font-size: 17px;
}

.result-box {
    padding: 25px;
    border-radius: 15px;
    background-color: #e8f5e9;
    text-align: center;
    color: #166534;
}
</style>
""", unsafe_allow_html=True)

# ==========================================
# HEADER
# ==========================================

st.markdown(
    '<div class="main-title">😊 AI Facial Emotion Detector</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="subtitle">Detect facial expressions using Artificial Intelligence</div>',
    unsafe_allow_html=True
)

st.divider()

# ==========================================
# SIDEBAR
# ==========================================

st.sidebar.title("About Project")

st.sidebar.write("""
This AI application detects facial
expressions from uploaded images.

It uses DeepFace and computer
vision technology.
""")

st.sidebar.info("""
Technologies:

- Python
- Streamlit
- DeepFace
- OpenCV
- NumPy
- Plotly
""")

st.sidebar.write("Developed as a beginner AI project.")

# ==========================================
# EMOTION ICONS
# ==========================================

emotion_icons = {
    "happy": "😊",
    "sad": "😢",
    "angry": "😠",
    "fear": "😨",
    "surprise": "😲",
    "disgust": "🤢",
    "neutral": "😐"
}

# ==========================================
# IMAGE UPLOAD
# ==========================================

st.subheader("📸 Upload Your Image")

uploaded_file = st.file_uploader(
    "Choose a JPG, JPEG or PNG image",
    type=["jpg", "jpeg", "png"]
)

# ==========================================
# IMAGE PROCESSING
# ==========================================

if uploaded_file is not None:

    try:
        image = Image.open(uploaded_file).convert("RGB")

        image_array = np.array(image)

        col1, col2 = st.columns(2)

        with col1:
            st.image(
                image,
                caption="Uploaded Image",
                use_container_width=True
            )

        with col2:
            st.subheader("Image Information")
            st.write("Width:", image.width, "pixels")
            st.write("Height:", image.height, "pixels")
            st.write("Image format:", uploaded_file.type)

        st.divider()

        # ==========================================
        # EMOTION DETECTION BUTTON
        # ==========================================

        if st.button(
            "🔍 Analyze Emotion",
            type="primary",
            use_container_width=True
        ):

            with st.spinner("AI is analyzing the face..."):

                # Convert RGB image to BGR for OpenCV
                image_bgr = cv2.cvtColor(
                    image_array,
                    cv2.COLOR_RGB2BGR
                )

                # ==========================================
                # DEEPFACE ANALYSIS
                # ==========================================

                results = DeepFace.analyze(
                    img_path=image_bgr,
                    actions=["emotion"],
                    detector_backend="opencv",
                    enforce_detection=True
                )

                # ==========================================
                # GET DETECTION RESULT
                # ==========================================

                if isinstance(results, list):

                    if len(results) == 0:
                        st.error("No face detected in this image.")
                        st.stop()

                    result = results[0]

                else:
                    result = results

                if "emotion" not in result:
                    st.error("Emotion analysis was unsuccessful.")
                    st.stop()

                dominant_emotion = result["dominant_emotion"]
                emotions = result["emotion"]

            # ==========================================
            # DISPLAY RESULT
            # ==========================================

            st.success("Emotion detected successfully!")

            st.subheader("🎯 Prediction Result")

            icon = emotion_icons.get(
                dominant_emotion.lower(),
                "🙂"
            )

            confidence = emotions[dominant_emotion]

            st.markdown(
                f"""
                <div class="result-box">
                    <h1>{icon}</h1>
                    <h2>{dominant_emotion.upper()}</h2>
                    <h3>Confidence: {confidence:.2f}%</h3>
                </div>
                """,
                unsafe_allow_html=True
            )

            # ==========================================
            # EMOTION SCORES
            # ==========================================

            st.subheader("📊 Emotion Confidence Scores")

            df = pd.DataFrame({
                "Emotion": list(emotions.keys()),
                "Confidence": list(emotions.values())
            })

            df = df.sort_values(
                by="Confidence",
                ascending=False
            )

            # ==========================================
            # BAR CHART
            # ==========================================

            fig = px.bar(
                df,
                x="Emotion",
                y="Confidence",
                color="Emotion",
                title="Emotion Analysis",
                text_auto=".2f"
            )

            fig.update_layout(
                yaxis_title="Confidence (%)",
                xaxis_title="Emotion",
                showlegend=False
            )

            st.plotly_chart(
                fig,
                use_container_width=True
            )

            # ==========================================
            # SCORE TABLE
            # ==========================================

            st.subheader("Detailed Results")

            st.dataframe(
                df,
                use_container_width=True,
                hide_index=True
            )

            # ==========================================
            # FACE DETECTION DETAILS
            # ==========================================

            st.subheader("Face Detection Information")

            face_region = result.get("region", {})

            if face_region:
                st.write("Detected face coordinates:")
                st.json(face_region)

            st.caption(
                "Confidence scores represent model estimates "
                "of visible facial expressions, not actual feelings."
            )

    except ValueError as e:

        st.error("Face detection or image analysis error:")
        st.code(str(e))

    except Exception as e:

        st.error("An error occurred during image analysis:")
        st.code(str(e))

else:

    st.info(
        "👆 Upload an image to start facial emotion detection."
    )

# ==========================================
# FOOTER
# ==========================================

st.divider()

st.markdown(
    """
    <center>
    <p>AI Facial Emotion Detection System</p>
    <p>Developed using Python | Streamlit | DeepFace</p>
    </center>
    """,
    unsafe_allow_html=True
)
