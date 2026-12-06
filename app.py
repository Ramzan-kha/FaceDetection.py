  
import streamlit as st
import numpy as np
import pandas as pd
import plotly.express as px
import cv2

from PIL import Image, ImageOps
from deepface import DeepFace

# ==========================================
# PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="AI Facial Emotion Detection",
    page_icon="😊",
    layout="centered",
    initial_sidebar_state="collapsed"
)

# ==========================================
# MOBILE-FRIENDLY CSS
# ==========================================

st.markdown("""
<style>
.main-title {
    text-align: center;
    font-size: clamp(25px, 5vw, 38px);
    font-weight: bold;
    color: #2563eb;
    line-height: 1.3;
}

.subtitle {
    text-align: center;
    color: gray;
    font-size: clamp(14px, 3vw, 17px);
}

.result-box {
    padding: 20px;
    border-radius: 15px;
    background-color: #e8f5e9;
    text-align: center;
    color: #166534;
    overflow-wrap: break-word;
}

.result-box h1 {
    font-size: 45px;
}

.result-box h2 {
    font-size: clamp(22px, 5vw, 30px);
}

.stButton button {
    width: 100%;
    min-height: 48px;
    font-size: 16px;
    border-radius: 10px;
}

[data-testid="stImage"] img {
    max-width: 100%;
    height: auto;
    border-radius: 10px;
}

.block-container {
    padding-top: 2rem;
    padding-bottom: 2rem;
    padding-left: 1rem;
    padding-right: 1rem;
}

@media (max-width: 600px) {
    .block-container {
        padding-left: 0.8rem;
        padding-right: 0.8rem;
    }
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

# Maximum image upload size: 8 MB
MAX_FILE_SIZE = 8 * 1024 * 1024

# Maximum image dimensions for AI processing
MAX_IMAGE_DIMENSION = 1280

# ==========================================
# IMAGE PROCESSING
# ==========================================

if uploaded_file is not None:

    if uploaded_file.size > MAX_FILE_SIZE:
        st.error(
            "Image is too large. Please upload an image "
            "smaller than 8 MB."
        )
        st.stop()

    try:
        # Open and correct image orientation
        image = Image.open(uploaded_file)
        image = ImageOps.exif_transpose(image).convert("RGB")

        original_width, original_height = image.size

        # Resize large images to reduce memory usage
        image.thumbnail(
            (MAX_IMAGE_DIMENSION, MAX_IMAGE_DIMENSION),
            Image.Resampling.LANCZOS
        )

        image_array = np.array(image)

        # Display image first (mobile-friendly single column)
        st.image(
            image,
            caption="Uploaded Image",
            width="stretch"
        )

        # Image information
        st.subheader("📋 Image Information")

        st.write("Original width:", original_width, "pixels")
        st.write("Original height:", original_height, "pixels")
        st.write("Processing width:", image.width, "pixels")
        st.write("Processing height:", image.height, "pixels")
        st.write("Image format:", uploaded_file.type)

        st.divider()

        # ==========================================
        # ANALYZE BUTTON
        # ==========================================

        if st.button(
            "🔍 Analyze Emotion",
            type="primary",
            width="stretch"
        ):

            with st.spinner(
                "AI is analyzing the face. Please wait..."
            ):

                # Convert RGB to BGR
                image_bgr = cv2.cvtColor(
                    image_array,
                    cv2.COLOR_RGB2BGR
                )

                # DeepFace emotion analysis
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
            # MOBILE-FRIENDLY BAR CHART
            # ==========================================

            fig = px.bar(
                df,
                x="Confidence",
                y="Emotion",
                orientation="h",
                color="Emotion",
                title="Emotion Analysis",
                text_auto=".2f"
            )

            fig.update_layout(
                height=350,
                yaxis_title="Emotion",
                xaxis_title="Confidence (%)",
                showlegend=False,
                margin=dict(l=10, r=10, t=50, b=20)
            )

            st.plotly_chart(
                fig,
                width="stretch",
                config={"responsive": True}
            )

            # ==========================================
            # SCORE TABLE
            # ==========================================

            st.subheader("Detailed Results")

            st.dataframe(
                df,
                width="stretch",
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
        st.write(str(e))

    except Exception as e:

        st.error("An error occurred during image analysis:")
        st.exception(e)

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
