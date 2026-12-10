from io import BytesIO, StringIO
import base64
import csv
from pathlib import Path

import numpy as np
import streamlit as st
import tensorflow as tf
from PIL import Image, ImageOps


APP_DIR = Path(__file__).parent
MODELS = {
    "potato": {
        "filename": "potato_disease_efficientnetb2.keras",
        "image_size": 500,
        "classes": [
            "Bacteria", "Fungi", "Healthy", "Nematode", "Pest",
            "Phytopthora", "Virus",
        ],
    },
    "tomato": {
        "filename": "tomato_disease_efficientnetb2.keras",
        "image_size": 224,
        "classes": [
            "Bacterial_spot", "Early_blight", "Late_blight", "Leaf_Mold",
            "Septoria_leaf_spot", "Spider_mites Two-spotted_spider_mite",
            "Target_Spot", "Tomato_Yellow_Leaf_Curl_Virus",
            "Tomato_mosaic_virus", "healthy", "powdery_mildew",
        ],
    },
    "sugarcane": {
        "filename": "resnet50_sugarcane_leaf_model.keras",
        "image_size": 224,
        "classes": ["Healthy", "Mosaic", "RedRot", "Rust", "Yellow"],
    },
}

TEXT = {
    "English": {
        "welcome": "Welcome, Farmer",
        "language_title": "Choose your language",
        "language_text": "Select a language to continue",
        "brand": "LeafLens",
        "tagline": "Smart crop health screening",
        "hero_title": "Protect your crop. Improve your harvest.",
        "hero_text": "Upload a clear photo of your potato, tomato, or sugarcane leaf and get an AI screening to guide your next step.",
        "start": "Start leaf check",
        "why_title": "Why use LeafLens?",
        "why_text": "Detect early warning signs before they spread across the field.",
        "why_card_1": "Fast screening",
        "why_text_1": "Get a leaf health estimate in a few seconds.",
        "why_card_2": "Easy to use",
        "why_text_2": "Just select the crop, upload a photo and analyze.",
        "why_card_3": "Made for farmers",
        "why_text_3": "Simple results and guidance in your own language.",
        "steps_title": "Check a leaf in 3 simple steps",
        "step_1": "Choose your crop",
        "step_1_text": "Select potato, tomato, or sugarcane.",
        "step_2": "Upload clear photos",
        "step_2_text": "Show one leaf clearly in the frame.",
        "step_3": "View the result",
        "step_3_text": "Review the prediction and confidence.",
        "gallery_title": "Potato, tomato and sugarcane examples",
        "language": "Language",
        "crop": "Select crop",
        "potato": "Potato",
        "tomato": "Tomato",
        "sugarcane": "Sugarcane",
        "upload": "Upload leaf images",
        "upload_help": "Take a sharp, well-lit photo of one leaf.",
        "analyze": "Analyze leaf",
        "ready": "Ready to analyze",
        "prediction": "Prediction",
        "confidence": "Confidence",
        "top": "Top predictions",
        "download": "Download results",
        "empty": "Choose at least one image to begin.",
        "missing": "Model file is missing",
        "missing_help": "Place the required .keras file beside app.py.",
        "ready_model": "Model ready",
        "loading_model": "Loading the {crop} model...",
        "uncertain": "The result is uncertain. Try a clearer photo with the leaf filling most of the frame.",
        "disclaimer": "LeafLens provides an AI estimate and is not a final diagnosis. Confirm serious cases with an agriculture expert.",
        "switch": "Change language",
    },
    "Hindi": {
        "welcome": "स्वागत है, किसान",
        "language_title": "अपनी भाषा चुनें",
        "language_text": "आगे बढ़ने के लिए भाषा चुनें",
        "brand": "LeafLens",
        "tagline": "फसल स्वास्थ्य की स्मार्ट जांच",
        "hero_title": "फसल की रक्षा करें। पैदावार बढ़ाएं।",
        "hero_text": "अपने आलू, टमाटर या गन्ने की पत्ती की साफ तस्वीर अपलोड करें और AI जांच प्राप्त करें।",
        "start": "पत्ती जांच शुरू करें",
        "why_title": "LeafLens क्यों इस्तेमाल करें?",
        "why_text": "बीमारी पूरे खेत में फैलने से पहले शुरुआती संकेत पहचानें।",
        "why_card_1": "तेज़ जांच",
        "why_text_1": "कुछ सेकंड में पत्ती की स्वास्थ्य स्थिति जानें।",
        "why_card_2": "उपयोग में आसान",
        "why_text_2": "फसल चुनें, फोटो अपलोड करें और जांच करें।",
        "why_card_3": "किसानों के लिए",
        "why_text_3": "अपनी भाषा में सरल परिणाम और सलाह।",
        "steps_title": "केवल 3 आसान चरणों में जांच करें",
        "step_1": "फसल चुनें",
        "step_1_text": "आलू, टमाटर या गन्ना चुनें।",
        "step_2": "साफ तस्वीरें अपलोड करें",
        "step_2_text": "एक पत्ती को फ्रेम में साफ रखें।",
        "step_3": "परिणाम देखें",
        "step_3_text": "अनुमान और भरोसे का स्तर देखें।",
        "gallery_title": "आलू, टमाटर और गन्ने के उदाहरण",
        "language": "भाषा",
        "crop": "फसल चुनें",
        "potato": "आलू",
        "tomato": "टमाटर",
        "sugarcane": "गन्ना",
        "upload": "पत्ती की तस्वीरें अपलोड करें",
        "upload_help": "एक पत्ती की साफ और अच्छी रोशनी वाली तस्वीर लें।",
        "analyze": "पत्ती का विश्लेषण करें",
        "ready": "विश्लेषण के लिए तैयार",
        "prediction": "अनुमान",
        "confidence": "विश्वास स्तर",
        "top": "मुख्य अनुमान",
        "download": "परिणाम डाउनलोड करें",
        "empty": "शुरू करने के लिए कम से कम एक तस्वीर चुनें।",
        "missing": "मॉडल फाइल नहीं मिली",
        "missing_help": "आवश्यक .keras फाइल को app.py के पास रखें।",
        "ready_model": "मॉडल तैयार है",
        "loading_model": "{crop} मॉडल लोड हो रहा है...",
        "uncertain": "परिणाम निश्चित नहीं है। पत्ती को फ्रेम में बड़ा रखते हुए साफ तस्वीर लें।",
        "disclaimer": "LeafLens AI अनुमान देता है, अंतिम निदान नहीं। गंभीर मामलों में कृषि विशेषज्ञ से सलाह लें।",
        "switch": "भाषा बदलें",
    },
    "বাংলা": {
        "welcome": "স্বাগতম, কৃষক",
        "language_title": "আপনার ভাষা বেছে নিন",
        "language_text": "এগিয়ে যেতে একটি ভাষা নির্বাচন করুন",
        "brand": "LeafLens",
        "tagline": "স্মার্ট ফসলের স্বাস্থ্য পরীক্ষা",
        "hero_title": "ফসল রক্ষা করুন। ফলন বাড়ান।",
        "hero_text": "আপনার আলু, টমেটো বা আখের পাতার স্পষ্ট ছবি আপলোড করুন এবং AI পরীক্ষা পান।",
        "start": "পাতার পরীক্ষা শুরু করুন",
        "why_title": "LeafLens কেন ব্যবহার করবেন?",
        "why_text": "রোগ পুরো ক্ষেতে ছড়ানোর আগেই প্রাথমিক লক্ষণ শনাক্ত করুন।",
        "why_card_1": "দ্রুত পরীক্ষা",
        "why_text_1": "কয়েক সেকেন্ডে পাতার স্বাস্থ্য অনুমান পান।",
        "why_card_2": "ব্যবহার করা সহজ",
        "why_text_2": "ফসল বেছে ছবি আপলোড করে পরীক্ষা করুন।",
        "why_card_3": "কৃষকদের জন্য",
        "why_text_3": "আপনার ভাষায় সহজ ফলাফল ও নির্দেশনা।",
        "steps_title": "৩টি সহজ ধাপে পরীক্ষা করুন",
        "step_1": "ফসল বেছে নিন",
        "step_1_text": "আলু, টমেটো বা আখ নির্বাচন করুন।",
        "step_2": "স্পষ্ট ছবি আপলোড করুন",
        "step_2_text": "একটি পাতা ফ্রেমে পরিষ্কার রাখুন।",
        "step_3": "ফলাফল দেখুন",
        "step_3_text": "অনুমান এবং আস্থার মাত্রা দেখুন।",
        "gallery_title": "আলু, টমেটো এবং আখের উদাহরণ",
        "language": "ভাষা",
        "crop": "ফসল বেছে নিন",
        "potato": "আলু",
        "tomato": "টমেটো",
        "sugarcane": "আখ",
        "upload": "পাতার ছবি আপলোড করুন",
        "upload_help": "একটি পাতার স্পষ্ট ও ভালো আলোর ছবি তুলুন।",
        "analyze": "পাতা বিশ্লেষণ করুন",
        "ready": "বিশ্লেষণের জন্য প্রস্তুত",
        "prediction": "অনুমান",
        "confidence": "আস্থার মাত্রা",
        "top": "প্রধান অনুমান",
        "download": "ফলাফল ডাউনলোড করুন",
        "empty": "শুরু করতে অন্তত একটি ছবি বেছে নিন।",
        "missing": "মডেল ফাইল পাওয়া যায়নি",
        "missing_help": "প্রয়োজনীয় .keras ফাইলটি app.py-এর পাশে রাখুন।",
        "ready_model": "মডেল প্রস্তুত",
        "loading_model": "{crop} মডেল লোড হচ্ছে...",
        "uncertain": "ফলাফল নিশ্চিত নয়। পাতা ফ্রেমে বড় রেখে আরও পরিষ্কার ছবি চেষ্টা করুন।",
        "disclaimer": "LeafLens AI অনুমান দেয়, চূড়ান্ত diagnosis নয়। গুরুতর ক্ষেত্রে কৃষি বিশেষজ্ঞের পরামর্শ নিন।",
        "switch": "ভাষা পরিবর্তন করুন",
    },
}


@st.cache_data
def banner_image_data():
    image = Image.open(APP_DIR / "reference.png").convert("RGB")
    image.thumbnail((1400, 700))
    canvas = Image.new("RGB", (1400, 700), "#dce8df")
    canvas.paste(image, ((1400 - image.width) // 2, (700 - image.height) // 2))
    buffer = BytesIO()
    canvas.save(buffer, format="JPEG", quality=82)
    return base64.b64encode(buffer.getvalue()).decode()


st.set_page_config(page_title="LeafLens", page_icon="🌿", layout="wide")
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;600;700;800&family=Noto+Sans+Bengali:wght@400;600;700&family=Noto+Sans+Devanagari:wght@400;600;700&display=swap');
:root { --green:#174f3d; --lime:#e7ef9a; --cream:#f6f8f2; --ink:#18352a; }
.stApp, section[data-testid="stMain"] { background:var(--cream); color:var(--ink); font-family:'DM Sans','Noto Sans Bengali','Noto Sans Devanagari',sans-serif; }
.block-container, [data-testid="stMainBlockContainer"] { max-width:1180px; padding-top:3rem !important; padding-bottom:3rem; }
[data-testid="stSidebar"] { display:none; }
.st-key-language_gate { max-width:760px; margin:4vh auto 0; background:#ffffff; border:1px solid #dde7dc; border-radius:24px; padding:26px 34px 20px; box-shadow:0 14px 45px rgba(23,79,61,.10); }
.st-key-language_gate h1 { color:var(--green); font-size:38px; margin:8px 0 4px; }
.st-key-language_gate p { color:#668075; font-size:17px; }
.brand { display:flex; align-items:center; gap:10px; color:var(--green); font-size:22px; font-weight:800; }
.brand-mark { width:42px; height:42px; display:grid; place-items:center; border-radius:50%; background:var(--lime); font-size:22px; }
.topbar { display:flex; align-items:center; justify-content:space-between; margin-bottom:18px; }
.hero { position:relative; min-height:430px; border-radius:26px; overflow:hidden; background-size:cover; background-position:center; margin-bottom:28px; }
.hero:after { content:''; position:absolute; inset:0; background:linear-gradient(90deg,rgba(10,57,43,.96) 0%,rgba(10,57,43,.76) 42%,rgba(10,57,43,.10) 100%); }
.hero-copy { position:absolute; z-index:2; left:54px; top:50%; transform:translateY(-50%); max-width:560px; color:white; }
.hero-copy h1 { color:white; font-size:54px; line-height:1.04; margin:12px 0 18px; }
.hero-copy p { color:#edf7ec; font-size:20px; line-height:1.55; max-width:520px; }
.eyebrow { display:inline-block; background:var(--lime); color:#174f3d; border-radius:999px; padding:8px 14px; font-weight:800; }
.section-head { text-align:center; margin:34px 0 20px; }
.section-head h2 { color:var(--green); font-size:36px; margin:8px 0; }
.section-head p { color:#6a7d74; font-size:17px; }
.feature-card { min-height:210px; background:white; border:1px solid #dde7dc; border-radius:18px; padding:18px 22px 20px; }
.feature-card h3 { color:var(--green); margin:8px 0 6px; }
.feature-card p { margin:0; line-height:1.55; }
.feature-icon { width:48px; height:48px; display:grid; place-items:center; background:#edf3df; border-radius:14px; font-size:24px; }
.step-card { min-height:150px; background:white; border:1px solid #dde7dc; border-radius:18px; padding:18px 20px; }
.step-number { width:38px; height:38px; display:grid; place-items:center; background:var(--green); color:white; border-radius:50%; font-weight:800; }
.step-card h3 { color:var(--green); margin-top:12px; }
.gallery-card { border-radius:16px; overflow:hidden; background:white; border:1px solid #dde7dc; }
.detector { background:white; border:1px solid #dde7dc; border-radius:24px; padding:24px; margin-top:28px; }
.disclaimer { background:#eef4e8; border-left:4px solid #87a84c; color:#4d6257; border-radius:10px; padding:14px 16px; margin-top:20px; }
div[data-testid="stFileUploader"] section { background:#f7faf5; border:2px dashed #b3c7b7; border-radius:16px; }
section[data-testid="stFileUploaderDropzone"] button,
section[data-testid="stFileUploaderDropzone"] button * {
    background:#174f3d !important;
    color:#ffffff !important;
    border:1px solid #174f3d !important;
    border-radius:999px !important;
    opacity:1 !important;
}
section[data-testid="stFileUploaderDropzone"] button:hover {
    background:#0d3d2e !important;
    color:#ffffff !important;
}
div[data-testid="stMetric"] { background:#f7faf5; border-radius:14px; padding:14px; }
.stButton > button, .stDownloadButton > button { border-radius:999px; min-height:48px; border:0; background:var(--green); color:white; font-weight:800; }
.stButton > button:hover, .stDownloadButton > button:hover { background:#0d3d2e; color:white; }
.st-key-crop_potato button[data-testid="stBaseButton-secondary"],
.st-key-crop_tomato button[data-testid="stBaseButton-secondary"],
.st-key-crop_sugarcane button[data-testid="stBaseButton-secondary"] { background:#ffffff !important; color:#174f3d !important; border:1px solid #b9cbbd !important; }
.st-key-crop_potato button[data-testid="stBaseButton-secondary"]:hover,
.st-key-crop_tomato button[data-testid="stBaseButton-secondary"]:hover,
.st-key-crop_sugarcane button[data-testid="stBaseButton-secondary"]:hover { background:#eaf2e8 !important; color:#0d3d2e !important; border-color:#174f3d !important; }
.st-key-crop_potato button[data-testid="stBaseButton-primary"],
.st-key-crop_tomato button[data-testid="stBaseButton-primary"],
.st-key-crop_sugarcane button[data-testid="stBaseButton-primary"] { background:#174f3d !important; color:#ffffff !important; border:1px solid #174f3d !important; }
.st-key-crop_potato button[data-testid="stBaseButton-primary"]:hover,
.st-key-crop_tomato button[data-testid="stBaseButton-primary"]:hover,
.st-key-crop_sugarcane button[data-testid="stBaseButton-primary"]:hover { background:#0d3d2e !important; color:#ffffff !important; border-color:#0d3d2e !important; }
@media(max-width:700px) {
 .hero { min-height:520px; }
 .hero-copy { left:28px; right:28px; top:auto; bottom:34px; transform:none; }
 .hero-copy h1 { font-size:38px; }
 .hero-copy p { font-size:16px; }
 .hero:after { background:linear-gradient(0deg,rgba(10,57,43,.96) 0%,rgba(10,57,43,.72) 60%,rgba(10,57,43,.12) 100%); }
 .st-key-language_gate { margin-top:2vh; padding:22px 18px 14px; }
}
</style>
""", unsafe_allow_html=True)


if "language" not in st.session_state:
    st.session_state.language = None

if st.session_state.language is None:
    with st.container(border=True, key="language_gate"):
        st.markdown(
            '<div style="display:flex;justify-content:center;"><div class="brand-mark">🌿</div></div>'
            '<h1 style="text-align:center;">LeafLens</h1>'
            '<p style="text-align:center;margin:0 0 16px;">'
            '<strong>Choose your language / अपनी भाषा चुनें / আপনার ভাষা বেছে নিন</strong></p>',
            unsafe_allow_html=True,
        )
        cols = st.columns(3)
        for col, (key, native) in zip(cols, [
            ("English", "English"),
            ("Hindi", "हिन्दी"),
            ("বাংলা", "বাংলা"),
        ]):
            with col:
                if st.button(native, key=f"lang_{key}", use_container_width=True):
                    st.session_state.language = key
                    st.rerun()
        st.caption("🌾 LeafLens · Crop Disease Screening")
    st.stop()

language = st.session_state.language
t = TEXT[language]

st.markdown(
    '<div class="topbar"><div class="brand"><div class="brand-mark">🌿</div>'
    f'<span>{t["brand"]}</span></div></div>',
    unsafe_allow_html=True,
)

col_brand, col_lang = st.columns([5, 1])
with col_lang:
    if st.button(t["switch"], use_container_width=True):
        st.session_state.language = None
        st.rerun()

hero_url = banner_image_data()
st.markdown(
    f'<div class="hero" style="background-image:url(data:image/jpeg;base64,{hero_url})">'
    f'<div class="hero-copy"><span class="eyebrow">{t["welcome"]}</span>'
    f'<h1>{t["hero_title"]}</h1><p>{t["hero_text"]}</p></div></div>',
    unsafe_allow_html=True,
)

st.markdown(
    f'<div class="section-head"><h2>{t["why_title"]}</h2><p>{t["why_text"]}</p></div>',
    unsafe_allow_html=True,
)
c1, c2, c3 = st.columns(3)
for col, icon, title, text in [
    (c1, "⚡", t["why_card_1"], t["why_text_1"]),
    (c2, "📷", t["why_card_2"], t["why_text_2"]),
    (c3, "🌱", t["why_card_3"], t["why_text_3"]),
]:
    with col:
        st.markdown(
            f'<div class="feature-card"><div class="feature-icon">{icon}</div>'
            f'<h3>{title}</h3><p>{text}</p></div>',
            unsafe_allow_html=True,
        )

st.markdown(
    f'<div class="section-head"><h2>{t["steps_title"]}</h2></div>',
    unsafe_allow_html=True,
)
s1, s2, s3 = st.columns(3)
for col, number, title, text in [
    (s1, "1", t["step_1"], t["step_1_text"]),
    (s2, "2", t["step_2"], t["step_2_text"]),
    (s3, "3", t["step_3"], t["step_3_text"]),
]:
    with col:
        st.markdown(
            f'<div class="step-card"><div class="step-number">{number}</div>'
            f'<h3>{title}</h3><p>{text}</p></div>',
            unsafe_allow_html=True,
        )

st.markdown(
    f'<div class="section-head"><h2>{t["gallery_title"]}</h2></div>',
    unsafe_allow_html=True,
)
sample_images = [
    ("potato1.png", t["potato"]),
    ("potato2.png", t["potato"]),
    ("tomato1.png", t["tomato"]),
    ("tomato2.png", t["tomato"]),
    ("tomato3.png", t["tomato"]),
    ("sugercan1.png", t["sugarcane"]),
    ("sugercane2.png", t["sugarcane"]),
]
for row_start in range(0, len(sample_images), 4):
    gallery_columns = st.columns(4)
    for col, (filename, label) in zip(
        gallery_columns,
        sample_images[row_start:row_start + len(gallery_columns)],
    ):
        with col:
            st.image(APP_DIR / filename, caption=label, use_container_width=True)

st.markdown('<div class="detector">', unsafe_allow_html=True)
if "active_crop" not in st.session_state:
    st.session_state.active_crop = "potato"


def select_crop(crop):
    st.session_state.active_crop = crop


st.markdown(f"**{t['crop']}**")
potato_column, tomato_column, sugarcane_column = st.columns(3)
with potato_column:
    st.button(
        t["potato"],
        key="crop_potato",
        type="primary" if st.session_state.active_crop == "potato" else "secondary",
        on_click=select_crop,
        args=("potato",),
        use_container_width=True,
    )
with tomato_column:
    st.button(
        t["tomato"],
        key="crop_tomato",
        type="primary" if st.session_state.active_crop == "tomato" else "secondary",
        on_click=select_crop,
        args=("tomato",),
        use_container_width=True,
    )
with sugarcane_column:
    st.button(
        t["sugarcane"],
        key="crop_sugarcane",
        type="primary" if st.session_state.active_crop == "sugarcane" else "secondary",
        on_click=select_crop,
        args=("sugarcane",),
        use_container_width=True,
    )

crop_key = st.session_state.active_crop

config = MODELS[crop_key]
model_path = APP_DIR / config["filename"]
class_names = config["classes"]
image_size = config["image_size"]

if not model_path.exists():
    st.error(f"{t['missing']}: {config['filename']}")
    st.info(t["missing_help"])
    st.stop()


@st.cache_resource
def load_model(path_string):
    return tf.keras.models.load_model(path_string)


try:
    with st.spinner(t["loading_model"].format(crop=t[crop_key])):
        model = load_model(str(model_path))
except Exception as error:
    st.error(f"Could not load the {t[crop_key]} model: {error}")
    st.stop()

st.success(f"{t['ready_model']}: {config['filename']}")
uploaded_files = st.file_uploader(
    t["upload"],
    type=["jpg", "jpeg", "png", "webp"],
    accept_multiple_files=True,
    help=t["upload_help"],
)
st.markdown('</div>', unsafe_allow_html=True)

if not uploaded_files:
    st.info(t["empty"])
    st.markdown(f'<div class="disclaimer">{t["disclaimer"]}</div>', unsafe_allow_html=True)
    st.stop()

images = []
for uploaded_file in uploaded_files:
    try:
        image = ImageOps.exif_transpose(Image.open(uploaded_file)).convert("RGB")
        images.append((uploaded_file.name, image))
    except Exception:
        st.warning(f"Could not read {uploaded_file.name}.")

if not images:
    st.error(t["empty"])
    st.stop()

st.write(f"{t['ready']}: {len(images)}")
preview_columns = st.columns(min(len(images), 4))
for image_index, (image_name, image) in enumerate(images):
    with preview_columns[image_index % len(preview_columns)]:
        st.image(image, caption=image_name, use_container_width=True)

if st.button(t["analyze"], type="primary", use_container_width=True):
    with st.spinner(t["analyze"]):
        image_batch = np.stack([
            np.asarray(image.resize((image_size, image_size)), dtype=np.float32)
            for _, image in images
        ])
        probabilities_by_image = []
        for start in range(0, len(image_batch), 8):
            probabilities_by_image.extend(
                model.predict(image_batch[start:start + 8], verbose=0)
            )

    results = []
    st.subheader(t["prediction"])
    for (image_name, image), probabilities in zip(images, probabilities_by_image):
        top_indices = np.argsort(probabilities)[::-1][:3]
        predicted_class = class_names[int(top_indices[0])]
        confidence = float(probabilities[int(top_indices[0])])
        results.append({
            "filename": image_name,
            "plant": t[crop_key],
            "prediction": predicted_class,
            "confidence": f"{confidence:.2%}",
            "top_2": class_names[int(top_indices[1])],
            "top_3": class_names[int(top_indices[2])],
        })

        with st.expander(f"{image_name}: {predicted_class} ({confidence:.1%})"):
            left, right = st.columns([1, 1])
            with left:
                st.image(image, caption=image_name, use_container_width=True)
            with right:
                st.metric(t["prediction"], predicted_class)
                st.metric(t["confidence"], f"{confidence:.1%}")
                st.write(t["top"])
                for index in top_indices:
                    st.write(
                        f"**{class_names[index]}**: {probabilities[index]:.1%}"
                    )
                    st.progress(float(probabilities[index]))
                if confidence < 0.60:
                    st.warning(t["uncertain"])

    csv_buffer = StringIO()
    writer = csv.DictWriter(csv_buffer, fieldnames=results[0].keys())
    writer.writeheader()
    writer.writerows(results)
    st.download_button(
        t["download"],
        data=csv_buffer.getvalue(),
        file_name=f"{crop_key}_disease_predictions.csv",
        mime="text/csv",
        use_container_width=True,
    )

st.markdown(f'<div class="disclaimer">{t["disclaimer"]}</div>', unsafe_allow_html=True)
