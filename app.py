from io import StringIO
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
            "Bacteria", "Fungi", "Healthy", "Nematode", "Pest", "Phytopthora", "Virus"
        ],
    },
    "tomato": {
        "filename": "tomato_disease_efficientnetb2.keras",
        "image_size": 224,
        "classes": [
            "Bacterial_spot", "Early_blight", "Late_blight", "Leaf_Mold",
            "Septoria_leaf_spot", "Spider_mites Two-spotted_spider_mite",
            "Target_Spot", "Tomato_Yellow_Leaf_Curl_Virus", "Tomato_mosaic_virus",
            "healthy", "powdery_mildew",
        ],
    },
}

TEXT = {
    "English": {
        "potato": "Potato", "tomato": "Tomato", "title": "LeafLens",
        "subtitle": "Plant disease screening for potato and tomato leaves",
        "why": "Why use LeafLens?", "why_text": "LeafLens gives a fast first screening from a leaf photo. It compares your image with patterns learned from labeled plant-disease images and shows the most likely classes.",
        "how": "How to get a better result", "how_text": "Use a sharp, well-lit photo. Fill most of the frame with one leaf, avoid heavy shadows and blur, and photograph visible symptoms clearly. Treat the result as an estimate and confirm serious cases with an agriculture professional.",
        "language": "Language", "crop": "Plant", "upload": "Upload one or more leaf images",
        "analyze": "Analyze images", "ready": "Ready to analyze", "prediction": "Prediction",
        "confidence": "Confidence", "top": "Top predictions", "download": "Download results CSV",
        "empty": "Choose at least one image to begin.", "missing": "Model file is missing",
        "missing_help": "Place the required .keras file beside app.py.", "ready_model": "Model ready",
        "uncertain": "The model is uncertain. Try a clearer image with the leaf filling most of the frame.",
    },
    "Hindi": {
        "potato": "आलू", "tomato": "टमाटर", "title": "LeafLens",
        "subtitle": "आलू और टमाटर की पत्तियों की बीमारी की प्रारंभिक जांच",
        "why": "LeafLens का उपयोग क्यों करें?", "why_text": "LeafLens पत्ती की तस्वीर से तेज प्रारंभिक जांच करता है और संभावित बीमारी दिखाता है।",
        "how": "बेहतर परिणाम के लिए", "how_text": "साफ और अच्छी रोशनी वाली तस्वीर लें। एक पत्ती को फ्रेम में बड़ा रखें और छाया व धुंधलापन कम करें। परिणाम अनुमान है; गंभीर मामलों में कृषि विशेषज्ञ से सलाह लें।",
        "language": "भाषा", "crop": "पौधा", "upload": "एक या अधिक पत्तियों की तस्वीरें अपलोड करें",
        "analyze": "तस्वीरों का विश्लेषण करें", "ready": "विश्लेषण के लिए तैयार", "prediction": "अनुमान",
        "confidence": "विश्वास स्तर", "top": "मुख्य अनुमान", "download": "परिणाम CSV डाउनलोड करें",
        "empty": "शुरू करने के लिए कम से कम एक तस्वीर चुनें।", "missing": "मॉडल फाइल नहीं मिली",
        "missing_help": "आवश्यक .keras फाइल को app.py के पास रखें।", "ready_model": "मॉडल तैयार है",
        "uncertain": "मॉडल निश्चित नहीं है। पत्ती को फ्रेम में बड़ा रखते हुए साफ तस्वीर लें।",
    },
    "বাংলা": {
        "potato": "আলু", "tomato": "টমেটো", "title": "LeafLens",
        "subtitle": "আলু ও টমেটোর পাতার রোগের প্রাথমিক পরীক্ষা",
        "why": "LeafLens কেন ব্যবহার করবেন?", "why_text": "LeafLens পাতার ছবির মাধ্যমে দ্রুত প্রাথমিক পরীক্ষা করে এবং সম্ভাব্য রোগের শ্রেণি দেখায়।",
        "how": "ভালো ফলাফলের জন্য", "how_text": "পরিষ্কার ও ভালো আলোতে ছবি তুলুন। একটি পাতা ফ্রেমের বেশিরভাগ অংশে রাখুন এবং ছায়া ও ঝাপসা ছবি এড়িয়ে চলুন। ফলাফলটি একটি অনুমান; গুরুতর ক্ষেত্রে কৃষি বিশেষজ্ঞের পরামর্শ নিন।",
        "language": "ভাষা", "crop": "গাছ", "upload": "এক বা একাধিক পাতার ছবি আপলোড করুন",
        "analyze": "ছবি বিশ্লেষণ করুন", "ready": "বিশ্লেষণের জন্য প্রস্তুত", "prediction": "অনুমান",
        "confidence": "আস্থার মাত্রা", "top": "প্রধান অনুমান", "download": "ফলাফল CSV ডাউনলোড করুন",
        "empty": "শুরু করতে অন্তত একটি ছবি বেছে নিন।", "missing": "মডেল ফাইল পাওয়া যায়নি",
        "missing_help": "প্রয়োজনীয় .keras ফাইলটি app.py-এর পাশে রাখুন।", "ready_model": "মডেল প্রস্তুত",
        "uncertain": "মডেলটি নিশ্চিত নয়। পাতাটি ফ্রেমে বড় রেখে আরও পরিষ্কার ছবি চেষ্টা করুন।",
    },
    "සිංහල": {
        "potato": "අර්තාපල්", "tomato": "තක්කාලි", "title": "LeafLens",
        "subtitle": "අර්තාපල් සහ තක්කාලි පත්‍ර රෝග පරීක්ෂාව", "why": "LeafLens භාවිතා කරන්නේ ඇයි?",
        "why_text": "LeafLens පත්‍ර ඡායාරූපයකින් වේගවත් පළමු පරීක්ෂාවක් ලබා දෙයි.", "how": "වඩා හොඳ ප්‍රතිඵලයක් සඳහා",
        "how_text": "පැහැදිලි සහ හොඳ ආලෝකයක ඡායාරූපයක් භාවිතා කරන්න. පත්‍රය රාමුව පුරා තබන්න. ප්‍රතිඵලය ඇස්තමේන්තුවක් පමණි.",
        "language": "භාෂාව", "crop": "ශාකය", "upload": "පත්‍ර ඡායාරූප එකක් හෝ කිහිපයක් එක් කරන්න",
        "analyze": "ඡායාරූප විශ්ලේෂණය කරන්න", "ready": "විශ්ලේෂණයට සූදානම්", "prediction": "අනාවැකිය",
        "confidence": "විශ්වාසය", "top": "ප්‍රධාන අනාවැකි", "download": "ප්‍රතිඵල CSV බාගන්න",
        "empty": "ආරම්භ කිරීමට ඡායාරූපයක් තෝරන්න.", "missing": "ආකෘති ගොනුව නොමැත",
        "missing_help": "අවශ්‍ය .keras ගොනුව app.py අසල තබන්න.", "ready_model": "ආකෘතිය සූදානම්",
        "uncertain": "ආකෘතියට විශ්වාසය අඩුයි. පැහැදිලි ඡායාරූපයක් උත්සාහ කරන්න.",
    },
}

st.set_page_config(page_title="LeafLens", page_icon="🌿", layout="wide")
st.markdown("""<style>
.stApp { background: #f5f7f2; }
.block-container { max-width: 1100px; padding-top: 2rem; }
section[data-testid="stMain"] { color: #173f35 !important; }
section[data-testid="stMain"] [data-testid="stMarkdownContainer"],
section[data-testid="stMain"] [data-testid="stMarkdownContainer"] p,
section[data-testid="stMain"] label { color: #173f35 !important; }
section[data-testid="stMain"] [data-testid="stExpander"] { background: #ffffff; border: 1px solid #dfe8df; border-radius: 12px; }
section[data-testid="stMain"] [data-testid="stExpander"] summary,
section[data-testid="stMain"] [data-testid="stExpander"] summary p,
section[data-testid="stMain"] [data-testid="stExpander"] [data-testid="stMarkdownContainer"] p { color: #173f35 !important; }
section[data-testid="stMain"] [data-testid="stFileUploaderDropzone"],
section[data-testid="stMain"] [data-testid="stFileUploaderDropzone"] * { color: #173f35 !important; }
.hero { padding: 1.5rem 1.75rem; background: #173f35; color: white; border-radius: 18px; margin-bottom: 1.25rem; }
.hero h1 { margin: 0; font-size: 2.5rem; }
.hero p { margin: .45rem 0 0; color: #d7eee3; }
section[data-testid="stMain"] .hero,
section[data-testid="stMain"] .hero h1 { color: #ffffff !important; }
section[data-testid="stMain"] .hero p { color: #d7eee3 !important; }
</style>""", unsafe_allow_html=True)

with st.sidebar:
    language = st.selectbox("Language / भाषा / භාෂාව", list(TEXT.keys()))
    t = TEXT[language]
    crop_key = st.radio(t["crop"], ["potato", "tomato"], format_func=lambda key: t[key])
    st.divider()
    st.caption("LeafLens | EfficientNetB2")

config = MODELS[crop_key]
model_path = APP_DIR / config["filename"]
class_names = config["classes"]
image_size = config["image_size"]
st.markdown(f'<div class="hero"><h1>{t["title"]}</h1><p>{t["subtitle"]}</p></div>', unsafe_allow_html=True)

with st.expander(t["why"], expanded=True):
    st.write(t["why_text"])
with st.expander(t["how"]):
    st.write(t["how_text"])


@st.cache_resource
def load_model(path_string):
    return tf.keras.models.load_model(path_string)


if not model_path.exists():
    st.error(f"{t['missing']}: {config['filename']}")
    st.info(t["missing_help"])
    st.stop()

try:
    model = load_model(str(model_path))
except Exception as error:
    st.error(f"Could not load the {t[crop_key]} model: {error}")
    st.stop()

st.success(f"{t['ready_model']}: {config['filename']}")
uploaded_files = st.file_uploader(t["upload"], type=["jpg", "jpeg", "png", "webp"], accept_multiple_files=True)
if not uploaded_files:
    st.info(t["empty"])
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
            probabilities_by_image.extend(model.predict(image_batch[start:start + 8], verbose=0))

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
                    st.write(f"**{class_names[index]}**: {probabilities[index]:.1%}")
                    st.progress(float(probabilities[index]))
                if confidence < 0.60:
                    st.warning(t["uncertain"])

    csv_buffer = StringIO()
    writer = csv.DictWriter(csv_buffer, fieldnames=results[0].keys())
    writer.writeheader()
    writer.writerows(results)
    st.download_button(t["download"], data=csv_buffer.getvalue(), file_name=f"{crop_key}_disease_predictions.csv", mime="text/csv", use_container_width=True)
