# LeafLens: Crop Disease Screening

LeafLens is a Streamlit app for screening potato, tomato, and sugarcane leaf images with trained image-classification models.

## Required model files

Place all three model files beside `app.py`:

```text
potato_disease_efficientnetb2.keras
tomato_disease_efficientnetb2.keras
resnet50_sugarcane_leaf_model.keras
```

The sugarcane model accepts 224 × 224 RGB images and predicts these classes in order: Healthy, Mosaic, RedRot, Rust, Yellow.

## Run locally

Python 3.11 is recommended for TensorFlow:

```powershell
py -3.11 -m venv .venv
.venv\\Scripts\\Activate.ps1
python -m pip install -r requirements.txt
streamlit run app.py
```

## Use the app

1. On the first screen, choose English, Hindi, or Bengali.
2. Select Potato, Tomato, or Sugarcane.
3. Upload one or more clear leaf images.
4. Click Analyze leaf.
5. Review the prediction, confidence, and top alternatives.
6. Download the CSV summary when analyzing multiple images.

The interface includes a farmer welcome, a text-over-image hero, use-case cards,
three simple instruction steps, and potato, tomato, and sugarcane image examples.

## Better results

Use a sharp, well-lit image with one leaf filling most of the frame. Avoid blur, strong shadows, cluttered backgrounds, and images where the symptoms are too small to see. The prediction is an AI estimate, not a definitive agricultural diagnosis; confirm important cases with an agriculture professional.
