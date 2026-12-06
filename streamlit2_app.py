"""VISION MATRIX - CNN image classifier (11 classes) + YOLO comparison.

Put this file, CNNsession16.keras (and optionally yolo11m.pt) in the same folder, then run:
    streamlit run streamlit2_app.py
"""
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
import plotly.graph_objects as go
import streamlit as st
from PIL import Image, ImageEnhance, ImageFilter

BASE = Path(__file__).parent
MODEL_CANDIDATES = [BASE / "CNNsession16.keras", BASE / "model" / "CNNsession16.keras"]
YOLO_WEIGHTS = BASE / "yolo11m.pt"  # downloaded automatically by ultralytics if missing
TEST_ACCURACY = 0.719               # model.evaluate on the held-out test split (final epoch)

# Alphabetical folder order, as in CNN_Training.ipynb (sorted(os.listdir(dataset))).
DEFAULT_CLASSES = ["206", "bird", "carpet", "cat", "cellphone", "dog",
                   "fish", "horse", "laptop", "perfume", "sheep"]

INK, MADDER, IVORY, SAND, INDIGO, YELLOW = "#111111", "#5C7057", "#D1EDD3", "#BFE3C2", "#89A482", "#F2F098"

st.set_page_config(page_title="Vision Matrix", page_icon="👁️", layout="wide")
st.markdown(f"""
<style>
.stApp {{ background:{IVORY}; }}
.stApp, .stApp p, .stApp label, .stApp span, .stApp li, .stApp h1, .stApp h2, .stApp h3,
[data-testid="stMarkdownContainer"] {{ color:{INK} !important; }}
[data-testid="stHeader"] {{ background:{IVORY}; }}
[data-testid="stSidebar"] {{ background:{SAND}; }}
.stButton > button {{ background:{MADDER}; color:{YELLOW} !important; border:0; border-radius:8px; font-weight:600; }}
.stButton > button:hover {{ background:{INK}; color:{YELLOW} !important; }}
.stButton > button p {{ color:{YELLOW} !important; }}
[data-testid="stFileUploader"] section {{ background:{SAND}; border:2px dashed {MADDER}; border-radius:10px; }}
[data-testid="stFileUploader"] section * {{ color:{INK} !important; }}
[data-testid="stFileUploader"] button {{ background:{INK}; }}
[data-testid="stFileUploader"] button * {{ color:{YELLOW} !important; }}
.stTabs [data-baseweb="tab"] p {{ font-size:1.05rem; font-weight:600; }}
.big {{ font-size:2.6rem; font-weight:800; line-height:1.1; color:{MADDER} !important; }}
</style>""", unsafe_allow_html=True)


# ------------------------------ models ------------------------------
@st.cache_resource(show_spinner="Loading CNN...")
def load_cnn():
    import tensorflow as tf
    for p in MODEL_CANDIDATES:
        if p.exists():
            return tf.keras.models.load_model(str(p), compile=False)
    return None


@st.cache_resource(show_spinner="Loading YOLO...")
def load_yolo():
    from ultralytics import YOLO
    return YOLO(str(YOLO_WEIGHTS) if YOLO_WEIGHTS.exists() else "yolo11m.pt")


cnn = load_cnn()
if cnn is None:
    st.error("CNNsession16.keras not found. Put it next to streamlit_app.py.")
    st.stop()
H, W = int(cnn.input_shape[1]), int(cnn.input_shape[2])


# ------------------------------ sidebar ------------------------------
with st.sidebar:
    st.header("Image edits")
    rotate = st.selectbox("Rotate", [0, 90, 180, 270])
    blur = st.slider("Blur", 0.0, 10.0, 0.0, 0.5)
    brightness = st.slider("Brightness", 0.2, 2.0, 1.0, 0.05)
    contrast = st.slider("Contrast", 0.2, 2.0, 1.0, 0.05)
    noise = st.slider("Noise", 0, 80, 0, 1)

    with st.expander("Model settings"):
        norm = st.radio("Pixel scaling", ["Divide by 255", "None (0-255)"],
                        help="Must match training. If predictions look random, flip this.")
        bgr = st.checkbox("BGR channel order (as in training)", value=True,
                          help="The notebook loads images with OpenCV (BGR). Keep this on.")
        names_text = st.text_area("Class order (one per line)", "\n".join(DEFAULT_CLASSES), height=220)
CLASSES = [c.strip() for c in names_text.splitlines() if c.strip()]


def edit(img, noise_std=None, seed=0):
    out = img.convert("RGB")
    if rotate:
        out = out.rotate(-rotate, expand=True)
    if blur > 0:
        out = out.filter(ImageFilter.GaussianBlur(blur))
    out = ImageEnhance.Brightness(out).enhance(brightness)
    out = ImageEnhance.Contrast(out).enhance(contrast)
    n = noise if noise_std is None else noise_std
    if n > 0:
        arr = np.asarray(out).astype(np.float32)
        arr += np.random.default_rng(seed).normal(0, n, arr.shape)
        out = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8))
    return out


def predict(images):
    arrs = []
    for i in images:
        a = np.asarray(i.convert("RGB"))
        if bgr:  # training images were read with cv2.imread (BGR)
            a = a[..., ::-1]
        arrs.append(cv2.resize(np.ascontiguousarray(a), (W, H)).astype(np.float32))
    batch = np.stack(arrs)
    if norm.startswith("Divide"):
        batch /= 255.0
    p = cnn.predict(batch, verbose=0)
    if p.shape[1] != len(CLASSES):
        st.error(f"Model has {p.shape[1]} outputs but you listed {len(CLASSES)} classes.")
        st.stop()
    return p


def prob_chart(scores):
    order = np.argsort(scores)
    colors = [MADDER if i == order[-1] else INDIGO for i in order]
    fig = go.Figure(go.Bar(x=scores[order] * 100, y=[CLASSES[i] for i in order], orientation="h",
                           marker_color=colors, text=[f"{scores[i]*100:.1f}%" for i in order],
                           textposition="outside"))
    fig.update_layout(height=400, margin=dict(l=0, r=30, t=10, b=0), xaxis=dict(range=[0, 110], title="%"),
                      paper_bgcolor=IVORY, plot_bgcolor=IVORY, font=dict(color=INK, size=15))
    return fig


# ------------------------------ page ------------------------------
st.title("Vision Matrix")
st.caption("A CNN I trained to recognize 11 classes, from a Peugeot 206 to a Persian carpet.")

up = st.file_uploader("Upload an image", type=["png", "jpg", "jpeg", "webp"])
if up is None:
    st.info("Upload a photo to begin. Edits in the sidebar apply to every tab.")
    st.stop()
original = Image.open(up).convert("RGB")
edited = edit(original)

tab1, tab2, tab3, tab4 = st.tabs(["Classify", "Fool the AI", "CNN vs YOLO", "About"])

with tab1:
    a, b = st.columns([1, 1.3], gap="large")
    scores = predict([edited])[0]
    top = int(scores.argmax())
    with a:
        st.image(edited, caption="What the CNN sees", use_container_width=True)
    with b:
        st.markdown(f'<div class="big">{CLASSES[top]}</div>', unsafe_allow_html=True)
        st.metric("Confidence", f"{scores[top]*100:.1f}%")
        st.plotly_chart(prob_chart(scores), use_container_width=True, config={"displayModeBar": False})

with tab2:
    st.subheader("How much noise before the AI gets it wrong?")
    st.write("The same photo, with more and more noise. Watch the confidence collapse.")
    if st.button("Run noise test"):
        levels = [0, 10, 20, 30, 40, 50, 60, 80]
        probs = predict([edit(original, noise_std=n) for n in levels])
        true_idx = int(predict([edit(original, noise_std=0)])[0].argmax())
        rows = []
        cols = st.columns(len(levels))
        for c, n, p in zip(cols, levels, probs):
            with c:
                st.image(edit(original, noise_std=n), use_container_width=True)
                st.markdown(f"**{CLASSES[int(p.argmax())]}**  \n{p.max()*100:.0f}%")
            rows.append(p[true_idx] * 100)
        fig = go.Figure(go.Scatter(x=levels, y=rows, mode="lines+markers", line=dict(color=MADDER, width=4)))
        fig.update_layout(height=340, xaxis_title="Noise level", yaxis_title=f"Confidence in '{CLASSES[true_idx]}' (%)",
                          paper_bgcolor=IVORY, plot_bgcolor=IVORY, font=dict(color=INK, size=15))
        st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})

with tab3:
    st.subheader("Same image, two different AIs")
    st.write("YOLO is pretrained on 80 everyday object types. My CNN is trained on my own 11 classes.")
    if st.button("Run both"):
        try:
            res = load_yolo().predict(np.ascontiguousarray(np.asarray(edited)[..., ::-1]), verbose=False)[0]
            plotted = Image.fromarray(res.plot()[..., ::-1])
            found = Counter(res.names[int(c)] for c in res.boxes.cls)
        except Exception as e:
            st.error(f"YOLO failed: {e}")
            plotted, found = None, {}
        p = predict([edited])[0]
        l, r = st.columns(2, gap="large")
        with l:
            st.markdown("#### My CNN")
            st.markdown(f'<div class="big">{CLASSES[int(p.argmax())]}</div>', unsafe_allow_html=True)
            st.metric("Confidence", f"{p.max()*100:.1f}%")
            st.image(edited, use_container_width=True)
        with r:
            st.markdown("#### YOLO")
            if plotted is not None:
                st.markdown(f'<div class="big">{", ".join(found) or "nothing"}</div>', unsafe_allow_html=True)
                st.metric("Objects found", sum(found.values()))
                st.image(plotted, use_container_width=True)
    st.caption("CNN classifies the whole image. YOLO finds and locates objects. Their scores are not comparable.")

with tab4:
    st.subheader("About")
    st.metric("Test accuracy", f"{TEST_ACCURACY*100:.1f}%")
    st.write("5 convolution layers, batch norm and dropout, trained on 11,957 images from 11 classes at "
             f"{W}x{H} pixels. Built with Python, TensorFlow/Keras, Ultralytics YOLO and Streamlit.")
    st.markdown("[HELIA TEHRANI LinkedIn](https://www.linkedin.com/in/helia-tehrani-3654b531b) · "
                "[HELIA TEHRANI GitHub](https://github.com/heliatehrani)")
    st.markdown("**Professor & Institute**")
    st.markdown(
        '[VAHID GHORBANI LinkedIn](https://www.linkedin.com/in/vahidghorbani/)  ·  '
        '[Sematec ](https://www.linkedin.com/company/sematec/)',
    )
