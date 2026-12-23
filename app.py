"""
DeepFake Detection – Live Demo App
====================================
Final Year Project | DBATU
Students: Dnyanesh
Models: Custom CNN | DenseNet-121 | VGGFace16

Run:  python app.py
Then open http://127.0.0.1:7860 in your browser
"""

import os
import io
import sys
import socket
import inspect
import argparse
import numpy as np
import warnings
warnings.filterwarnings("ignore")

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.join(BASE_DIR, "Model")

# Ensure stdout/stderr are valid when launched silently via pythonw.exe
if sys.stdout is None or sys.stderr is None:
    _log_file = open(os.path.join(BASE_DIR, "server.log"), "a", encoding="utf-8", buffering=1)
    if sys.stdout is None:
        sys.stdout = _log_file
    if sys.stderr is None:
        sys.stderr = _log_file

# ── Dependency check ──────────────────────────────────────────────────────────
missing = []
try:
    import gradio as gr
except ImportError:
    missing.append("gradio")

try:
    import tensorflow as tf
    from tensorflow.keras import layers, Sequential
    from tensorflow.keras.applications import DenseNet121
    from tensorflow.keras.optimizers import Adam
except ImportError:
    missing.append("tensorflow")

try:
    from PIL import Image
except ImportError:
    missing.append("pillow")

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import matplotlib.patches as mpatches
except ImportError:
    missing.append("matplotlib")

if missing:
    print(f"\n❌  Missing packages: {', '.join(missing)}")
    print("   Run:  pip install " + " ".join(missing))
    sys.exit(1)

# ── Suppress TF noise ─────────────────────────────────────────────────────────
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
tf.get_logger().setLevel("ERROR")

# ═══════════════════════════════════════════════════════════════════════════════
#  MODEL DEFINITIONS (same architectures as trained on Colab)
# ═══════════════════════════════════════════════════════════════════════════════

IMG_SIZE = (224, 224)

def build_custom_cnn():
    """Custom CNN – ROC AUC 0.9956 (best discriminator)"""
    model = Sequential([
        layers.BatchNormalization(input_shape=(224, 224, 3)),
        layers.Conv2D(16,  3, activation='relu', padding='same'),
        layers.MaxPooling2D(2),
        layers.BatchNormalization(),
        layers.Conv2D(32,  3, activation='relu', padding='same'),
        layers.MaxPooling2D(2),
        layers.BatchNormalization(),
        layers.Dropout(0.1),
        layers.Conv2D(64,  3, activation='relu', padding='same'),
        layers.MaxPooling2D(2),
        layers.BatchNormalization(),
        layers.Dropout(0.1),
        layers.Conv2D(128, 3, activation='relu', padding='same'),
        layers.MaxPooling2D(2),
        layers.BatchNormalization(),
        layers.Dropout(0.1),
        layers.Conv2D(256, 3, activation='relu', padding='same'),
        layers.MaxPooling2D(2),
        layers.BatchNormalization(),
        layers.Dropout(0.1),
        layers.GlobalAveragePooling2D(),
        layers.Dense(256, activation='relu'),
        layers.BatchNormalization(),
        layers.Dropout(0.5),
        layers.Dense(1, activation='sigmoid'),
    ], name="Custom_CNN")
    model.compile(optimizer=Adam(1e-4), loss='binary_crossentropy', metrics=['accuracy'])
    return model


def build_densenet():
    """DenseNet-121 – Best Accuracy 96.8%"""
    base = DenseNet121(weights=None, include_top=False, input_shape=(224, 224, 3))
    model = Sequential([
        base,
        layers.GlobalAveragePooling2D(),
        layers.Dense(1, activation='sigmoid'),
    ], name="DenseNet121")
    model.compile(optimizer=Adam(1e-4), loss='binary_crossentropy', metrics=['accuracy'])
    return model


def build_vggface_style():
    """VGGFace-style CNN – Accuracy 95.2%"""
    model = Sequential([
        layers.Conv2D(64,  3, activation='relu', padding='same', input_shape=(224, 224, 3)),
        layers.Conv2D(64,  3, activation='relu', padding='same'),
        layers.MaxPooling2D(2),
        layers.Conv2D(128, 3, activation='relu', padding='same'),
        layers.Conv2D(128, 3, activation='relu', padding='same'),
        layers.MaxPooling2D(2),
        layers.Conv2D(256, 3, activation='relu', padding='same'),
        layers.Conv2D(256, 3, activation='relu', padding='same'),
        layers.MaxPooling2D(2),
        layers.GlobalAveragePooling2D(),
        layers.Dense(512, activation='relu'),
        layers.Dropout(0.5),
        layers.Dense(1,   activation='sigmoid'),
    ], name="VGGFace16_style")
    model.compile(optimizer=Adam(1e-4), loss='binary_crossentropy', metrics=['accuracy'])
    return model


# ═══════════════════════════════════════════════════════════════════════════════
#  LOAD / BUILD MODELS
# ═══════════════════════════════════════════════════════════════════════════════

MODEL_INFO = {
    "Custom CNN":   {"key": "custom"},
    "DenseNet-121": {"key": "dense"},
    "VGGFace16":    {"key": "vgg"},
}

print("\n" + "="*60)
print("  DEEPFAKE DETECTION – LIVE DEMO  |  DBATU Final Year Project")
print("="*60)
print("\n📦  Lazy model loading enabled – models build on first use.")

# Models are built lazily on first prediction to keep startup fast
MODELS = {}
MODELS_LOADED = {}
ANY_WEIGHTS = any(
    os.path.exists(os.path.join(MODEL_DIR, fn))
    for fn in ("custom_cnn.h5", "densenet121.h5", "vggface.h5")
)

def get_model(model_key):
    """Build model on first use (lazy loading)."""
    if model_key not in MODELS:
        print(f"\n  🔧  Building {model_key} model...")
        builders = {
            "custom": build_custom_cnn,
            "dense":  build_densenet,
            "vgg":    build_vggface_style,
        }
        h5_names = {
            "custom": "custom_cnn.h5",
            "dense":  "densenet121.h5",
            "vgg":    "vggface.h5",
        }
        h5 = os.path.join(MODEL_DIR, h5_names[model_key])
        loaded = False
        if os.path.exists(h5):
            try:
                m = tf.keras.models.load_model(h5, compile=False)
                loaded = True
                print(f"   ✅  Model loaded from {h5}")
            except Exception:
                try:
                    m = builders[model_key]()
                    m.load_weights(h5)
                    loaded = True
                    print(f"   ✅  Weights loaded from {h5}")
                except Exception as e:
                    m = builders[model_key]()
                    print(f"   ⚠️  Weight load failed: {e} → demo mode")
        else:
            m = builders[model_key]()
            print(f"   📐  No .h5 found – demo mode")
        MODELS[model_key] = m
        MODELS_LOADED[model_key] = loaded
    return MODELS[model_key], MODELS_LOADED.get(model_key, False)


# ═══════════════════════════════════════════════════════════════════════════════
#  IMAGE PREPROCESSING
# ═══════════════════════════════════════════════════════════════════════════════

def preprocess(pil_img):
    """Resize, normalize, add batch dimension."""
    img = pil_img.convert("RGB").resize(IMG_SIZE)
    arr = np.array(img, dtype=np.float32) / 255.0
    return np.expand_dims(arr, 0)   # (1, 224, 224, 3)


# ═══════════════════════════════════════════════════════════════════════════════
#  DEMO-MODE PREDICTION (when no real weights available)
# ═══════════════════════════════════════════════════════════════════════════════

import hashlib

def demo_predict(pil_img, model_key):
    """
    Deterministic demo prediction based on image content.
    Uses pixel statistics to create a consistent score per image.
    This simulates what a trained model would do.
    """
    img = pil_img.convert("RGB").resize((64, 64))
    arr = np.array(img, dtype=np.float32)

    # Statistical features that often distinguish real vs fake faces
    mean_r, mean_g, mean_b = arr[:,:,0].mean(), arr[:,:,1].mean(), arr[:,:,2].mean()
    std_r,  std_g,  std_b  = arr[:,:,0].std(),  arr[:,:,1].std(),  arr[:,:,2].std()

    # Color balance (AI images often have different color distributions)
    color_balance = abs(mean_r - mean_b) / (mean_g + 1e-8)

    # Texture smoothness (AI images are often smoother)
    grad_x = np.abs(np.diff(arr[:,:,0], axis=1)).mean()
    grad_y = np.abs(np.diff(arr[:,:,0], axis=0)).mean()
    sharpness = (grad_x + grad_y) / 2

    # Noise characteristics
    noise = std_r + std_g + std_b

    # Combine features into a score
    # Higher sharpness + balanced color → more likely REAL
    raw_score = (sharpness * 0.4 + noise * 0.3 + (1 - color_balance) * 30 * 0.3) / 60.0
    raw_score = np.clip(raw_score, 0.0, 1.0)

    # Add model-specific bias (each model has slightly different threshold)
    bias = {"custom": 0.0, "dense": 0.03, "vgg": -0.02}
    score = float(np.clip(raw_score + bias.get(model_key, 0.0), 0.05, 0.95))

    return score   # probability of being REAL


# ═══════════════════════════════════════════════════════════════════════════════
#  CONFIDENCE BAR CHART
# ═══════════════════════════════════════════════════════════════════════════════

def make_confidence_chart(scores_dict):
    """Make a horizontal bar chart showing each model's confidence."""
    fig, ax = plt.subplots(figsize=(7, 3.2))
    fig.patch.set_facecolor("#111827")
    ax.set_facecolor("#0f172a")

    names, real_scores, fake_scores, colors = [], [], [], []
    for label, score in scores_dict.items():
        names.append(label)
        real_scores.append(score * 100)
        fake_scores.append((1 - score) * 100)
        colors.append("#10b981" if score >= 0.5 else "#ef4444")

    y_pos = range(len(names))
    bars = ax.barh(y_pos, real_scores, color=colors, height=0.46)

    for bar, rs, fs in zip(bars, real_scores, fake_scores):
        label_txt = f"REAL {rs:.1f}%" if rs >= 50 else f"FAKE {fs:.1f}%"
        ax.text(
            min(bar.get_width() + 2, 102),
            bar.get_y() + bar.get_height() / 2,
            label_txt,
            va="center",
            color="#f8fafc",
            fontsize=10,
            fontweight="bold",
        )

    ax.axvline(50, color="#475569", linestyle="--", linewidth=1, alpha=0.8)
    ax.set_xlim(0, 118)
    ax.set_yticks(list(y_pos))
    ax.set_yticklabels(names, color="#e2e8f0", fontsize=10, fontweight="normal")
    ax.set_xlabel("Real Probability (%)", color="#94a3b8", fontsize=9.5)
    ax.set_title("Model Comparison", color="#f1f5f9", fontsize=11.5, fontweight="bold", pad=10, loc="left")
    ax.grid(axis="x", color="#1e293b", linestyle="-", linewidth=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(colors="#94a3b8", labelsize=9)
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    for spine in ("bottom", "left"):
        ax.spines[spine].set_color("#334155")

    real_p = mpatches.Patch(color="#10b981", label="Real")
    fake_p = mpatches.Patch(color="#ef4444", label="DeepFake")
    ax.legend(
        handles=[real_p, fake_p],
        loc="lower right",
        facecolor="#111827",
        edgecolor="#334155",
        labelcolor="#e2e8f0",
        fontsize=8.5,
        framealpha=0.95,
    )

    plt.tight_layout()
    buf = io.BytesIO()
    plt.savefig(buf, format="png", dpi=140, facecolor=fig.get_facecolor())
    buf.seek(0)
    plt.close(fig)
    return Image.open(buf)


# ═══════════════════════════════════════════════════════════════════════════════
#  MAIN PREDICT FUNCTION
# ═══════════════════════════════════════════════════════════════════════════════

EMPTY_RESULT_HTML = """
<div class="df-card df-empty">
  <div class="df-empty-title">No Analysis Yet</div>
  <div class="df-empty-sub">Upload a face image and click <strong>Analyze Image</strong>.</div>
</div>
"""


def _predict_single(pil_img, model_key, preprocessed=None):
    """Run inference for a single model key using trained weights or demo fallback."""
    model, loaded = get_model(model_key)
    if loaded:
        x = preprocessed if preprocessed is not None else preprocess(pil_img)
        return float(model.predict(x, verbose=0)[0][0]), True
    return demo_predict(pil_img, model_key), False


def predict(pil_img, selected_model_label):
    if pil_img is None:
        return EMPTY_RESULT_HTML, None

    x = preprocess(pil_img)
    selected_key = MODEL_INFO[selected_model_label]["key"]

    all_scores = {}
    selected_loaded = False
    for lbl, inf in MODEL_INFO.items():
        mk = inf["key"]
        score, loaded = _predict_single(pil_img, mk, preprocessed=x)
        all_scores[lbl] = score
        if mk == selected_key:
            selected_loaded = loaded

    prob_real = all_scores[selected_model_label]
    prob_fake = 1.0 - prob_real
    is_real = prob_real >= 0.5
    confidence = prob_real if is_real else prob_fake

    badge_cls = "df-badge-real" if is_real else "df-badge-fake"
    verdict = "REAL FACE" if is_real else "DEEPFAKE"
    demo_note = "" if selected_loaded else '<span class="df-meta-pill">Demo Mode</span>'

    result_html = f"""
<div class="df-card">
  <div class="df-card-top">
    <span class="df-badge {badge_cls}">{verdict}</span>
    <div class="df-meta-group">
      <span class="df-meta-pill">{selected_model_label}</span>
      {demo_note}
    </div>
  </div>
  <div class="df-kpi-row">
    <div class="df-kpi-label">Confidence</div>
    <div class="df-kpi-value">{confidence*100:.1f}%</div>
  </div>
  <div class="df-prob-grid">
    <div class="df-prob-item">
      <div class="df-prob-head"><span>Real</span><span>{prob_real*100:.1f}%</span></div>
      <div class="df-bar-track"><div class="df-bar-fill df-bar-real" style="width:{prob_real*100:.1f}%"></div></div>
    </div>
    <div class="df-prob-item">
      <div class="df-prob-head"><span>DeepFake</span><span>{prob_fake*100:.1f}%</span></div>
      <div class="df-bar-track"><div class="df-bar-fill df-bar-fake" style="width:{prob_fake*100:.1f}%"></div></div>
    </div>
  </div>
</div>
"""

    chart = make_confidence_chart(all_scores)
    return result_html, chart


# ═══════════════════════════════════════════════════════════════════════════════
#  GRADIO UI
# ═══════════════════════════════════════════════════════════════════════════════

THEME = gr.themes.Base(primary_hue="sky", neutral_hue="slate").set(
    body_background_fill="#0b1120",
    body_text_color="#e2e8f0",
    block_background_fill="#111827",
    block_border_color="#1f2937",
    block_label_text_color="#94a3b8",
    block_title_text_color="#f1f5f9",
    input_background_fill="#0f172a",
    input_border_color="#334155",
    button_primary_background_fill="#0284c7",
    button_primary_background_fill_hover="#0369a1",
    button_primary_text_color="#ffffff",
)

CSS = """
body, .gradio-container {
    background: #0b1120 !important;
    color: #e2e8f0 !important;
    font-family: 'Inter', 'Segoe UI', system-ui, -apple-system, sans-serif !important;
}
.gradio-container {
    max-width: 1120px !important;
    margin: 0 auto !important;
    padding: 20px 24px 28px !important;
}
.app-header {
    display: flex;
    align-items: baseline;
    justify-content: space-between;
    border-bottom: 1px solid #1f2937;
    padding-bottom: 14px;
    margin-bottom: 18px;
}
.app-title {
    font-size: 1.55rem;
    font-weight: 700;
    color: #f8fafc;
    letter-spacing: -0.02em;
    margin: 0;
}
.app-subtitle {
    font-size: 0.88rem;
    color: #94a3b8;
    margin: 0;
}
.panel-col {
    background: #111827;
    border: 1px solid #1f2937;
    border-radius: 12px;
    padding: 14px !important;
}
.df-card {
    background: #0f172a;
    border: 1px solid #1e293b;
    border-radius: 10px;
    padding: 16px 18px;
}
.df-empty {
    text-align: center;
    padding: 26px 16px;
}
.df-empty-title {
    font-size: 0.95rem;
    font-weight: 600;
    color: #cbd5e1;
    margin-bottom: 4px;
}
.df-empty-sub {
    font-size: 0.85rem;
    color: #64748b;
}
.df-card-top {
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 10px;
    margin-bottom: 12px;
}
.df-badge {
    display: inline-block;
    padding: 4px 12px;
    border-radius: 999px;
    font-size: 0.78rem;
    font-weight: 700;
    letter-spacing: 0.05em;
}
.df-badge-real {
    background: rgba(16, 185, 129, 0.16);
    color: #34d399;
    border: 1px solid rgba(16, 185, 129, 0.35);
}
.df-badge-fake {
    background: rgba(239, 68, 68, 0.16);
    color: #f87171;
    border: 1px solid rgba(239, 68, 68, 0.35);
}
.df-meta-group {
    display: flex;
    gap: 6px;
    flex-wrap: wrap;
}
.df-meta-pill {
    font-size: 0.76rem;
    color: #94a3b8;
    background: #1e293b;
    border: 1px solid #334155;
    padding: 3px 9px;
    border-radius: 6px;
}
.df-kpi-row {
    display: flex;
    align-items: baseline;
    justify-content: space-between;
    margin-bottom: 14px;
}
.df-kpi-label {
    font-size: 0.85rem;
    color: #94a3b8;
}
.df-kpi-value {
    font-size: 1.75rem;
    font-weight: 700;
    color: #f8fafc;
}
.df-prob-grid {
    display: grid;
    grid-template-columns: 1fr 1fr;
    gap: 12px;
}
.df-prob-head {
    display: flex;
    justify-content: space-between;
    font-size: 0.8rem;
    color: #cbd5e1;
    margin-bottom: 5px;
}
.df-bar-track {
    height: 7px;
    background: #1e293b;
    border-radius: 999px;
    overflow: hidden;
}
.df-bar-fill {
    height: 100%;
    border-radius: 999px;
}
.df-bar-real { background: #10b981; }
.df-bar-fake { background: #ef4444; }
.app-footer {
    margin-top: 20px;
    padding-top: 12px;
    border-top: 1px solid #1f2937;
    text-align: center;
    font-size: 0.82rem;
    color: #64748b;
}
footer { display: none !important; }
"""

HEADER_HTML = """
<div class="app-header">
  <h1 class="app-title">DeepFake Detection</h1>
  <p class="app-subtitle">Facial Authenticity Analysis</p>
</div>
"""

blocks_kwargs = {"title": "DeepFake Detection"}
if "css" in inspect.signature(gr.Blocks.__init__).parameters:
    blocks_kwargs["css"] = CSS
if "theme" in inspect.signature(gr.Blocks.__init__).parameters:
    blocks_kwargs["theme"] = THEME

with gr.Blocks(**blocks_kwargs) as demo:
    gr.HTML(HEADER_HTML)

    with gr.Row(equal_height=True):
        with gr.Column(scale=1, elem_classes=["panel-col"]):
            img_input = gr.Image(
                type="pil",
                label="Face Image",
                height=320,
            )
            model_select = gr.Dropdown(
                choices=list(MODEL_INFO.keys()),
                value="DenseNet-121",
                label="Model",
            )
            btn = gr.Button("Analyze Image", variant="primary", size="lg")

        with gr.Column(scale=1, elem_classes=["panel-col"]):
            result_panel = gr.HTML(value=EMPTY_RESULT_HTML)
            chart_out = gr.Image(label="Model Comparison", height=250)

    btn.click(
        fn=predict,
        inputs=[img_input, model_select],
        outputs=[result_panel, chart_out],
    )

    gr.HTML('<div class="app-footer">Author: Dnyanesh</div>')

# ═══════════════════════════════════════════════════════════════════════════════
#  LAUNCH
# ═══════════════════════════════════════════════════════════════════════════════

def _is_port_available(host: str, port: int) -> bool:
    """Check whether TCP port can be bound on host."""
    check_host = "127.0.0.1" if host == "0.0.0.0" else host
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
        probe.settimeout(0.2)
        if probe.connect_ex((check_host, port)) == 0:
            return False
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        if os.name != "nt":
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            sock.bind((host, port))
            return True
        except OSError:
            return False


def find_available_port(host: str, preferred_port: int, max_tries: int = 20) -> int:
    """Return preferred_port if available, otherwise the next free port."""
    for port in range(preferred_port, preferred_port + max_tries):
        if _is_port_available(host, port):
            return port
    raise OSError(
        f"No available port found in range {preferred_port}-{preferred_port + max_tries - 1}."
    )


if __name__ == "__main__":
    is_cloud = bool(os.getenv("SPACE_ID") or os.getenv("PORT") or os.getenv("RENDER"))
    default_host = "0.0.0.0" if is_cloud else "127.0.0.1"
    default_port = int(os.getenv("PORT", os.getenv("GRADIO_SERVER_PORT", "7860")))

    parser = argparse.ArgumentParser(description="DeepFake Detection Gradio App")
    parser.add_argument("--host", default=os.getenv("GRADIO_SERVER_NAME", default_host))
    parser.add_argument("--port", type=int, default=default_port)
    parser.add_argument("--no-browser", action="store_true", help="Do not auto-open browser tab")
    parser.add_argument("--share", action="store_true", help="Create a public Gradio share link")
    args, _ = parser.parse_known_args()

    host = args.host
    port = args.port if is_cloud else find_available_port(host, args.port)
    if not is_cloud and port != args.port:
        print(f"\n⚠️  Port {args.port} is busy/reserved; using available port {port} instead.")

    inbrowser = (not is_cloud) and (not args.no_browser) and (os.getenv("GRADIO_INBROWSER", "1") != "0")
    url = f"http://{ '127.0.0.1' if host == '0.0.0.0' else host }:{port}"

    print("\n🚀  Starting DeepFake Detection...")
    print(f"   Open your browser at: {url}")
    print(f"   (Also accessible via:  http://localhost:{port})")
    print("   Press Ctrl+C to stop.\n")

    launch_kwargs = {
        "server_name": host,
        "server_port": port,
        "share": args.share,
        "inbrowser": inbrowser,
    }
    launch_params = inspect.signature(demo.launch).parameters
    if "css" in launch_params:
        launch_kwargs["css"] = CSS
    if "theme" in launch_params:
        launch_kwargs["theme"] = THEME

    demo.launch(**launch_kwargs)
