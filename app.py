import streamlit as st
import torch
import numpy as np
from transformers import AutoProcessor, MusicgenForConditionalGeneration

# ---------- PAGE CONFIG ----------
st.set_page_config(
    page_title="AI Music Generator",
    page_icon="🎵",
    layout="centered"
)

# ---------- HEADER ----------
st.title("🎵 AI Music Generator")
st.caption("Create short instrumental music from text prompts")

# ---------- LOAD MODEL ----------
@st.cache_resource
def load_model():
    processor = AutoProcessor.from_pretrained("facebook/musicgen-small")
    model = MusicgenForConditionalGeneration.from_pretrained(
        "facebook/musicgen-small"
    )
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model.to(device)
    return processor, model, device

processor, model, device = load_model()

# ---------- UI ----------
prompt = st.text_input(
    "Describe the vibe you want 🎧",
    placeholder="Calm instrumental music for studying"
)

preset = st.selectbox(
    "Quick presets",
    [
        "Custom",
        "Study / Focus",
        "Relax / Chill",
        "Cinematic",
        "Upbeat / Vlog"
    ]
)

preset_map = {
    "Study / Focus": "Calm instrumental music for studying",
    "Relax / Chill": "Relaxing ambient instrumental music",
    "Cinematic": "Epic cinematic instrumental background music",
    "Upbeat / Vlog": "Upbeat instrumental music for a vlog"
}

if preset != "Custom":
    prompt = preset_map[preset]

# ---------- GENERATE ----------
if st.button("✨ Create Music"):
    if not prompt.strip():
        st.warning("Please enter a music description")
    else:
        with st.spinner("🎶 Generating music... please wait"):
            inputs = processor(
                text=[prompt],
                padding=True,
                return_tensors="pt"
            )
            inputs = {k: v.to(device) for k, v in inputs.items()}

            audio_values = model.generate(
                **inputs,
                max_new_tokens=512
            )

            sampling_rate = model.config.audio_encoder.sampling_rate
            audio = audio_values[0].cpu().numpy()

        st.success("Music ready!")
        st.audio(audio, sample_rate=sampling_rate)
