import streamlit as st
from transformers import AutoProcessor, MusicgenForConditionalGeneration
import soundfile as sf
import torch
import os
import base64

# Create output folder if it doesn't exist
os.makedirs("audio_output", exist_ok=True)

@st.cache_resource
def load_model():
    processor = AutoProcessor.from_pretrained("facebook/musicgen-small")
    model = MusicgenForConditionalGeneration.from_pretrained(
        "facebook/musicgen-small", torch_dtype=torch.float32
    )
    return processor, model

def generate_music(description, duration):
    processor, model = load_model()

    inputs = processor(text=[description], padding=True, return_tensors="pt")
    audio_values = model.generate(**inputs, max_new_tokens=duration * 50)

    return audio_values[0, 0]

def save_audio(audio_tensor):
    output_path = "audio_output/generated.wav"
    sf.write(output_path, audio_tensor.numpy(), 32000)
    return output_path

def get_binary_file_downloader_html(bin_file, file_label='File'):
    with open(bin_file, 'rb') as f:
        data = f.read()
    bin_str = base64.b64encode(data).decode()
    href = f'<a href="data:application/octet-stream;base64,{bin_str}" download="{os.path.basename(bin_file)}">Download {file_label}</a>'
    return href

st.title("🎵 Music Generation (Windows Compatible)")

def main():
    text_area = st.text_area("Enter your description")
    time_slider = st.slider("Select duration (seconds)", 2, 20, 8)

    if st.button("Generate"):
        st.write("Generating music...")
        audio_tensor = generate_music(text_area, time_slider)

        file_path = save_audio(audio_tensor)
        st.audio(file_path)

        st.markdown(get_binary_file_downloader_html(file_path, "Generated Audio"), unsafe_allow_html=True)

if __name__ == "__main__":
    main()
