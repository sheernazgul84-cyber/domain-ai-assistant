import os
import streamlit as st
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM

st.set_page_config(page_title="Domain AI Assistant", page_icon="🤖", layout="centered")

st.title("🤖 Domain AI Assistant")
st.caption("A text-generation assistant powered by a fine-tuned decoder-only GPT-2 model.")

DEFAULT_MODEL_ID = os.getenv("HF_MODEL_ID", "sheernaz/domain-ai-assistant-gpt2")

@st.cache_resource(show_spinner="Loading the fine-tuned model...")
def load_model(model_id: str):
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    model = AutoModelForCausalLM.from_pretrained(model_id)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    model.config.pad_token_id = tokenizer.pad_token_id
    model.eval()
    return tokenizer, model

with st.sidebar:
    st.header("Model settings")
    model_id = st.text_input(
        "Hugging Face model repository",
        value=DEFAULT_MODEL_ID,
        help="Format: username/repository-name. The repository must be public or authenticated."
    )
    max_new_tokens = st.slider("Maximum response tokens", 32, 200, 100, 8)
    temperature = st.slider("Temperature", 0.1, 1.5, 0.7, 0.1)
    top_p = st.slider("Top-p", 0.1, 1.0, 0.9, 0.05)
    st.caption("Lower temperature generally makes generation less random.")

if not model_id or "sheernaz" in model_id:
    st.warning("Enter your actual Hugging Face model ID in the sidebar or set the HF_MODEL_ID environment variable.")
    st.stop()

try:
    tokenizer, model = load_model(model_id)
except Exception as exc:
    st.error("The model could not be loaded. Check the repository ID, internet connection, and repository access.")
    st.exception(exc)
    st.stop()

if "messages" not in st.session_state:
    st.session_state.messages = []

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

user_prompt = st.chat_input("Ask your question...")
if user_prompt:
    st.session_state.messages.append({"role": "user", "content": user_prompt})
    with st.chat_message("user"):
        st.markdown(user_prompt)

    formatted_prompt = (
        "### Instruction:\n"
        + user_prompt.strip()
        + "\n\n### Response:\n"
    )

    with st.chat_message("assistant"):
        with st.spinner("Generating response..."):
            try:
                device = next(model.parameters()).device
                inputs = tokenizer(
                    formatted_prompt,
                    return_tensors="pt",
                    truncation=True,
                    max_length=min(getattr(model.config, "n_positions", 1024) - max_new_tokens, 900),
                ).to(device)

                with torch.no_grad():
                    output_ids = model.generate(
                        **inputs,
                        max_new_tokens=max_new_tokens,
                        do_sample=(temperature > 0),
                        temperature=max(temperature, 1e-5),
                        top_p=top_p,
                        repetition_penalty=1.1,
                        pad_token_id=tokenizer.eos_token_id,
                        eos_token_id=tokenizer.eos_token_id,
                    )

                generated = tokenizer.decode(output_ids[0], skip_special_tokens=True)
                answer = generated[len(formatted_prompt):].strip()
                if not answer:
                    answer = "I couldn't generate a response. Please try rephrasing your question."
                st.markdown(answer)
                st.session_state.messages.append({"role": "assistant", "content": answer})
            except Exception as exc:
                st.error(f"Text generation failed: {exc}")

if st.sidebar.button("Clear conversation"):
    st.session_state.messages = []
    st.rerun()

st.divider()
st.caption("Note: This is an educational demonstration. Model outputs may be inaccurate or incomplete.")
