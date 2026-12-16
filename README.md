# Domain AI Assistant

A simple Streamlit web application that generates responses using a fine-tuned GPT-2 decoder-only Transformer hosted on Hugging Face.

## Project purpose

This project demonstrates an end-to-end text-generation application:
- A pretrained GPT-2 causal language model is fine-tuned on instruction-response examples.
- The trained model and tokenizer are published to Hugging Face.
- This Streamlit application loads the published model and generates responses to user prompts.

> **Important:** Replace the example Hugging Face model ID with your own public repository ID. This example app is a general instruction-response demonstration. The quality and domain suitability of answers depend on the dataset and fine-tuning results.

## Repository contents

```text
.
├── app.py
├── requirements.txt
├── README.md
└── .gitignore
```

## Requirements

- Python 3.10 or 3.11 recommended
- Internet connection to download the model from Hugging Face
- A Hugging Face model repository containing the fine-tuned model weights, configuration, and tokenizer files

## Run locally

### 1. Clone the GitHub repository

```bash
git clone https://github.com/YOUR_GITHUB_USERNAME/domain-ai-assistant.git
cd domain-ai-assistant
```

### 2. Create and activate a virtual environment (recommended)

Windows:

```bash
python -m venv .venv
.venv\Scripts\activate
```

macOS/Linux:

```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Set your Hugging Face model repository ID

The model ID must use this format:

```text
YOUR_HUGGING_FACE_USERNAME/domain-ai-assistant-gpt2
```

Windows PowerShell:

```powershell
$env:HF_MODEL_ID="YOUR_HUGGING_FACE_USERNAME/domain-ai-assistant-gpt2"
```

macOS/Linux:

```bash
export HF_MODEL_ID="YOUR_HUGGING_FACE_USERNAME/domain-ai-assistant-gpt2"
```

Alternatively, enter the model ID in the application's sidebar.

### 5. Start the application

```bash
streamlit run app.py
```

Streamlit will show a local URL, usually `http://localhost:8501`. Open it in your browser.

## How to use

1. Start the application.
2. Enter your Hugging Face model ID in the sidebar if it is not already configured.
3. Type a question in the chat box.
4. Wait for the model to generate a response.
5. Adjust maximum response tokens, temperature, and top-p in the sidebar if needed.

## Model and data

- Base architecture: GPT-2 (decoder-only Transformer)
- Model loading: Hugging Face Transformers
- Interface: Streamlit
- Model hosting: Hugging Face Hub
- Training dataset used in the example workflow: Databricks Dolly 15K

Check the Hugging Face model card and dataset license/attribution requirements before redistributing model files or datasets.

## Limitations

- GPT-2 is a relatively small base language model; it may produce inaccurate, repetitive, or irrelevant answers.
- Fine-tuning does not guarantee factual correctness or safe advice.
- The application is an educational prototype, not a professional medical, legal, financial, or safety advice service.
- Loading the model requires internet access the first time. Hardware requirements depend on the model and deployment environment.

## License

Add a project license only after confirming that it is compatible with the base model and training dataset terms.
