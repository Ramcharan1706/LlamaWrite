# LlamaWrite AI

LlamaWrite is a Streamlit-based AI writing workspace for creating, improving, and repurposing content.

## Features

- Blog posts, essays, guides, newsletters, social posts, and study notes
- Tone, audience, and approximate length controls
- Text rewriting and editing
- Content repurposing into social and email formats
- Basic keyword frequency and content-structure checks
- TXT, DOCX, and PDF downloads
- Recent work history for the current browser session

## Deployment

This project is designed for Streamlit Community Cloud. It does **not** run an AI model locally and does not require Ollama.

1. Push the project files to your GitHub repository.
2. In Streamlit Community Cloud, open the app's **Settings → Secrets**.
3. Add a Hugging Face token with Inference Providers permission:

   ```toml
   HF_TOKEN = "your_hugging_face_token"
   HF_MODEL = "deepseek-ai/DeepSeek-V4.1-Flash"
   ```

4. Save the secrets and reboot the app if it does not restart automatically.

Never commit the token to GitHub or put it directly in `LlamaWrite.py`.

## Install requirements

Streamlit Cloud installs dependencies from `requirements.txt` automatically after a commit. For local development only:

```bash
pip install -r requirements.txt
streamlit run LlamaWrite.py
```

## AI provider and costs

The app calls Hugging Face Inference Providers through `huggingface_hub`. A token is required. Inference Providers are pay-as-you-go; a Hugging Face account or token does not guarantee unlimited free model usage. Check the selected provider's current prices, available credits, and usage limits before enabling public use.

The default model can be changed with the `HF_MODEL` Streamlit secret. Choose a model currently listed as supported in the Hugging Face Inference Providers catalog.

## Storage note

The History tab stores the last 20 generated items in Streamlit's session state. It is not permanent database storage and may reset when the session ends or the app restarts.

## Security

- Keep API tokens in Streamlit Secrets.
- Do not commit `.streamlit/secrets.toml`.
- Revoke any token that was previously exposed in source code.
- Review AI-generated facts and citations before publishing.

## License

Add a license file if you intend to distribute this project. Do not claim a license until you have selected one.
