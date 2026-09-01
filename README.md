# LFM2-350M

A lightweight local inference setup for **Liquid AI's LFM2-350M** language model using 🤗 Transformers and Flask.

This repository provides scripts for downloading the model, loading it locally, running text generation, and exposing the model through a simple HTTP API with streaming responses.

## Features

* 🤖 Uses **Liquid AI LFM2-350M**
* 🤗 Built with **Hugging Face Transformers**
* 💾 Downloads and stores the model locally
* ⚡ Supports token-by-token streaming
* 🌐 Provides a simple **Flask API**
* 🧠 Includes a two-stage "thinking + final answer" example
* 📓 Includes a Jupyter notebook for experimentation

## Model

The project uses:

```text
LiquidAI/LFM2-350M
```

LFM2 is Liquid AI's hybrid model family designed with efficient inference in mind. The architecture combines short convolution blocks with grouped-query attention, making the family suitable for efficient CPU, GPU, and edge-oriented inference.

For the official model, see:

* [LiquidAI/LFM2-350M on Hugging Face](https://huggingface.co/LiquidAI/LFM2-350M)
* [LFM2 documentation in Transformers](https://huggingface.co/docs/transformers/main/en/model_doc/lfm2)

## Project Structure

```text
LFM2-350M/
├── GET_MODEL.py
├── server.py
└── notebook.ipynb
```

### `GET_MODEL.py`

Downloads the model snapshot from Hugging Face into:

```text
./LFM2-350M-local
```

It then loads the tokenizer and model using:

```python
AutoTokenizer.from_pretrained(...)
AutoModelForCausalLM.from_pretrained(...)
```

The repository currently uses `snapshot_download()` from `huggingface_hub` for the local model snapshot.

### `server.py`

Starts a Flask server and loads the locally downloaded model.

The server implements streaming generation using:

```python
TextIteratorStreamer
```

Generation runs in a separate thread while generated text is streamed back to the client.

### `notebook.ipynb`

The repository also includes a Jupyter notebook for experimenting with the LFM2-350M model.

## Installation

Clone the repository:

```bash
git clone https://github.com/azario0/LFM2-350M.git
cd LFM2-350M
```

Create a virtual environment:

```bash
python -m venv .venv
source .venv/bin/activate
```

Install the required packages:

```bash
pip install torch transformers huggingface_hub flask
```

For Jupyter notebook usage:

```bash
pip install notebook
```

## Download the Model

The easiest way to download the model is with `GET_MODEL.py`.

First authenticate with Hugging Face if required:

```bash
huggingface-cli login
```

Then run:

```bash
python GET_MODEL.py
```

The model will be downloaded to:

```text
LFM2-350M-local/
```

The script then loads the tokenizer and model from the downloaded directory.

## Running the API Server

After downloading the model:

```bash
python server.py
```

The Flask application listens on:

```text
http://0.0.0.0:5000
```

The server loads the tokenizer and model from:

```text
./LFM2-350M-local
```

and provides streaming inference endpoints.

## API

### Normal Generation

Endpoint:

```text
POST /normal
```

Request:

```json
{
  "message": "Explain what a neural network is."
}
```

Example using `curl`:

```bash
curl -N \
  -X POST http://127.0.0.1:5000/normal \
  -H "Content-Type: application/json" \
  -d '{"message":"Explain what a neural network is."}'
```

The response is streamed as plain text.

Internally, the server converts the message into a chat-template conversation, starts `model.generate()`, and streams generated tokens using `TextIteratorStreamer`.

### Thinking Endpoint

Endpoint:

```text
POST /thinking
```

Request:

```json
{
  "message": "Why is Python popular for machine learning?"
}
```

Example:

```bash
curl -N \
  -X POST http://127.0.0.1:5000/thinking \
  -H "Content-Type: application/json" \
  -d '{"message":"Why is Python popular for machine learning?"}'
```

This endpoint performs two generation stages:

```text
User question
     ↓
Thinking stage
     ↓
Captured reasoning
     ↓
Final-answer stage
     ↓
Streamed response
```

The implementation first asks the model to produce reasoning, stores that generated text, and then sends the reasoning into a second prompt requesting the final answer.

The server labels these sections as:

```text
--- Thinking ---

...

--- Final Answer ---
```

## How Streaming Works

The central streaming function is:

```python
def stream_chat(messages, tokenizer, model):
```

The process is:

1. The messages are converted using the tokenizer's chat template.
2. Inputs are moved to the model device.
3. `TextIteratorStreamer` is created.
4. `model.generate()` runs in a separate thread.
5. Generated tokens are yielded as they become available.
6. Flask returns the generator through a `Response`.

This allows the client to begin receiving generated text before the complete response has been produced.

## Example Python Client

```python
import requests

response = requests.post(
    "http://127.0.0.1:5000/normal",
    json={"message": "Write a short introduction to artificial intelligence."},
    stream=True,
)

for chunk in response.iter_content(chunk_size=None, decode_unicode=True):
    if chunk:
        print(chunk, end="", flush=True)
```

## Technologies

| Technology                | Purpose                        |
| ------------------------- | ------------------------------ |
| Python                    | Application and inference code |
| PyTorch                   | Model execution                |
| Hugging Face Transformers | Tokenizer and model loading    |
| Hugging Face Hub          | Model downloading              |
| Flask                     | HTTP API server                |
| Jupyter Notebook          | Interactive experimentation    |

## Important Notes

The repository is primarily an **inference and serving example** around the LFM2-350M model. It does not contain the original training process for LFM2-350M.

The `/thinking` implementation is also an application-level prompting strategy: the server explicitly asks the model to generate a reasoning-like intermediate response and then feeds that text into a second generation request. It should not be interpreted as exposing a special internal reasoning mechanism of the underlying model.

The current server sets:

```python
max_new_tokens=35000
```

for its streaming helper. Depending on hardware, model configuration, and input length, such a large generation limit can result in substantial computation or memory usage.

## Possible Applications

This project can be used as a starting point for:

* Local AI chat applications
* Offline assistants
* Python-based AI APIs
* Lightweight LLM experiments
* Prototyping chatbot interfaces
* Streaming text-generation services
* Educational experiments with local language models

## References

* [LFM2-350M GitHub Repository](https://github.com/azario0/LFM2-350M)
* [LFM2-350M on Hugging Face](https://huggingface.co/LiquidAI/LFM2-350M)
* [Hugging Face LFM2 Documentation](https://huggingface.co/docs/transformers/main/en/model_doc/lfm2)
* [Hugging Face Transformers](https://github.com/huggingface/transformers)

## Tutorial

https://softwarejournal.blog/blog/lfm2-350m-local-inference-streaming-flask-api/

## License

Please refer to the licensing terms of the **LiquidAI/LFM2-350M** model and the individual components used by this repository before redistributing or deploying the model.

## Author

Created by [azario0](https://github.com/azario0).

---

⭐ If this project is useful, consider starring the repository.
