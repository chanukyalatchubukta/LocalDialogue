# LocalDialogue

LocalDialogue is a local chat application for a 150.4M-parameter transformer I trained on an NVIDIA RTX 3050 laptop GPU. It includes the trained weights, a PyTorch inference server, and a browser interface with an optional Qwen2.5 assistant.

![LocalDialogue home screen](docs/chat-preview.png)

## Run the chat

Install Git LFS and use Python 3.11 or later with a compatible PyTorch build. Clone the repository and create a virtual environment.

```sh
git lfs install
git clone https://github.com/chanukyalatchubukta/LocalDialogue.git
cd LocalDialogue
git lfs pull
python -m venv .venv
```

Activate the environment with `.venv\Scripts\Activate.ps1` on Windows or `source .venv/bin/activate` on macOS and Linux. Then start the app.

```sh
python -m pip install -r requirements.txt
python serve.py
```

Open [LocalDialogue](http://127.0.0.1:8767/). The server uses CUDA when available and falls back to CPU. The model and tokenizer are under `weights/`. Enter sends a message and Shift+Enter adds a line. New chat clears the conversation in this tab.

## Model and behavior

LocalDialogue uses a PyTorch decoder with 21 transformer blocks, 12 attention heads and a 512-token context window. Training grew an earlier 11.4M model and continued on science questions, instructions, dialogue and everyday situations. The model can produce irrelevant or inaccurate answers, especially with unfamiliar phrasing.

Recent turns are included while they fit in context. Simple greetings and name recall have local helpers. The optional WordNet dictionary handles direct definition questions and labels its replies. The browser keeps conversation history in session storage.

## Model selector

LocalDialogue is selected by default. Choose Qwen2.5 Instruct in the header for the optional pretrained assistant. Each model keeps its own conversation in the tab. For a fresh installation, place the [Qwen2.5-1.5B-Instruct Q4_K_M GGUF](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct-GGUF) at `local-assistant/qwen.gguf` and install [llama-server](https://github.com/ggml-org/llama.cpp) on PATH or in the same directory. The selector enables Qwen when those files are available. The server starts it on first use. You can also point to an existing local Qwen server with `--qwen-port PORT`.

## API

Send a JSON POST to `/chat`. Use `"stage":"assistant"` for Qwen or `"stage":"chat"` for LocalDialogue. Include previous turns as pairs of user and assistant messages for follow-ups.

```json
{"prompt":"I am playing cricket","history":[],"use_dictionary":false}
```

The response contains `answer` and `source`. A dictionary reply names WordNet as its source.

## Training and data

The training scripts and [experiment notes](docs/training.md) document the development process, data sources, and limitations. Large original training corpora and intermediate checkpoints are excluded from Git. The Git LFS checkpoint includes the final inference weights. The bundled glossary includes its [WordNet license](data/wordnet/LICENSE).

