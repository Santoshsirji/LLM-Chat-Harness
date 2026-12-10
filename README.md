# HF Chatbot

A local chatbot built on the Hugging Face `transformers` library and the
[Qwen3-0.6B](https://huggingface.co/Qwen/Qwen3-0.6B) model. It has two front ends:

- **`chat.py`**: a terminal chatbot with slash commands
- **`web.py`**: a browser-based chat interface built with [NiceGUI](https://nicegui.io)

Both use the same `ChatSession` class, so they share features such as context management, thinking mode and conversation compaction.

## Features

- **Streaming replies.** Text appears as the model generates it.
- **Thinking mode.** Turns on Qwen3's reasoning mode. The model's reasoning is shown separately from its final answer. It uses a larger token budget (1,024 reserved per reply instead of 256) and different sampling settings.
- **Selective context.** Sends the model only the last exchange or two, plus older exchanges that share keywords (words of 4+ letters) with your latest message. This reduces the number of tokens per request.
- **Automatic context trimming.** When the conversation exceeds the token budget, the oldest exchanges are dropped.
- **Compaction.** Summarizes older messages into a short summary that is added to the system prompt. The two most recent messages are kept as they are. If the summary does not reduce the token count, the original history is kept.
- **Token usage stats.** Shows how much of the context window is in use.
- **Multiple chats (web only).** Create and switch between separate conversations in the sidebar.

## Requirements

- Python 3.11 (other recent 3.x versions should also work)
- `torch`
- `transformers`
- `accelerate` (needed for `device_map='auto'`)
- `nicegui` (web interface only)

A GPU is used automatically if one is available; otherwise the model runs on the CPU. The model weights (about 1.5 GB) are downloaded from the Hugging Face Hub the first time you run it.

## Installation

```bash
pip install torch transformers accelerate nicegui
```

For GPU support, install the build of PyTorch that matches your CUDA version. See [pytorch.org](https://pytorch.org/get-started/locally/).

## Usage

### Terminal chatbot

```bash
python chat.py
```

Type a message and press Enter. Available commands:

| Command      | Description                                   |
|--------------|-----------------------------------------------|
| `/help`      | Show the list of commands                     |
| `/context`   | Show the full conversation context and token usage |
| `/compact`   | Summarize older messages to save space        |
| `/think`     | Turn thinking mode on or off                  |
| `/selective` | Turn selective context on or off              |
| `/reset`     | Start a new conversation                      |
| `/quit`      | Exit (Ctrl+C also works)                      |

### Web interface

```bash
python web.py
```

Then open <http://localhost:8080> in your browser (NiceGUI's default port).

- Type in the message box and press **Enter** or the send button.
- Use the **Thinking** and **Selective context** buttons below the input box to toggle those options. The settings apply to the next message you send.
- **Compact** (top right) summarizes older messages; **Reset** clears the current chat.
- **New chat** in the sidebar starts a separate conversation.

Chats are kept in memory only and are lost when the server stops.

## Project structure

```
Lab 10/
├── chat.py   # Model loading, ChatSession class and terminal interface
└── web.py    # NiceGUI web interface
```

### How it works

- `chat.py` loads the model once through a `text-generation` pipeline. A lock lets only one request use the model at a time.
- `ChatSession` stores the message history and an optional summary. It builds the prompt with the Qwen chat template and counts tokens to stay within the context window (40,704 tokens, or the model's maximum if that is smaller).
- `split_reply()` separates the model's `<think>…</think>` reasoning from its answer, including while a reply is still streaming.
- `web.py` runs generation in a background thread and reads tokens from a `TextIteratorStreamer` to update the page in real time.

## Configuration

To change the model, context size or system prompt, edit these constants at the top of `chat.py`:

```python
MODEL = 'Qwen/Qwen3-0.6B'
CONTEXT_WINDOW = 40704
SYSTEM = "You are a helpful and friendly AI assistant. ..."
```

Thinking mode needs a model whose chat template supports `enable_thinking`, such as the Qwen3 models.
