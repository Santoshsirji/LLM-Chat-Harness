print('Loading chatbot...')

import re
import sys
from threading import Lock
from transformers import pipeline, TextStreamer, TextIteratorStreamer

MODEL = 'Qwen/Qwen3-0.6B'
CONTEXT_WINDOW = 40704
GENERATOR = pipeline('text-generation', model=MODEL, device_map='auto', torch_dtype='auto')
TOKENIZER = GENERATOR.tokenizer
TOKENIZER.model_max_length = CONTEXT_WINDOW
MODEL_LOCK = Lock()
SYSTEM = (
    "You are a helpful and friendly AI assistant. "
    "Keep answers concise, clear, and accurate. "
    "Limit responses to 3-5 sentences unless asked otherwise. "
    "Avoid unnecessary explanations and repetition."
)


def keywords(text):
    return set(re.findall(r'[a-z]{4,}', text.lower()))


def split_reply(text, thinking=False, finished=False):
    # The Qwen template may already contain the opening <think> tag.
    if '</think>' in text:
        thought, answer = text.split('</think>', 1)
        return thought.replace('<think>', '', 1).strip(), answer.strip(), True
    if thinking or text.lstrip().startswith('<think>'):
        thought = text.replace('<think>', '', 1).strip()
        if not finished:
            # Do not display an incomplete closing tag while streaming.
            for n in range(min(len(thought), 7), 0, -1):
                if '</think>'.startswith(thought[-n:]):
                    thought = thought[:-n]
                    break
        answer = 'The model reached its thinking limit before answering.' if finished else ''
        return thought, answer, finished
    return '', text.strip(), True


class ChatSession:
    def __init__(self, max_context=CONTEXT_WINDOW):
        self.max_context = min(max_context, getattr(GENERATOR.model.config, 'max_position_embeddings', max_context))
        self.thinking = False
        self.selective = False
        self.reset()

    def reset(self):
        self.messages = []
        self.summary = ''

    @property
    def max_new_tokens(self):
        return 1024 if self.thinking else 256

    @property
    def budget(self):
        return self.max_context - self.max_new_tokens

    def full_context(self):
        system = SYSTEM
        if self.summary:
            system += f'\n\nSummary of earlier conversation: {self.summary}'
        return [{'role': 'system', 'content': system}] + self.messages

    def prompt_context(self):
        system, *history = self.full_context()
        if not self.selective or len(history) <= 3:
            return [system] + history
        # Keep complete exchanges, including the latest user message.
        recent_count = 3 if history[-1]['role'] == 'user' else 4
        old, recent = history[:-recent_count], history[-recent_count:]
        query = keywords(next(m['content'] for m in reversed(recent) if m['role'] == 'user'))
        kept = []
        for i in range(0, len(old), 2):
            exchange = old[i:i+2]
            if query & keywords(' '.join(m['content'] for m in exchange)):
                kept.extend(exchange)
        return [system] + kept + recent

    def to_text(self, messages, thinking=False):
        return TOKENIZER.apply_chat_template(messages, tokenize=False,
                                             add_generation_prompt=True,
                                             enable_thinking=thinking)

    def count_tokens(self, messages=None):
        if messages is None:
            messages = self.full_context()
        return len(TOKENIZER(self.to_text(messages, self.thinking), add_special_tokens=False).input_ids)

    def stats(self):
        used = self.count_tokens(self.prompt_context())
        return f'Context: {used:,}/{self.budget:,} tokens, {len(self.messages)} messages'

    def fit_context(self):
        while self.count_tokens(self.prompt_context()) > self.budget:
            if len(self.messages) <= 1:
                raise ValueError('Your message is too long. Please shorten it.')
            del self.messages[:2]
            print('[Old conversation removed to save space]')

    def generate(self, messages, thinking=False, streamer=None, max_tokens=None):
        if max_tokens is None:
            max_tokens = 8192 if thinking else 2048
        prompt = self.to_text(messages, thinking)
        input_tokens = len(TOKENIZER(prompt, add_special_tokens=False).input_ids)
        max_tokens = min(max_tokens, self.max_context - input_tokens)
        if max_tokens <= 0:
            raise ValueError('Context window is full.')
        with MODEL_LOCK:
            output = GENERATOR(prompt, max_new_tokens=max_tokens,
                               do_sample=True, temperature=0.6 if thinking else 0.7,
                               top_p=0.95 if thinking else 0.8, top_k=20,
                               return_full_text=False, streamer=streamer,
                               add_special_tokens=False)
        return output[0]['generated_text'].strip()

    def chat(self, text, streamer=None):
        previous = self.messages[:]
        self.messages.append({'role': 'user', 'content': text})
        try:
            self.fit_context()
            reply = self.generate(self.prompt_context(), self.thinking, streamer)
            thought, answer, _ = split_reply(reply, self.thinking, finished=True)
            self.messages.append({'role': 'assistant', 'content': answer, 'thinking': thought})
            return answer
        except Exception:
            self.messages = previous
            raise

    def make_streamer(self):
        return TextIteratorStreamer(TOKENIZER, skip_prompt=True,
                                    skip_special_tokens=True, timeout=0.1,
                                    clean_up_tokenization_spaces=False)

    def compact(self, keep=2):
        if keep < 2 or keep % 2:
            raise ValueError('Keep must be a positive, even number of messages.')
        if len(self.messages) <= keep:
            return 'Not enough messages to compact.'

        before = self.count_tokens(self.prompt_context())
        original_messages = self.messages[:]
        original_summary = self.summary
        old = original_messages[:-keep]
        transcript = '\n'.join(f"{m['role']}: {m['content']}" for m in old)
        if original_summary:
            transcript = f'Earlier summary: {original_summary}\n{transcript}'

        old_tokens = len(TOKENIZER(transcript, add_special_tokens=False).input_ids)
        summary_limit = min(256, max(16, old_tokens // 4))
        prompt = [
            {'role': 'system', 'content': 'Summarize the conversation briefly. Preserve names, facts, preferences and decisions. Omit lengthy explanations. Return only the summary.'},
            {'role': 'user', 'content': transcript}
        ]

        for limit in dict.fromkeys([summary_limit, max(8, summary_limit // 2)]):
            raw = self.generate(prompt, thinking=False, max_tokens=limit)
            _, summary, _ = split_reply(raw)
            if not summary.strip():
                continue
            try:
                self.summary = summary.strip()
                self.messages = original_messages[-keep:]
                after = self.count_tokens(self.prompt_context())
                if after < before:
                    saved = before - after
                    return (f'Context compacted: {before:,} to {after:,} tokens. '
                            f'Saved {saved:,} tokens ({saved / before:.1%}).')
            except Exception:
                self.messages = original_messages
                self.summary = original_summary
                raise
            self.messages = original_messages
            self.summary = original_summary

        return 'Compaction did not reduce context. Original history retained.'


HELP = '''Commands:
/context   - show conversation context and token usage
/compact   - summarize older messages
/think     - toggle thinking mode
/selective - toggle selective context
/reset     - start a new conversation
/quit      - exit'''


def main():
    if hasattr(sys.stdout, 'reconfigure'):
        sys.stdout.reconfigure(encoding='utf-8')
    session = ChatSession()
    print(f'\nChat session started. Context window: {session.max_context:,} tokens')
    print('Type /help for commands.')
    while True:
        try:
            text = input('\nYOU: ').strip()
        except (KeyboardInterrupt, EOFError):
            text = '/quit'
        if not text:
            continue
        if text == '/quit':
            print('Goodbye!')
            break
        elif text == '/help':
            print(HELP)
        elif text == '/reset':
            session.reset()
            print('Conversation reset.')
        elif text == '/context':
            for m in session.full_context():
                print(f"{m['role']}: {m['content']}\n")
            print(session.stats())
        elif text == '/think':
            session.thinking = not session.thinking
            print(f"Thinking mode {'on' if session.thinking else 'off'}.")
        elif text == '/selective':
            session.selective = not session.selective
            print(f"Selective context {'on' if session.selective else 'off'}.")
        elif text.startswith('/') and text != '/compact':
            print('Unknown command. Type /help.')
        else:
            try:
                if text == '/compact':
                    print(session.compact())
                else:
                    print('BOT: ', end='', flush=True)
                    session.chat(text, TextStreamer(TOKENIZER, skip_prompt=True, skip_special_tokens=True))
            except Exception as error:
                print(error)


if __name__ == '__main__':
    main()
