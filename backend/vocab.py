import json
import pickle
import re
from collections import Counter
from typing import List, Callable, Optional, Dict, Any


class TokenizerFactory:
    """
    Factory to provide different tokenization strategies.
    Supports: whitespace, char, regex, and custom logic.
    """
    @staticmethod
    def get_tokenizer(config: Dict[str, Any]) -> Callable[[str], List[str]]:
        t_type = config.get("type", "whitespace").lower()
        lowercase = config.get("lowercase", True)

        def pre_process(text: str) -> str:
            return text.lower() if lowercase else text

        if t_type == "whitespace":
            return lambda text: pre_process(text).split()
        
        if t_type == "char":
            return lambda text: list(pre_process(text))
        
        if t_type == "regex":
            pattern = config.get("pattern", r"\w+|[^\w\s]")
            prog = re.compile(pattern)
            return lambda text: prog.findall(pre_process(text))
        
        # Default fallback
        return lambda text: pre_process(text).split()


class Vocabulary:
    """
    A reusable vocabulary class with:
    - configurable tokenizer via TokenizerFactory
    - reserved/special tokens
    - frequency filtering
    - deterministic ordering
    - encode/decode utilities
    - save/load support
    """

    def __init__(
        self,
        tokenizer: Optional[Callable[[str], List[str]]] = None,
        min_freq: int = 1,
        max_size: Optional[int] = None,
        specials: Optional[List[str]] = None,
        unk_token: Optional[str] = "<UNK>",
    ):
        self.tokenizer = tokenizer if tokenizer is not None else TokenizerFactory.get_tokenizer({"type": "whitespace"})
        self.min_freq = min_freq
        self.max_size = max_size
        self.unk_token = unk_token

        self.specials = specials if specials is not None else []
        if unk_token and unk_token not in self.specials:
            self.specials = [unk_token] + self.specials

        self.freqs = Counter()
        self.stoi = {}
        self.itos = {}

        self._frozen = False

    def _default_tokenizer(self, text: str) -> List[str]:
        """Shim for legacy pickle support."""
        return text.lower().split()

    def build(self, texts: List[str]):
        if self._frozen:
            raise RuntimeError("Vocabulary is frozen. Cannot rebuild.")
        self.freqs.clear()

        for text in texts:
            tokens = self.tokenizer(text)
            self.freqs.update(tokens)

        tokens_and_freqs = sorted(
            [(tok, freq) for tok, freq in self.freqs.items() if freq >= self.min_freq],
            key=lambda x: (-x[1], x[0])
        )

        if self.max_size:
            tokens_and_freqs = tokens_and_freqs[: self.max_size]

        self.stoi = {}
        self.itos = {}
        idx = 0
        for token in self.specials:
            self.stoi[token] = idx
            self.itos[idx] = token
            idx += 1

        for token, _ in tokens_and_freqs:
            if token not in self.stoi:
                self.stoi[token] = idx
                self.itos[idx] = token
                idx += 1

    def encode(self, text: str) -> List[int]:
        tokens = self.tokenizer(text)
        return [self.token_to_id(token) for token in tokens]

    def decode(self, indices: List[int], skip_specials: bool = False) -> List[str]:
        tokens = []
        for idx in indices:
            token = self.itos.get(idx, self.unk_token)
            if skip_specials and token in self.specials:
                continue
            tokens.append(token)
        return tokens

    def token_to_id(self, token: str) -> int:
        if token in self.stoi:
            return self.stoi[token]
        if self.unk_token is not None:
            return self.stoi[self.unk_token]
        raise KeyError(f"Token '{token}' not in vocabulary")

    def id_to_token(self, idx: int) -> str:
        return self.itos.get(idx, self.unk_token)

    def __len__(self):
        return len(self.stoi)

    def freeze(self):
        self._frozen = True

    @classmethod
    def load(cls, path: str, tokenizer=None):
        """
        Loads vocabulary from JSON or Pickle.
        If path is a folder, it looks for vocab.json or vocab.pkl inside.
        """
        import os
        if os.path.isdir(path):
            json_path = os.path.join(path, "vocab.json")
            pkl_path = os.path.join(path, "vocab.pkl")
            if os.path.exists(json_path):
                path = json_path
            elif os.path.exists(pkl_path):
                path = pkl_path
            else:
                raise FileNotFoundError(f"No vocab.json or vocab.pkl found in {path}")

        if path.endswith(".pkl"):
            with open(path, "rb") as f:
                v = pickle.load(f)
                # Ensure it has a tokenizer if it's the old format
                if not hasattr(v, 'tokenizer') or v.tokenizer is None:
                     v.tokenizer = TokenizerFactory.get_tokenizer({"type": "whitespace"})
                return v

        with open(path, "r") as f:
            data = json.load(f)

        # Handle standardized schema if present
        t_config = {"type": "whitespace"}
        if "tokenizer" in data:
            t_config = data["tokenizer"]
        
        v_tokenizer = tokenizer if tokenizer is not None else TokenizerFactory.get_tokenizer(t_config)

        vocab = cls(
            tokenizer=v_tokenizer,
            specials=data.get("specials", []),
            unk_token=data.get("unk_token", "<UNK>")
        )

        # Convert keys to int for itos
        vocab.stoi = {k: int(v) for k, v in data["stoi"].items()}
        vocab.itos = {int(k): v for k, v in data["itos"].items()}
        vocab._frozen = True
        return vocab
