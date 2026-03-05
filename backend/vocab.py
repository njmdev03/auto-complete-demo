import json
import pickle
from collections import Counter
from typing import List, Callable, Optional


class Vocabulary:
    """
    A reusable vocabulary class with:
    - configurable tokenizer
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
        """
        Args:
            tokenizer: function that converts string -> list[str]
            min_freq: minimum frequency for tokens to be included
            max_size: maximum vocab size (excluding specials)
            specials: list of reserved tokens (e.g. ["<PAD>", "<SOS>", "<EOS>"])
            unk_token: token used for unknown words
        """
        self.tokenizer = tokenizer if tokenizer is not None else self._default_tokenizer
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

    # -------------------------
    # Tokenization
    # -------------------------

    def _default_tokenizer(self, text: str) -> List[str]:
        return text.lower().split()

    # -------------------------
    # Build Vocabulary
    # -------------------------

    def build(self, texts: List[str]):
        """
        Build vocabulary from a list of texts.
        """
        if self._frozen:
            raise RuntimeError("Vocabulary is frozen. Cannot rebuild.")

        self.freqs.clear()

        for text in texts:
            tokens = self.tokenizer(text)
            self.freqs.update(tokens)

        # Sort tokens deterministically
        tokens_and_freqs = sorted(
            [(tok, freq) for tok, freq in self.freqs.items() if freq >= self.min_freq],
            key=lambda x: (-x[1], x[0])  # sort by freq desc, then alphabetically
        )

        if self.max_size:
            tokens_and_freqs = tokens_and_freqs[: self.max_size]

        # Reset mappings
        self.stoi = {}
        self.itos = {}

        idx = 0

        # Add special tokens first
        for token in self.specials:
            self.stoi[token] = idx
            self.itos[idx] = token
            idx += 1

        # Add regular tokens
        for token, _ in tokens_and_freqs:
            if token not in self.stoi:
                self.stoi[token] = idx
                self.itos[idx] = token
                idx += 1

    # -------------------------
    # Encoding / Decoding
    # -------------------------

    def encode(self, text: str) -> List[int]:
        tokens = self.tokenizer(text)
        return [self.token_to_id(token) for token in tokens]

    def encode_batch(self, texts: List[str]) -> List[List[int]]:
        return [self.encode(text) for text in texts]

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
        raise KeyError(f"Token '{token}' not in vocabulary and no UNK token defined.")

    def id_to_token(self, idx: int) -> str:
        return self.itos.get(idx, self.unk_token)

    # -------------------------
    # Utilities
    # -------------------------

    def __len__(self):
        return len(self.stoi)

    def freeze(self):
        self._frozen = True

    def unfreeze(self):
        self._frozen = False

    # -------------------------
    # Save / Load
    # -------------------------

    def save(self, path: str):
        with open(path, "w") as f:
            json.dump({
                "stoi": self.stoi,
                "itos": {str(k): v for k, v in self.itos.items()},
                "specials": self.specials,
                "unk_token": self.unk_token
            }, f)

    @classmethod
    def load(cls, path: str, tokenizer=None):
        if path.endswith(".pkl"):
            with open(path, "rb") as f:
                return pickle.load(f)
        
        with open(path, "r") as f:
            data = json.load(f)

        vocab = cls(
            tokenizer=tokenizer,
            specials=data["specials"],
            unk_token=data["unk_token"]
        )

        vocab.stoi = {k: int(v) for k, v in data["stoi"].items()}
        vocab.itos = {int(k): v for k, v in data["itos"].items()}
        vocab._frozen = True
        return vocab
