import os
from functools import lru_cache

from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI

load_dotenv()

# ---------------------------------------------------------------------------
# Gemini API keys (used ONLY for answer generation now)
# ---------------------------------------------------------------------------
API_KEYS = [
    os.getenv("GEMINI_API_KEY_1"),
    os.getenv("GEMINI_API_KEY_2"),
    os.getenv("GEMINI_API_KEY_3")
]

API_KEYS = [key for key in API_KEYS if key]
if not API_KEYS:
    raise ValueError("No API Keys found in .env")
#print(f"{len(API_KEYS)} API Keys loaded successfully.")

# Three LLM clients (one per API key)
llm_clients = [
    ChatGoogleGenerativeAI(
        model="gemini-3.5-flash-lite", temperature=0, google_api_key=key)
    for key in API_KEYS
]
active_llm_index = 0


# Automatic failover mechanism (answer generation)
def is_quota_error(error):
    """Identify quota and rate-limit errors."""
    message = str(error).lower()
    status_code = (
        getattr(error, "status_code", None)
        or getattr(getattr(error, "response", None), "status_code", None)
    )

    return (
        status_code == 429
        or "resource_exhausted" in message
        or "quota" in message
        or "rate limit" in message
        or "too many requests" in message
    )


def invoke_with_fallback(prompt):
    """LLM invocation with automatic failover across API keys."""
    global active_llm_index
    total_keys = len(llm_clients)
    for attempt in range(total_keys):
        current_index = (active_llm_index + attempt) % total_keys
        try:
            print(f"Using Gemini API Key {current_index + 1}")
            response = llm_clients[current_index].invoke(prompt)
            active_llm_index = current_index
            return response
        except Exception as e:
            if is_quota_error(e):
                print(
                    f"API Key {current_index + 1} exhausted. "
                    "Switching to backup..."
                )
                continue
            # Don't hide unrelated errors
            raise e

    raise RuntimeError(
        "All Gemini API keys have exhausted their quota."
    )


# ---------------------------------------------------------------------------
# Local embeddings: Qwen/Qwen3-Embedding-0.6B (no API key, no quota)
#
# Memory-friendly design:
#   * torch / sentence-transformers are imported lazily, so importing this
#     module for plain LLM calls costs no extra RAM.
#   * Uses the GPU in fp16 (~1.2 GB VRAM) when available, otherwise the CPU.
#   * Small batches + max_seq_length=512 keep activation memory low.
#   * If the GPU runs out of memory, the batch size is halved automatically.
#   * The model is loaded once and shared (lru_cache below).
# ---------------------------------------------------------------------------
EMBEDDING_MODEL_NAME = "Qwen/Qwen3-Embedding-0.6B"
EMBEDDING_DIM = 1024


class LocalQwenEmbeddings:
    """LangChain-compatible embeddings (embed_documents / embed_query)."""

    def __init__(
        self,
        model_name: str = EMBEDDING_MODEL_NAME,
        gpu_batch_size: int = 16,
        cpu_batch_size: int = 4,
        max_seq_length: int = 512,
        device: str | None = None,
    ):
        import torch
        from sentence_transformers import SentenceTransformer

        self._torch = torch
        self._model_name = model_name

        # EMBED_DEVICE=cpu in .env forces CPU if the GPU is needed elsewhere
        device = device or os.getenv("EMBED_DEVICE")
        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = device

        # fp16 on GPU halves memory; fp32 on CPU (fp16 is slow/unsupported there)
        dtype = torch.float16 if device.startswith("cuda") else torch.float32

        print(f"Loading {model_name} on {device} ({str(dtype).split('.')[-1]})...")
        # Newer transformers versions call this kwarg `dtype`, older ones
        # `torch_dtype`; try both so either install works.
        self._model = None
        last_error = None
        for dtype_key in ("dtype", "torch_dtype"):
            try:
                self._model = SentenceTransformer(
                    model_name,
                    device=device,
                    model_kwargs={dtype_key: dtype, "low_cpu_mem_usage": True},
                )
                break
            except (TypeError, ValueError) as e:
                last_error = e
        if self._model is None:
            raise last_error
        self._model.max_seq_length = max_seq_length
        self._model.eval()

        self.batch_size = gpu_batch_size if device.startswith("cuda") else cpu_batch_size

    @property
    def model_name(self):
        return self._model_name

    def _encode(self, texts, **kwargs):
        """Encode with automatic batch-size reduction on out-of-memory."""
        torch = self._torch
        batch_size = self.batch_size

        while True:
            try:
                with torch.inference_mode():
                    vectors = self._model.encode(
                        texts,
                        batch_size=batch_size,
                        normalize_embeddings=True,
                        convert_to_numpy=True,
                        show_progress_bar=False,
                        **kwargs,
                    )
                return vectors.astype("float32").tolist()
            except torch.cuda.OutOfMemoryError:
                torch.cuda.empty_cache()
                if batch_size == 1:
                    raise
                batch_size = max(1, batch_size // 2)
                self.batch_size = batch_size  # remember for next calls
                print(f"GPU out of memory. Retrying with batch size {batch_size}.")
            finally:
                if self.device.startswith("cuda"):
                    torch.cuda.empty_cache()

    def embed_documents(self, texts):
        if not texts:
            return []
        return self._encode(list(texts))

    def embed_query(self, text):
        # Qwen3-Embedding is instruction-aware: queries use the "query" prompt,
        # documents are embedded without one.
        return self._encode([text], prompt_name="query")[0]


@lru_cache(maxsize=1)
def get_local_embeddings():
    """Load the embedding model once and reuse it everywhere."""
    return LocalQwenEmbeddings()


def create_embeddings_with_failover(model_name=None):
    """Backward-compatible name. Embeddings are local now, so no failover
    is needed; `model_name` is ignored."""
    return get_local_embeddings()
