import os
from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings

load_dotenv()

API_KEYS = [
    os.getenv("GEMINI_API_KEY_1"),
    os.getenv("GEMINI_API_KEY_2"),
    os.getenv("GEMINI_API_KEY_3")
]

API_KEYS = [key for key in API_KEYS if key]
if not API_KEYS:
    raise ValueError("No API Keys found in .env")
#print(f"{len(API_KEYS)} API Keys loaded successfully.")

# Active key index for round-robin failover
_active_api_key_index = 0

def get_api_key():
    """Get the next API key using round-robin for even distribution."""
    global _active_api_key_index
    key = API_KEYS[_active_api_key_index]
    _active_api_key_index = (_active_api_key_index + 1) % len(API_KEYS)
    return key

def reset_api_key_index():
    """Reset to first key (useful for embeddings batch operations)."""
    global _active_api_key_index
    _active_api_key_index = 0

# Three LLM clients (one per API key)
llm_clients = [
    ChatGoogleGenerativeAI(
        model="gemini-3.5-flash-lite", temperature=0, google_api_key=key)
    for key in API_KEYS
]
active_llm_index = 0

#Automatic failover mechanism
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



class FailOverEmbeddings:
    def __init__(self, model_name, api_keys):
        if not api_keys:
            raise ValueError("No Gemini API keys configured.")

        self.api_keys = api_keys
        self.key_index = 0
        self._model_name = model_name

        self._client = GoogleGenerativeAIEmbeddings(
            model=model_name,
            api_key=self.api_keys[self.key_index]
        )

    @property
    def model_name(self):
        return self._model_name

    def _refresh_client(self):
        # Move to the next key before creating a client
        self.key_index = (self.key_index + 1) % len(self.api_keys)

        self._client = GoogleGenerativeAIEmbeddings(
            model=self._model_name,
            api_key=self.api_keys[self.key_index]
        )

    def embed_documents(self, texts):
        for attempt in range(len(self.api_keys)):
            try:
                return self._client.embed_documents(texts)

            except Exception as e:
                if is_quota_error(e):
                    print(f"Embedding key {self.key_index + 1} failed. Switching keys.")
                    if attempt < len(self.api_keys) - 1:
                        self._refresh_client()
                        continue
                raise

        raise RuntimeError("All API keys exhausted for embeddings.")

    def embed_query(self, text):
        for attempt in range(len(self.api_keys)):
            try:
                return self._client.embed_query(text)

            except Exception as e:
                if is_quota_error(e):
                    print(f"Embedding key {self.key_index + 1} failed. Switching keys.")
                    if attempt < len(self.api_keys) - 1:
                        self._refresh_client()
                        continue
                raise

        raise RuntimeError("All API keys exhausted for embeddings.")

    def __getattr__(self, name):
        return getattr(self._client, name)


def create_embeddings_with_failover(model_name="gemini-embedding-001"):
    """
    Create embeddings with automatic API key failover.

    Returns an embedding model that will rotate through available API keys
    on quota errors. Uses round-robin for even key distribution.

    Usage:
        embedder = create_embeddings_with_failover()
        # embedder.embed_documents() and embedder.embed_query() work normally
    """
    reset_api_key_index()
    return FailOverEmbeddings(model_name, API_KEYS)