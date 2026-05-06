from dataclasses import dataclass, field


@dataclass
class Config:
    llm_base_url: str = "http://127.0.0.1:8080/v1"
    embed_base_url: str = "http://127.0.0.1:8081/v1"
    model_name: str = "qwen3-8b"
    embed_model: str = "nomic-embed-text-v1.5"
    api_key: str = "local"

    max_tokens: int = 4096
    temperature: float = 0.6
    top_p: float = 0.95

    chroma_path: str = "./data/chroma"
    collection_name: str = "local_ai_rag"

    max_iterations: int = 20
    code_exec_timeout: int = 30


cfg = Config()
