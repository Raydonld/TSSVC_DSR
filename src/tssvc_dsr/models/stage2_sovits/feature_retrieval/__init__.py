from .retrieval import DummyRetrieval, FaissIndexRetrieval, IRetrieval

load_retrieve_index = None

try:
    from .index import load_retrieve_index  # type: ignore
except ModuleNotFoundError as exc:
    if exc.name != "faiss":
        raise

__all__ = [
    "IRetrieval",
    "DummyRetrieval",
    "FaissIndexRetrieval",
    "load_retrieve_index",
]
