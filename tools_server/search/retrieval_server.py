"""Local FAISS retrieval service used by the IGPO web_search tool."""

import argparse
import importlib
import os
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel


@dataclass
class RetrievalConfig:
    index_path: str
    corpus_path: str
    retriever_name: str
    retriever_model: str
    topk: int = 3
    pooling_method: str = "mean"
    query_max_length: int = 256
    batch_size: int = 512
    use_fp16: bool = True
    device: str = "cuda"
    faiss_threads: int = 16
    hnsw_ef_search: int = 64


def _validate_file(path: str, description: str) -> None:
    if not os.path.isfile(path):
        raise FileNotFoundError(f"{description} does not exist or is not a file: {path}")


def load_corpus(corpus_path: str):
    import datasets

    return datasets.load_dataset(
        "json", data_files=corpus_path, split="train", num_proc=4
    )


def load_docs(corpus, doc_indices: List[int]) -> List[Dict[str, Any]]:
    return [corpus[int(index)] for index in doc_indices]


def pooling(
    pooler_output: torch.Tensor,
    last_hidden_state: torch.Tensor,
    attention_mask: torch.Tensor,
    pooling_method: str,
) -> torch.Tensor:
    if pooling_method == "mean":
        masked = last_hidden_state.masked_fill(
            ~attention_mask[..., None].bool(), 0.0
        )
        return masked.sum(dim=1) / attention_mask.sum(dim=1)[..., None]
    if pooling_method == "cls":
        return last_hidden_state[:, 0]
    if pooling_method == "pooler":
        return pooler_output
    raise ValueError(f"Unsupported pooling method: {pooling_method}")


class Encoder:
    def __init__(self, config: RetrievalConfig):
        from transformers import AutoModel, AutoTokenizer

        if config.device.startswith("cuda") and not torch.cuda.is_available():
            raise RuntimeError(
                "CUDA was requested but is unavailable. Use --device cpu to run on CPU."
            )

        self.model_name = config.retriever_name
        self.pooling_method = config.pooling_method
        self.max_length = config.query_max_length
        self.device = torch.device(config.device)
        self.use_fp16 = config.use_fp16 and self.device.type == "cuda"

        self.model = AutoModel.from_pretrained(
            config.retriever_model, trust_remote_code=True
        ).to(self.device)
        if self.use_fp16:
            self.model = self.model.half()
        self.model.eval()
        self.tokenizer = AutoTokenizer.from_pretrained(
            config.retriever_model, use_fast=True, trust_remote_code=True
        )

    @torch.no_grad()
    def encode(self, queries: List[str]) -> np.ndarray:
        if isinstance(queries, str):
            queries = [queries]
        if "e5" in self.model_name.lower():
            queries = [f"query: {query}" for query in queries]
        elif "bge" in self.model_name.lower():
            queries = [
                f"Represent this sentence for searching relevant passages: {query}"
                for query in queries
            ]

        inputs = self.tokenizer(
            queries,
            max_length=self.max_length,
            padding=True,
            truncation=True,
            return_tensors="pt",
        )
        inputs = {key: value.to(self.device) for key, value in inputs.items()}

        if "T5" in type(self.model).__name__:
            decoder_input_ids = torch.zeros(
                (inputs["input_ids"].shape[0], 1),
                dtype=torch.long,
                device=self.device,
            )
            output = self.model(
                **inputs, decoder_input_ids=decoder_input_ids, return_dict=True
            )
            embeddings = output.last_hidden_state[:, 0, :]
        else:
            output = self.model(**inputs, return_dict=True)
            embeddings = pooling(
                output.pooler_output,
                output.last_hidden_state,
                inputs["attention_mask"],
                self.pooling_method,
            )
            if "dpr" not in self.model_name.lower():
                embeddings = torch.nn.functional.normalize(embeddings, dim=-1)

        result = embeddings.detach().float().cpu().numpy()
        return result.astype(np.float32, order="C")


class DenseRetriever:
    def __init__(self, config: RetrievalConfig):
        faiss = importlib.import_module("faiss")

        _validate_file(config.index_path, "FAISS index")
        _validate_file(config.corpus_path, "Corpus")

        print(f"Loading FAISS index from {config.index_path} into CPU memory...")
        self.index = faiss.read_index(config.index_path)
        faiss.omp_set_num_threads(config.faiss_threads)
        if hasattr(self.index, "hnsw"):
            self.index.hnsw.efSearch = config.hnsw_ef_search
            print(
                f"HNSW index loaded: ntotal={self.index.ntotal}, d={self.index.d}, "
                f"efSearch={config.hnsw_ef_search}"
            )
        else:
            print(f"FAISS index loaded: ntotal={self.index.ntotal}, d={self.index.d}")

        print(f"Loading corpus from {config.corpus_path}...")
        self.corpus = load_corpus(config.corpus_path)
        print(f"Loading encoder from {config.retriever_model} on {config.device}...")
        self.encoder = Encoder(config)
        self.topk = config.topk
        self.batch_size = config.batch_size

    def batch_search(
        self, queries: List[str], topk: Optional[int] = None
    ) -> Tuple[List[List[Dict[str, Any]]], List[List[float]]]:
        topk = topk or self.topk
        if topk <= 0:
            raise ValueError("topk must be greater than zero")

        all_results: List[List[Dict[str, Any]]] = []
        all_scores: List[List[float]] = []
        for start in range(0, len(queries), self.batch_size):
            query_batch = queries[start : start + self.batch_size]
            embeddings = self.encoder.encode(query_batch)
            scores, indices = self.index.search(embeddings, k=topk)
            for row_indices, row_scores in zip(indices.tolist(), scores.tolist()):
                valid = [
                    (index, score)
                    for index, score in zip(row_indices, row_scores)
                    if index >= 0
                ]
                all_results.append(load_docs(self.corpus, [item[0] for item in valid]))
                all_scores.append([item[1] for item in valid])
        return all_results, all_scores


class QueryRequest(BaseModel):
    queries: List[str]
    topk: Optional[int] = None
    return_scores: bool = False


app = FastAPI(title="IGPO Local Retrieval Service")
retriever: Optional[DenseRetriever] = None
config: Optional[RetrievalConfig] = None


@app.get("/health")
def health() -> Dict[str, Any]:
    return {"status": "ok" if retriever is not None else "initializing"}


@app.post("/retrieve")
def retrieve(request: QueryRequest) -> Dict[str, Any]:
    if retriever is None or config is None:
        raise HTTPException(status_code=503, detail="Retriever is not initialized")
    if not request.queries or any(not query.strip() for query in request.queries):
        raise HTTPException(status_code=400, detail="queries must contain non-empty strings")

    try:
        results, scores = retriever.batch_search(request.queries, request.topk)
    except ValueError as error:
        raise HTTPException(status_code=400, detail=str(error)) from error

    response = []
    for query_results, query_scores in zip(results, scores):
        items = []
        for document, score in zip(query_results, query_scores):
            if request.return_scores:
                items.append({"document": document, "score": score})
            else:
                items.append(
                    document.get("contents", "")
                    if isinstance(document, dict)
                    else str(document)
                )
        response.append(items)
    return {"result": response}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Launch the IGPO local FAISS retriever")
    parser.add_argument("--index_path", required=True, help="FAISS index file")
    parser.add_argument("--corpus_path", required=True, help="JSONL corpus file")
    parser.add_argument("--retriever_model", required=True, help="Encoder model path")
    parser.add_argument("--retriever_name", default="e5", help="Encoder family name")
    parser.add_argument("--topk", type=int, default=3)
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--batch_size", type=int, default=512)
    parser.add_argument("--faiss_threads", type=int, default=16)
    parser.add_argument("--hnsw_ef_search", type=int, default=64)
    parser.add_argument("--no_fp16", action="store_true")
    return parser.parse_args()


def build_config(args: argparse.Namespace) -> RetrievalConfig:
    return RetrievalConfig(
        index_path=os.path.abspath(os.path.expanduser(args.index_path)),
        corpus_path=os.path.abspath(os.path.expanduser(args.corpus_path)),
        retriever_name=args.retriever_name,
        retriever_model=os.path.abspath(os.path.expanduser(args.retriever_model)),
        topk=args.topk,
        batch_size=args.batch_size,
        use_fp16=not args.no_fp16,
        device=args.device,
        faiss_threads=args.faiss_threads,
        hnsw_ef_search=args.hnsw_ef_search,
    )


def main() -> None:
    import uvicorn

    args = parse_args()
    if args.workers != 1:
        raise ValueError(
            "Only --workers 1 is supported because the model and index are initialized "
            "in-process. Start separate services on different ports for multiple GPUs."
        )

    global config, retriever
    config = build_config(args)
    retriever = DenseRetriever(config)
    uvicorn.run(app, host=args.host, port=args.port, workers=1)


if __name__ == "__main__":
    main()
