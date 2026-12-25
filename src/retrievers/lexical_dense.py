from __future__ import annotations
import json
import math
import time
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple
import numpy as np
from src.llm_client import EmbeddingProvider, UnifiedLLMClient
from src.retrievers.base import BaseRAGMethod, RetrievalTrace, RetrievedChunk, build_case_query_text, compute_docs_fingerprint, ensure_dir, get_index_text, make_index_audit, tokenize_chinese
try:
    from rank_bm25 import BM25Okapi as _ExternalBM25Okapi
    _HAS_RANK_BM25 = True
except Exception:
    _ExternalBM25Okapi = None
    _HAS_RANK_BM25 = False
try:
    import faiss
    _HAS_FAISS = True
except Exception:
    faiss = None
    _HAS_FAISS = False

class _PureBM25Okapi:

    def __init__(self, corpus: Sequence[Sequence[str]], k1: float=1.5, b: float=0.75) -> None:
        self.k1 = float(k1)
        self.b = float(b)
        self.corpus_size = len(corpus)
        self.doc_freqs: List[Counter] = []
        self.doc_len = np.zeros(self.corpus_size, dtype=np.float32)
        nd: Counter = Counter()
        for idx, tokens in enumerate(corpus):
            tf = Counter(tokens)
            self.doc_freqs.append(tf)
            self.doc_len[idx] = len(tokens)
            for term in tf.keys():
                nd[term] += 1
        self.avgdl = float(np.mean(self.doc_len)) if self.corpus_size > 0 else 0.0
        self.idf: Dict[str, float] = {}
        idf_sum = 0.0
        negative_idfs: List[str] = []
        for word, freq in nd.items():
            idf = math.log(self.corpus_size - freq + 0.5) - math.log(freq + 0.5)
            self.idf[word] = idf
            idf_sum += idf
            if idf < 0:
                negative_idfs.append(word)
        average_idf = idf_sum / len(self.idf) if self.idf else 0.0
        eps = 0.25 * average_idf
        for word in negative_idfs:
            self.idf[word] = eps

    def get_scores(self, query_tokens: Sequence[str]) -> np.ndarray:
        scores = np.zeros(self.corpus_size, dtype=np.float64)
        if self.corpus_size == 0 or not query_tokens:
            return scores
        avgdl = self.avgdl if self.avgdl > 0 else 1.0
        for q in query_tokens:
            idf = self.idf.get(q)
            if idf is None:
                continue
            for idx, tf_map in enumerate(self.doc_freqs):
                freq = tf_map.get(q, 0)
                if freq <= 0:
                    continue
                dl = float(self.doc_len[idx])
                denom = freq + self.k1 * (1.0 - self.b + self.b * (dl / avgdl))
                scores[idx] += idf * (freq * (self.k1 + 1.0)) / denom
        return scores

class BM25Index:

    def __init__(self, k1: float=1.5, b: float=0.75) -> None:
        self.k1 = float(k1)
        self.b = float(b)
        self.doc_ids: List[str] = []
        self.tokenized_corpus: List[List[str]] = []
        self._bm25 = None

    def build_or_load(self, docs: Sequence[Dict[str, Any]], cache_dir: str, *, texts_override: Optional[Sequence[str]]=None, cache_tag: str='bm25') -> Tuple[bool, float]:
        t0 = time.perf_counter()
        texts = list(texts_override) if texts_override is not None else [get_index_text(d) for d in docs]
        fp = compute_docs_fingerprint(docs, extra=f'{cache_tag}|k1={self.k1}|b={self.b}|n={len(texts)}', texts_override=texts)
        cdir = ensure_dir(cache_dir)
        cache_path = cdir / f'{cache_tag}_{fp}.json'
        cache_hit = False
        if cache_path.exists():
            try:
                with open(cache_path, 'r', encoding='utf-8') as f:
                    saved = json.load(f)
                if saved.get('fingerprint') == fp and len(saved.get('tokenized_corpus', [])) == len(texts):
                    self.doc_ids = list(saved['doc_ids'])
                    self.tokenized_corpus = list(saved['tokenized_corpus'])
                    cache_hit = True
            except Exception:
                cache_hit = False
        if not cache_hit:
            self.doc_ids = [d['doc_id'] for d in docs]
            self.tokenized_corpus = [tokenize_chinese(t) for t in texts]
            try:
                with open(cache_path, 'w', encoding='utf-8') as f:
                    json.dump({'fingerprint': fp, 'doc_ids': self.doc_ids, 'tokenized_corpus': self.tokenized_corpus}, f, ensure_ascii=False)
            except Exception:
                pass
        if _HAS_RANK_BM25 and _ExternalBM25Okapi is not None:
            self._bm25 = _ExternalBM25Okapi(self.tokenized_corpus, k1=self.k1, b=self.b)
        else:
            self._bm25 = _PureBM25Okapi(self.tokenized_corpus, k1=self.k1, b=self.b)
        return (cache_hit, time.perf_counter() - t0)

    def score_all(self, query: str) -> np.ndarray:
        if self._bm25 is None or not self.tokenized_corpus:
            return np.zeros(0, dtype=np.float64)
        q_tokens = tokenize_chinese(query)
        return np.asarray(self._bm25.get_scores(q_tokens), dtype=np.float64)

    def search(self, query: str, top_k: int=5) -> List[Tuple[int, float]]:
        scores = self.score_all(query)
        if scores.size == 0:
            return []
        k = min(int(top_k), scores.size)
        order = np.argsort(-scores, kind='stable')[:k]
        return [(int(i), float(scores[i])) for i in order]

class DenseVectorIndex:

    def __init__(self, embedder: Optional[EmbeddingProvider]=None) -> None:
        self.embedder = embedder or EmbeddingProvider(mode='auto')
        self.doc_ids: List[str] = []
        self.embeddings: np.ndarray = np.zeros((0, 1), dtype=np.float32)
        self._faiss_index = None

    def build_or_load(self, docs: Sequence[Dict[str, Any]], cache_dir: str, *, texts_override: Optional[Sequence[str]]=None, cache_tag: str='dense') -> Tuple[bool, float]:
        t0 = time.perf_counter()
        texts = list(texts_override) if texts_override is not None else [get_index_text(d) for d in docs]
        fp = compute_docs_fingerprint(docs, extra=f'{cache_tag}|{self.embedder.fingerprint}|n={len(texts)}', texts_override=texts)
        cdir = ensure_dir(cache_dir)
        npy_path = cdir / f'{cache_tag}_{fp}.npy'
        meta_path = cdir / f'{cache_tag}_{fp}.meta.json'
        cache_hit = False
        if npy_path.exists() and meta_path.exists():
            try:
                with open(meta_path, 'r', encoding='utf-8') as f:
                    meta = json.load(f)
                arr = np.load(npy_path)
                if meta.get('fingerprint') == fp and arr.shape[0] == len(texts):
                    self.doc_ids = list(meta['doc_ids'])
                    self.embeddings = np.asarray(arr, dtype=np.float32)
                    cache_hit = True
            except Exception:
                cache_hit = False
        if not cache_hit:
            self.doc_ids = [d['doc_id'] for d in docs]
            self.embeddings = self.embedder.embed_texts(texts, normalize=True).astype(np.float32)
            try:
                np.save(npy_path, self.embeddings)
                with open(meta_path, 'w', encoding='utf-8') as f:
                    json.dump({'fingerprint': fp, 'embedder': self.embedder.fingerprint, 'doc_ids': self.doc_ids, 'shape': list(self.embeddings.shape)}, f, ensure_ascii=False)
            except Exception:
                pass
        self._faiss_index = None
        if _HAS_FAISS and faiss is not None and (self.embeddings.shape[0] > 0):
            dim = int(self.embeddings.shape[1])
            index = faiss.IndexFlatIP(dim)
            index.add(np.ascontiguousarray(self.embeddings, dtype=np.float32))
            self._faiss_index = index
        return (cache_hit, time.perf_counter() - t0)

    def score_all(self, query: str) -> np.ndarray:
        if self.embeddings.shape[0] == 0:
            return np.zeros(0, dtype=np.float64)
        q_vec = self.embedder.embed_query(query).astype(np.float32)
        scores = np.dot(self.embeddings, q_vec)
        return np.asarray(scores, dtype=np.float64)

    def search(self, query: str, top_k: int=5) -> List[Tuple[int, float]]:
        n = self.embeddings.shape[0]
        if n == 0:
            return []
        k = min(int(top_k), n)
        if self._faiss_index is not None:
            q_vec = self.embedder.embed_query(query).astype(np.float32).reshape(1, -1)
            scores, indices = self._faiss_index.search(np.ascontiguousarray(q_vec), k)
            out: List[Tuple[int, float]] = []
            for idx, sc in zip(indices[0], scores[0]):
                if int(idx) >= 0:
                    out.append((int(idx), float(sc)))
            return out
        scores = self.score_all(query)
        order = np.argsort(-scores, kind='stable')[:k]
        return [(int(i), float(scores[i])) for i in order]

def rrf_fuse(ranked_lists: Sequence[Sequence[Tuple[int, float]]], *, k: int=60, top_k: int=5) -> List[Tuple[int, float]]:
    fused: Dict[int, float] = {}
    for rlist in ranked_lists:
        for rank, (doc_idx, _) in enumerate(rlist, start=1):
            fused[doc_idx] = fused.get(doc_idx, 0.0) + 1.0 / (k + rank)
    ordered = sorted(fused.items(), key=lambda x: (-x[1], x[0]))
    return ordered[:top_k]

def _minmax_normalize(arr: np.ndarray) -> np.ndarray:
    if arr.size == 0:
        return arr.astype(np.float64)
    arr = np.asarray(arr, dtype=np.float64)
    mn = float(np.min(arr))
    mx = float(np.max(arr))
    span = mx - mn
    if span <= 1e-12:
        return np.zeros_like(arr, dtype=np.float64)
    return (arr - mn) / span

def minmax_weighted_fuse(dense_scores: np.ndarray, sparse_scores: np.ndarray, *, dense_weight: float=0.6, sparse_weight: float=0.4, top_k: int=5) -> List[Tuple[int, float]]:
    if dense_scores.size == 0:
        return []
    d_norm = _minmax_normalize(dense_scores)
    s_norm = _minmax_normalize(sparse_scores)
    combined = float(dense_weight) * d_norm + float(sparse_weight) * s_norm
    k = min(int(top_k), combined.size)
    order = np.argsort(-combined, kind='stable')[:k]
    return [(int(i), float(combined[i])) for i in order]

class R1_BM25RAG(BaseRAGMethod):
    method_id = 'R1'
    name = 'BM25RAG'

    def __init__(self, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self.bm25 = BM25Index(k1=float(self.config.get('bm25_k1', self.config.get('k1', 1.5))), b=float(self.config.get('bm25_b', self.config.get('b', 0.75))))

    def build_index(self, docs: List[Any], cache_dir: str, llm_client: Optional[UnifiedLLMClient]=None) -> Dict[str, Any]:
        self._register_docs(docs)
        cache_hit, elapsed = self.bm25.build_or_load(self.docs, cache_dir, cache_tag='r1_bm25')
        self.index_stats = make_index_audit(index_time_sec=elapsed, num_docs=len(self.docs), cache_hit=cache_hit)
        return self.index_stats

    def retrieve(self, case: Any, top_k: int=5) -> RetrievalTrace:
        t0 = time.perf_counter()
        query = build_case_query_text(case)
        hits = self.bm25.search(query, top_k=top_k)
        chunks = [self._make_chunk(self.docs[i], sc, reason='BM25词法匹配') for i, sc in hits]
        return RetrievalTrace(method_id=self.method_id, query=query, chunks=chunks, retrieval_latency_sec=time.perf_counter() - t0, diagnostics={'backend': 'rank_bm25' if _HAS_RANK_BM25 else 'pure_bm25'})

class R2_SemanticDenseRAG(BaseRAGMethod):
    method_id = 'R2'
    name = 'SemanticDenseRAG'

    def __init__(self, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self.dense = DenseVectorIndex(embedder=self.embedder)

    def build_index(self, docs: List[Any], cache_dir: str, llm_client: Optional[UnifiedLLMClient]=None) -> Dict[str, Any]:
        self._register_docs(docs)
        cache_hit, elapsed = self.dense.build_or_load(self.docs, cache_dir, cache_tag='r2_dense')
        self.index_stats = make_index_audit(index_time_sec=elapsed, num_docs=len(self.docs), cache_hit=cache_hit)
        return self.index_stats

    def retrieve(self, case: Any, top_k: int=5) -> RetrievalTrace:
        t0 = time.perf_counter()
        query = build_case_query_text(case)
        hits = self.dense.search(query, top_k=top_k)
        chunks = [self._make_chunk(self.docs[i], sc, reason='稠密语义检索') for i, sc in hits]
        return RetrievalTrace(method_id=self.method_id, query=query, chunks=chunks, retrieval_latency_sec=time.perf_counter() - t0, diagnostics={'backend': 'faiss' if self.dense._faiss_index is not None else 'numpy_cosine'})

class R3_RRFRAG(BaseRAGMethod):
    method_id = 'R3'
    name = 'RRFRAG'

    def __init__(self, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self.bm25 = BM25Index()
        self.dense = DenseVectorIndex(embedder=self.embedder)
        self.rrf_k = int(self.config.get('rrf_k', 60))
        self.candidate_pool = int(self.config.get('candidate_pool', 40))

    def build_index(self, docs: List[Any], cache_dir: str, llm_client: Optional[UnifiedLLMClient]=None) -> Dict[str, Any]:
        self._register_docs(docs)
        hit_b, t_b = self.bm25.build_or_load(self.docs, cache_dir, cache_tag='shared_bm25')
        hit_d, t_d = self.dense.build_or_load(self.docs, cache_dir, cache_tag='shared_dense')
        self.index_stats = make_index_audit(index_time_sec=t_b + t_d, num_docs=len(self.docs), cache_hit=hit_b and hit_d)
        return self.index_stats

    def retrieve(self, case: Any, top_k: int=5) -> RetrievalTrace:
        t0 = time.perf_counter()
        query = build_case_query_text(case)
        pool = max(self.candidate_pool, top_k * 4)
        bm25_hits = self.bm25.search(query, top_k=pool)
        dense_hits = self.dense.search(query, top_k=pool)
        fused = rrf_fuse([bm25_hits, dense_hits], k=self.rrf_k, top_k=top_k)
        chunks = [self._make_chunk(self.docs[i], sc, reason=f'RRF(k={self.rrf_k})融合') for i, sc in fused]
        return RetrievalTrace(method_id=self.method_id, query=query, chunks=chunks, retrieval_latency_sec=time.perf_counter() - t0, diagnostics={'rrf_k': self.rrf_k})

class R4_WeightedHybridRAG(BaseRAGMethod):
    method_id = 'R4'
    name = 'WeightedHybridRAG'

    def __init__(self, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self.bm25 = BM25Index()
        self.dense = DenseVectorIndex(embedder=self.embedder)
        self.dense_weight = float(self.config.get('alpha_dense', self.config.get('dense_weight', 0.6)))
        self.sparse_weight = float(self.config.get('beta_sparse', self.config.get('sparse_weight', 0.4)))

    def build_index(self, docs: List[Any], cache_dir: str, llm_client: Optional[UnifiedLLMClient]=None) -> Dict[str, Any]:
        self._register_docs(docs)
        hit_b, t_b = self.bm25.build_or_load(self.docs, cache_dir, cache_tag='shared_bm25')
        hit_d, t_d = self.dense.build_or_load(self.docs, cache_dir, cache_tag='shared_dense')
        self.index_stats = make_index_audit(index_time_sec=t_b + t_d, num_docs=len(self.docs), cache_hit=hit_b and hit_d)
        return self.index_stats

    def retrieve(self, case: Any, top_k: int=5) -> RetrievalTrace:
        t0 = time.perf_counter()
        query = build_case_query_text(case)
        d_scores = self.dense.score_all(query)
        s_scores = self.bm25.score_all(query)
        fused = minmax_weighted_fuse(d_scores, s_scores, dense_weight=self.dense_weight, sparse_weight=self.sparse_weight, top_k=top_k)
        chunks = [self._make_chunk(self.docs[i], sc, reason=f'MinMax加权融合({self.dense_weight:.1f}Dense+{self.sparse_weight:.1f}BM25)') for i, sc in fused]
        return RetrievalTrace(method_id=self.method_id, query=query, chunks=chunks, retrieval_latency_sec=time.perf_counter() - t0, diagnostics={'dense_weight': self.dense_weight, 'sparse_weight': self.sparse_weight})

class R5_HybridRerankRAG(BaseRAGMethod):
    method_id = 'R5'
    name = 'HybridRerankRAG'

    def __init__(self, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self.bm25 = BM25Index()
        self.dense = DenseVectorIndex(embedder=self.embedder)
        self.coarse_top_k = int(self.config.get('coarse_top_k', 20))
        self.coarse_fusion = str(self.config.get('fusion', self.config.get('coarse_fusion', 'rrf'))).lower()
        self.dense_weight = float(self.config.get('alpha_dense', self.config.get('dense_weight', 0.6)))
        self.sparse_weight = float(self.config.get('beta_sparse', self.config.get('sparse_weight', 0.4)))
        self.rrf_k = int(self.config.get('rrf_k', 60))

    def build_index(self, docs: List[Any], cache_dir: str, llm_client: Optional[UnifiedLLMClient]=None) -> Dict[str, Any]:
        self._register_docs(docs)
        hit_b, t_b = self.bm25.build_or_load(self.docs, cache_dir, cache_tag='shared_bm25')
        hit_d, t_d = self.dense.build_or_load(self.docs, cache_dir, cache_tag='shared_dense')
        self.index_stats = make_index_audit(index_time_sec=t_b + t_d, num_docs=len(self.docs), cache_hit=hit_b and hit_d)
        return self.index_stats

    def retrieve(self, case: Any, top_k: int=5) -> RetrievalTrace:
        t0 = time.perf_counter()
        query = build_case_query_text(case)
        coarse_k = max(self.coarse_top_k, top_k)
        if self.coarse_fusion == 'rrf':
            b_hits = self.bm25.search(query, top_k=coarse_k * 2)
            d_hits = self.dense.search(query, top_k=coarse_k * 2)
            coarse_hits = rrf_fuse([b_hits, d_hits], k=self.rrf_k, top_k=coarse_k)
        else:
            d_scores = self.dense.score_all(query)
            s_scores = self.bm25.score_all(query)
            coarse_hits = minmax_weighted_fuse(d_scores, s_scores, dense_weight=self.dense_weight, sparse_weight=self.sparse_weight, top_k=coarse_k)
        cand_indices = [idx for idx, _ in coarse_hits]
        cand_texts = [get_index_text(self.docs[idx]) for idx in cand_indices]
        reranked = self.dense.embedder.rerank(query, cand_texts, top_k=top_k)
        chunks: List[RetrievedChunk] = []
        for local_i, r_score in reranked:
            doc_idx = cand_indices[local_i]
            chunks.append(self._make_chunk(self.docs[doc_idx], r_score, reason=f'混合粗排Top-{len(cand_indices)}+CrossEncoder精排'))
        return RetrievalTrace(method_id=self.method_id, query=query, chunks=chunks, retrieval_latency_sec=time.perf_counter() - t0, diagnostics={'coarse_fusion': self.coarse_fusion, 'coarse_candidates': len(cand_indices), 'reranker_mode': self.dense.embedder.mode})
