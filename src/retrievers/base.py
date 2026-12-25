from __future__ import annotations
import hashlib
import inspect
import json
import os
import re
import threading
import time
from abc import ABC, abstractmethod
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Tuple, Union
from src.llm_client import PURE_TCM_REQUIRED_KEYS, PURE_TCM_SYSTEM_PROMPT, EmbeddingProvider, LLMResponse, UnifiedLLMClient, build_pure_tcm_user_prompt, build_safety_revision_prompt
try:
    import jieba
    _HAS_JIEBA = True
except Exception:
    jieba = None
    _HAS_JIEBA = False

def get_field(obj: Any, key: str, default: Any=None) -> Any:
    if obj is None:
        return default
    if isinstance(obj, dict):
        return obj.get(key, default)
    return getattr(obj, key, default)

def normalize_doc(doc: Any) -> Dict[str, Any]:
    doc_id = str(get_field(doc, 'doc_id', '') or '')
    text = str(get_field(doc, 'text', '') or '')
    parent_id = get_field(doc, 'parent_id', None)
    parent_text = get_field(doc, 'parent_text', None)
    source_type = str(get_field(doc, 'source_type', 'pbk_case') or 'pbk_case')
    metadata = get_field(doc, 'metadata', None) or {}
    if not isinstance(metadata, dict):
        metadata = dict(metadata) if hasattr(metadata, 'items') else {}
    return {'doc_id': doc_id, 'text': text, 'parent_id': str(parent_id) if parent_id not in (None, '') else doc_id, 'parent_text': str(parent_text) if parent_text not in (None, '') else text, 'source_type': source_type, 'metadata': dict(metadata)}

def normalize_case(case: Any) -> Dict[str, Any]:
    metadata = get_field(case, 'metadata', None) or {}
    if not isinstance(metadata, dict):
        metadata = dict(metadata) if hasattr(metadata, 'items') else {}
    wm_ctx = get_field(case, 'wm_context_dict', None) or {}
    if not isinstance(wm_ctx, dict):
        wm_ctx = dict(wm_ctx) if hasattr(wm_ctx, 'items') else {}
    query_text = str(get_field(case, 'query_text', get_field(case, 'query', '')) or '')
    history_summary = str(get_field(case, 'history_summary', '') or '')
    return {'sample_id': str(get_field(case, 'sample_id', get_field(case, 'query_id', 'unknown')) or 'unknown'), 'patient_uid': get_field(case, 'patient_uid', metadata.get('patient_uid')), 'visit_seq': get_field(case, 'visit_seq', metadata.get('visit_seq')), 'query_text': query_text, 'history_summary': history_summary, 'wm_context_dict': dict(wm_ctx), 'metadata': dict(metadata)}
_RETRIEVAL_NEG_SYMPTOM_RE = re.compile('(?:^|[，,；;。])\\s*(?:无(?:胸闷|咳嗽|咳痰|咳血|咯血|胸痛|腰背痛|气短|乏力|汗出|盗汗|自汗|口干|口渴|咽干痛|咽痛|腰酸|发热|头晕|头痛|恶心|呕吐|腹痛|腹胀|水肿|皮疹)|(?:纳佳|食纳可|睡眠好|眠可|大便正常|小便正常|二便调|二便正常))(?=[，,；;。]|$)')

def clean_clinical_retrieval_text(text: str) -> str:
    raw = str(text or '').strip()
    if not raw:
        return ''
    work = raw
    for marker in ('【患者基本特征', '【本次就诊信息】', '【主诉】', '【刻下症'):
        idx = work.find(marker)
        if idx > 0 and ('前诊摘要】' in work[:idx] or '【既往病史基线' in work[:idx]):
            work = work[idx:]
            break
    out_lines: List[str] = []
    for ln in work.splitlines():
        s = ln.strip()
        if not s:
            continue
        if s.startswith('【第') and '前诊摘要】' in s or s.startswith('【早期诊疗概览】') or s.startswith('【既往病史基线'):
            continue
        s = _RETRIEVAL_NEG_SYMPTOM_RE.sub('', s)
        s = re.sub('[，,；;]{2,}', '，', s).strip(' ，,；;')
        if s:
            out_lines.append(s)
    cleaned = '\n'.join(out_lines).strip()
    return cleaned if len(cleaned) >= 15 else raw

def _dedup_chunks_by_patient(chunks: Sequence[RetrievedChunk], max_pbk_cases: int=15) -> List[RetrievedChunk]:
    seen_patients: Set[str] = set()
    kept: List[RetrievedChunk] = []
    pbk_count = 0
    for ch in chunks:
        if str(ch.source_type or '') != 'pbk_case':
            kept.append(ch)
            continue
        if pbk_count >= max_pbk_cases:
            continue
        meta = ch.metadata if isinstance(ch.metadata, dict) else {}
        puid = str(meta.get('patient_uid') or '').strip()
        if not puid:
            m = re.match('^(.+)_V\\d+', str(ch.doc_id or ''))
            puid = m.group(1) if m else str(ch.doc_id or '')
        if puid in seen_patients:
            continue
        seen_patients.add(puid)
        kept.append(ch)
        pbk_count += 1
    return kept

def get_index_text(doc: Dict[str, Any]) -> str:
    meta = doc.get('metadata') or {}
    stype = str(doc.get('source_type') or 'pbk_case')
    cstrat = str(meta.get('chunk_strategy') or '')
    doc_id = str(doc.get('doc_id') or '')
    if stype == 'pbk_case' and cstrat not in ('C-Fixed', 'C-Semantic') and ('#' not in doc_id) and meta.get('retrieval_text'):
        return clean_clinical_retrieval_text(str(meta['retrieval_text']))
    return str(doc.get('text') or '').strip()

def build_case_query_text(case: Any, include_history: bool=False, include_wm: bool=True) -> str:
    c = normalize_case(case)
    parts: List[str] = []
    if c['query_text'].strip():
        parts.append(clean_clinical_retrieval_text(c['query_text']))
    if include_history and c['history_summary'].strip():
        parts.append(f"病史摘要: {clean_clinical_retrieval_text(c['history_summary'])}")
    if include_wm and c['wm_context_dict']:
        wm_items = []
        for k, v in c['wm_context_dict'].items():
            if v is None or v == '' or v == []:
                continue
            if isinstance(v, (list, tuple)):
                v_str = '、'.join((str(x) for x in v if x))
            else:
                v_str = str(v)
            if v_str:
                wm_items.append(f'{k}:{v_str}')
        if wm_items:
            parts.append('西医背景: ' + '; '.join(wm_items))
    return '\n'.join(parts).strip()

def tokenize_chinese(text: str) -> List[str]:
    if not text:
        return []
    cleaned = str(text).strip().lower()
    if _HAS_JIEBA and jieba is not None:
        raw_tokens = jieba.lcut(cleaned, cut_all=False)
        tokens = [t.strip() for t in raw_tokens if t.strip() and (not re.fullmatch('[\\W_]+', t))]
        if tokens:
            return tokens
    tokens: List[str] = []
    for seg in re.findall('[a-z0-9_.\\-]+|[\\u4e00-\\u9fff]+', cleaned):
        if re.fullmatch('[a-z0-9_.\\-]+', seg):
            tokens.append(seg)
        else:
            n = len(seg)
            if n == 1:
                tokens.append(seg)
            else:
                for i in range(n):
                    tokens.append(seg[i])
                    if i + 2 <= n:
                        tokens.append(seg[i:i + 2])
    return tokens

def ensure_dir(path: Union[str, Path]) -> Path:
    p = Path(path)
    p.mkdir(parents=True, exist_ok=True)
    return p

def compute_docs_fingerprint(docs: Sequence[Dict[str, Any]], extra: str='', texts_override: Optional[Sequence[str]]=None) -> str:
    h = hashlib.sha256()
    h.update(f'count={len(docs)}|extra={extra}\n'.encode('utf-8'))
    for i, d in enumerate(docs):
        doc_id = str(d.get('doc_id', ''))
        stype = str(d.get('source_type', ''))
        txt = str(texts_override[i]) if texts_override is not None and i < len(texts_override) else str(d.get('text', ''))
        th = hashlib.sha1(txt.encode('utf-8', errors='ignore')).hexdigest()[:12]
        h.update(f'{doc_id}|{stype}|{len(txt)}|{th}\n'.encode('utf-8'))
    return h.hexdigest()[:16]

def make_index_audit(*, index_time_sec: float, index_tokens_in: int=0, index_tokens_out: int=0, num_docs: int=0, num_nodes: int=0, num_edges: int=0, cache_hit: bool=False) -> Dict[str, Any]:
    return {'index_time_sec': round(float(index_time_sec), 4), 'index_tokens_in': int(index_tokens_in), 'index_tokens_out': int(index_tokens_out), 'num_docs': int(num_docs), 'num_nodes': int(num_nodes), 'num_edges': int(num_edges), 'cache_hit': bool(cache_hit)}

@dataclass
class RetrievedChunk:
    doc_id: str
    text: str
    score: float
    source_type: str = 'pbk_case'
    parent_id: Optional[str] = None
    parent_text: Optional[str] = None
    metadata: Dict[str, Any] = field(default_factory=dict)
    retrieval_reason: str = ''

    def to_dict(self) -> Dict[str, Any]:
        return {'doc_id': self.doc_id, 'text': self.text, 'score': round(float(self.score), 6), 'source_type': self.source_type, 'parent_id': self.parent_id, 'metadata': self.metadata, 'retrieval_reason': self.retrieval_reason}

@dataclass
class RetrievalTrace:
    method_id: str
    query: str
    chunks: List[RetrievedChunk] = field(default_factory=list)
    retrieval_latency_sec: float = 0.0
    extra_llm_prompt_tokens: int = 0
    extra_llm_completion_tokens: int = 0
    extra_llm_calls: int = 0
    sub_queries: List[str] = field(default_factory=list)
    diagnostics: Dict[str, Any] = field(default_factory=dict)

    @property
    def doc_ids(self) -> List[str]:
        return [c.doc_id for c in self.chunks]

    @property
    def total_extra_tokens(self) -> int:
        return int(self.extra_llm_prompt_tokens) + int(self.extra_llm_completion_tokens)

    def to_dict(self) -> Dict[str, Any]:
        return {'method_id': self.method_id, 'query': self.query, 'doc_ids': self.doc_ids, 'chunks': [c.to_dict() for c in self.chunks], 'retrieval_latency_sec': round(float(self.retrieval_latency_sec), 4), 'extra_llm_prompt_tokens': int(self.extra_llm_prompt_tokens), 'extra_llm_completion_tokens': int(self.extra_llm_completion_tokens), 'extra_llm_calls': int(self.extra_llm_calls), 'sub_queries': list(self.sub_queries), 'diagnostics': self.diagnostics}

@dataclass
class CasePrediction:
    sample_id: str
    method_id: str
    prediction_json: Optional[Dict[str, Any]]
    raw_response: str
    parse_success: bool
    parse_error: str
    retry_count: int
    retrieval_trace: RetrievalTrace
    generation_latency_sec: float
    total_latency_sec: float
    gen_prompt_tokens: int
    gen_completion_tokens: int
    total_prompt_tokens: int
    total_completion_tokens: int
    cited_doc_ids: List[str] = field(default_factory=list)
    guardrail_triggered: bool = False
    guardrail_revised: bool = False
    guardrail_report: Optional[Dict[str, Any]] = None
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {'sample_id': self.sample_id, 'method_id': self.method_id, 'prediction_json': self.prediction_json, 'raw_response': self.raw_response, 'parse_success': self.parse_success, 'parse_error': self.parse_error, 'retry_count': self.retry_count, 'retrieval_trace': self.retrieval_trace.to_dict(), 'generation_latency_sec': round(float(self.generation_latency_sec), 4), 'total_latency_sec': round(float(self.total_latency_sec), 4), 'gen_prompt_tokens': int(self.gen_prompt_tokens), 'gen_completion_tokens': int(self.gen_completion_tokens), 'total_prompt_tokens': int(self.total_prompt_tokens), 'total_completion_tokens': int(self.total_completion_tokens), 'cited_doc_ids': list(self.cited_doc_ids), 'guardrail_triggered': self.guardrail_triggered, 'guardrail_revised': self.guardrail_revised, 'guardrail_report': self.guardrail_report, 'metadata': self.metadata}

def _invoke_safety_guardrail(safety_guardrail: Any, case: Any, prediction_json: Optional[Dict[str, Any]], trace: RetrievalTrace) -> Dict[str, Any]:
    if safety_guardrail is None or prediction_json is None:
        return {'passed': True, 'violations': [], 'raw': None}
    fn: Optional[Callable[..., Any]] = None
    if callable(safety_guardrail):
        fn = safety_guardrail
    else:
        for attr in ('check', 'audit', 'evaluate', 'validate', 'review'):
            cand = getattr(safety_guardrail, attr, None)
            if callable(cand):
                fn = cand
                break
    if fn is None:
        return {'passed': True, 'violations': [], 'raw': None}
    try:
        sig = inspect.signature(fn)
        params = [p for p in sig.parameters.values() if p.kind in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)]
        has_varargs = any((p.kind == inspect.Parameter.VAR_POSITIONAL for p in sig.parameters.values()))
        if has_varargs or len(params) >= 3:
            res = fn(case, prediction_json, trace)
        elif len(params) == 2:
            res = fn(case, prediction_json)
        else:
            res = fn(prediction_json)
    except TypeError:
        res = fn(case, prediction_json, trace)
    if isinstance(res, bool):
        return {'passed': res, 'violations': [] if res else ['safety_guardrail_failed'], 'raw': res}
    if isinstance(res, dict):
        passed = res.get('passed', res.get('is_safe', res.get('safe', None)))
        violations = list(res.get('violations', res.get('issues', res.get('errors', []))) or [])
        if passed is None:
            passed = len(violations) == 0
        return {'passed': bool(passed), 'violations': [str(v) for v in violations], 'raw': res}
    passed = getattr(res, 'passed', getattr(res, 'is_safe', getattr(res, 'safe', None)))
    violations = list(getattr(res, 'violations', getattr(res, 'issues', [])) or [])
    if passed is None:
        passed = len(violations) == 0
    return {'passed': bool(passed), 'violations': [str(v) for v in violations], 'raw': str(res)}

class BaseRAGMethod(ABC):
    method_id: str = 'BASE'
    name: str = 'BaseRAGMethod'

    def __init__(self, method_id: Optional[str]=None, config: Optional[Dict[str, Any]]=None, embedder: Optional[EmbeddingProvider]=None, graph_llm_client: Optional[UnifiedLLMClient]=None) -> None:
        if method_id:
            self.method_id = method_id
        self.config: Dict[str, Any] = dict(config or {})
        self.embedder: Optional[EmbeddingProvider] = embedder
        self.graph_llm_client: Optional[UnifiedLLMClient] = graph_llm_client
        self.docs: List[Dict[str, Any]] = []
        self.doc_map: Dict[str, Dict[str, Any]] = {}
        self.index_stats: Dict[str, Any] = {}
        self._tls = threading.local()

    @property
    def _runtime_llm_client(self) -> Optional[UnifiedLLMClient]:
        return getattr(self._tls, 'llm_client', None)

    @_runtime_llm_client.setter
    def _runtime_llm_client(self, value: Optional[UnifiedLLMClient]) -> None:
        self._tls.llm_client = value

    def _register_docs(self, docs: Sequence[Any]) -> List[Dict[str, Any]]:
        self.docs = [normalize_doc(d) for d in docs]
        self.doc_map = {d['doc_id']: d for d in self.docs}
        return self.docs

    def _make_chunk(self, doc: Dict[str, Any], score: float, *, text_override: Optional[str]=None, reason: str='') -> RetrievedChunk:
        return RetrievedChunk(doc_id=doc['doc_id'], text=text_override if text_override is not None else doc['text'], score=float(score), source_type=doc.get('source_type', 'pbk_case'), parent_id=doc.get('parent_id'), parent_text=doc.get('parent_text'), metadata=dict(doc.get('metadata', {})), retrieval_reason=reason)

    @abstractmethod
    def build_index(self, docs: List[Any], cache_dir: str, llm_client: Optional[UnifiedLLMClient]=None) -> Dict[str, Any]:
        pass

    @abstractmethod
    def retrieve(self, case: Any, top_k: int=5) -> RetrievalTrace:
        pass

    def extra_prompt_instructions(self, case: Any, trace: RetrievalTrace) -> Optional[str]:
        return None

    def post_generate_hook(self, case: Any, prediction_json: Optional[Dict[str, Any]], trace: RetrievalTrace, llm_client: UnifiedLLMClient) -> Tuple[Optional[Dict[str, Any]], Dict[str, Any]]:
        return (prediction_json, {})

    def run_case(self, case: Any, llm_client: UnifiedLLMClient, top_k: int=5, safety_guardrail: Any=None) -> CasePrediction:
        t_start = time.perf_counter()
        infer_case = case.to_inference_case() if hasattr(case, 'to_inference_case') else case
        norm_case = normalize_case(infer_case)
        prev_client = self._runtime_llm_client
        self._runtime_llm_client = llm_client
        try:
            if self.method_id not in ('B0', 'B1'):
                pool_k = max(int(top_k) * 5, 36)
                trace = self.retrieve(infer_case, top_k=pool_k)
                if trace.chunks:
                    trace.chunks = _dedup_chunks_by_patient(trace.chunks, max_pbk_cases=max(int(top_k), 15))
            else:
                trace = self.retrieve(infer_case, top_k=top_k)
        finally:
            self._runtime_llm_client = prev_client
        extra_instr = self.extra_prompt_instructions(infer_case, trace)
        user_prompt = build_pure_tcm_user_prompt(infer_case, retrieved_chunks=trace.chunks, extra_instructions=extra_instr)
        gen_resp: LLMResponse = llm_client.generate_json(PURE_TCM_SYSTEM_PROMPT, user_prompt, required_keys=PURE_TCM_REQUIRED_KEYS)
        pred_json = gen_resp.parsed_json
        raw_response = gen_resp.content
        parse_success = gen_resp.parse_success
        parse_error = gen_resp.parse_error
        retry_count = gen_resp.retry_count
        gen_prompt_tok = gen_resp.prompt_tokens
        gen_comp_tok = gen_resp.completion_tokens
        gen_latency = gen_resp.latency_sec
        hook_meta: Dict[str, Any] = {}
        if pred_json is not None:
            pred_json, hook_meta = self.post_generate_hook(case, pred_json, trace, llm_client)
        guardrail_triggered = False
        guardrail_revised = False
        guardrail_report: Optional[Dict[str, Any]] = None
        if safety_guardrail is not None and pred_json is not None:
            check_res = _invoke_safety_guardrail(safety_guardrail, infer_case, pred_json, trace)
            guardrail_report = check_res
            if not check_res.get('passed', True):
                guardrail_triggered = True
                rev_prompt = build_safety_revision_prompt(pred_json, check_res.get('violations', []), retrieved_chunks=trace.chunks, case=infer_case)
                rev_resp = llm_client.generate_json(PURE_TCM_SYSTEM_PROMPT, rev_prompt, required_keys=PURE_TCM_REQUIRED_KEYS)
                gen_prompt_tok += rev_resp.prompt_tokens
                gen_comp_tok += rev_resp.completion_tokens
                gen_latency += rev_resp.latency_sec
                retry_count += rev_resp.retry_count
                if rev_resp.parse_success and rev_resp.parsed_json is not None:
                    pred_json = rev_resp.parsed_json
                    raw_response = rev_resp.content
                    parse_success = True
                    parse_error = ''
                    guardrail_revised = True
                    pred_json, rev_hook_meta = self.post_generate_hook(infer_case, pred_json, trace, llm_client)
                    if rev_hook_meta:
                        hook_meta = rev_hook_meta
                    post_check = _invoke_safety_guardrail(safety_guardrail, infer_case, pred_json, trace)
                    guardrail_report = {'initial_check': check_res, 'post_revision_check': post_check, 'passed': post_check.get('passed', True)}
        cited_ids: List[str] = []
        if isinstance(pred_json, dict) and isinstance(pred_json.get('cited_doc_ids'), list):
            cited_ids = [str(x) for x in pred_json['cited_doc_ids'] if str(x).strip()]
        total_latency = time.perf_counter() - t_start
        total_prompt = gen_prompt_tok + trace.extra_llm_prompt_tokens
        total_comp = gen_comp_tok + trace.extra_llm_completion_tokens
        pred_meta = dict(norm_case.get('metadata', {}))
        if hook_meta:
            pred_meta['post_generate_hook'] = hook_meta
        return CasePrediction(sample_id=norm_case['sample_id'], method_id=self.method_id, prediction_json=pred_json, raw_response=raw_response, parse_success=parse_success, parse_error=parse_error, retry_count=retry_count, retrieval_trace=trace, generation_latency_sec=gen_latency, total_latency_sec=total_latency, gen_prompt_tokens=gen_prompt_tok, gen_completion_tokens=gen_comp_tok, total_prompt_tokens=total_prompt, total_completion_tokens=total_comp, cited_doc_ids=cited_ids, guardrail_triggered=guardrail_triggered, guardrail_revised=guardrail_revised, guardrail_report=guardrail_report, metadata=pred_meta)

class NoRAGBaseline(BaseRAGMethod):
    method_id = 'B0'
    name = 'NoRAGBaseline'

    def build_index(self, docs: List[Any], cache_dir: str, llm_client: Optional[UnifiedLLMClient]=None) -> Dict[str, Any]:
        t0 = time.perf_counter()
        self._register_docs(docs)
        self.index_stats = make_index_audit(index_time_sec=time.perf_counter() - t0, num_docs=len(self.docs), cache_hit=True)
        return self.index_stats

    def retrieve(self, case: Any, top_k: int=5) -> RetrievalTrace:
        t0 = time.perf_counter()
        query = build_case_query_text(case)
        return RetrievalTrace(method_id=self.method_id, query=query, chunks=[], retrieval_latency_sec=time.perf_counter() - t0, diagnostics={'mode': 'no_rag'})

class SnapshotRegressionGate:

    def __init__(self, queries_source: Union[str, Path, Sequence[Dict[str, Any]]], top_k: int=5, min_hit_rate: float=0.75) -> None:
        self.top_k = int(top_k)
        self.min_hit_rate = float(min_hit_rate)
        if isinstance(queries_source, (str, Path)):
            self.source_path: Optional[str] = str(queries_source)
            with open(queries_source, 'r', encoding='utf-8') as f:
                data = json.load(f)
            if isinstance(data, dict) and 'queries' in data:
                self.queries = list(data['queries'])
            elif isinstance(data, list):
                self.queries = list(data)
            else:
                raise ValueError(f'Unsupported regression query JSON structure in {queries_source}')
        else:
            self.source_path = None
            self.queries = [dict(q) for q in queries_source]

    def evaluate(self, retriever: BaseRAGMethod, audit_log_path: Optional[Union[str, Path]]=None) -> Dict[str, Any]:
        t0 = time.perf_counter()
        details: List[Dict[str, Any]] = []
        failures: List[Dict[str, Any]] = []
        hits = 0
        rr_sum = 0.0
        recall_sum = 0.0
        for idx, item in enumerate(self.queries):
            qid = str(item.get('query_id', item.get('sample_id', f'reg_{idx:02d}')))
            expected_raw = item.get('expected_doc_ids') or item.get('expected_docs') or item.get('gold_doc_ids') or []
            if isinstance(expected_raw, str):
                expected = [expected_raw]
            else:
                expected = [str(x) for x in expected_raw if str(x).strip()]
            expected_set = set(expected)
            eval_case = {'sample_id': qid, 'patient_uid': item.get('patient_uid'), 'visit_seq': item.get('visit_seq'), 'query_text': item.get('query_text', item.get('query', '')), 'history_summary': item.get('history_summary', ''), 'wm_context_dict': item.get('wm_context_dict', {}), 'metadata': item.get('metadata', {})}
            trace = retriever.retrieve(eval_case, top_k=self.top_k)
            retrieved_ids = trace.doc_ids[:self.top_k]
            retrieved_parents = [str(c.parent_id or c.doc_id).split('#')[0] for c in trace.chunks[:self.top_k]]
            expected_parents = {e.split('#')[0] for e in expected_set}
            matched = [d for d, p in zip(retrieved_ids, retrieved_parents) if d in expected_set or p in expected_parents]
            is_hit = len(matched) > 0 if expected_set else True
            if is_hit:
                hits += 1
            rr = 0.0
            for rank, (d, p) in enumerate(zip(retrieved_ids, retrieved_parents), start=1):
                if d in expected_set or p in expected_parents:
                    rr = 1.0 / rank
                    break
            rr_sum += rr
            matched_parents = {p for d, p in zip(retrieved_ids, retrieved_parents) if d in expected_set or p in expected_parents}
            recall = len(matched_parents) / len(expected_parents) if expected_parents else 1.0
            recall_sum += recall
            record = {'query_id': qid, 'expected_doc_ids': expected, 'retrieved_doc_ids': retrieved_ids, 'matched_doc_ids': matched, 'hit': is_hit, 'reciprocal_rank': round(rr, 4), 'recall_at_k': round(recall, 4), 'latency_sec': round(trace.retrieval_latency_sec, 4)}
            details.append(record)
            if not is_hit:
                failures.append(record)
        total = len(self.queries)
        hit_rate = hits / total if total > 0 else 0.0
        mrr = rr_sum / total if total > 0 else 0.0
        mean_recall = recall_sum / total if total > 0 else 0.0
        passed = hit_rate >= self.min_hit_rate
        report = {'gate': 'SnapshotRegressionGate', 'method_id': retriever.method_id, 'source_path': self.source_path, 'top_k': self.top_k, 'total_queries': total, 'hits': hits, 'hit_rate': round(hit_rate, 4), 'mrr_at_k': round(mrr, 4), 'mean_recall_at_k': round(mean_recall, 4), 'min_hit_rate': self.min_hit_rate, 'passed': passed, 'elapsed_sec': round(time.perf_counter() - t0, 4), 'num_failures': len(failures), 'failures': failures, 'details': details}
        if audit_log_path is not None:
            out_path = Path(audit_log_path)
            out_path.parent.mkdir(parents=True, exist_ok=True)
            with open(out_path, 'w', encoding='utf-8') as f:
                json.dump(report, f, ensure_ascii=False, indent=2)
        return report
