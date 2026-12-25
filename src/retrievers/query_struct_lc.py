from __future__ import annotations
import json
import re
import time
from collections import defaultdict
from typing import Any, Dict, List, Optional, Sequence, Tuple
from src.llm_client import UnifiedLLMClient
from src.retrievers.base import BaseRAGMethod, RetrievalTrace, RetrievedChunk, build_case_query_text, compute_docs_fingerprint, ensure_dir, make_index_audit, normalize_case
from src.retrievers.lexical_dense import BM25Index, DenseVectorIndex, rrf_fuse
_R6_DECOMP_SYSTEM = '[TASK:QUERY_DECOMP]\n你是中西医结合肺癌检索规划器。请将患者临床信息拆分为两条互补检索子查询，并按需生成简短假设性参考片段（HyDE）。\n仅输出严格 JSON 对象，字段如下：\n{\n  "wm_safety_query": "聚焦西医病理分期、靶向/免疫/化疗/放疗阶段与安全红旗禁忌的检索词",\n  "tcm_syndrome_query": "聚焦中医四诊舌脉症状、辨证证型与朴炳奎肺癌方药加减的检索词",\n  "hyde_wm_passage": "100字以内假设性西医协同安全规范片段",\n  "hyde_tcm_passage": "120字以内假设性朴炳奎肺癌辨证处方病案片段"\n}'

def _deterministic_clinical_decomp(case: Any) -> Dict[str, str]:
    c = normalize_case(case)
    q = c['query_text']
    hist = c['history_summary']
    wm = c['wm_context_dict']
    wm_parts: List[str] = []
    for k, v in wm.items():
        if v:
            wm_parts.append(f'{k} {v}')
    wm_terms = re.findall('(?:肺腺癌|肺鳞癌|小细胞肺癌|非小细胞肺癌|EGFR|ALK|KRAS|PD-1|PD-L1|奥希替尼|吉非替尼|化疗|放疗|靶向|免疫|术后|骨髓抑制|间质性肺炎|咯血|转移|分期|[IVⅠⅡⅢⅣ]+期)', f'{q} {hist}', flags=re.IGNORECASE)
    wm_parts.extend(wm_terms)
    wm_q = ' '.join(dict.fromkeys(wm_parts)).strip()
    if not wm_q:
        wm_q = f'{q[:120]} 肺癌 西医治疗 指南 安全红旗'
    else:
        wm_q = f'{wm_q} 肺癌 安全红旗 指南 禁忌'
    tcm_q = f'{q} {hist[:120]} 中医 辨证 治法 朴炳奎 方药 加减'.strip()
    return {'wm_safety_query': wm_q, 'tcm_syndrome_query': tcm_q, 'hyde_wm_passage': f'肺癌指南安全规范：{wm_q}，须警惕严重不良反应并规范监测，严禁擅自调整西药。', 'hyde_tcm_passage': f'朴炳奎肺癌病案参考：{q[:100]}，以扶正培本、益气养阴、化痰解毒散结为主随症加减。'}

class R6_QueryDecompHyDERAG(BaseRAGMethod):
    method_id = 'R6'
    name = 'QueryDecompHyDERAG'

    def __init__(self, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self.bm25 = BM25Index()
        self.dense = DenseVectorIndex(embedder=self.embedder)
        self.use_hyde = bool(self.config.get('use_hyde', True))
        self.rrf_k = int(self.config.get('rrf_k', 60))
        self.branch_pool = int(self.config.get('branch_pool', 25))

    def build_index(self, docs: List[Any], cache_dir: str, llm_client: Optional[UnifiedLLMClient]=None) -> Dict[str, Any]:
        self._register_docs(docs)
        hit_b, t_b = self.bm25.build_or_load(self.docs, cache_dir, cache_tag='shared_bm25')
        hit_d, t_d = self.dense.build_or_load(self.docs, cache_dir, cache_tag='shared_dense')
        self.index_stats = make_index_audit(index_time_sec=t_b + t_d, num_docs=len(self.docs), cache_hit=hit_b and hit_d)
        return self.index_stats

    def _decompose(self, case: Any, llm_client: Optional[UnifiedLLMClient]) -> Tuple[Dict[str, str], int, int, int]:
        if llm_client is None:
            return (_deterministic_clinical_decomp(case), 0, 0, 0)
        raw_query = build_case_query_text(case)
        resp = llm_client.generate_json(_R6_DECOMP_SYSTEM, f'请拆分以下肺癌临床案例查询（use_hyde={self.use_hyde}）：\n{raw_query}', required_keys=('wm_safety_query', 'tcm_syndrome_query'), max_tokens=512)
        if resp.parse_success and resp.parsed_json:
            parsed = resp.parsed_json
            fallback = _deterministic_clinical_decomp(case)
            out = {'wm_safety_query': str(parsed.get('wm_safety_query') or fallback['wm_safety_query']), 'tcm_syndrome_query': str(parsed.get('tcm_syndrome_query') or fallback['tcm_syndrome_query']), 'hyde_wm_passage': str(parsed.get('hyde_wm_passage') or fallback['hyde_wm_passage']), 'hyde_tcm_passage': str(parsed.get('hyde_tcm_passage') or fallback['hyde_tcm_passage'])}
            return (out, resp.prompt_tokens, resp.completion_tokens, 1)
        return (_deterministic_clinical_decomp(case), resp.prompt_tokens, resp.completion_tokens, 1)

    def retrieve(self, case: Any, top_k: int=5) -> RetrievalTrace:
        t0 = time.perf_counter()
        raw_query = build_case_query_text(case)
        active_llm = self._runtime_llm_client or self.graph_llm_client
        decomp, p_tok, c_tok, llm_calls = self._decompose(case, active_llm)
        wm_q = decomp['wm_safety_query']
        tcm_q = decomp['tcm_syndrome_query']
        wm_dense_q = f"{wm_q}\n{decomp['hyde_wm_passage']}" if self.use_hyde else wm_q
        tcm_dense_q = f"{tcm_q}\n{decomp['hyde_tcm_passage']}" if self.use_hyde else tcm_q
        pool = max(self.branch_pool, top_k * 4)
        ranked_lists = [self.bm25.search(wm_q, top_k=pool), self.dense.search(wm_dense_q, top_k=pool), self.bm25.search(tcm_q, top_k=pool), self.dense.search(tcm_dense_q, top_k=pool), self.bm25.search(raw_query, top_k=pool), self.dense.search(raw_query, top_k=pool)]
        fused = rrf_fuse(ranked_lists, k=self.rrf_k, top_k=top_k)
        mode_tag = '双子查询+HyDE+RRF' if self.use_hyde else '双子查询+RRF'
        chunks = [self._make_chunk(self.docs[i], sc, reason=mode_tag) for i, sc in fused]
        return RetrievalTrace(method_id=self.method_id, query=raw_query, chunks=chunks, retrieval_latency_sec=time.perf_counter() - t0, extra_llm_prompt_tokens=p_tok, extra_llm_completion_tokens=c_tok, extra_llm_calls=llm_calls, sub_queries=[wm_q, tcm_q], diagnostics={'use_hyde': self.use_hyde, 'decomp': decomp})

def _build_structural_prefix(doc: Dict[str, Any]) -> str:
    meta = doc.get('metadata', {}) or {}
    source_map = {'pbk_case': '朴炳奎肺癌医案', 'guideline': '肺癌中西医诊疗指南', 'safety_table': '肺癌安全禁忌与红旗表'}
    stype = source_map.get(doc.get('source_type', ''), str(doc.get('source_type', '临床资料')))
    parts = [f'来源:{stype}']
    if meta.get('cancer_subtype'):
        parts.append(f"亚型:{meta['cancer_subtype']}")
    wm_phases = meta.get('wm_phases')
    if wm_phases:
        v = '、'.join(wm_phases) if isinstance(wm_phases, (list, tuple)) else str(wm_phases)
        parts.append(f'西医阶段:{v}')
    therapies = meta.get('modern_therapies')
    if therapies:
        v = '、'.join(therapies) if isinstance(therapies, (list, tuple)) else str(therapies)
        parts.append(f'现代治疗:{v}')
    if meta.get('is_followup') is not None:
        parts.append('复诊' if meta.get('is_followup') else '初诊')
    if meta.get('has_metastasis'):
        parts.append('伴转移')
    if meta.get('cohort_era'):
        parts.append(f"时期:{meta['cohort_era']}")
    elif meta.get('year'):
        parts.append(f"年份:{meta['year']}")
    return '[' + ' | '.join(parts) + ']'

def _split_child_segments(text: str, chunk_chars: int=260, overlap: int=60) -> List[str]:
    text = text.strip()
    if len(text) <= chunk_chars:
        return [text] if text else ['']
    sentences = [s.strip() for s in re.split('(?<=[。！？；\\n])', text) if s.strip()]
    if len(sentences) <= 1:
        segments: List[str] = []
        step = max(40, chunk_chars - overlap)
        for start in range(0, len(text), step):
            seg = text[start:start + chunk_chars].strip()
            if seg:
                segments.append(seg)
            if start + chunk_chars >= len(text):
                break
        return segments or [text]
    segments = []
    cur = ''
    for sent in sentences:
        if len(cur) + len(sent) <= chunk_chars:
            cur += sent
        else:
            if cur:
                segments.append(cur)
            if len(sent) > chunk_chars:
                step = max(40, chunk_chars - overlap)
                for start in range(0, len(sent), step):
                    segments.append(sent[start:start + chunk_chars])
                cur = ''
            else:
                tail = cur[-overlap:] if overlap > 0 and cur else ''
                cur = (tail + sent).strip()
    if cur:
        segments.append(cur)
    return segments or [text]

class R7_HierarchicalContextualRAG(BaseRAGMethod):
    method_id = 'R7'
    name = 'HierarchicalContextualRAG'

    def __init__(self, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self.child_chunk_chars = int(self.config.get('child_chunk_chars', 260))
        self.child_overlap = int(self.config.get('child_overlap', 60))
        self.rrf_k = int(self.config.get('rrf_k', 60))
        self.bm25 = BM25Index()
        self.dense = DenseVectorIndex(embedder=self.embedder)
        self.child_records: List[Dict[str, Any]] = []

    def build_index(self, docs: List[Any], cache_dir: str, llm_client: Optional[UnifiedLLMClient]=None) -> Dict[str, Any]:
        t0 = time.perf_counter()
        self._register_docs(docs)
        self.child_records = []
        child_docs_for_index: List[Dict[str, Any]] = []
        for doc_idx, doc in enumerate(self.docs):
            prefix = _build_structural_prefix(doc)
            segs = _split_child_segments(doc['text'], chunk_chars=self.child_chunk_chars, overlap=self.child_overlap)
            for s_idx, seg in enumerate(segs):
                contextual_text = f'{prefix}\n{seg}'
                child_id = f"{doc['doc_id']}__c{s_idx}"
                rec = {'child_id': child_id, 'doc_idx': doc_idx, 'doc_id': doc['doc_id'], 'parent_id': doc['parent_id'], 'prefix': prefix, 'text': contextual_text}
                self.child_records.append(rec)
                child_docs_for_index.append({'doc_id': child_id, 'text': contextual_text, 'source_type': doc['source_type']})
        hit_b, t_b = self.bm25.build_or_load(child_docs_for_index, cache_dir, cache_tag='r7_child_bm25')
        hit_d, t_d = self.dense.build_or_load(child_docs_for_index, cache_dir, cache_tag='r7_child_dense')
        self.index_stats = make_index_audit(index_time_sec=time.perf_counter() - t0, num_docs=len(self.docs), num_nodes=len(self.child_records), num_edges=len(self.child_records), cache_hit=hit_b and hit_d)
        return self.index_stats

    def retrieve(self, case: Any, top_k: int=5) -> RetrievalTrace:
        t0 = time.perf_counter()
        query = build_case_query_text(case)
        child_pool = max(top_k * 5, 25)
        b_hits = self.bm25.search(query, top_k=child_pool)
        d_hits = self.dense.search(query, top_k=child_pool)
        fused_children = rrf_fuse([b_hits, d_hits], k=self.rrf_k, top_k=child_pool)
        seen_parents: set = set()
        chunks: List[RetrievedChunk] = []
        for child_idx, score in fused_children:
            rec = self.child_records[child_idx]
            parent_key = rec['parent_id'] or rec['doc_id']
            if parent_key in seen_parents:
                continue
            seen_parents.add(parent_key)
            orig_doc = self.docs[rec['doc_idx']]
            full_parent = orig_doc.get('parent_text') or orig_doc['text']
            enriched_parent = f"{rec['prefix']}\n{full_parent}"
            chunks.append(self._make_chunk(orig_doc, score, text_override=enriched_parent, reason=f"父子层级回填(child={rec['child_id']})"))
            if len(chunks) >= top_k:
                break
        return RetrievalTrace(method_id=self.method_id, query=query, chunks=chunks, retrieval_latency_sec=time.perf_counter() - t0, diagnostics={'total_child_chunks': len(self.child_records), 'unique_parents_returned': len(chunks)})

class R8_LongContextRAG(BaseRAGMethod):
    method_id = 'R8'
    name = 'LongContextRAG'

    def __init__(self, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self.max_context_chars = int(self.config.get('max_context_chars', 24000))
        self.guideline_budget_ratio = float(self.config.get('guideline_budget_ratio', 0.35))
        self.packed_doc_indices: List[int] = []

    def _select_stratified_indices(self) -> List[int]:
        guidelines_safety: List[int] = []
        pbk_by_stratum: Dict[Tuple[str, str, str], List[int]] = defaultdict(list)
        for idx, doc in enumerate(self.docs):
            stype = doc.get('source_type', 'pbk_case')
            if stype in ('guideline', 'safety_table'):
                guidelines_safety.append(idx)
            else:
                meta = doc.get('metadata', {}) or {}
                subtype = str(meta.get('cancer_subtype') or 'unspecified')
                phases = meta.get('wm_phases')
                phase_key = str(phases[0]) if isinstance(phases, list) and phases else str(phases or 'general')
                era = str(meta.get('cohort_era') or ('followup' if meta.get('is_followup') else 'initial'))
                pbk_by_stratum[subtype, phase_key, era].append(idx)
        selected: List[int] = []
        used_chars = 0
        gs_budget = int(self.max_context_chars * self.guideline_budget_ratio)
        guidelines_safety.sort(key=lambda i: (0 if self.docs[i]['source_type'] == 'safety_table' else 1, i))
        for idx in guidelines_safety:
            dlen = len(self.docs[idx]['text'])
            if used_chars + dlen <= gs_budget or not selected:
                selected.append(idx)
                used_chars += dlen
        stratum_keys = sorted(pbk_by_stratum.keys())
        cursors = {k: 0 for k in stratum_keys}
        added_any = True
        while added_any and used_chars < self.max_context_chars:
            added_any = False
            for k in stratum_keys:
                c = cursors[k]
                bucket = pbk_by_stratum[k]
                if c >= len(bucket):
                    continue
                idx = bucket[c]
                cursors[k] = c + 1
                dlen = len(self.docs[idx]['text'])
                if used_chars + dlen <= self.max_context_chars:
                    selected.append(idx)
                    used_chars += dlen
                    added_any = True
                elif not selected:
                    selected.append(idx)
                    used_chars += dlen
                    added_any = True
                    break
        return selected

    def build_index(self, docs: List[Any], cache_dir: str, llm_client: Optional[UnifiedLLMClient]=None) -> Dict[str, Any]:
        t0 = time.perf_counter()
        self._register_docs(docs)
        fp = compute_docs_fingerprint(self.docs, extra=f'r8_lc_{self.max_context_chars}')
        cdir = ensure_dir(cache_dir)
        cache_path = cdir / f'r8_longcontext_{fp}.json'
        cache_hit = False
        if cache_path.exists():
            try:
                with open(cache_path, 'r', encoding='utf-8') as f:
                    saved = json.load(f)
                if saved.get('fingerprint') == fp:
                    self.packed_doc_indices = [int(i) for i in saved['packed_doc_indices'] if int(i) < len(self.docs)]
                    cache_hit = True
            except Exception:
                cache_hit = False
        if not cache_hit:
            self.packed_doc_indices = self._select_stratified_indices()
            try:
                with open(cache_path, 'w', encoding='utf-8') as f:
                    json.dump({'fingerprint': fp, 'max_context_chars': self.max_context_chars, 'packed_doc_indices': self.packed_doc_indices}, f, ensure_ascii=False)
            except Exception:
                pass
        self.index_stats = make_index_audit(index_time_sec=time.perf_counter() - t0, num_docs=len(self.docs), num_nodes=len(self.packed_doc_indices), cache_hit=cache_hit)
        return self.index_stats

    def retrieve(self, case: Any, top_k: int=5) -> RetrievalTrace:
        t0 = time.perf_counter()
        query = build_case_query_text(case)
        chunks: List[RetrievedChunk] = []
        used_chars = 0
        for rank, idx in enumerate(self.packed_doc_indices, start=1):
            doc = self.docs[idx]
            txt = doc['text']
            remaining = self.max_context_chars - used_chars
            if remaining <= 0:
                break
            if len(txt) > remaining:
                txt = txt[:remaining]
            used_chars += len(txt)
            chunks.append(self._make_chunk(doc, score=1.0 / rank, text_override=txt, reason='长上下文无检索分层打包'))
        return RetrievalTrace(method_id=self.method_id, query=query, chunks=chunks, retrieval_latency_sec=time.perf_counter() - t0, diagnostics={'mode': 'long_context_no_retrieval', 'packed_docs': len(chunks), 'packed_chars': used_chars, 'max_context_chars': self.max_context_chars})
