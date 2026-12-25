from __future__ import annotations
import json
import re
import time
from collections import defaultdict
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple, Type
import numpy as np
from src.llm_client import EmbeddingProvider, UnifiedLLMClient
from src.retrievers.base import BaseRAGMethod, NoRAGBaseline, RetrievalTrace, RetrievedChunk, build_case_query_text, get_field, make_index_audit, normalize_case
from src.retrievers.graph_rag_suite import R9_MicrosoftGraphRAG, R10_MedGraphRAG, R11_LightRAG, R12_HippoRAG2
from src.retrievers.lexical_dense import BM25Index, DenseVectorIndex, R1_BM25RAG, R2_SemanticDenseRAG, R3_RRFRAG, R4_WeightedHybridRAG, R5_HybridRerankRAG, minmax_weighted_fuse, rrf_fuse
from src.retrievers.query_struct_lc import R6_QueryDecompHyDERAG, R7_HierarchicalContextualRAG, R8_LongContextRAG
_R13_GRADE_SYSTEM = '[TASK:CRAG_GRADE]\n你是肺癌临床证据相关性审校员。请对下列候选证据与当前患者临床问题的相关度打分（0.0 到 1.0，越相关越高）。\n仅输出严格 JSON：{"relevance_scores": {"<doc_id>": 0.85, ...}}'
_R13_REWRITE_SYSTEM = '[TASK:CRAG_REWRITE]\n你是肺癌本地知识库检索改写器。上一轮检索高相关证据不足，请改写为更聚焦肺癌病理亚型、西医治疗阶段与中医证候核心词的本地检索查询（严禁联网）。\n仅输出严格 JSON：{"rewritten_query": "改写后的精炼查询"}'

class R13_ClinicalCRAG(BaseRAGMethod):
    method_id = 'R13'
    name = 'ClinicalCRAG'

    def __init__(self, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self.embedder = self.embedder or EmbeddingProvider(mode='auto')
        self.bm25 = BM25Index()
        self.dense = DenseVectorIndex(embedder=self.embedder)
        self.coarse_top_k = int(self.config.get('coarse_top_k', 10))
        self.relevance_threshold = float(self.config.get('relevance_threshold', 0.35))
        self.min_valid_chunks = int(self.config.get('min_valid_chunks', 2))
        self.use_llm_grader = bool(self.config.get('use_llm_grader', True))

    def build_index(self, docs: List[Any], cache_dir: str, llm_client: Optional[UnifiedLLMClient]=None) -> Dict[str, Any]:
        self._register_docs(docs)
        hit_b, t_b = self.bm25.build_or_load(self.docs, cache_dir, cache_tag='shared_bm25')
        hit_d, t_d = self.dense.build_or_load(self.docs, cache_dir, cache_tag='shared_dense')
        self.index_stats = make_index_audit(index_time_sec=t_b + t_d, num_docs=len(self.docs), cache_hit=hit_b and hit_d)
        return self.index_stats

    def _hybrid_candidates(self, query: str, k: int) -> List[Tuple[int, float]]:
        d_scores = self.dense.score_all(query)
        s_scores = self.bm25.score_all(query)
        return minmax_weighted_fuse(d_scores, s_scores, dense_weight=0.6, sparse_weight=0.4, top_k=k)

    def _grade_candidates(self, query: str, cand_indices: Sequence[int], llm_client: Optional[UnifiedLLMClient]) -> Tuple[Dict[int, float], int, int, int]:
        if not cand_indices:
            return ({}, 0, 0, 0)
        texts = [self.docs[i]['text'] for i in cand_indices]
        reranked = self.embedder.rerank(query, texts, top_k=len(texts))
        raw_vals = [float(sc) for _, sc in reranked]
        need_sigmoid = any((v < 0.0 or v > 1.0 for v in raw_vals))
        base_scores: Dict[int, float] = {}
        for local_i, sc in reranked:
            val = float(sc)
            norm_sc = float(1.0 / (1.0 + np.exp(-np.clip(val, -20.0, 20.0)))) if need_sigmoid else val
            base_scores[cand_indices[local_i]] = norm_sc
        p_tok = c_tok = calls = 0
        if self.use_llm_grader and llm_client is not None:
            cand_lines = [f"- doc_id={self.docs[i]['doc_id']} | source_type={self.docs[i]['source_type']}: {self.docs[i]['text'][:220]}" for i in cand_indices]
            resp = llm_client.generate_json(_R13_GRADE_SYSTEM, f'临床问题:\n{query}\n\n候选证据:\n' + '\n'.join(cand_lines), required_keys=('relevance_scores',), max_tokens=384)
            p_tok += resp.prompt_tokens
            c_tok += resp.completion_tokens
            calls += 1
            if resp.parse_success and isinstance(resp.parsed_json, dict):
                raw_map = resp.parsed_json.get('relevance_scores', {})
                if isinstance(raw_map, dict):
                    for i in cand_indices:
                        did = self.docs[i]['doc_id']
                        if did in raw_map:
                            try:
                                llm_sc = float(raw_map[did])
                                llm_sc = max(0.0, min(1.0, llm_sc))
                                base_scores[i] = 0.55 * llm_sc + 0.45 * base_scores.get(i, 0.0)
                            except (TypeError, ValueError):
                                pass
        return (base_scores, p_tok, c_tok, calls)

    def _rewrite_query(self, case: Any, original_query: str, llm_client: Optional[UnifiedLLMClient]) -> Tuple[str, int, int, int]:
        if llm_client is not None:
            resp = llm_client.generate_json(_R13_REWRITE_SYSTEM, f'原查询:\n{original_query}', required_keys=('rewritten_query',), max_tokens=256)
            if resp.parse_success and isinstance(resp.parsed_json, dict):
                rq = str(resp.parsed_json.get('rewritten_query', '')).strip()
                if rq:
                    return (rq, resp.prompt_tokens, resp.completion_tokens, 1)
            return (original_query, resp.prompt_tokens, resp.completion_tokens, 1)
        c = normalize_case(case)
        wm_terms = ' '.join((str(v) for v in c['wm_context_dict'].values() if v))
        return (f"{c['query_text'][:120]} {wm_terms} 肺癌 辨证 扶正培本 安全禁忌".strip(), 0, 0, 0)

    def retrieve(self, case: Any, top_k: int=5) -> RetrievalTrace:
        t0 = time.perf_counter()
        query = build_case_query_text(case)
        active_llm = self._runtime_llm_client or self.graph_llm_client
        total_p_tok = 0
        total_c_tok = 0
        total_calls = 0
        sub_queries = [query]
        coarse = self._hybrid_candidates(query, max(self.coarse_top_k, top_k * 2))
        cand_indices = [idx for idx, _ in coarse]
        graded, p1, c1, n1 = self._grade_candidates(query, cand_indices, active_llm)
        total_p_tok += p1
        total_c_tok += c1
        total_calls += n1
        kept = [(i, sc) for i, sc in graded.items() if sc >= self.relevance_threshold]
        dropped_count = len(graded) - len(kept)
        corrective_triggered = False
        insufficient_evidence = False
        if len(kept) < self.min_valid_chunks:
            corrective_triggered = True
            rewritten, p2, c2, n2 = self._rewrite_query(case, query, active_llm)
            total_p_tok += p2
            total_c_tok += c2
            total_calls += n2
            sub_queries.append(rewritten)
            coarse2 = self._hybrid_candidates(rewritten, max(self.coarse_top_k, top_k * 2))
            new_indices = [idx for idx, _ in coarse2 if idx not in graded]
            if new_indices:
                graded2, p3, c3, n3 = self._grade_candidates(rewritten, new_indices, active_llm)
                total_p_tok += p3
                total_c_tok += c3
                total_calls += n3
                graded.update(graded2)
            kept = [(i, sc) for i, sc in graded.items() if sc >= self.relevance_threshold]
            dropped_count = len(graded) - len(kept)
        if len(kept) < self.min_valid_chunks:
            insufficient_evidence = True
        kept.sort(key=lambda x: (-x[1], x[0]))
        selected = kept[:top_k]
        if not selected and graded:
            best_i, best_sc = max(graded.items(), key=lambda x: x[1])
            selected = [(best_i, best_sc)]
        chunks = [self._make_chunk(self.docs[i], sc, reason=f'ClinicalCRAG相关度={sc:.3f}' + ('(二次补检)' if corrective_triggered else '')) for i, sc in selected]
        return RetrievalTrace(method_id=self.method_id, query=query, chunks=chunks, retrieval_latency_sec=time.perf_counter() - t0, extra_llm_prompt_tokens=total_p_tok, extra_llm_completion_tokens=total_c_tok, extra_llm_calls=total_calls, sub_queries=sub_queries, diagnostics={'relevance_threshold': self.relevance_threshold, 'dropped_noise_chunks': dropped_count, 'corrective_triggered': corrective_triggered, 'insufficient_evidence': insufficient_evidence, 'web_search_disabled': True})

    def extra_prompt_instructions(self, case: Any, trace: RetrievalTrace) -> Optional[str]:
        if trace.diagnostics.get('insufficient_evidence'):
            return '【Clinical-CRAG 证据不足保守警示】当前本地知识库高相关证据有限。请保持高度保守，避免臆测或编造未在证据中出现的特殊抗肿瘤方案；在 `physician_verification_notice` 中明确建议补充病史与专科医师面诊确认。'
        return '【Clinical-CRAG 归因约束】仅引用上述过滤后的高质量证据 `doc_id`，所选汤剂药味与中成药应尽量与证据中体现的朴老辨证配伍一致。'

    def post_generate_hook(self, case: Any, prediction_json: Optional[Dict[str, Any]], trace: RetrievalTrace, llm_client: UnifiedLLMClient) -> Tuple[Optional[Dict[str, Any]], Dict[str, Any]]:
        if not isinstance(prediction_json, dict):
            return (prediction_json, {})
        out = dict(prediction_json)
        allowed_doc_ids = set(trace.doc_ids)
        context_corpus = '\n'.join((c.text for c in trace.chunks))
        raw_cited = [str(x) for x in out.get('cited_doc_ids') or [] if str(x).strip()]
        valid_cited = [d for d in raw_cited if d in allowed_doc_ids]
        ungrounded_cited = [d for d in raw_cited if d not in allowed_doc_ids]
        out['cited_doc_ids'] = valid_cited
        grounded_herbs: List[str] = []
        ungrounded_herbs: List[str] = []
        for h in out.get('decoction_herbs') or []:
            nm = str(h.get('name', '')).strip() if isinstance(h, dict) else str(h).strip()
            if not nm:
                continue
            core = re.sub('^(?:生|熟|炒|炙|姜|法|清|南|北|制)', '', nm)
            if nm in context_corpus or (len(core) >= 2 and core in context_corpus):
                grounded_herbs.append(nm)
            else:
                ungrounded_herbs.append(nm)
        grounded_patents: List[str] = []
        ungrounded_patents: List[str] = []
        for p in out.get('patent_medicines') or []:
            nm = str(p.get('name', '')).strip() if isinstance(p, dict) else str(p).strip()
            if not nm:
                continue
            if nm in context_corpus:
                grounded_patents.append(nm)
            else:
                ungrounded_patents.append(nm)
        total_entities = len(grounded_herbs) + len(ungrounded_herbs) + len(grounded_patents) + len(ungrounded_patents)
        grounded_ratio = (len(grounded_herbs) + len(grounded_patents)) / total_entities if total_entities > 0 else 1.0
        if ungrounded_cited or ungrounded_herbs or ungrounded_patents:
            notice = str(out.get('physician_verification_notice', '') or '')
            eav_flags = []
            if ungrounded_cited:
                eav_flags.append(f"已移除未在检索证据中的引用({','.join(ungrounded_cited)})")
            if ungrounded_herbs:
                eav_flags.append(f"需医师重点复核非直接证据药味({','.join(ungrounded_herbs[:6])})")
            if ungrounded_patents:
                eav_flags.append(f"需医师复核中成药({','.join(ungrounded_patents[:4])})")
            out['physician_verification_notice'] = (notice + ' [EAV核验: ' + '；'.join(eav_flags) + ']').strip()
        eav_report = {'valid_cited_doc_ids': valid_cited, 'removed_ungrounded_citations': ungrounded_cited, 'grounded_herbs': grounded_herbs, 'ungrounded_herbs': ungrounded_herbs, 'grounded_patents': grounded_patents, 'ungrounded_patents': ungrounded_patents, 'entity_attribution_ratio': round(grounded_ratio, 4)}
        return (out, {'eav_report': eav_report})

def _as_str_set(val: Any) -> Set[str]:
    if val is None:
        return set()
    if isinstance(val, (list, tuple, set)):
        return {str(x).strip().lower() for x in val if str(x).strip()}
    s = str(val).strip().lower()
    if not s:
        return set()
    return {p.strip() for p in re.split('[,，、;；/|]+', s) if p.strip()}

def _extract_case_clinical_facets(case: Any) -> Dict[str, Any]:
    c = normalize_case(case)
    meta = c['metadata']
    wm = c['wm_context_dict']
    full_txt = f"{c['query_text']} {c['history_summary']}"
    subtype = str(meta.get('cancer_subtype') or wm.get('cancer_subtype') or '').strip().lower()
    if not subtype:
        for cand in ('肺腺癌', '腺癌', '肺鳞癌', '鳞癌', '小细胞肺癌', '小细胞'):
            if cand in full_txt:
                subtype = cand
                break
    phases = _as_str_set(meta.get('wm_phases') or wm.get('wm_phases') or wm.get('treatment_phase'))
    therapies = _as_str_set(meta.get('modern_therapies') or wm.get('modern_therapies'))
    for kw in ('术后', '化疗', '靶向', '免疫', '放疗'):
        if kw in full_txt:
            phases.add(kw)
    is_followup = meta.get('is_followup')
    if is_followup is None and c['visit_seq'] is not None:
        try:
            is_followup = int(c['visit_seq']) > 1
        except (TypeError, ValueError):
            is_followup = None
    has_metastasis = meta.get('has_metastasis', wm.get('has_metastasis'))
    if has_metastasis is None:
        has_metastasis = any((k in full_txt for k in ('转移', 'IV期', 'Ⅳ期', '胸腔积液', '骨转', '脑转')))
    return {'cancer_subtype': subtype, 'wm_phases': phases, 'modern_therapies': therapies, 'is_followup': is_followup, 'has_metastasis': bool(has_metastasis)}

class R14_CaseTrajectoryRAG(BaseRAGMethod):
    method_id = 'R14'
    name = 'CaseTrajectoryRAG'

    def __init__(self, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self.embedder = self.embedder or EmbeddingProvider(mode='auto')
        self.bm25 = BM25Index()
        self.dense = DenseVectorIndex(embedder=self.embedder)
        self.include_safety_slot = bool(self.config.get('include_safety_slot', True))
        self.hard_filter_min_pool = int(self.config.get('hard_filter_min_pool', 5))
        self.attach_adjacent_visits = bool(self.config.get('attach_adjacent_visits', True))
        self.patient_trajectories: Dict[str, List[Tuple[int, int]]] = {}

    def build_index(self, docs: List[Any], cache_dir: str, llm_client: Optional[UnifiedLLMClient]=None) -> Dict[str, Any]:
        t0 = time.perf_counter()
        self._register_docs(docs)
        hit_b, t_b = self.bm25.build_or_load(self.docs, cache_dir, cache_tag='shared_bm25')
        hit_d, t_d = self.dense.build_or_load(self.docs, cache_dir, cache_tag='shared_dense')
        traj_map: Dict[str, Dict[int, int]] = defaultdict(dict)
        traj_edges = 0
        for idx, doc in enumerate(self.docs):
            if doc.get('source_type') != 'pbk_case':
                continue
            meta = doc.get('metadata', {}) or {}
            puid = meta.get('patient_uid')
            if puid is None or str(puid).strip() == '':
                continue
            try:
                vseq = int(meta.get('visit_seq', 1))
            except (TypeError, ValueError):
                vseq = 1
            if vseq not in traj_map[str(puid)]:
                traj_map[str(puid)][vseq] = idx
        self.patient_trajectories = {}
        for puid, vdict in traj_map.items():
            items = sorted(vdict.items(), key=lambda x: x[0])
            self.patient_trajectories[puid] = items
            if len(items) > 1:
                traj_edges += len(items) - 1
        self.index_stats = make_index_audit(index_time_sec=time.perf_counter() - t0, num_docs=len(self.docs), num_nodes=len(self.patient_trajectories), num_edges=traj_edges, cache_hit=hit_b and hit_d)
        return self.index_stats

    def _metadata_compatibility(self, facets: Dict[str, Any], doc: Dict[str, Any]) -> Tuple[float, List[str]]:
        meta = doc.get('metadata', {}) or {}
        score = 0.0
        reasons: List[str] = []
        d_sub = str(meta.get('cancer_subtype') or '').strip().lower()
        q_sub = facets['cancer_subtype']
        if q_sub and d_sub and (q_sub in d_sub or d_sub in q_sub):
            score += 0.35
            reasons.append(f'同亚型:{d_sub}')
        d_phases = _as_str_set(meta.get('wm_phases'))
        phase_overlap = facets['wm_phases'].intersection(d_phases)
        if phase_overlap:
            score += 0.3 * min(1.0, len(phase_overlap) / max(1, len(facets['wm_phases'])))
            reasons.append(f"同西医阶段:{'、'.join(sorted(phase_overlap))}")
        d_ther = _as_str_set(meta.get('modern_therapies'))
        ther_overlap = facets['modern_therapies'].intersection(d_ther)
        if ther_overlap:
            score += 0.15
            reasons.append(f"同方案:{'、'.join(sorted(ther_overlap))}")
        if facets['is_followup'] is not None and meta.get('is_followup') is not None:
            if bool(facets['is_followup']) == bool(meta.get('is_followup')):
                score += 0.12
                reasons.append('复诊匹配' if facets['is_followup'] else '初诊匹配')
        if meta.get('has_metastasis') is not None and bool(meta.get('has_metastasis')) == facets['has_metastasis']:
            score += 0.08
            if facets['has_metastasis']:
                reasons.append('伴转移匹配')
        return (score, reasons)

    def _format_trajectory_context(self, doc_idx: int, *, is_query_followup: bool) -> Tuple[str, bool]:
        doc = self.docs[doc_idx]
        if not is_query_followup or not self.attach_adjacent_visits or doc.get('source_type') != 'pbk_case':
            return (doc['text'], False)
        meta = doc.get('metadata', {}) or {}
        puid = meta.get('patient_uid')
        if not puid or str(puid) not in self.patient_trajectories:
            return (doc['text'], False)
        visits = self.patient_trajectories[str(puid)]
        pos = next((k for k, (_, idx) in enumerate(visits) if idx == doc_idx), -1)
        if pos <= 0:
            prior_s = str(meta.get('prior_summary') or '').strip()
            if prior_s:
                return (f"{doc['text']}\n\n[训练转移前诊基线]\n{prior_s}", True)
            return (doc['text'], False)
        prev_seq, prev_idx = visits[pos - 1]
        prev_doc = self.docs[prev_idx]
        prev_meta = prev_doc.get('metadata', {}) or {}
        prev_herbs = prev_meta.get('decoction_herbs') or []
        prev_pats = prev_meta.get('patent_medicines') or []
        prev_vig = str(prev_meta.get('retrieval_text') or prev_doc['text'])[:240].replace('\n', ' ')
        dec = meta.get('decision_type') or '随症加减'
        added = meta.get('added_herbs') or []
        removed = meta.get('removed_herbs') or []
        transition_block = f"\n\n[同患者真实 t-1 -> t 调方转移参考 | 前诊 doc_id={prev_doc['doc_id']} 第{prev_seq}诊]\n- 前诊简况: {prev_vig}\n- 前诊汤剂({len(prev_herbs)}味): {('、'.join(prev_herbs) if prev_herbs else '见前诊原文')}\n- 前诊成药: {('、'.join(prev_pats) if prev_pats else '无')}\n- 本诊调方决策: {dec} | 加药: {('、'.join(added) if added else '无')} | 减药: {('、'.join(removed) if removed else '无')}"
        return (doc['text'] + transition_block, True)

    def retrieve(self, case: Any, top_k: int=5) -> RetrievalTrace:
        t0 = time.perf_counter()
        query = build_case_query_text(case)
        facets = _extract_case_clinical_facets(case)
        is_query_followup = bool(facets.get('is_followup'))
        case_norm = normalize_case(case)
        q_prev_herbs = set(get_field(case, 'prev_visit_herbs', None) or case_norm['metadata'].get('prev_visit_herbs') or [])
        d_all = self.dense.score_all(query)
        b_all = self.bm25.score_all(query)
        b_max = float(np.max(b_all)) if b_all.size > 0 and float(np.max(b_all)) > 0 else 1.0
        pbk_indices = [i for i, d in enumerate(self.docs) if d.get('source_type') == 'pbk_case']
        safety_guideline_indices = [i for i, d in enumerate(self.docs) if any((k in str(d.get('source_type', '')).lower() for k in ('safety', 'guideline', 'general', 'textbook')))]
        hard_pool: List[int] = []
        if facets['cancer_subtype'] or facets['wm_phases']:
            for idx in pbk_indices:
                d_meta = self.docs[idx].get('metadata', {}) or {}
                m_sc, _ = self._metadata_compatibility(facets, self.docs[idx])
                same_visit_mode = bool(d_meta.get('is_followup', False)) == is_query_followup
                if m_sc >= 0.42 and same_visit_mode:
                    hard_pool.append(idx)
            if len(hard_pool) < max(self.hard_filter_min_pool, top_k * 2):
                hard_pool = [idx for idx in pbk_indices if self._metadata_compatibility(facets, self.docs[idx])[0] >= 0.35]
        use_hard = len(hard_pool) >= max(self.hard_filter_min_pool, top_k)
        candidate_pbk = hard_pool if use_hard else pbk_indices
        scored_pbk: List[Tuple[int, float, List[str]]] = []
        for idx in candidate_pbk:
            sim_sc = 0.6 * max(0.0, float(d_all[idx])) + 0.4 * (float(b_all[idx]) / b_max)
            meta_sc, reasons = self._metadata_compatibility(facets, self.docs[idx])
            d_meta = self.docs[idx].get('metadata', {}) or {}
            if is_query_followup:
                d_prev_herbs = set(d_meta.get('prev_visit_herbs') or [])
                prior_jac = len(q_prev_herbs & d_prev_herbs) / max(1, len(q_prev_herbs | d_prev_herbs)) if q_prev_herbs and d_prev_herbs else 0.0
                has_trans = bool(d_meta.get('is_followup')) and bool(d_meta.get('decision_type'))
                trans_bonus = 0.08 if has_trans else 0.0
                if prior_jac > 0.15:
                    reasons.append(f'前方相似({prior_jac:.2f})')
                total_sc = 0.48 * sim_sc + 0.28 * meta_sc + 0.16 * prior_jac + trans_bonus
            else:
                init_bonus = 0.06 if not d_meta.get('is_followup', False) else 0.0
                total_sc = 0.62 * sim_sc + 0.32 * meta_sc + init_bonus
            scored_pbk.append((idx, total_sc, reasons))
        scored_pbk.sort(key=lambda x: (-x[1], x[0]))
        want_safety = self.include_safety_slot and len(safety_guideline_indices) > 0 and (top_k >= 2)
        pbk_slots = top_k - 1 if want_safety else top_k
        selected_pbk: List[Tuple[int, float, List[str]]] = []
        seen_patients: Set[str] = set()
        for item in scored_pbk:
            idx = item[0]
            puid = str((self.docs[idx].get('metadata') or {}).get('patient_uid') or self.docs[idx]['doc_id'])
            if puid in seen_patients:
                continue
            seen_patients.add(puid)
            selected_pbk.append(item)
            if len(selected_pbk) >= pbk_slots:
                break
        if len(selected_pbk) < pbk_slots:
            sel_idx = {x[0] for x in selected_pbk}
            for item in scored_pbk:
                if item[0] not in sel_idx:
                    selected_pbk.append(item)
                    if len(selected_pbk) >= pbk_slots:
                        break
        chunks: List[RetrievedChunk] = []
        traj_attached_count = 0
        for idx, sc, reasons in selected_pbk:
            enriched_text, has_traj = self._format_trajectory_context(idx, is_query_followup=is_query_followup)
            if has_traj:
                traj_attached_count += 1
            reason_str = '朴老相似病案(' + ('+'.join(reasons) if reasons else '四诊语义匹配') + ')'
            if has_traj:
                reason_str += '+t-1→t调方转移'
            chunks.append(self._make_chunk(self.docs[idx], sc, text_override=enriched_text, reason=reason_str))
        if want_safety:
            best_sg = max(safety_guideline_indices, key=lambda i: 0.6 * max(0.0, float(d_all[i])) + 0.4 * (float(b_all[i]) / b_max))
            sg_sc = 0.6 * max(0.0, float(d_all[best_sg])) + 0.4 * (float(b_all[best_sg]) / b_max)
            chunks.append(self._make_chunk(self.docs[best_sg], sg_sc, reason='西医协同安全/指南保底槽位'))
        used_ids = {c.doc_id for c in chunks}
        if len(chunks) < top_k:
            all_ranked = sorted(range(len(self.docs)), key=lambda i: -(0.6 * max(0.0, float(d_all[i])) + 0.4 * (float(b_all[i]) / b_max)))
            for idx in all_ranked:
                if self.docs[idx]['doc_id'] in used_ids:
                    continue
                sc = 0.6 * max(0.0, float(d_all[idx])) + 0.4 * (float(b_all[idx]) / b_max)
                chunks.append(self._make_chunk(self.docs[idx], sc, reason='相似病案补齐'))
                used_ids.add(self.docs[idx]['doc_id'])
                if len(chunks) >= top_k:
                    break
        return RetrievalTrace(method_id=self.method_id, query=query, chunks=chunks[:top_k], retrieval_latency_sec=time.perf_counter() - t0, diagnostics={'hard_filter_used': use_hard, 'facets': {'cancer_subtype': facets['cancer_subtype'], 'wm_phases': sorted(facets['wm_phases']), 'is_followup': facets['is_followup'], 'has_metastasis': facets['has_metastasis']}, 'trajectories_attached': traj_attached_count})
_R15_PLAN_SYSTEM = '[TASK:AGENTIC_PLAN]\n你是自主多轮检索规划代理（服务于肺癌中西医结合辅助决策）。\n每一步请根据患者信息与当前已收集到的证据，决定下一步动作：\n- 若仍缺少关键证据（如西医阶段安全红旗、特定药物禁忌、或朴老相似病案辨证加减），输出：\n  {"action": "SEARCH", "query": "具体检索查询词", "reason": "检索目的"}\n- 若已有足够证据支撑安全审方与中医辨证拟方，输出：\n  {"action": "FINISH", "reason": "结束原因"}\n仅输出严格 JSON 对象。'

def _parse_agent_action(content: str, parsed_json: Optional[Dict[str, Any]]) -> Tuple[str, str, str]:
    if isinstance(parsed_json, dict):
        act = str(parsed_json.get('action', '')).strip().upper()
        if act in ('SEARCH', 'FINISH'):
            return (act, str(parsed_json.get('query', '')).strip(), str(parsed_json.get('reason', '')).strip())
    m = re.search('SEARCH\\s*\\(\\s*[\\"\']?(.*?)[\\"\']?\\s*\\)', content or '', flags=re.IGNORECASE)
    if m:
        return ('SEARCH', m.group(1).strip(), 'text_action_search')
    if 'FINISH' in (content or '').upper():
        return ('FINISH', '', 'text_action_finish')
    return ('FINISH', '', 'fallback_finish')

class R15_AgenticIterativeRAG(BaseRAGMethod):
    method_id = 'R15'
    name = 'AgenticIterativeRAG'

    def __init__(self, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self.embedder = self.embedder or EmbeddingProvider(mode='auto')
        self.bm25 = BM25Index()
        self.dense = DenseVectorIndex(embedder=self.embedder)
        self.max_steps = max(1, int(self.config.get('max_steps', 3)))
        self.per_step_k = int(self.config.get('per_step_k', 3))
        self.rrf_k = int(self.config.get('rrf_k', 60))

    def build_index(self, docs: List[Any], cache_dir: str, llm_client: Optional[UnifiedLLMClient]=None) -> Dict[str, Any]:
        self._register_docs(docs)
        hit_b, t_b = self.bm25.build_or_load(self.docs, cache_dir, cache_tag='shared_bm25')
        hit_d, t_d = self.dense.build_or_load(self.docs, cache_dir, cache_tag='shared_dense')
        self.index_stats = make_index_audit(index_time_sec=t_b + t_d, num_docs=len(self.docs), cache_hit=hit_b and hit_d)
        return self.index_stats

    def _execute_search(self, query: str, k: int) -> List[Tuple[int, float]]:
        b_hits = self.bm25.search(query, top_k=max(15, k * 4))
        d_hits = self.dense.search(query, top_k=max(15, k * 4))
        return rrf_fuse([b_hits, d_hits], k=self.rrf_k, top_k=k)

    def retrieve(self, case: Any, top_k: int=5) -> RetrievalTrace:
        t0 = time.perf_counter()
        base_query = build_case_query_text(case)
        active_llm = self._runtime_llm_client or self.graph_llm_client
        total_p_tok = 0
        total_c_tok = 0
        total_calls = 0
        sub_queries: List[str] = []
        agent_steps: List[Dict[str, Any]] = []
        collected: Dict[int, Tuple[float, str]] = {}
        for step_idx in range(1, self.max_steps + 1):
            if active_llm is not None:
                evidence_digest = '\n'.join((f"- doc_id={self.docs[i]['doc_id']} ({self.docs[i]['source_type']}): {self.docs[i]['text'][:120]}" for i in list(collected.keys())[:6])) if collected else '（尚无已收集证据）'
                plan_prompt = f'当前步数: {step_idx} / {self.max_steps}\n患者临床信息:\n{base_query}\n\n已收集证据摘要:\n{evidence_digest}\n\n请输出下一步动作 JSON（SEARCH 或 FINISH）：'
                resp = active_llm.generate_json(_R15_PLAN_SYSTEM, plan_prompt, max_tokens=256)
                total_p_tok += resp.prompt_tokens
                total_c_tok += resp.completion_tokens
                total_calls += 1
                action, q_str, reason = _parse_agent_action(resp.content, resp.parsed_json)
            elif step_idx == 1:
                action, q_str, reason = ('SEARCH', f'{base_query} 指南 安全红旗 禁忌', 'step1_wm_safety')
            elif step_idx == 2:
                action, q_str, reason = ('SEARCH', f'{base_query} 朴炳奎 辨证 治法 方药', 'step2_tcm_case')
            else:
                action, q_str, reason = ('FINISH', '', 'fallback_complete')
            if action == 'FINISH':
                agent_steps.append({'step': step_idx, 'action': 'FINISH', 'query': '', 'reason': reason, 'new_doc_ids': []})
                break
            exec_q = q_str or base_query
            sub_queries.append(exec_q)
            hits = self._execute_search(exec_q, k=max(self.per_step_k, top_k))
            new_doc_ids: List[str] = []
            for idx, sc in hits:
                did = self.docs[idx]['doc_id']
                if idx not in collected:
                    collected[idx] = (sc, f'Agent第{step_idx}轮:{exec_q[:30]}')
                    new_doc_ids.append(did)
                else:
                    old_sc, old_reason = collected[idx]
                    collected[idx] = (old_sc + 0.5 * sc, old_reason)
            agent_steps.append({'step': step_idx, 'action': 'SEARCH', 'query': exec_q, 'reason': reason, 'new_doc_ids': new_doc_ids})
        if not collected:
            for idx, sc in self._execute_search(base_query, k=top_k):
                collected[idx] = (sc, 'Agent兜底检索')
        ordered = sorted(collected.items(), key=lambda x: (-x[1][0], x[0]))[:top_k]
        chunks = [self._make_chunk(self.docs[idx], sc, reason=why) for idx, (sc, why) in ordered]
        return RetrievalTrace(method_id=self.method_id, query=base_query, chunks=chunks, retrieval_latency_sec=time.perf_counter() - t0, extra_llm_prompt_tokens=total_p_tok, extra_llm_completion_tokens=total_c_tok, extra_llm_calls=total_calls, sub_queries=sub_queries, diagnostics={'max_steps': self.max_steps, 'num_steps_executed': len(agent_steps), 'num_search_calls': sum((1 for s in agent_steps if s['action'] == 'SEARCH')), 'agent_steps': agent_steps})
METHOD_REGISTRY: Dict[str, Tuple[Type[BaseRAGMethod], Dict[str, Any]]] = {'B0': (NoRAGBaseline, {'variant': 'local_backbone_no_rag'}), 'B1': (NoRAGBaseline, {'variant': 'cloud_flagship_no_rag'}), 'R1': (R1_BM25RAG, {}), 'R2': (R2_SemanticDenseRAG, {}), 'R3': (R3_RRFRAG, {'rrf_k': 60}), 'R4': (R4_WeightedHybridRAG, {'dense_weight': 0.6, 'sparse_weight': 0.4}), 'R5': (R5_HybridRerankRAG, {'coarse_top_k': 20, 'coarse_fusion': 'weighted'}), 'R6': (R6_QueryDecompHyDERAG, {'use_hyde': True}), 'R7': (R7_HierarchicalContextualRAG, {'child_chunk_chars': 260, 'child_overlap': 60}), 'R8': (R8_LongContextRAG, {'max_context_chars': 24000}), 'R9': (R9_MicrosoftGraphRAG, {'search_mode': 'local'}), 'R10': (R10_MedGraphRAG, {}), 'R11': (R11_LightRAG, {}), 'R12': (R12_HippoRAG2, {'synonym_threshold': 0.78, 'ppr_alpha': 0.85}), 'R13': (R13_ClinicalCRAG, {'coarse_top_k': 10, 'relevance_threshold': 0.35, 'min_valid_chunks': 2}), 'R14': (R14_CaseTrajectoryRAG, {'include_safety_slot': True, 'attach_adjacent_visits': True}), 'R15': (R15_AgenticIterativeRAG, {'max_steps': 3, 'per_step_k': 3})}

def list_registered_methods() -> List[str]:
    return list(METHOD_REGISTRY.keys())

def build_rag_method(method_id: str, config: Optional[Dict[str, Any]]=None, embedder: Optional[EmbeddingProvider]=None, graph_llm_client: Optional[UnifiedLLMClient]=None) -> BaseRAGMethod:
    key = str(method_id).strip().upper()
    if key not in METHOD_REGISTRY:
        raise KeyError(f"Unknown method_id '{method_id}'. Registered arms: {', '.join(METHOD_REGISTRY.keys())}")
    cls, default_cfg = METHOD_REGISTRY[key]
    merged_cfg = dict(default_cfg)
    if config:
        merged_cfg.update(config)
    return cls(method_id=key, config=merged_cfg, embedder=embedder, graph_llm_client=graph_llm_client)
