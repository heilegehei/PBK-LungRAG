from __future__ import annotations
import argparse
import csv
import inspect
import json
import os
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple
import yaml
from tqdm import tqdm
from src.evaluator import aggregate_visit_metrics, compute_dataset_metrics, evaluate_external_stratified, load_predictions_jsonl, patient_cluster_bootstrap_ci
from src.llm_client import EmbeddingProvider, MockLLMClient, UnifiedLLMClient
from src.retrievers.base import BaseRAGMethod, CasePrediction, RetrievalTrace, get_field
from src.retrievers.clinical_advanced import build_rag_method
ALL_STAGE1_METHODS: Tuple[str, ...] = ('B0', 'B1', 'R1', 'R2', 'R3', 'R4', 'R5', 'R6', 'R7', 'R8', 'R9', 'R10', 'R11', 'R12', 'R13', 'R14', 'R15')
COST_PER_1M_TOKENS_USD: Dict[str, Tuple[float, float]] = {'i7': (0.0, 0.0), 'q14': (0.0, 0.0), 'mock': (0.0, 0.0), 'cloud': (0.27, 1.1), 'b1': (0.27, 1.1)}

def _call_with_accepted_kwargs(fn: Any, *args: Any, **kwargs: Any) -> Any:
    sig = inspect.signature(fn)
    accepts_var_kw = any((p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()))
    if accepts_var_kw:
        return fn(*args, **kwargs)
    filtered = {k: v for k, v in kwargs.items() if k in sig.parameters}
    return fn(*args, **filtered)

def _load_cv5_fold(config_path: Path, fold: int, cfg: Dict[str, Any]) -> Tuple[List[Any], List[Any]]:
    from src.data_loader import get_cv5_fold_data
    res = _call_with_accepted_kwargs(get_cv5_fold_data, fold=fold, fold_id=fold, fold_idx=fold, config_path=str(config_path), config=cfg)
    if isinstance(res, dict):
        kb_docs = res.get('kb_docs') or res.get('train_kb_docs') or res.get('train_docs') or []
        eval_cases = res.get('eval_cases') or res.get('val_cases') or res.get('test_cases') or []
        return (list(kb_docs), list(eval_cases))
    kb_docs, eval_cases = res
    return (list(kb_docs), list(eval_cases))

def _load_external_split(config_path: Path, tier_filter: str, cfg: Dict[str, Any]) -> Tuple[List[Any], List[Any]]:
    from src.data_loader import get_external_eval_data
    res = _call_with_accepted_kwargs(get_external_eval_data, tier_filter=tier_filter, heldout_subset=tier_filter, tier=tier_filter, config_path=str(config_path), config=cfg)
    if isinstance(res, dict):
        kb_docs = res.get('kb_docs') or res.get('dev_kb_docs') or res.get('train_docs') or []
        eval_cases = res.get('eval_cases') or res.get('ext_cases') or res.get('test_cases') or []
        return (list(kb_docs), list(eval_cases))
    kb_docs, eval_cases = res
    return (list(kb_docs), list(eval_cases))

def _load_guidelines(config_path: Path, cfg: Dict[str, Any]) -> List[Any]:
    from src.chunking_and_kb import load_external_guidelines
    rel_dir = cfg.get('paths', {}).get('external_guidelines_dir', 'external_guidelines')
    guide_dir = (config_path.parent.parent / rel_dir).resolve()
    try:
        docs = _call_with_accepted_kwargs(load_external_guidelines, guidelines_dir=str(guide_dir), directory=str(guide_dir), path=str(guide_dir))
        return list(docs or [])
    except TypeError:
        return list(load_external_guidelines(str(guide_dir)) or [])

def _apply_chunker(docs: Sequence[Any], strategy: str, cfg: Dict[str, Any], embedder: Optional[EmbeddingProvider]=None) -> List[Any]:
    from src.chunking_and_kb import FixedTokenChunker, SemanticChunker, StructuralParentChildChunker
    ck_cfg = cfg.get('controlled_ablations', {}).get('chunking_strategies', {}).get(strategy, {})
    if strategy == 'C-Struct':
        chunker = _call_with_accepted_kwargs(StructuralParentChildChunker, child_max_tokens=ck_cfg.get('child_max_tokens', 320), max_child_tokens=ck_cfg.get('child_max_tokens', 320), preserve_prescription_integrity=ck_cfg.get('preserve_prescription_integrity', True), prepend_deterministic_path=ck_cfg.get('prepend_deterministic_path', True))
    elif strategy == 'C-Semantic':
        chunker = _call_with_accepted_kwargs(SemanticChunker, embedder=embedder, embedding_provider=embedder, similarity_drop_percentile=ck_cfg.get('similarity_drop_percentile', 20), min_chunk_tokens=ck_cfg.get('min_chunk_tokens', 128), max_chunk_tokens=ck_cfg.get('max_chunk_tokens', 512))
    else:
        chunker = _call_with_accepted_kwargs(FixedTokenChunker, chunk_size_tokens=ck_cfg.get('chunk_size_tokens', 448), chunk_size=ck_cfg.get('chunk_size_tokens', 448), overlap_ratio=ck_cfg.get('overlap_ratio', 0.2))
    for method_name in ('chunk_documents', 'chunk_docs', 'chunk', 'split_documents'):
        fn = getattr(chunker, method_name, None)
        if callable(fn):
            return list(fn(list(docs)))
    return list(docs)

def _sample_kb(docs: Sequence[Any], ratio: float, seed: int=101) -> List[Any]:
    if ratio >= 0.999:
        return list(docs)
    from src.chunking_and_kb import sample_kb_subset
    try:
        return list(_call_with_accepted_kwargs(sample_kb_subset, docs=list(docs), documents=list(docs), ratio=ratio, fraction=ratio, seed=seed))
    except TypeError:
        return list(sample_kb_subset(list(docs), ratio, seed=seed))

def _build_safety_guardrail(config_path: Path, cfg: Dict[str, Any]) -> Any:
    from src.safety_guardrail import DeterministicSafetyGuardrail
    rules_rel = cfg.get('paths', {}).get('safety_rules_json', 'config/safety_rules_oncology_tcm.json')
    rules_path = (config_path.parent.parent / rules_rel).resolve()
    try:
        return _call_with_accepted_kwargs(DeterministicSafetyGuardrail, rules_path=str(rules_path) if rules_path.is_file() else None, config_path=str(config_path), config=cfg)
    except Exception:
        return DeterministicSafetyGuardrail()

class SplitKBIsolatedRAGWrapper(BaseRAGMethod):

    def __init__(self, base_method_id: str, method_cfg: Dict[str, Any], embedder: Optional[EmbeddingProvider]=None, graph_llm_client: Optional[UnifiedLLMClient]=None, general_top_k: int=2, case_top_k: int=3) -> None:
        super().__init__(method_id=f'{base_method_id}__KB-Split', config=method_cfg, embedder=embedder, graph_llm_client=graph_llm_client)
        self.base_method_id = base_method_id
        self.general_top_k = general_top_k
        self.case_top_k = case_top_k
        self.general_retriever = build_rag_method(base_method_id, config=method_cfg, embedder=embedder, graph_llm_client=graph_llm_client)
        self.case_retriever = build_rag_method(base_method_id, config=method_cfg, embedder=embedder, graph_llm_client=graph_llm_client)
        self._has_general = False

    def build_index(self, docs: List[Any], cache_dir: str, llm_client: Optional[UnifiedLLMClient]=None) -> Dict[str, Any]:
        self._register_docs(docs)
        general_docs: List[Any] = []
        case_docs: List[Any] = []
        for d in docs:
            st = str(get_field(d, 'source_type', 'pbk_case') or 'pbk_case').lower()
            if any((k in st for k in ('guideline', 'general', 'textbook', 'rule', 'safety'))):
                general_docs.append(d)
            else:
                case_docs.append(d)
        case_stats = self.case_retriever.build_index(case_docs, cache_dir=str(Path(cache_dir) / 'split_cases'), llm_client=llm_client)
        gen_stats = {'index_time_sec': 0.0, 'num_docs': 0, 'num_nodes': 0, 'num_edges': 0, 'cache_hit': True}
        if general_docs:
            self._has_general = True
            gen_stats = self.general_retriever.build_index(general_docs, cache_dir=str(Path(cache_dir) / 'split_general'), llm_client=llm_client)
        self.index_stats = {'index_time_sec': round(case_stats.get('index_time_sec', 0.0) + gen_stats.get('index_time_sec', 0.0), 4), 'num_docs': len(docs), 'num_case_docs': len(case_docs), 'num_general_docs': len(general_docs), 'cache_hit': bool(case_stats.get('cache_hit', False) and gen_stats.get('cache_hit', True))}
        return self.index_stats

    def retrieve(self, case: Any, top_k: int=5) -> RetrievalTrace:
        t0 = time.perf_counter()
        self.case_retriever._runtime_llm_client = self._runtime_llm_client
        self.general_retriever._runtime_llm_client = self._runtime_llm_client
        gen_chunks = []
        extra_p = 0
        extra_c = 0
        extra_calls = 0
        if self._has_general and self.general_top_k > 0:
            gt = self.general_retriever.retrieve(case, top_k=self.general_top_k)
            gen_chunks = list(gt.chunks[:self.general_top_k])
            extra_p += gt.extra_llm_prompt_tokens
            extra_c += gt.extra_llm_completion_tokens
            extra_calls += gt.extra_llm_calls
        case_k = max(1, top_k - len(gen_chunks)) if self._has_general else top_k
        ct = self.case_retriever.retrieve(case, top_k=case_k)
        extra_p += ct.extra_llm_prompt_tokens
        extra_c += ct.extra_llm_completion_tokens
        extra_calls += ct.extra_llm_calls
        merged_chunks = gen_chunks + list(ct.chunks[:case_k])
        return RetrievalTrace(method_id=self.method_id, query=ct.query, chunks=merged_chunks, retrieval_latency_sec=time.perf_counter() - t0, extra_llm_prompt_tokens=extra_p, extra_llm_completion_tokens=extra_c, extra_llm_calls=extra_calls, diagnostics={'kb_organization': 'KB-Split', 'general_chunks': len(gen_chunks), 'case_chunks': len(merged_chunks) - len(gen_chunks)})

    def post_generate_hook(self, case: Any, prediction_json: Optional[Dict[str, Any]], trace: RetrievalTrace, llm_client: UnifiedLLMClient) -> Tuple[Optional[Dict[str, Any]], Dict[str, Any]]:
        return self.case_retriever.post_generate_hook(case, prediction_json, trace, llm_client)

def build_llm_client(backbone: str, cfg: Dict[str, Any], seed: int=42, for_b1_cloud: bool=False) -> UnifiedLLMClient:
    gen_cfg = cfg.get('generation_defaults', {})
    temp = float(gen_cfg.get('temperature', 0.0))
    max_tok = int(gen_cfg.get('max_tokens', 1536))
    retries = int(gen_cfg.get('max_retries', 3))
    if backbone == 'mock':
        return MockLLMClient(model=f'mock-{backbone}-s{seed}', seed=seed)
    if for_b1_cloud or backbone == 'cloud':
        c_cfg = cfg.get('models', {}).get('cloud_upper_bound_b1', {})
        api_key = os.environ.get(c_cfg.get('api_key_env', 'CLOUD_API_KEY'), '')
        base_url = os.environ.get(c_cfg.get('api_base_env', 'CLOUD_API_BASE'), '')
        model = os.environ.get(c_cfg.get('model_env', 'CLOUD_B1_MODEL'), c_cfg.get('default_model', 'deepseek-chat'))
        if not api_key:
            raise RuntimeError('CLOUD_API_KEY is not set in environment; cannot run B1 or --backbone cloud.')
        return UnifiedLLMClient(model=model, base_url=base_url, api_key=api_key, temperature=temp, max_tokens=max_tok, timeout=float(c_cfg.get('timeout_sec', 120)), max_retries=retries)
    bb_map = cfg.get('models', {}).get('local_backbones', {})
    if backbone not in bb_map:
        raise ValueError(f"Unknown local backbone '{backbone}'. Available: {list(bb_map.keys())}")
    bb = bb_map[backbone]
    return UnifiedLLMClient(model=bb['model_id'], base_url=bb['base_url'], api_key=os.environ.get(bb.get('api_key_env', 'VLLM_API_KEY'), bb.get('default_api_key', 'EMPTY')), temperature=temp, max_tokens=max_tok, max_retries=retries, extra_body={'seed': seed})

def build_graph_llm_client(backbone: str, cfg: Dict[str, Any], seed: int=42) -> UnifiedLLMClient:
    if backbone == 'mock':
        return MockLLMClient(model='mock-graph-builder', seed=seed)
    g_cfg = cfg.get('models', {}).get('graph_builder_cloud_api', {})
    api_key = os.environ.get(g_cfg.get('api_key_env', 'CLOUD_API_KEY'), '')
    if api_key:
        base_url = os.environ.get(g_cfg.get('api_base_env', 'CLOUD_API_BASE'), '')
        model = os.environ.get(g_cfg.get('model_env', 'CLOUD_GRAPH_MODEL'), g_cfg.get('default_model', 'deepseek-chat'))
        return UnifiedLLMClient(model=model, base_url=base_url, api_key=api_key, temperature=0.0, max_tokens=1024, timeout=float(g_cfg.get('timeout_sec', 90)), max_retries=int(g_cfg.get('max_retries', 3)), max_concurrency=int(g_cfg.get('max_concurrency', 8)))
    return build_llm_client(backbone, cfg, seed=seed, for_b1_cloud=False)

def build_embedder(backbone: str, cfg: Dict[str, Any]) -> EmbeddingProvider:
    emb_cfg = cfg.get('models', {}).get('embedding', {})
    rr_cfg = cfg.get('models', {}).get('reranker', {})
    mode = 'mock' if backbone == 'mock' else 'bge_m3'
    return EmbeddingProvider(mode=mode, embed_model_name=emb_cfg.get('model_id', 'BAAI/bge-m3'), rerank_model_name=rr_cfg.get('model_id', 'BAAI/bge-reranker-v2-m3'), device=emb_cfg.get('device', 'auto'), batch_size=int(emb_cfg.get('batch_size', 64)))

def load_completed_sample_ids(jsonl_path: Path) -> Set[str]:
    done: Set[str] = set()
    if not jsonl_path.is_file():
        return done
    with jsonl_path.open('r', encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
                sid = str(obj.get('sample_id') or '')
                if sid:
                    done.add(sid)
            except json.JSONDecodeError:
                continue
    return done

def _estimate_cost_usd(backbone: str, method_id: str, prompt_tok: int, comp_tok: int) -> float:
    key = 'b1' if method_id.upper() == 'B1' else backbone
    in_rate, out_rate = COST_PER_1M_TOKENS_USD.get(key, (0.0, 0.0))
    return round((prompt_tok * in_rate + comp_tok * out_rate) / 1000000.0, 6)

def serialize_prediction_record(case: Any, pred: CasePrediction, *, backbone: str, eval_mode: str, method_tag: str, seed: int, fold: Optional[int]=None, ablation_group: Optional[str]=None, ablation_value: Optional[str]=None) -> Dict[str, Any]:
    meta = get_field(case, 'metadata', {}) or {}
    gt = get_field(case, 'ground_truth', {}) or {}
    if not isinstance(gt, dict):
        gt = {}
    gt_herbs = get_field(case, 'gt_herbs', None) or get_field(case, 'gold_herbs', None) or gt.get('decoction_herbs') or gt.get('herbs') or meta.get('gt_herbs') or []
    gt_patents = get_field(case, 'gt_patent_medicines', None) or get_field(case, 'gold_patent_medicines', None) or gt.get('patent_medicines') or meta.get('patent_medicines') or []
    gt_syndromes = get_field(case, 'gt_syndromes', None) or get_field(case, 'gold_syndromes', None) or gt.get('tcm_syndromes_std') or gt.get('syndromes') or meta.get('tcm_syndromes_std') or []
    gt_decision = get_field(case, 'gt_decision_type', None) or get_field(case, 'decision_type', None) or gt.get('decision_type') or meta.get('decision_type')
    prev_herbs = get_field(case, 'prev_visit_herbs', None) or get_field(case, 'prior_herbs', None) or meta.get('prev_visit_herbs') or []
    p_dict = pred.to_dict()
    p_dict.update({'patient_uid': str(get_field(case, 'patient_uid', meta.get('patient_uid', '')) or ''), 'visit_seq': get_field(case, 'visit_seq', meta.get('visit_seq')), 'eval_tier': get_field(case, 'eval_tier', meta.get('eval_tier')), 'visit_date': str(get_field(case, 'visit_date', meta.get('visit_date', '')) or ''), 'is_followup': bool(get_field(case, 'is_followup', meta.get('is_followup', False))), 'cancer_subtype': str(get_field(case, 'cancer_subtype', meta.get('cancer_subtype', meta.get('cancer_subtype_at_visit', ''))) or ''), 'clinical_vignette': str(get_field(case, 'query_text', '') or ''), 'gt_herbs': gt_herbs, 'gt_patent_medicines': gt_patents, 'gt_syndromes': gt_syndromes, 'gt_decision_type': gt_decision, 'prev_visit_herbs': prev_herbs, 'backbone': backbone, 'eval_mode': eval_mode, 'method_tag': method_tag, 'seed': seed, 'fold': fold, 'ablation_group': ablation_group, 'ablation_value': ablation_value, 'latency_s': p_dict['total_latency_sec'], 'prompt_tokens': p_dict['total_prompt_tokens'], 'completion_tokens': p_dict['total_completion_tokens'], 'retrieved_doc_ids': p_dict['retrieval_trace']['doc_ids'], 'estimated_cost_usd': _estimate_cost_usd(backbone, pred.method_id, p_dict['total_prompt_tokens'], p_dict['total_completion_tokens'])})
    return p_dict

def execute_method_on_cases(*, method_obj: BaseRAGMethod, cases: Sequence[Any], llm_client: UnifiedLLMClient, out_jsonl: Path, backbone: str, eval_mode: str, method_tag: str, seed: int, fold: Optional[int]=None, top_k: int=5, safety_guardrail: Optional[Any]=None, resume: bool=True, append_mode: bool=False, workers: int=1, ablation_group: Optional[str]=None, ablation_value: Optional[str]=None) -> Path:
    out_jsonl.parent.mkdir(parents=True, exist_ok=True)
    completed_ids = load_completed_sample_ids(out_jsonl) if resume or append_mode else set()
    mode = 'a' if (resume or append_mode) and out_jsonl.is_file() else 'w'
    pending = [c for c in cases if str(get_field(c, 'sample_id', '')) not in completed_ids]
    desc = f'{backbone}|{eval_mode}|{method_tag}|s{seed}' + (f'|f{fold}' if fold is not None else '')
    if not pending:
        print(f'[RESUME-SKIP] {desc}: all {len(cases)} cases already completed -> {out_jsonl.name}')
        return out_jsonl
    n_workers = max(1, int(workers))
    if backbone == 'mock':
        n_workers = 1
    print(f'[RUN] {desc}: {len(pending)}/{len(cases)} pending cases (workers={n_workers}) -> {out_jsonl.name}')
    write_lock = threading.Lock()

    def _run_one(case_obj: Any) -> Dict[str, Any]:
        pred = method_obj.run_case(case_obj, llm_client=llm_client, top_k=top_k, safety_guardrail=safety_guardrail)
        return serialize_prediction_record(case_obj, pred, backbone=backbone, eval_mode=eval_mode, method_tag=method_tag, seed=seed, fold=fold, ablation_group=ablation_group, ablation_value=ablation_value)
    with out_jsonl.open(mode, encoding='utf-8') as fout:
        if n_workers <= 1:
            for case in tqdm(pending, desc=desc, leave=False):
                rec = _run_one(case)
                fout.write(json.dumps(rec, ensure_ascii=False) + '\n')
                fout.flush()
                try:
                    os.fsync(fout.fileno())
                except OSError:
                    pass
        else:
            with ThreadPoolExecutor(max_workers=n_workers) as ex:
                futs = [ex.submit(_run_one, c) for c in pending]
                for fut in tqdm(as_completed(futs), total=len(futs), desc=desc, leave=False):
                    rec = fut.result()
                    with write_lock:
                        fout.write(json.dumps(rec, ensure_ascii=False) + '\n')
                        fout.flush()
                        try:
                            os.fsync(fout.fileno())
                        except OSError:
                            pass
    return out_jsonl

def run_stage1(args: argparse.Namespace, cfg: Dict[str, Any], config_path: Path) -> List[str]:
    output_dir = Path(args.output_dir).resolve()
    pred_dir = output_dir / 'predictions'
    idx_dir = output_dir / 'indices'
    rep_dir = output_dir / 'reports'
    for d in (pred_dir, idx_dir, rep_dir):
        d.mkdir(parents=True, exist_ok=True)
    methods = [m.strip().upper() for m in args.methods.split(',') if m.strip()]
    seeds = [int(s.strip()) for s in args.seeds.split(',') if s.strip()]
    folds = [int(f.strip()) for f in args.folds.split(',') if f.strip()]
    top_k = int(args.top_k or cfg.get('retrieval_defaults', {}).get('top_k', 5))
    embedder = build_embedder(args.backbone, cfg)
    graph_llm = build_graph_llm_client(args.backbone, cfg, seed=seeds[0])
    ext_guidelines = _load_guidelines(config_path, cfg)
    splits: List[Tuple[Optional[int], List[Any], List[Any], str]] = []
    if args.eval_mode == 'cv5':
        for fold in folds:
            kb_docs, val_cases = _load_cv5_fold(config_path, fold, cfg)
            if args.max_cases is not None:
                val_cases = val_cases[:args.max_cases]
            splits.append((fold, list(kb_docs) + list(ext_guidelines), val_cases, f'cv5_fold{fold}'))
    else:
        kb_docs, ext_cases = _load_external_split(config_path, args.heldout_subset, cfg)
        if args.max_cases is not None:
            ext_cases = ext_cases[:args.max_cases]
        splits.append((None, list(kb_docs) + list(ext_guidelines), ext_cases, f'ext_{args.heldout_subset}'))
    chunked_cache: Dict[Tuple[str, str], List[Any]] = {}

    def _get_chunked_kb(split_tag: str, raw_docs: List[Any], chunk_strat: str) -> List[Any]:
        key = (split_tag, chunk_strat)
        if key not in chunked_cache:
            chunked_cache[key] = _apply_chunker(raw_docs, chunk_strat, cfg, embedder=embedder)
        return chunked_cache[key]
    stage1_method_cfg_map = cfg.get('benchmark_methods', {})
    for method_id in methods:
        if method_id == 'B1' and args.backbone != 'mock' and (not os.environ.get('CLOUD_API_KEY')):
            print('[SKIP] B1 skipped because CLOUD_API_KEY is not set.')
            continue
        m_cfg = dict(stage1_method_cfg_map.get(method_id, {}))
        chunk_strat = m_cfg.get('chunking_override', cfg.get('retrieval_defaults', {}).get('default_chunking', 'C-Fixed'))
        for split_idx, (fold, raw_kb_docs, eval_cases, split_tag) in enumerate(splits):
            kb_chunks = _get_chunked_kb(split_tag, raw_kb_docs, chunk_strat)
            retriever = build_rag_method(method_id, config=m_cfg, embedder=embedder, graph_llm_client=graph_llm)
            cache_subdir = str(idx_dir / f'{split_tag}_{chunk_strat}')
            retriever.build_index(kb_chunks, cache_dir=cache_subdir, llm_client=graph_llm)
            for seed in seeds:
                llm_client = build_llm_client(args.backbone, cfg, seed=seed, for_b1_cloud=method_id == 'B1' and args.backbone != 'mock')
                out_jsonl = pred_dir / f'{args.backbone}_{args.eval_mode}_{method_id}_seed{seed}.jsonl'
                execute_method_on_cases(method_obj=retriever, cases=eval_cases, llm_client=llm_client, out_jsonl=out_jsonl, backbone=args.backbone, eval_mode=args.eval_mode, method_tag=method_id, seed=seed, fold=fold, top_k=top_k, safety_guardrail=None, resume=args.resume, append_mode=split_idx > 0, workers=args.workers)
    primary_seed = seeds[0]
    leaderboard_rows: List[Dict[str, Any]] = []
    method_records_map: Dict[str, List[Dict[str, Any]]] = {}
    for method_id in methods:
        p = pred_dir / f'{args.backbone}_{args.eval_mode}_{method_id}_seed{primary_seed}.jsonl'
        if not p.is_file():
            continue
        recs = load_predictions_jsonl(p)
        if not recs:
            continue
        method_records_map[method_id] = recs
        summary, vrows = compute_dataset_metrics(recs)
        ci = patient_cluster_bootstrap_ci(vrows, metric_keys=('top40_weighted_f1', 'herb_macro_f1', 'safety_violation_rate'), n_boot=2000 if len(vrows) >= 20 else 400, seed=42)
        row = {'method': method_id, 'n_patients': summary.get('n_patients', 0), 'n_visits': summary.get('n_visits', 0), 'top40_weighted_f1': summary.get('top40_weighted_f1'), 'top40_weighted_f1_ci_low': ci.get('top40_weighted_f1', {}).get('ci_low'), 'top40_weighted_f1_ci_high': ci.get('top40_weighted_f1', {}).get('ci_high'), 'herb_macro_f1': summary.get('herb_macro_f1'), 'herb_micro_f1': summary.get('herb_micro_f1'), 'pair_cooccurrence_recall': summary.get('pair_cooccurrence_recall'), 'patent_active_f1': summary.get('patent_active_f1'), 'syndrome_any_match_rate': summary.get('syndrome_any_match_rate'), 'longitudinal_decision_acc': summary.get('longitudinal_decision_acc'), 'tmr_inertia_rate': summary.get('tmr_inertia_rate'), 'safety_violation_rate': summary.get('safety_violation_rate'), 'citation_valid_rate': summary.get('citation_valid_rate'), 'latency_median_s': summary.get('latency_median_s'), 'latency_p95_s': summary.get('latency_p95_s')}
        leaderboard_rows.append(row)
    leaderboard_rows.sort(key=lambda r: (r['top40_weighted_f1'] if r.get('top40_weighted_f1') is not None else -1.0, r['herb_macro_f1'] if r.get('herb_macro_f1') is not None else -1.0, -(r['safety_violation_rate'] if r.get('safety_violation_rate') is not None else 1.0)), reverse=True)
    if leaderboard_rows:
        lb_csv = rep_dir / f'stage1_leaderboard_{args.backbone}_{args.eval_mode}.csv'
        with lb_csv.open('w', encoding='utf-8-sig', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=list(leaderboard_rows[0].keys()))
            writer.writeheader()
            writer.writerows(leaderboard_rows)
        (rep_dir / f'stage1_leaderboard_{args.backbone}_{args.eval_mode}.json').write_text(json.dumps(leaderboard_rows, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    if args.eval_mode == 'external' and method_records_map:
        evaluate_external_stratified(method_records_map, output_dir=rep_dir / f'external_stratified_{args.backbone}', n_boot=2000 if not args.max_cases else 400, seed=42)
    rag_only = [r['method'] for r in leaderboard_rows if r['method'].startswith('R')]
    top2 = rag_only[:2] if len(rag_only) >= 2 else rag_only
    winners_payload = {'backbone': args.backbone, 'eval_mode': args.eval_mode, 'selection_criterion': 'top40_weighted_f1 (tie-break: herb_macro_f1, lowest safety_violation_rate)', 'top2_rag_methods': top2, 'full_rag_ranking': rag_only}
    if args.eval_mode == 'cv5':
        cv_sel_path = rep_dir / f'selection_cv5_{args.backbone}.json'
        cv_sel_path.write_text(json.dumps(winners_payload, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
        legacy_path = rep_dir / f'stage1_top2_winners_{args.backbone}.json'
        legacy_path.write_text(json.dumps(winners_payload, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
        print(f'[STAGE 1 CV5 DONE] Frozen CV5 Top-2 winners saved to {cv_sel_path}: {top2}')
    else:
        ext_rep_path = rep_dir / f'stage1_external_ranking_{args.backbone}.json'
        ext_rep_path.write_text(json.dumps(winners_payload, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
        print(f'[STAGE 1 EXTERNAL DONE] External ranking logged to {ext_rep_path} (CV5 selection untouched)')
    return top2

def run_stage2(args: argparse.Namespace, cfg: Dict[str, Any], config_path: Path, override_top2: Optional[List[str]]=None) -> List[Dict[str, Any]]:
    output_dir = Path(args.output_dir).resolve()
    pred_dir = output_dir / 'predictions'
    idx_dir = output_dir / 'indices'
    rep_dir = output_dir / 'reports'
    for d in (pred_dir, idx_dir, rep_dir):
        d.mkdir(parents=True, exist_ok=True)
    if override_top2:
        top2 = override_top2
    elif args.methods and args.methods != ','.join(ALL_STAGE1_METHODS):
        top2 = [m.strip().upper() for m in args.methods.split(',') if m.strip() and m.strip().upper().startswith('R')][:2]
    else:
        cv_sel_path = rep_dir / f'selection_cv5_{args.backbone}.json'
        legacy_path = rep_dir / f'stage1_top2_winners_{args.backbone}.json'
        chosen = cv_sel_path if cv_sel_path.is_file() else legacy_path
        if chosen.is_file():
            top2 = json.loads(chosen.read_text(encoding='utf-8')).get('top2_rag_methods', [])
        else:
            raise RuntimeError(f'Frozen CV5 winner selection file missing ({cv_sel_path}). Run Stage 1 in `--eval-mode cv5` first or pass `--methods R_a,R_b` explicitly.')
    if not top2:
        raise RuntimeError('No RAG methods available for Stage 2 ablations.')
    print(f'[STAGE 2] Running 4 controlled ablations on Top-2 winners: {top2}')
    seeds = [int(s.strip()) for s in args.seeds.split(',') if s.strip()]
    folds = [int(f.strip()) for f in args.folds.split(',') if f.strip()]
    top_k = int(args.top_k or cfg.get('retrieval_defaults', {}).get('top_k', 5))
    embedder = build_embedder(args.backbone, cfg)
    graph_llm = build_graph_llm_client(args.backbone, cfg, seed=seeds[0])
    ext_guidelines = _load_guidelines(config_path, cfg)
    guardrail = _build_safety_guardrail(config_path, cfg)
    if args.eval_mode == 'cv5':
        splits = []
        for fold in folds:
            kb_docs, val_cases = _load_cv5_fold(config_path, fold, cfg)
            if args.max_cases is not None:
                val_cases = val_cases[:args.max_cases]
            splits.append((fold, list(kb_docs) + list(ext_guidelines), val_cases, f'cv5_fold{fold}'))
    else:
        kb_docs, ext_cases = _load_external_split(config_path, args.heldout_subset, cfg)
        if args.max_cases is not None:
            ext_cases = ext_cases[:args.max_cases]
        splits = [(None, list(kb_docs) + list(ext_guidelines), ext_cases, f'ext_{args.heldout_subset}')]
    s2_cfg = cfg.get('controlled_ablations', {})
    kb_ratios = s2_cfg.get('kb_size_sweep', {}).get('ratios', [0.2, 0.4, 0.6, 0.8, 1.0])
    kb_sweep_seed = int(s2_cfg.get('kb_size_sweep', {}).get('seed', 101))
    chunk_modes = ['C-Fixed', 'C-Struct', 'C-Semantic']
    kb_org_modes = ['KB-Mixed', 'KB-Split']
    safety_modes = ['Safety-Off', 'Safety-On']
    kb_split_cfg = s2_cfg.get('kb_organization', {}).get('KB-Split', {})
    gen_k = int(kb_split_cfg.get('general_kb_top_k', 2))
    case_k = int(kb_split_cfg.get('case_kb_top_k', 3))
    ablation_summary_rows: List[Dict[str, Any]] = []

    def _run_and_record(method_id: str, ablation_group: str, ablation_value: str, build_fn: Any, use_guardrail: Optional[Any]) -> None:
        method_tag = f'{method_id}__{ablation_group}_{ablation_value}'
        for split_idx, (fold, raw_docs, eval_cases, split_tag) in enumerate(splits):
            retriever = build_fn(raw_docs, split_tag)
            for seed in seeds:
                llm_client = build_llm_client(args.backbone, cfg, seed=seed)
                out_jsonl = pred_dir / f'{args.backbone}_{args.eval_mode}_{method_tag}_seed{seed}.jsonl'
                execute_method_on_cases(method_obj=retriever, cases=eval_cases, llm_client=llm_client, out_jsonl=out_jsonl, backbone=args.backbone, eval_mode=args.eval_mode, method_tag=method_tag, seed=seed, fold=fold, top_k=top_k, safety_guardrail=use_guardrail, resume=args.resume, append_mode=split_idx > 0, workers=args.workers, ablation_group=ablation_group, ablation_value=ablation_value)
        p = pred_dir / f'{args.backbone}_{args.eval_mode}_{method_tag}_seed{seeds[0]}.jsonl'
        if p.is_file():
            recs = load_predictions_jsonl(p)
            summary, _ = compute_dataset_metrics(recs, guardrail=guardrail)
            ablation_summary_rows.append({'method': method_id, 'ablation_group': ablation_group, 'ablation_value': ablation_value, 'n_patients': summary.get('n_patients', 0), 'n_visits': summary.get('n_visits', 0), 'top40_weighted_f1': summary.get('top40_weighted_f1'), 'herb_macro_f1': summary.get('herb_macro_f1'), 'pair_cooccurrence_recall': summary.get('pair_cooccurrence_recall'), 'patent_active_f1': summary.get('patent_active_f1'), 'longitudinal_decision_acc': summary.get('longitudinal_decision_acc'), 'tmr_inertia_rate': summary.get('tmr_inertia_rate'), 'safety_violation_rate': summary.get('safety_violation_rate'), 'citation_valid_rate': summary.get('citation_valid_rate'), 'latency_median_s': summary.get('latency_median_s')})
    base_chunk = str(cfg.get('retrieval_defaults', {}).get('default_chunking', 'C-Struct'))
    for method_id in top2:
        m_cfg = dict(cfg.get('benchmark_methods', {}).get(method_id, {}))
        ref_chunk = str(m_cfg.get('chunking_override', base_chunk))
        for ratio in kb_ratios:
            r_str = f'{float(ratio):.1f}'

            def _build_kb_ratio(raw_docs: List[Any], split_tag: str, _r: float=float(ratio), _rs: str=r_str, _rc: str=ref_chunk) -> BaseRAGMethod:
                sub_docs = _sample_kb(raw_docs, ratio=_r, seed=kb_sweep_seed)
                chunks = _apply_chunker(sub_docs, _rc, cfg, embedder=embedder)
                ret = build_rag_method(method_id, config=m_cfg, embedder=embedder, graph_llm_client=graph_llm)
                ret.build_index(chunks, cache_dir=str(idx_dir / f's2_{split_tag}_{_rc}_kb{_rs}'), llm_client=graph_llm)
                return ret
            _run_and_record(method_id, 'kb_size_sweep', r_str, _build_kb_ratio, use_guardrail=None)
        for ck in chunk_modes:

            def _build_chunk(raw_docs: List[Any], split_tag: str, _ck: str=ck) -> BaseRAGMethod:
                chunks = _apply_chunker(raw_docs, _ck, cfg, embedder=embedder)
                ret = build_rag_method(method_id, config=m_cfg, embedder=embedder, graph_llm_client=graph_llm)
                ret.build_index(chunks, cache_dir=str(idx_dir / f's2_{split_tag}_{_ck}'), llm_client=graph_llm)
                return ret
            _run_and_record(method_id, 'chunking', ck, _build_chunk, use_guardrail=None)
        for org in kb_org_modes:

            def _build_org(raw_docs: List[Any], split_tag: str, _org: str=org, _rc: str=ref_chunk) -> BaseRAGMethod:
                chunks = _apply_chunker(raw_docs, _rc, cfg, embedder=embedder)
                if _org == 'KB-Split':
                    ret: BaseRAGMethod = SplitKBIsolatedRAGWrapper(base_method_id=method_id, method_cfg=m_cfg, embedder=embedder, graph_llm_client=graph_llm, general_top_k=gen_k, case_top_k=case_k)
                else:
                    ret = build_rag_method(method_id, config=m_cfg, embedder=embedder, graph_llm_client=graph_llm)
                ret.build_index(chunks, cache_dir=str(idx_dir / f's2_{split_tag}_{_rc}_{_org}'), llm_client=graph_llm)
                return ret
            _run_and_record(method_id, 'kb_organization', org, _build_org, use_guardrail=None)
        for smode in safety_modes:

            def _build_safety(raw_docs: List[Any], split_tag: str, _rc: str=ref_chunk) -> BaseRAGMethod:
                chunks = _apply_chunker(raw_docs, _rc, cfg, embedder=embedder)
                ret = build_rag_method(method_id, config=m_cfg, embedder=embedder, graph_llm_client=graph_llm)
                ret.build_index(chunks, cache_dir=str(idx_dir / f's2_{split_tag}_{_rc}'), llm_client=graph_llm)
                return ret
            _run_and_record(method_id, 'safety_patch', smode, _build_safety, use_guardrail=guardrail if smode == 'Safety-On' else None)
    if ablation_summary_rows:
        s2_csv = rep_dir / f'stage2_ablations_{args.backbone}_{args.eval_mode}.csv'
        with s2_csv.open('w', encoding='utf-8-sig', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=list(ablation_summary_rows[0].keys()))
            writer.writeheader()
            writer.writerows(ablation_summary_rows)
        (rep_dir / f'stage2_ablations_{args.backbone}_{args.eval_mode}.json').write_text(json.dumps(ablation_summary_rows, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
        print(f'[STAGE 2 DONE] Ablation summary exported -> {s2_csv}')
    return ablation_summary_rows

def parse_args(argv: Optional[Sequence[str]]=None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description='PBK Lung Cancer TCM RAG Benchmark Master Runner (Crash-Proof Resume).')
    parser.add_argument('--config', type=Path, default=Path('config/benchmark_config.yaml'), help='Path to benchmark_config.yaml')
    parser.add_argument('--stage', choices=['1', '2', 'all'], default='1', help='Stage 1 (17-arm head-to-head), Stage 2 (Top-2 controlled ablations), or all.')
    parser.add_argument('--eval-mode', choices=['cv5', 'external'], default='external', help='Internal 5-fold CV (cv5) or independent held-out validation (external).')
    parser.add_argument('--heldout-subset', choices=['verified', 'verified_electronic', 'verified_record', 'all'], default='verified', help='External validation tier filter (only used when --eval-mode external).')
    parser.add_argument('--backbone', choices=['i7', 'q14', 'cloud', 'mock'], default='i7', help='Generator LLM backbone (i7=InternLM2.5-7B, q14=Qwen2.5-14B, cloud=B1 API, mock=CPU test).')
    parser.add_argument('--methods', type=str, default=','.join(ALL_STAGE1_METHODS), help='Comma-separated list of arms (e.g., B0,R1,R2,R5,R14,R15).')
    parser.add_argument('--folds', type=str, default='0,1,2,3,4', help='Comma-separated fold indices for cv5 mode.')
    parser.add_argument('--seeds', type=str, default='42', help='Comma-separated random seeds (e.g., 42,43,44).')
    parser.add_argument('--max-cases', type=int, default=None, help='Optional cap on evaluation cases per split for quick smoke runs.')
    parser.add_argument('--top-k', type=int, default=None, help='Override retrieval top_k (default from benchmark_config.yaml).')
    parser.add_argument('--output-dir', type=Path, default=Path('outputs'), help='Root directory for predictions/, indices/, and reports/.')
    parser.add_argument('--resume', action='store_true', help='Skip already-completed sample_ids in existing prediction JSONLs.')
    parser.add_argument('--workers', type=int, default=8, help='Concurrent generation workers for vLLM/cloud continuous batching (mock forces 1).')
    return parser.parse_args(argv)

def main(argv: Optional[Sequence[str]]=None) -> int:
    args = parse_args(argv)
    config_path = args.config.resolve()
    if not config_path.is_file():
        print(f'[ERROR] Config file not found: {config_path}', file=sys.stderr)
        return 1
    cfg = yaml.safe_load(config_path.read_text(encoding='utf-8'))
    t0 = time.perf_counter()
    top2: Optional[List[str]] = None
    if args.stage in {'1', 'all'}:
        top2 = run_stage1(args, cfg, config_path)
    if args.stage in {'2', 'all'}:
        run_stage2(args, cfg, config_path, override_top2=top2)
    elapsed = time.perf_counter() - t0
    print(f'[COMPLETE] Runner finished in {elapsed:.1f}s (stage={args.stage}, mode={args.eval_mode}, backbone={args.backbone}).')
    return 0
if __name__ == '__main__':
    raise SystemExit(main())
