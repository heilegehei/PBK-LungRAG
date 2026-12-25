from __future__ import annotations
import hashlib
import importlib.util
import json
import re
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple
import networkx as nx
import numpy as np
from src.llm_client import EmbeddingProvider, UnifiedLLMClient
from src.retrievers.base import BaseRAGMethod, RetrievalTrace, RetrievedChunk, build_case_query_text, compute_docs_fingerprint, ensure_dir, make_index_audit, tokenize_chinese
from src.retrievers.lexical_dense import BM25Index, DenseVectorIndex
_HAS_OFFICIAL_LIGHTRAG = importlib.util.find_spec('lightrag') is not None
_HAS_OFFICIAL_GRAPHRAG = importlib.util.find_spec('graphrag') is not None
CONTROLLED_MEDICAL_ONTOLOGY: Dict[str, Dict[str, Any]] = {'ONC_LUAD': {'label': '肺腺癌(LUAD)', 'category': 'cancer_subtype', 'synonyms': ['肺腺癌', '腺癌', 'luad', '肺泡细胞癌', 'egfr', 'alk', 'ros1']}, 'ONC_LUSC': {'label': '肺鳞癌(LUSC)', 'category': 'cancer_subtype', 'synonyms': ['肺鳞癌', '鳞癌', '鳞状细胞癌', 'lusc', '中央型肺癌']}, 'ONC_SCLC': {'label': '小细胞肺癌(SCLC)', 'category': 'cancer_subtype', 'synonyms': ['小细胞肺癌', '小细胞', 'sclc', '广泛期', '局限期']}, 'WM_SURGERY': {'label': '肺癌术后康复期', 'category': 'wm_phase', 'synonyms': ['术后', '手术', '肺叶切除', '楔形切除', '纵隔淋巴结清扫', '术后调理']}, 'WM_CHEMO_MYELOSUPP': {'label': '化疗与骨髓抑制管理', 'category': 'wm_phase', 'synonyms': ['化疗', '顺铂', '卡铂', '培美曲塞', '紫杉醇', '依托泊苷', '骨髓抑制', '白细胞', '血小板', '贫血', '恶心', '呕吐']}, 'WM_TARGETED_TKI': {'label': '靶向治疗(EGFR/ALK-TKI)及不良反应', 'category': 'wm_phase', 'synonyms': ['靶向', '奥希替尼', '泰瑞沙', '吉非替尼', '易瑞沙', '厄洛替尼', '埃克替尼', '阿美替尼', '克唑替尼', '阿来替尼', '皮疹', '甲沟炎', '腹泻', '肝损伤', 'tki']}, 'WM_IMMUNO_IRAE': {'label': '免疫治疗(PD-1/PD-L1)与irAE红旗', 'category': 'wm_phase', 'synonyms': ['免疫治疗', '免疫', 'pd-1', 'pd-l1', '帕博利珠单抗', '信迪利单抗', '卡瑞利珠单抗', '替雷利珠单抗', '间质性肺炎', '免疫性肺炎', 'irae', '心肌炎', '甲状腺']}, 'WM_RADIOTHERAPY': {'label': '放疗与放射性肺炎/食管炎', 'category': 'wm_phase', 'synonyms': ['放疗', '放射治疗', '放射性肺炎', '放射性食管炎', '干咳', '咽痛', '吞咽痛']}, 'WM_REDFLAG_EMERGENCY': {'label': '肿瘤急症与安全红旗(咯血/积液/脑转移)', 'category': 'safety', 'synonyms': ['咯血', '痰中带血', '大咯血', '胸腔积液', '心包积液', '脑转移', '骨转移', '肝转移', '上腔静脉', '抗凝', '华法林', '十八反', '十九畏', '禁忌']}, 'TCM_SYN_QI_YIN': {'label': '气阴两虚证', 'category': 'tcm_syndrome', 'synonyms': ['气阴两虚', '益气养阴', '口干', '咽干', '盗汗', '干咳少痰', '舌红少苔', '沙参', '麦冬', '太子参', '五味子']}, 'TCM_SYN_LUNG_SPLEEN': {'label': '肺脾气虚/痰湿蕴肺证', 'category': 'tcm_syndrome', 'synonyms': ['肺脾气虚', '脾虚', '痰湿', '健脾益气', '扶正培本', '乏力', '纳差', '便溏', '黄芪', '生黄芪', '党参', '白术', '炒白术', '茯苓', '生薏苡仁', '陈皮', '半夏']}, 'TCM_SYN_PHLEGM_STASIS': {'label': '痰瘀互结/毒瘀阻肺证', 'category': 'tcm_syndrome', 'synonyms': ['痰瘀互结', '气滞血瘀', '化痰散结', '活血化瘀', '胸痛', '舌紫暗', '瘀斑', '浙贝母', '瓜蒌', '夏枯草', '生牡蛎', '丹参', '郁金', '三七']}, 'TCM_DETOX_ANTICANCER': {'label': '朴老解毒散结抗瘤药组', 'category': 'tcm_principle', 'synonyms': ['解毒散结', '清热解毒', '白花蛇舌草', '半枝莲', '山慈菇', '石见穿', '藤梨根', '重楼', '肺瘤平', '肺瘤平膏', '华蟾素', '参一胶囊']}, 'TCM_TONIFY_MARROW': {'label': '补肾益髓升血药组', 'category': 'tcm_principle', 'synonyms': ['补肾益髓', '补气养血', '鸡血藤', '女贞子', '枸杞子', '补骨脂', '菟丝子', '黄精', '阿胶', '仙鹤草']}}
_CANONICAL_SYNONYM_GROUPS: List[List[str]] = [['黄芪', '生黄芪', '炙黄芪'], ['白术', '炒白术', '生白术'], ['半夏', '姜半夏', '法半夏', '清半夏'], ['沙参', '南沙参', '北沙参'], ['薏苡仁', '生薏苡仁', '炒薏苡仁', '生苡仁'], ['奥希替尼', '泰瑞沙', 'egfr-tki'], ['吉非替尼', '易瑞沙'], ['骨髓抑制', '白细胞减少', '粒细胞减少', '血小板减少'], ['肺瘤平', '肺瘤平膏', '益肺清化膏'], ['间质性肺炎', '免疫性肺炎', '放射性肺炎']]
_GRAPH_EXTRACT_SYSTEM_PROMPT = '[TASK:GRAPH_EXTRACT]\n你是中西医结合肺癌知识图谱构建专家。请从给定临床病历/指南/安全表中抽取核心结构化实体、关系、开放三元组与双层检索键。\n严格要求：仅输出紧凑单行 JSON（无Markdown代码块、无长解释）；entities 6-10项且description限8字以内；relations 4-8项；triples 4-8项；high_level_keys 3-6项；low_level_keys 4-8项。\n格式：{"entities":[{"name":"实体名","type":"cancer_subtype|wm_phase|wm_drug|adverse_event|symptom|tcm_syndrome|tcm_principle|tcm_herb|patent_medicine","description":"简述"}],"relations":[{"source":"源","target":"目标","relation":"关系","weight":1.0}],"triples":[{"subject":"主","predicate":"谓","object":"宾"}],"high_level_keys":["证候/治法/西医阶段主题"],"low_level_keys":["药味/西药/症状实体"]}'
_COMMUNITY_SUMMARY_SYSTEM_PROMPT = '[TASK:COMMUNITY_SUMMARY]\n你是肺癌中西医协同知识图谱社区摘要生成器。请基于给定的社区核心实体与关系，生成简明、准确的临床主题标题与120字以内摘要。\n仅输出严格 JSON 对象：{"title": "社区主题标题", "summary": "社区临床核心结论摘要"}'

def _rule_extract_doc_graph(doc: Dict[str, Any]) -> Dict[str, Any]:
    text = doc['text']
    meta = doc.get('metadata', {}) or {}
    entities: List[Dict[str, str]] = []
    seen: Set[str] = set()

    def _add(name: str, etype: str, desc: str) -> None:
        n = name.strip()
        if not n or n in seen:
            return
        seen.add(n)
        entities.append({'name': n, 'type': etype, 'description': desc})
    if meta.get('cancer_subtype'):
        _add(str(meta['cancer_subtype']), 'cancer_subtype', '肺癌病理亚型')
    for key, etype in (('wm_phases', 'wm_phase'), ('modern_therapies', 'wm_drug')):
        val = meta.get(key)
        if isinstance(val, list):
            for x in val:
                _add(str(x), etype, f'西医诊疗阶段/方案:{x}')
        elif val:
            _add(str(val), etype, f'西医诊疗阶段/方案:{val}')
    for cid, spec in CONTROLLED_MEDICAL_ONTOLOGY.items():
        cat = spec['category']
        for syn in spec['synonyms']:
            if syn.lower() in text.lower():
                _add(syn, cat, f"归属概念:{spec['label']}")
    if not entities:
        tokens = [t for t in tokenize_chinese(text) if len(t) >= 2][:6]
        for tok in tokens:
            _add(tok, 'clinical_term', '临床关键词')
    entities = entities[:16]
    relations: List[Dict[str, Any]] = []
    triples: List[Dict[str, str]] = []
    for i in range(len(entities) - 1):
        s_ent = entities[i]
        t_ent = entities[i + 1]
        pred = '协同干预' if s_ent['type'] != t_ent['type'] else '临床关联'
        relations.append({'source': s_ent['name'], 'target': t_ent['name'], 'relation': pred, 'weight': 1.0})
        triples.append({'subject': s_ent['name'], 'predicate': pred, 'object': t_ent['name']})
    high_keys = [e['name'] for e in entities if e['type'] in ('cancer_subtype', 'wm_phase', 'safety', 'tcm_syndrome', 'tcm_principle')][:6]
    low_keys = [e['name'] for e in entities if e['type'] not in ('cancer_subtype', 'wm_phase')][:8]
    if not high_keys and entities:
        high_keys = [entities[0]['name']]
    if not low_keys and entities:
        low_keys = [entities[0]['name']]
    return {'doc_id': doc['doc_id'], 'entities': entities, 'relations': relations, 'triples': triples, 'high_level_keys': high_keys, 'low_level_keys': low_keys}

def _extract_or_load_corpus_artifacts(docs: Sequence[Dict[str, Any]], cache_dir: str, llm_client: Optional[UnifiedLLMClient], *, max_text_chars: int=1200) -> Tuple[List[Dict[str, Any]], int, int, bool]:
    model_tag = llm_client.model if llm_client is not None else 'rule_fallback'
    fp = compute_docs_fingerprint(docs, extra=f'graph_extract_v2|{model_tag}')
    cdir = ensure_dir(cache_dir)
    cache_path = cdir / f'shared_graph_extract_{fp}.json'
    if cache_path.exists():
        try:
            with open(cache_path, 'r', encoding='utf-8') as f:
                saved = json.load(f)
            if saved.get('fingerprint') == fp and len(saved.get('records', [])) == len(docs):
                return (list(saved['records']), int(saved.get('extraction_tokens_in', 0)), int(saved.get('extraction_tokens_out', 0)), True)
        except Exception:
            pass
    model_slug = re.sub('[^A-Za-z0-9._-]+', '_', str(model_tag)).strip('_') or 'model'
    doc_cache_dir = ensure_dir(cdir.parent) if cdir.parent != cdir else cdir
    doc_cache_path = doc_cache_dir / f'shared_doc_graph_extract_v2_{model_slug}.jsonl'
    doc_cache: Dict[str, Dict[str, Any]] = {}
    if doc_cache_path.exists():
        try:
            with open(doc_cache_path, 'r', encoding='utf-8') as f:
                for ln in f:
                    ln = ln.strip()
                    if not ln:
                        continue
                    try:
                        obj = json.loads(ln)
                        key = str(obj.get('_cache_key', ''))
                        rec = obj.get('record')
                        if key and isinstance(rec, dict):
                            doc_cache[key] = rec
                    except Exception:
                        continue
        except Exception:
            pass

    def _doc_cache_key(doc: Dict[str, Any]) -> str:
        h = hashlib.sha256(str(doc.get('text', '')).encode('utf-8')).hexdigest()[:16]
        return f"{doc.get('doc_id', '')}|{h}"
    tokens_in = 0
    tokens_out = 0
    records_by_idx: List[Optional[Dict[str, Any]]] = [None] * len(docs)
    missing_indices: List[int] = []
    for idx, doc in enumerate(docs):
        ck = _doc_cache_key(doc)
        if ck in doc_cache:
            records_by_idx[idx] = doc_cache[ck]
        else:
            missing_indices.append(idx)
    if llm_client is not None and missing_indices:

        def _slice_clinical_and_rx(text: str, budget: int) -> str:
            if len(text) <= budget:
                return text
            marker = '=== 朴炳奎教授肺癌辨证处方记录 ==='
            if marker in text:
                vig, rx = text.split(marker, 1)
                half = max(350, budget // 2)
                return vig[:half].strip() + '\n\n' + marker + rx[:budget - half].strip()
            return text[:budget]
        missing_docs = [docs[i] for i in missing_indices]
        msgs_list = [[{'role': 'system', 'content': _GRAPH_EXTRACT_SYSTEM_PROMPT}, {'role': 'user', 'content': f"doc_id={d['doc_id']} | source_type={d['source_type']}\n{_slice_clinical_and_rx(d['text'], max(max_text_chars, 1400))}"}] for d in missing_docs]
        orig_conc = getattr(llm_client, 'max_concurrency', 8)
        base_url = str(getattr(llm_client, 'base_url', '') or '')
        if ('127.0.0.1' in base_url or 'localhost' in base_url) and orig_conc < 24:
            llm_client.max_concurrency = 24
        try:
            responses = llm_client.generate_batch(msgs_list, expect_json=True, max_tokens=1536)
        finally:
            llm_client.max_concurrency = orig_conc
        new_cache_lines: List[str] = []
        for idx, doc, resp in zip(missing_indices, missing_docs, responses):
            tokens_in += resp.prompt_tokens
            tokens_out += resp.completion_tokens
            rule_fb = _rule_extract_doc_graph(doc)
            if resp.parse_success and isinstance(resp.parsed_json, dict):
                pj = resp.parsed_json
                ents = pj.get('entities') if isinstance(pj.get('entities'), list) and pj.get('entities') else rule_fb['entities']
                rels = pj.get('relations') if isinstance(pj.get('relations'), list) else rule_fb['relations']
                triples = pj.get('triples') if isinstance(pj.get('triples'), list) and pj.get('triples') else rule_fb['triples']
                hkeys = pj.get('high_level_keys') if isinstance(pj.get('high_level_keys'), list) and pj.get('high_level_keys') else rule_fb['high_level_keys']
                lkeys = pj.get('low_level_keys') if isinstance(pj.get('low_level_keys'), list) and pj.get('low_level_keys') else rule_fb['low_level_keys']
                ent_names = {str(e.get('name', '')).strip() for e in ents if isinstance(e, dict)}
                clean_ents = [{'name': str(e.get('name', '')).strip(), 'type': str(e.get('type', 'clinical_term')), 'description': str(e.get('description', ''))} for e in ents if isinstance(e, dict) and str(e.get('name', '')).strip()]
                for fe in rule_fb['entities']:
                    if fe['name'] not in ent_names and len(clean_ents) < 20:
                        clean_ents.append(fe)
                        ent_names.add(fe['name'])
                rec = {'doc_id': doc['doc_id'], 'entities': clean_ents, 'relations': [r for r in rels if isinstance(r, dict) and r.get('source') and r.get('target')], 'triples': [t for t in triples if isinstance(t, dict) and t.get('subject') and t.get('object')], 'high_level_keys': [str(k) for k in hkeys if str(k).strip()], 'low_level_keys': [str(k) for k in lkeys if str(k).strip()]}
            else:
                rec = rule_fb
            records_by_idx[idx] = rec
            new_cache_lines.append(json.dumps({'_cache_key': _doc_cache_key(doc), 'record': rec}, ensure_ascii=False))
        if new_cache_lines:
            try:
                with open(doc_cache_path, 'a', encoding='utf-8') as f:
                    for ln in new_cache_lines:
                        f.write(ln + '\n')
            except Exception:
                pass
    else:
        for idx in missing_indices:
            records_by_idx[idx] = _rule_extract_doc_graph(docs[idx])
    records: List[Dict[str, Any]] = [r for r in records_by_idx if r is not None]
    try:
        with open(cache_path, 'w', encoding='utf-8') as f:
            json.dump({'fingerprint': fp, 'model': model_tag, 'extraction_tokens_in': tokens_in, 'extraction_tokens_out': tokens_out, 'records': records}, f, ensure_ascii=False)
    except Exception:
        pass
    return (records, tokens_in, tokens_out, False)

def _cosine_match_names(query: str, names: Sequence[str], name_embs: np.ndarray, embedder: EmbeddingProvider, top_k: int=8) -> List[Tuple[int, float]]:
    if not names or name_embs.shape[0] == 0:
        return []
    q_vec = embedder.embed_query(query).astype(np.float32)
    cos_scores = np.dot(name_embs, q_vec).astype(np.float64)
    q_lower = query.lower()
    for idx, nm in enumerate(names):
        if nm and nm.lower() in q_lower:
            cos_scores[idx] += 0.35
    k = min(int(top_k), len(names))
    order = np.argsort(-cos_scores, kind='stable')[:k]
    return [(int(i), float(cos_scores[i])) for i in order]

class R9_MicrosoftGraphRAG(BaseRAGMethod):
    method_id = 'R9'
    name = 'MicrosoftGraphRAG'

    def __init__(self, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self.search_mode = str(self.config.get('search_mode', 'local')).lower()
        self.embedder = self.embedder or EmbeddingProvider(mode='auto')
        self.dense = DenseVectorIndex(embedder=self.embedder)
        self.bm25 = BM25Index()
        self.graph: nx.Graph = nx.Graph()
        self.communities: List[Dict[str, Any]] = []
        self.entity_to_comm: Dict[str, int] = {}
        self.entity_names: List[str] = []
        self.entity_embs: np.ndarray = np.zeros((0, 1), dtype=np.float32)
        self.comm_embs: np.ndarray = np.zeros((0, 1), dtype=np.float32)

    def _detect_communities(self, G: nx.Graph) -> List[List[str]]:
        if G.number_of_nodes() == 0:
            return []
        if G.number_of_edges() == 0:
            return [[n] for n in sorted(G.nodes())]
        try:
            comms = nx.algorithms.community.louvain_communities(G, weight='weight', seed=42)
            return [sorted(list(c)) for c in comms]
        except Exception:
            comms = nx.algorithms.community.greedy_modularity_communities(G, weight='weight')
            return [sorted(list(c)) for c in comms]

    def build_index(self, docs: List[Any], cache_dir: str, llm_client: Optional[UnifiedLLMClient]=None) -> Dict[str, Any]:
        t0 = time.perf_counter()
        self._register_docs(docs)
        builder_llm = llm_client or self.graph_llm_client
        self.bm25.build_or_load(self.docs, cache_dir, cache_tag='shared_bm25')
        self.dense.build_or_load(self.docs, cache_dir, cache_tag='shared_dense')
        model_tag = builder_llm.model if builder_llm is not None else 'rule_fallback'
        fp = compute_docs_fingerprint(self.docs, extra=f'r9_msgraphrag|{model_tag}')
        cdir = ensure_dir(cache_dir)
        snap_path = cdir / f'r9_snapshot_{fp}.json'
        cache_hit = False
        tokens_in = 0
        tokens_out = 0
        if snap_path.exists():
            try:
                with open(snap_path, 'r', encoding='utf-8') as f:
                    snap = json.load(f)
                if snap.get('fingerprint') == fp:
                    self._load_snapshot(snap)
                    cache_hit = True
            except Exception:
                cache_hit = False
        if not cache_hit:
            records, ext_in, ext_out, ext_hit = _extract_or_load_corpus_artifacts(self.docs, cache_dir, builder_llm)
            if not ext_hit:
                tokens_in += ext_in
                tokens_out += ext_out
            else:
                tokens_in += ext_in
                tokens_out += ext_out
            G = nx.Graph()
            for rec in records:
                doc_id = rec['doc_id']
                for ent in rec['entities']:
                    nm = ent['name']
                    if not G.has_node(nm):
                        G.add_node(nm, type=ent.get('type', 'clinical_term'), description=ent.get('description', ''), doc_ids=[doc_id])
                    else:
                        dids = G.nodes[nm]['doc_ids']
                        if doc_id not in dids:
                            dids.append(doc_id)
                for rel in rec['relations']:
                    u, v = (str(rel['source']).strip(), str(rel['target']).strip())
                    if not u or not v or u == v:
                        continue
                    if not G.has_node(u):
                        G.add_node(u, type='clinical_term', description='', doc_ids=[doc_id])
                    if not G.has_node(v):
                        G.add_node(v, type='clinical_term', description='', doc_ids=[doc_id])
                    if G.has_edge(u, v):
                        G[u][v]['weight'] = float(G[u][v].get('weight', 1.0)) + float(rel.get('weight', 1.0))
                        if doc_id not in G[u][v]['doc_ids']:
                            G[u][v]['doc_ids'].append(doc_id)
                    else:
                        G.add_edge(u, v, relation=str(rel.get('relation', '关联')), weight=float(rel.get('weight', 1.0)), doc_ids=[doc_id])
            self.graph = G
            raw_comms = self._detect_communities(G)
            self.communities = []
            self.entity_to_comm = {}
            comm_prompts: List[List[Dict[str, str]]] = []
            comm_meta: List[Tuple[int, List[str], List[str]]] = []
            for cid, members in enumerate(raw_comms):
                for m in members:
                    self.entity_to_comm[m] = cid
                doc_set: List[str] = []
                rel_lines: List[str] = []
                for m in members:
                    for did in G.nodes[m].get('doc_ids', []):
                        if did not in doc_set:
                            doc_set.append(did)
                sub = G.subgraph(members)
                for u, v, edata in list(sub.edges(data=True))[:15]:
                    rel_lines.append(f"{u} -[{edata.get('relation', '关联')}]-> {v}")
                comm_meta.append((cid, members, doc_set))
                comm_prompts.append([{'role': 'system', 'content': _COMMUNITY_SUMMARY_SYSTEM_PROMPT}, {'role': 'user', 'content': f"社区编号:{cid}\n核心实体:{'、'.join(members[:15])}\n主要关系:\n" + '\n'.join(rel_lines[:12])}])
            if builder_llm is not None and comm_prompts:
                orig_c = getattr(builder_llm, 'max_concurrency', 8)
                burl = str(getattr(builder_llm, 'base_url', '') or '')
                if ('127.0.0.1' in burl or 'localhost' in burl) and orig_c < 24:
                    builder_llm.max_concurrency = 24
                try:
                    resps = builder_llm.generate_batch(comm_prompts, expect_json=True, max_tokens=512)
                finally:
                    builder_llm.max_concurrency = orig_c
                for (cid, members, doc_set), resp in zip(comm_meta, resps):
                    tokens_in += resp.prompt_tokens
                    tokens_out += resp.completion_tokens
                    if resp.parse_success and isinstance(resp.parsed_json, dict):
                        title = str(resp.parsed_json.get('title') or f'社区{cid}')
                        summary = str(resp.parsed_json.get('summary') or f"核心临床实体：{'、'.join(members[:10])}")
                    else:
                        title = f"社区{cid}({'、'.join(members[:4])})"
                        summary = f"该肺癌知识社区聚合实体：{'、'.join(members[:12])}。"
                    self.communities.append({'community_id': cid, 'title': title, 'summary': summary, 'entities': members, 'doc_ids': doc_set})
            else:
                for cid, members, doc_set in comm_meta:
                    self.communities.append({'community_id': cid, 'title': f"社区{cid}({'、'.join(members[:4])})", 'summary': f"该肺癌诊疗社区涵盖 {'、'.join(members[:12])} 等关键中西医协同节点。", 'entities': members, 'doc_ids': doc_set})
            snap = {'fingerprint': fp, 'nodes': [{'id': n, **dict(d)} for n, d in self.graph.nodes(data=True)], 'edges': [{'u': u, 'v': v, **dict(d)} for u, v, d in self.graph.edges(data=True)], 'communities': self.communities}
            try:
                with open(snap_path, 'w', encoding='utf-8') as f:
                    json.dump(snap, f, ensure_ascii=False)
            except Exception:
                pass
        self._build_lookup_embeddings()
        self.index_stats = make_index_audit(index_time_sec=time.perf_counter() - t0, index_tokens_in=tokens_in, index_tokens_out=tokens_out, num_docs=len(self.docs), num_nodes=self.graph.number_of_nodes(), num_edges=self.graph.number_of_edges(), cache_hit=cache_hit)
        return self.index_stats

    def _load_snapshot(self, snap: Dict[str, Any]) -> None:
        G = nx.Graph()
        for n in snap.get('nodes', []):
            nid = n['id']
            attrs = {k: v for k, v in n.items() if k != 'id'}
            G.add_node(nid, **attrs)
        for e in snap.get('edges', []):
            u, v = (e['u'], e['v'])
            attrs = {k: val for k, val in e.items() if k not in ('u', 'v')}
            G.add_edge(u, v, **attrs)
        self.graph = G
        self.communities = list(snap.get('communities', []))
        self.entity_to_comm = {}
        for c in self.communities:
            cid = int(c['community_id'])
            for ent in c.get('entities', []):
                self.entity_to_comm[ent] = cid

    def _build_lookup_embeddings(self) -> None:
        self.entity_names = sorted(self.graph.nodes())
        ent_texts = [f"{nm} {self.graph.nodes[nm].get('description', '')}" for nm in self.entity_names]
        self.entity_embs = self.embedder.embed_texts(ent_texts, normalize=True) if ent_texts else np.zeros((0, 1), dtype=np.float32)
        comm_texts = [f"{c['title']} {c['summary']}" for c in self.communities]
        self.comm_embs = self.embedder.embed_texts(comm_texts, normalize=True) if comm_texts else np.zeros((0, 1), dtype=np.float32)

    def retrieve(self, case: Any, top_k: int=5) -> RetrievalTrace:
        t0 = time.perf_counter()
        query = build_case_query_text(case)
        doc_scores: Dict[str, float] = defaultdict(float)
        doc_comm_note: Dict[str, str] = {}
        d_all = self.dense.score_all(query)
        b_all = self.bm25.score_all(query)
        b_max = float(np.max(b_all)) if b_all.size > 0 and float(np.max(b_all)) > 0 else 1.0
        for idx, doc in enumerate(self.docs):
            doc_scores[doc['doc_id']] += 0.35 * max(0.0, float(d_all[idx])) + 0.15 * (float(b_all[idx]) / b_max)
        matched_comm_ids: List[int] = []
        matched_entities: List[str] = []
        if self.search_mode == 'global' and self.communities:
            q_vec = self.embedder.embed_query(query).astype(np.float32)
            c_scores = np.dot(self.comm_embs, q_vec).astype(np.float64)
            order = np.argsort(-c_scores, kind='stable')[:max(3, top_k)]
            for cid_idx in order:
                c = self.communities[int(cid_idx)]
                sc = max(0.0, float(c_scores[int(cid_idx)]))
                matched_comm_ids.append(int(c['community_id']))
                for did in c.get('doc_ids', []):
                    if did in self.doc_map:
                        doc_scores[did] += 0.65 * sc
                        doc_comm_note.setdefault(did, f"[GraphRAG全局社区:{c['title']}] {c['summary']}")
        else:
            ent_hits = _cosine_match_names(query, self.entity_names, self.entity_embs, self.embedder, top_k=8)
            for e_idx, e_score in ent_hits:
                enm = self.entity_names[e_idx]
                matched_entities.append(enm)
                cid = self.entity_to_comm.get(enm)
                comm_note = ''
                if cid is not None and cid < len(self.communities):
                    matched_comm_ids.append(cid)
                    c = self.communities[cid]
                    comm_note = f"[GraphRAG社区:{c['title']}] {c['summary']}"
                for did in self.graph.nodes[enm].get('doc_ids', []):
                    if did in self.doc_map:
                        doc_scores[did] += 0.45 * max(0.0, e_score)
                        if comm_note:
                            doc_comm_note.setdefault(did, comm_note)
                for nb in self.graph.neighbors(enm):
                    edge_w = float(self.graph[enm][nb].get('weight', 1.0))
                    for did in self.graph[enm][nb].get('doc_ids', []):
                        if did in self.doc_map:
                            doc_scores[did] += 0.2 * max(0.0, e_score) * min(2.0, edge_w)
                            if comm_note:
                                doc_comm_note.setdefault(did, comm_note)
        ranked = sorted(doc_scores.items(), key=lambda x: (-x[1], x[0]))[:top_k]
        chunks: List[RetrievedChunk] = []
        for did, sc in ranked:
            doc = self.doc_map[did]
            note = doc_comm_note.get(did, '')
            enriched = f"{note}\n{doc['text']}" if note else doc['text']
            chunks.append(self._make_chunk(doc, sc, text_override=enriched, reason=f'MicrosoftGraphRAG({self.search_mode})'))
        return RetrievalTrace(method_id=self.method_id, query=query, chunks=chunks, retrieval_latency_sec=time.perf_counter() - t0, diagnostics={'search_mode': self.search_mode, 'matched_entities': matched_entities[:8], 'matched_communities': list(dict.fromkeys(matched_comm_ids))[:5], 'official_pkg_available': _HAS_OFFICIAL_GRAPHRAG})

class R10_MedGraphRAG(BaseRAGMethod):
    method_id = 'R10'
    name = 'MedGraphRAG'

    def __init__(self, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self.embedder = self.embedder or EmbeddingProvider(mode='auto')
        self.dense = DenseVectorIndex(embedder=self.embedder)
        self.bm25 = BM25Index()
        self.graph: nx.Graph = nx.Graph()
        self.concept_ids: List[str] = []
        self.concept_embs: np.ndarray = np.zeros((0, 1), dtype=np.float32)

    def _map_entity_to_concepts(self, entity_name: str, entity_desc: str, concept_ids: Sequence[str], concept_embs: np.ndarray) -> List[str]:
        matched: List[str] = []
        probe = f'{entity_name} {entity_desc}'.lower()
        for cid in concept_ids:
            spec = CONTROLLED_MEDICAL_ONTOLOGY[cid]
            if any((syn.lower() in probe or probe.strip() == syn.lower() for syn in spec['synonyms'])):
                matched.append(cid)
        if not matched and concept_embs.shape[0] > 0:
            e_vec = self.embedder.embed_query(f'{entity_name} {entity_desc}').astype(np.float32)
            sims = np.dot(concept_embs, e_vec)
            best_i = int(np.argmax(sims))
            if float(sims[best_i]) >= 0.25:
                matched.append(concept_ids[best_i])
        return matched

    def build_index(self, docs: List[Any], cache_dir: str, llm_client: Optional[UnifiedLLMClient]=None) -> Dict[str, Any]:
        t0 = time.perf_counter()
        self._register_docs(docs)
        builder_llm = llm_client or self.graph_llm_client
        self.bm25.build_or_load(self.docs, cache_dir, cache_tag='shared_bm25')
        self.dense.build_or_load(self.docs, cache_dir, cache_tag='shared_dense')
        self.concept_ids = sorted(CONTROLLED_MEDICAL_ONTOLOGY.keys())
        concept_texts = [f"{CONTROLLED_MEDICAL_ONTOLOGY[cid]['label']} {' '.join(CONTROLLED_MEDICAL_ONTOLOGY[cid]['synonyms'])}" for cid in self.concept_ids]
        self.concept_embs = self.embedder.embed_texts(concept_texts, normalize=True)
        model_tag = builder_llm.model if builder_llm is not None else 'rule_fallback'
        fp = compute_docs_fingerprint(self.docs, extra=f'r10_medgraphrag|{model_tag}')
        cdir = ensure_dir(cache_dir)
        snap_path = cdir / f'r10_snapshot_{fp}.json'
        cache_hit = False
        tokens_in = 0
        tokens_out = 0
        if snap_path.exists():
            try:
                with open(snap_path, 'r', encoding='utf-8') as f:
                    snap = json.load(f)
                if snap.get('fingerprint') == fp:
                    self._load_snapshot(snap)
                    cache_hit = True
            except Exception:
                cache_hit = False
        if not cache_hit:
            records, ext_in, ext_out, _ = _extract_or_load_corpus_artifacts(self.docs, cache_dir, builder_llm)
            tokens_in += ext_in
            tokens_out += ext_out
            G = nx.Graph()
            for cid in self.concept_ids:
                spec = CONTROLLED_MEDICAL_ONTOLOGY[cid]
                G.add_node(f'L3::{cid}', layer=3, concept_id=cid, label=spec['label'], category=spec['category'])
            for rec in records:
                doc_id = rec['doc_id']
                l1_node = f'L1::{doc_id}'
                G.add_node(l1_node, layer=1, doc_id=doc_id)
                for ent in rec['entities']:
                    enm = ent['name']
                    l2_node = f'L2::{enm}'
                    if not G.has_node(l2_node):
                        G.add_node(l2_node, layer=2, name=enm, etype=ent.get('type', 'clinical_term'), description=ent.get('description', ''))
                    G.add_edge(l1_node, l2_node, edge_type='MENTIONS', weight=1.0)
                    cids = self._map_entity_to_concepts(enm, ent.get('description', ''), self.concept_ids, self.concept_embs)
                    for cid in cids:
                        G.add_edge(l2_node, f'L3::{cid}', edge_type='IS_A_CONCEPT', weight=1.0)
            self.graph = G
            snap = {'fingerprint': fp, 'nodes': [{'id': n, **dict(d)} for n, d in G.nodes(data=True)], 'edges': [{'u': u, 'v': v, **dict(d)} for u, v, d in G.edges(data=True)]}
            try:
                with open(snap_path, 'w', encoding='utf-8') as f:
                    json.dump(snap, f, ensure_ascii=False)
            except Exception:
                pass
        self.index_stats = make_index_audit(index_time_sec=time.perf_counter() - t0, index_tokens_in=tokens_in, index_tokens_out=tokens_out, num_docs=len(self.docs), num_nodes=self.graph.number_of_nodes(), num_edges=self.graph.number_of_edges(), cache_hit=cache_hit)
        return self.index_stats

    def _load_snapshot(self, snap: Dict[str, Any]) -> None:
        G = nx.Graph()
        for n in snap.get('nodes', []):
            nid = n['id']
            G.add_node(nid, **{k: v for k, v in n.items() if k != 'id'})
        for e in snap.get('edges', []):
            G.add_edge(e['u'], e['v'], **{k: v for k, v in e.items() if k not in ('u', 'v')})
        self.graph = G

    def retrieve(self, case: Any, top_k: int=5) -> RetrievalTrace:
        t0 = time.perf_counter()
        query = build_case_query_text(case)
        q_lower = query.lower()
        q_vec = self.embedder.embed_query(query).astype(np.float32)
        c_sims = np.dot(self.concept_embs, q_vec).astype(np.float64)
        for idx, cid in enumerate(self.concept_ids):
            if any((syn.lower() in q_lower for syn in CONTROLLED_MEDICAL_ONTOLOGY[cid]['synonyms'])):
                c_sims[idx] += 0.45
        top_c_order = np.argsort(-c_sims, kind='stable')[:4]
        selected_l3 = [(self.concept_ids[int(i)], float(c_sims[int(i)])) for i in top_c_order]
        l1_topdown_score: Dict[str, float] = defaultdict(float)
        l1_paths: Dict[str, List[str]] = defaultdict(list)
        for cid, c_sc in selected_l3:
            l3_node = f'L3::{cid}'
            if not self.graph.has_node(l3_node):
                continue
            clabel = CONTROLLED_MEDICAL_ONTOLOGY[cid]['label']
            for l2_node in self.graph.neighbors(l3_node):
                if self.graph.nodes[l2_node].get('layer') != 2:
                    continue
                ename = self.graph.nodes[l2_node].get('name', l2_node)
                ent_bonus = 1.4 if ename.lower() in q_lower else 1.0
                for l1_node in self.graph.neighbors(l2_node):
                    if self.graph.nodes[l1_node].get('layer') != 1:
                        continue
                    did = self.graph.nodes[l1_node].get('doc_id')
                    if did in self.doc_map:
                        l1_topdown_score[did] += max(0.05, c_sc) * ent_bonus * 0.25
                        path_str = f'{clabel}->{ename}'
                        if path_str not in l1_paths[did] and len(l1_paths[did]) < 4:
                            l1_paths[did].append(path_str)
        d_all = self.dense.score_all(query)
        b_all = self.bm25.score_all(query)
        b_max = float(np.max(b_all)) if b_all.size > 0 and float(np.max(b_all)) > 0 else 1.0
        final_scores: Dict[str, float] = {}
        for idx, doc in enumerate(self.docs):
            did = doc['doc_id']
            base_sim = 0.45 * max(0.0, float(d_all[idx])) + 0.2 * (float(b_all[idx]) / b_max)
            td_sc = min(1.0, l1_topdown_score.get(did, 0.0))
            final_scores[did] = base_sim + 0.35 * td_sc
        ranked = sorted(final_scores.items(), key=lambda x: (-x[1], x[0]))[:top_k]
        chunks: List[RetrievedChunk] = []
        for did, sc in ranked:
            doc = self.doc_map[did]
            paths = l1_paths.get(did, [])
            prefix = f"[MedGraphRAG三层路径: {' ; '.join(paths)}]\n" if paths else ''
            chunks.append(self._make_chunk(doc, sc, text_override=prefix + doc['text'], reason='MedGraphRAG三层U-Retrieval'))
        return RetrievalTrace(method_id=self.method_id, query=query, chunks=chunks, retrieval_latency_sec=time.perf_counter() - t0, diagnostics={'top_l3_concepts': [CONTROLLED_MEDICAL_ONTOLOGY[cid]['label'] for cid, _ in selected_l3]})

class R11_LightRAG(BaseRAGMethod):
    method_id = 'R11'
    name = 'LightRAG'

    def __init__(self, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self.embedder = self.embedder or EmbeddingProvider(mode='auto')
        self.dense = DenseVectorIndex(embedder=self.embedder)
        self.bm25 = BM25Index()
        self.graph: nx.Graph = nx.Graph()
        self.low_level_kv: Dict[str, Dict[str, Any]] = {}
        self.high_level_kv: Dict[str, Dict[str, Any]] = {}
        self.low_keys: List[str] = []
        self.high_keys: List[str] = []
        self.low_embs: np.ndarray = np.zeros((0, 1), dtype=np.float32)
        self.high_embs: np.ndarray = np.zeros((0, 1), dtype=np.float32)

    def build_index(self, docs: List[Any], cache_dir: str, llm_client: Optional[UnifiedLLMClient]=None) -> Dict[str, Any]:
        t0 = time.perf_counter()
        self._register_docs(docs)
        builder_llm = llm_client or self.graph_llm_client
        self.bm25.build_or_load(self.docs, cache_dir, cache_tag='shared_bm25')
        self.dense.build_or_load(self.docs, cache_dir, cache_tag='shared_dense')
        model_tag = builder_llm.model if builder_llm is not None else 'rule_fallback'
        fp = compute_docs_fingerprint(self.docs, extra=f'r11_lightrag|{model_tag}')
        cdir = ensure_dir(cache_dir)
        snap_path = cdir / f'r11_snapshot_{fp}.json'
        cache_hit = False
        tokens_in = 0
        tokens_out = 0
        if snap_path.exists():
            try:
                with open(snap_path, 'r', encoding='utf-8') as f:
                    snap = json.load(f)
                if snap.get('fingerprint') == fp:
                    self._load_snapshot(snap)
                    cache_hit = True
            except Exception:
                cache_hit = False
        if not cache_hit:
            records, ext_in, ext_out, _ = _extract_or_load_corpus_artifacts(self.docs, cache_dir, builder_llm)
            tokens_in += ext_in
            tokens_out += ext_out
            self.graph = nx.Graph()
            self.low_level_kv = {}
            self.high_level_kv = {}
            for rec in records:
                did = rec['doc_id']
                for lk in rec.get('low_level_keys', []):
                    entry = self.low_level_kv.setdefault(lk, {'key': lk, 'doc_ids': [], 'neighbors': []})
                    if did not in entry['doc_ids']:
                        entry['doc_ids'].append(did)
                    self.graph.add_node(lk, level='low')
                for hk in rec.get('high_level_keys', []):
                    entry = self.high_level_kv.setdefault(hk, {'key': hk, 'doc_ids': [], 'related_low': []})
                    if did not in entry['doc_ids']:
                        entry['doc_ids'].append(did)
                    self.graph.add_node(hk, level='high')
                for hk in rec.get('high_level_keys', []):
                    for lk in rec.get('low_level_keys', []):
                        if hk != lk:
                            self.graph.add_edge(hk, lk, doc_id=did, weight=1.0)
                            if lk not in self.high_level_kv[hk]['related_low'] and len(self.high_level_kv[hk]['related_low']) < 12:
                                self.high_level_kv[hk]['related_low'].append(lk)
                            if hk not in self.low_level_kv[lk]['neighbors'] and len(self.low_level_kv[lk]['neighbors']) < 12:
                                self.low_level_kv[lk]['neighbors'].append(hk)
                for rel in rec.get('relations', []):
                    u, v = (str(rel['source']).strip(), str(rel['target']).strip())
                    if u and v and (u != v):
                        self.graph.add_edge(u, v, relation=str(rel.get('relation', '关联')), doc_id=did, weight=1.0)
            snap = {'fingerprint': fp, 'low_level_kv': self.low_level_kv, 'high_level_kv': self.high_level_kv, 'nodes': [{'id': n, **dict(d)} for n, d in self.graph.nodes(data=True)], 'edges': [{'u': u, 'v': v, **dict(d)} for u, v, d in self.graph.edges(data=True)]}
            try:
                with open(snap_path, 'w', encoding='utf-8') as f:
                    json.dump(snap, f, ensure_ascii=False)
            except Exception:
                pass
        self._build_kv_embeddings()
        self.index_stats = make_index_audit(index_time_sec=time.perf_counter() - t0, index_tokens_in=tokens_in, index_tokens_out=tokens_out, num_docs=len(self.docs), num_nodes=self.graph.number_of_nodes(), num_edges=self.graph.number_of_edges(), cache_hit=cache_hit)
        return self.index_stats

    def _load_snapshot(self, snap: Dict[str, Any]) -> None:
        self.low_level_kv = dict(snap.get('low_level_kv', {}))
        self.high_level_kv = dict(snap.get('high_level_kv', {}))
        G = nx.Graph()
        for n in snap.get('nodes', []):
            G.add_node(n['id'], **{k: v for k, v in n.items() if k != 'id'})
        for e in snap.get('edges', []):
            G.add_edge(e['u'], e['v'], **{k: v for k, v in e.items() if k not in ('u', 'v')})
        self.graph = G

    def _build_kv_embeddings(self) -> None:
        self.low_keys = sorted(self.low_level_kv.keys())
        self.high_keys = sorted(self.high_level_kv.keys())
        low_texts = [f"{k} {' '.join(self.low_level_kv[k].get('neighbors', [])[:4])}" for k in self.low_keys]
        high_texts = [f"{k} {' '.join(self.high_level_kv[k].get('related_low', [])[:5])}" for k in self.high_keys]
        self.low_embs = self.embedder.embed_texts(low_texts, normalize=True) if low_texts else np.zeros((0, 1), dtype=np.float32)
        self.high_embs = self.embedder.embed_texts(high_texts, normalize=True) if high_texts else np.zeros((0, 1), dtype=np.float32)

    def retrieve(self, case: Any, top_k: int=5) -> RetrievalTrace:
        t0 = time.perf_counter()
        query = build_case_query_text(case)
        low_hits = _cosine_match_names(query, self.low_keys, self.low_embs, self.embedder, top_k=8)
        high_hits = _cosine_match_names(query, self.high_keys, self.high_embs, self.embedder, top_k=6)
        doc_scores: Dict[str, float] = defaultdict(float)
        doc_tags: Dict[str, List[str]] = defaultdict(list)
        matched_low: List[str] = []
        for idx, sc in low_hits:
            k = self.low_keys[idx]
            matched_low.append(k)
            for did in self.low_level_kv[k].get('doc_ids', []):
                if did in self.doc_map:
                    doc_scores[did] += 0.35 * max(0.0, sc)
                    if f'低层实体:{k}' not in doc_tags[did]:
                        doc_tags[did].append(f'低层实体:{k}')
        matched_high: List[str] = []
        for idx, sc in high_hits:
            k = self.high_keys[idx]
            matched_high.append(k)
            for did in self.high_level_kv[k].get('doc_ids', []):
                if did in self.doc_map:
                    doc_scores[did] += 0.35 * max(0.0, sc)
                    if f'高层主题:{k}' not in doc_tags[did]:
                        doc_tags[did].append(f'高层主题:{k}')
        d_all = self.dense.score_all(query)
        b_all = self.bm25.score_all(query)
        b_max = float(np.max(b_all)) if b_all.size > 0 and float(np.max(b_all)) > 0 else 1.0
        for idx, doc in enumerate(self.docs):
            did = doc['doc_id']
            doc_scores[did] += 0.35 * max(0.0, float(d_all[idx])) + 0.15 * (float(b_all[idx]) / b_max)
        ranked = sorted(doc_scores.items(), key=lambda x: (-x[1], x[0]))[:top_k]
        chunks: List[RetrievedChunk] = []
        for did, sc in ranked:
            doc = self.doc_map[did]
            tags = doc_tags.get(did, [])[:4]
            prefix = f"[LightRAG双层键: {' | '.join(tags)}]\n" if tags else ''
            chunks.append(self._make_chunk(doc, sc, text_override=prefix + doc['text'], reason='LightRAG双层键值融合'))
        return RetrievalTrace(method_id=self.method_id, query=query, chunks=chunks, retrieval_latency_sec=time.perf_counter() - t0, diagnostics={'matched_low_keys': matched_low[:6], 'matched_high_keys': matched_high[:6], 'official_pkg_available': _HAS_OFFICIAL_LIGHTRAG})

class R12_HippoRAG2(BaseRAGMethod):
    method_id = 'R12'
    name = 'HippoRAG2'

    def __init__(self, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self.embedder = self.embedder or EmbeddingProvider(mode='auto')
        self.dense = DenseVectorIndex(embedder=self.embedder)
        self.bm25 = BM25Index()
        self.synonym_threshold = float(self.config.get('synonym_threshold', 0.78))
        self.ppr_alpha = float(self.config.get('ppr_alpha', 0.85))
        self.graph: nx.Graph = nx.Graph()
        self.entity_names: List[str] = []
        self.entity_embs: np.ndarray = np.zeros((0, 1), dtype=np.float32)

    def _add_synonym_bridges(self, G: nx.Graph, entity_names: Sequence[str], entity_embs: np.ndarray) -> int:
        added = 0
        ent_set = set(entity_names)
        for group in _CANONICAL_SYNONYM_GROUPS:
            present = [term for term in group if term in ent_set]
            for i in range(len(present)):
                for j in range(i + 1, len(present)):
                    u, v = (f'E::{present[i]}', f'E::{present[j]}')
                    if not G.has_edge(u, v):
                        G.add_edge(u, v, edge_type='SYNONYM_BRIDGE', weight=0.95)
                        added += 1
        n = len(entity_names)
        if n > 1 and entity_embs.shape[0] == n:
            sim_mat = np.dot(entity_embs, entity_embs.T)
            for i in range(n):
                for j in range(i + 1, n):
                    sim = float(sim_mat[i, j])
                    if sim >= self.synonym_threshold:
                        u, v = (f'E::{entity_names[i]}', f'E::{entity_names[j]}')
                        if not G.has_edge(u, v):
                            G.add_edge(u, v, edge_type='SYNONYM_BRIDGE', weight=round(sim, 4))
                            added += 1
        return added

    def build_index(self, docs: List[Any], cache_dir: str, llm_client: Optional[UnifiedLLMClient]=None) -> Dict[str, Any]:
        t0 = time.perf_counter()
        self._register_docs(docs)
        builder_llm = llm_client or self.graph_llm_client
        self.bm25.build_or_load(self.docs, cache_dir, cache_tag='shared_bm25')
        self.dense.build_or_load(self.docs, cache_dir, cache_tag='shared_dense')
        model_tag = builder_llm.model if builder_llm is not None else 'rule_fallback'
        fp = compute_docs_fingerprint(self.docs, extra=f'r12_hipporag2|{model_tag}|{self.synonym_threshold}')
        cdir = ensure_dir(cache_dir)
        snap_path = cdir / f'r12_snapshot_{fp}.json'
        cache_hit = False
        tokens_in = 0
        tokens_out = 0
        if snap_path.exists():
            try:
                with open(snap_path, 'r', encoding='utf-8') as f:
                    snap = json.load(f)
                if snap.get('fingerprint') == fp:
                    self._load_snapshot(snap)
                    cache_hit = True
            except Exception:
                cache_hit = False
        if not cache_hit:
            records, ext_in, ext_out, _ = _extract_or_load_corpus_artifacts(self.docs, cache_dir, builder_llm)
            tokens_in += ext_in
            tokens_out += ext_out
            G = nx.Graph()
            ent_set: Set[str] = set()
            for rec in records:
                did = rec['doc_id']
                p_node = f'P::{did}'
                G.add_node(p_node, node_type='passage', doc_id=did)
                for ent in rec.get('entities', []):
                    nm = ent['name']
                    ent_set.add(nm)
                    e_node = f'E::{nm}'
                    if not G.has_node(e_node):
                        G.add_node(e_node, node_type='entity', name=nm)
                    G.add_edge(p_node, e_node, edge_type='CONTAINS', weight=1.0)
                for tr in rec.get('triples', []):
                    subj = str(tr.get('subject', '')).strip()
                    pred = str(tr.get('predicate', '关联')).strip()
                    obj = str(tr.get('object', '')).strip()
                    if not subj or not obj or subj == obj:
                        continue
                    ent_set.add(subj)
                    ent_set.add(obj)
                    u, v = (f'E::{subj}', f'E::{obj}')
                    if not G.has_node(u):
                        G.add_node(u, node_type='entity', name=subj)
                    if not G.has_node(v):
                        G.add_node(v, node_type='entity', name=obj)
                    G.add_edge(p_node, u, edge_type='CONTAINS', weight=1.0)
                    G.add_edge(p_node, v, edge_type='CONTAINS', weight=1.0)
                    if G.has_edge(u, v):
                        G[u][v]['weight'] = float(G[u][v].get('weight', 1.0)) + 0.5
                    else:
                        G.add_edge(u, v, edge_type='TRIPLE', predicate=pred, weight=1.0)
            self.entity_names = sorted(ent_set)
            self.entity_embs = self.embedder.embed_texts(self.entity_names, normalize=True) if self.entity_names else np.zeros((0, 1), dtype=np.float32)
            self._add_synonym_bridges(G, self.entity_names, self.entity_embs)
            self.graph = G
            snap = {'fingerprint': fp, 'nodes': [{'id': n, **dict(d)} for n, d in G.nodes(data=True)], 'edges': [{'u': u, 'v': v, **dict(d)} for u, v, d in G.edges(data=True)]}
            try:
                with open(snap_path, 'w', encoding='utf-8') as f:
                    json.dump(snap, f, ensure_ascii=False)
            except Exception:
                pass
        else:
            self.entity_names = sorted((d['name'] for _, d in self.graph.nodes(data=True) if d.get('node_type') == 'entity' and d.get('name')))
            self.entity_embs = self.embedder.embed_texts(self.entity_names, normalize=True) if self.entity_names else np.zeros((0, 1), dtype=np.float32)
        self.index_stats = make_index_audit(index_time_sec=time.perf_counter() - t0, index_tokens_in=tokens_in, index_tokens_out=tokens_out, num_docs=len(self.docs), num_nodes=self.graph.number_of_nodes(), num_edges=self.graph.number_of_edges(), cache_hit=cache_hit)
        return self.index_stats

    def _load_snapshot(self, snap: Dict[str, Any]) -> None:
        G = nx.Graph()
        for n in snap.get('nodes', []):
            G.add_node(n['id'], **{k: v for k, v in n.items() if k != 'id'})
        for e in snap.get('edges', []):
            G.add_edge(e['u'], e['v'], **{k: v for k, v in e.items() if k not in ('u', 'v')})
        self.graph = G

    def retrieve(self, case: Any, top_k: int=5) -> RetrievalTrace:
        t0 = time.perf_counter()
        query = build_case_query_text(case)
        personalization: Dict[str, float] = {}
        seed_entities: List[str] = []
        ent_hits = _cosine_match_names(query, self.entity_names, self.entity_embs, self.embedder, top_k=8)
        for idx, sc in ent_hits:
            nm = self.entity_names[idx]
            node = f'E::{nm}'
            if self.graph.has_node(node):
                w = max(0.05, float(sc))
                personalization[node] = personalization.get(node, 0.0) + 1.5 * w
                seed_entities.append(nm)
        dense_hits = self.dense.search(query, top_k=max(10, top_k * 2))
        for doc_idx, sc in dense_hits:
            p_node = f"P::{self.docs[doc_idx]['doc_id']}"
            if self.graph.has_node(p_node):
                personalization[p_node] = personalization.get(p_node, 0.0) + max(0.05, float(sc))
        if not personalization and self.graph.number_of_nodes() > 0:
            for n in self.graph.nodes():
                personalization[n] = 1.0
        ppr_scores: Dict[str, float] = {}
        if self.graph.number_of_nodes() > 0:
            total_w = sum(personalization.values())
            norm_pers = {k: v / total_w for k, v in personalization.items()} if total_w > 0 else None
            try:
                ppr_scores = nx.pagerank(self.graph, alpha=self.ppr_alpha, personalization=norm_pers, weight='weight', max_iter=100)
            except Exception:
                ppr_scores = norm_pers or {}
        b_all = self.bm25.score_all(query)
        b_max = float(np.max(b_all)) if b_all.size > 0 and float(np.max(b_all)) > 0 else 1.0
        passage_ranked: List[Tuple[str, float]] = []
        ppr_vals = [ppr_scores.get(f"P::{d['doc_id']}", 0.0) for d in self.docs]
        ppr_max = max(ppr_vals) if ppr_vals and max(ppr_vals) > 0 else 1.0
        for idx, doc in enumerate(self.docs):
            did = doc['doc_id']
            p_sc = ppr_scores.get(f'P::{did}', 0.0) / ppr_max
            b_sc = float(b_all[idx]) / b_max
            combined = 0.8 * p_sc + 0.2 * b_sc
            passage_ranked.append((did, combined))
        passage_ranked.sort(key=lambda x: (-x[1], x[0]))
        chunks = [self._make_chunk(self.doc_map[did], sc, reason=f'HippoRAG2多跳PPR(alpha={self.ppr_alpha})') for did, sc in passage_ranked[:top_k]]
        return RetrievalTrace(method_id=self.method_id, query=query, chunks=chunks, retrieval_latency_sec=time.perf_counter() - t0, diagnostics={'ppr_alpha': self.ppr_alpha, 'seed_entities': seed_entities[:8], 'synonym_bridge_edges': sum((1 for _, _, d in self.graph.edges(data=True) if d.get('edge_type') == 'SYNONYM_BRIDGE'))})
