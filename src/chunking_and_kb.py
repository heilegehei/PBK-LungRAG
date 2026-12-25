from __future__ import annotations
import math
import random
import re
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple
import numpy as np
from src.data_loader import KBDocument

def _get(obj: Any, key: str, default: Any=None) -> Any:
    if isinstance(obj, dict):
        return obj.get(key, default)
    return getattr(obj, key, default)

def _estimate_tokens(text: str) -> int:
    if not text:
        return 0
    cjk = len(re.findall('[\\u4e00-\\u9fff]', text))
    other = len(text) - cjk
    return max(1, int(math.ceil(cjk * 0.8 + other / 3.5)))

def _split_sentences(text: str) -> List[str]:
    raw = re.split('(?<=[。！？；\\n])', text.strip())
    return [s.strip() for s in raw if s and s.strip()]

def _as_kb_doc(doc: Any) -> KBDocument:
    if isinstance(doc, KBDocument):
        return doc
    return KBDocument(doc_id=str(_get(doc, 'doc_id', '')), text=str(_get(doc, 'text', '')), source_type=str(_get(doc, 'source_type', 'pbk_case')), parent_id=_get(doc, 'parent_id', None), parent_text=_get(doc, 'parent_text', None), metadata=dict(_get(doc, 'metadata', {}) or {}))

def load_external_guidelines(guidelines_dir: Optional[str]=None) -> List[KBDocument]:
    if not guidelines_dir:
        return []
    gdir = Path(guidelines_dir)
    if not gdir.is_dir():
        return []
    docs: List[KBDocument] = []
    for p in sorted(gdir.rglob('*')):
        if not p.is_file() or p.name.startswith('.'):
            continue
        ext = p.suffix.lower()
        if ext in ('.md', '.txt'):
            content = p.read_text(encoding='utf-8', errors='ignore').strip()
            if not content:
                continue
            doc_id = f'GUIDE_{p.stem}'
            docs.append(KBDocument(doc_id=doc_id, text=content, source_type='general_guideline', parent_id=doc_id, parent_text=content, metadata={'title': p.stem, 'filename': p.name, 'cohort_era': 'guideline', 'section_path': p.stem}))
        elif ext == '.json':
            try:
                data = p.read_text(encoding='utf-8')
                import json
                obj = json.loads(data)
                items = obj if isinstance(obj, list) else obj.get('documents', [])
                for i, item in enumerate(items):
                    if isinstance(item, dict) and item.get('text'):
                        did = str(item.get('doc_id') or f'GUIDE_{p.stem}_{i:03d}')
                        txt = str(item['text']).strip()
                        docs.append(KBDocument(doc_id=did, text=txt, source_type=str(item.get('source_type') or 'general_guideline'), parent_id=str(item.get('parent_id') or did), parent_text=str(item.get('parent_text') or txt), metadata=dict(item.get('metadata') or {'title': p.stem, 'cohort_era': 'guideline'})))
            except Exception:
                continue
    return docs

class FixedTokenChunker:

    def __init__(self, chunk_size_tokens: int=448, overlap_ratio: float=0.2) -> None:
        self.chunk_size_tokens = max(64, int(chunk_size_tokens))
        self.overlap_ratio = min(0.5, max(0.0, float(overlap_ratio)))
        self.chunk_chars = int(self.chunk_size_tokens * 1.25)
        self.step_chars = max(64, int(self.chunk_chars * (1.0 - self.overlap_ratio)))

    def chunk_documents(self, docs: Sequence[Any]) -> List[KBDocument]:
        out: List[KBDocument] = []
        for raw in docs:
            d = _as_kb_doc(raw)
            text = d.text.strip()
            if not text:
                continue
            if len(text) <= self.chunk_chars:
                out.append(KBDocument(doc_id=d.doc_id, text=text, source_type=d.source_type, parent_id=d.parent_id or d.doc_id, parent_text=d.parent_text or text, metadata={**d.metadata, 'chunk_strategy': 'C-Fixed', 'chunk_idx': 0}))
                continue
            idx = 0
            start = 0
            while start < len(text):
                end = min(len(text), start + self.chunk_chars)
                sub = text[start:end].strip()
                if sub:
                    out.append(KBDocument(doc_id=f'{d.doc_id}#f{idx}', text=sub, source_type=d.source_type, parent_id=d.parent_id or d.doc_id, parent_text=d.parent_text or text, metadata={**d.metadata, 'chunk_strategy': 'C-Fixed', 'chunk_idx': idx}))
                    idx += 1
                if end >= len(text):
                    break
                start += self.step_chars
        return out
    chunk_docs = chunk_documents
    chunk = chunk_documents

class StructuralParentChildChunker:

    def __init__(self, child_max_tokens: int=320, preserve_prescription_integrity: bool=True, prepend_deterministic_path: bool=True) -> None:
        self.child_max_tokens = max(128, int(child_max_tokens))
        self.preserve_prescription_integrity = bool(preserve_prescription_integrity)
        self.prepend_deterministic_path = bool(prepend_deterministic_path)

    def _build_case_path_prefix(self, d: KBDocument) -> str:
        m = d.metadata
        subtype = m.get('cancer_subtype_at_visit') or m.get('cancer_subtype') or '肺癌'
        phases = '、'.join(m.get('wm_phases') or []) or '未记阶段'
        vtype = f"第{m.get('visit_seq', 1)}诊({('复诊' if m.get('is_followup') else '初诊')})"
        syns = '、'.join(m.get('tcm_syndromes_std') or [])
        syn_part = f' | 证型:{syns}' if syns else ''
        return f'[路径: 朴炳奎肺癌医案 | {subtype} | {phases} | {vtype}{syn_part}]'

    def _chunk_guideline(self, d: KBDocument) -> List[KBDocument]:
        title = str(d.metadata.get('title') or d.doc_id)
        sections = re.split('(?m)(?=^#{1,3}\\s+|^第[一二三四五六七八九十]+章|^[一二三四五六七八九十]+、)', d.text)
        sections = [s.strip() for s in sections if s and s.strip()]
        if not sections:
            sections = [d.text.strip()]
        out: List[KBDocument] = []
        child_chars = int(self.child_max_tokens * 1.35)
        idx = 0
        for sec in sections:
            first_line = sec.splitlines()[0].strip('# ').strip()[:60]
            prefix = f'[路径: 指南规范 | {title} | {first_line}]\n' if self.prepend_deterministic_path else ''
            if len(sec) <= child_chars:
                out.append(KBDocument(doc_id=f'{d.doc_id}#s{idx}', text=prefix + sec, source_type=d.source_type, parent_id=d.doc_id, parent_text=sec, metadata={**d.metadata, 'chunk_strategy': 'C-Struct', 'section_heading': first_line, 'chunk_idx': idx}))
                idx += 1
            else:
                sents = _split_sentences(sec)
                buf = ''
                for sent in sents:
                    if buf and len(buf) + len(sent) > child_chars:
                        out.append(KBDocument(doc_id=f'{d.doc_id}#s{idx}', text=prefix + buf.strip(), source_type=d.source_type, parent_id=f'{d.doc_id}#sec{idx}', parent_text=prefix + sec, metadata={**d.metadata, 'chunk_strategy': 'C-Struct', 'section_heading': first_line, 'chunk_idx': idx}))
                        idx += 1
                        buf = sent
                    else:
                        buf += sent
                if buf.strip():
                    out.append(KBDocument(doc_id=f'{d.doc_id}#s{idx}', text=prefix + buf.strip(), source_type=d.source_type, parent_id=f'{d.doc_id}#sec{idx}', parent_text=prefix + sec, metadata={**d.metadata, 'chunk_strategy': 'C-Struct', 'section_heading': first_line, 'chunk_idx': idx}))
                    idx += 1
        return out

    def chunk_documents(self, docs: Sequence[Any]) -> List[KBDocument]:
        out: List[KBDocument] = []
        for raw in docs:
            d = _as_kb_doc(raw)
            if not d.text.strip():
                continue
            if d.source_type == 'pbk_case' and self.preserve_prescription_integrity:
                prefix = self._build_case_path_prefix(d) + '\n' if self.prepend_deterministic_path else ''
                full_with_prefix = prefix + d.text.strip()
                out.append(KBDocument(doc_id=d.doc_id, text=full_with_prefix, source_type=d.source_type, parent_id=d.doc_id, parent_text=full_with_prefix, metadata={**d.metadata, 'chunk_strategy': 'C-Struct', 'chunk_idx': 0}))
            else:
                out.extend(self._chunk_guideline(d))
        return out
    chunk_docs = chunk_documents
    chunk = chunk_documents

class SemanticChunker:

    def __init__(self, embedder: Optional[Any]=None, similarity_drop_percentile: float=20.0, min_chunk_tokens: int=128, max_chunk_tokens: int=512) -> None:
        self.embedder = embedder
        self.similarity_drop_percentile = float(similarity_drop_percentile)
        self.min_chunk_tokens = max(32, int(min_chunk_tokens))
        self.max_chunk_tokens = max(self.min_chunk_tokens + 32, int(max_chunk_tokens))

    def _adjacent_sims(self, sentences: List[str]) -> List[float]:
        if len(sentences) <= 1:
            return []
        if self.embedder is not None and hasattr(self.embedder, 'embed_texts'):
            vecs = np.asarray(self.embedder.embed_texts(sentences), dtype=np.float32)
            norms = np.linalg.norm(vecs, axis=1, keepdims=True)
            norms = np.where(norms > 1e-08, norms, 1.0)
            vecs = vecs / norms
            return [float(np.dot(vecs[i], vecs[i + 1])) for i in range(len(sentences) - 1)]

        def _bigrams(s: str) -> set:
            return {s[i:i + 2] for i in range(max(0, len(s) - 1))} or {s}
        bgs = [_bigrams(s) for s in sentences]
        sims: List[float] = []
        for i in range(len(bgs) - 1):
            inter = len(bgs[i] & bgs[i + 1])
            union = max(1, len(bgs[i] | bgs[i + 1]))
            sims.append(inter / union)
        return sims

    def chunk_documents(self, docs: Sequence[Any]) -> List[KBDocument]:
        out: List[KBDocument] = []
        for raw in docs:
            d = _as_kb_doc(raw)
            text = d.text.strip()
            if not text:
                continue
            if _estimate_tokens(text) <= self.max_chunk_tokens:
                out.append(KBDocument(doc_id=d.doc_id, text=text, source_type=d.source_type, parent_id=d.parent_id or d.doc_id, parent_text=d.parent_text or text, metadata={**d.metadata, 'chunk_strategy': 'C-Semantic', 'chunk_idx': 0}))
                continue
            sents = _split_sentences(text)
            if len(sents) <= 2:
                out.append(KBDocument(doc_id=d.doc_id, text=text, source_type=d.source_type, parent_id=d.parent_id or d.doc_id, parent_text=d.parent_text or text, metadata={**d.metadata, 'chunk_strategy': 'C-Semantic', 'chunk_idx': 0}))
                continue
            sims = self._adjacent_sims(sents)
            thresh = float(np.percentile(sims, self.similarity_drop_percentile)) if sims else 0.0
            chunks: List[str] = []
            buf: List[str] = [sents[0]]
            buf_tok = _estimate_tokens(sents[0])
            for i in range(1, len(sents)):
                s = sents[i]
                s_tok = _estimate_tokens(s)
                is_valley = sims[i - 1] <= thresh
                if buf_tok + s_tok > self.max_chunk_tokens or (is_valley and buf_tok >= self.min_chunk_tokens):
                    chunks.append(''.join(buf).strip())
                    buf = [s]
                    buf_tok = s_tok
                else:
                    buf.append(s)
                    buf_tok += s_tok
            if buf:
                chunks.append(''.join(buf).strip())
            for c_idx, ch_txt in enumerate(chunks):
                if not ch_txt:
                    continue
                out.append(KBDocument(doc_id=f'{d.doc_id}#sem{c_idx}', text=ch_txt, source_type=d.source_type, parent_id=d.parent_id or d.doc_id, parent_text=d.parent_text or text, metadata={**d.metadata, 'chunk_strategy': 'C-Semantic', 'chunk_idx': c_idx}))
        return out
    chunk_docs = chunk_documents
    chunk = chunk_documents

def sample_kb_subset(docs: Sequence[Any], ratio: float, seed: int=101) -> List[KBDocument]:
    kb_docs = [_as_kb_doc(d) for d in docs]
    if ratio >= 0.999 or not kb_docs:
        return kb_docs
    if ratio <= 0.0:
        return []
    rng = random.Random(int(seed))
    strata: Dict[Tuple[str, str], List[KBDocument]] = defaultdict(list)
    for d in kb_docs:
        era = str(d.metadata.get('cohort_era') or 'unknown')
        strata[d.source_type, era].append(d)
    sampled: List[KBDocument] = []
    for key in sorted(strata.keys()):
        group = list(strata[key])
        rng.shuffle(group)
        k = max(1, int(round(len(group) * ratio)))
        sampled.extend(group[:k])
    return sampled
