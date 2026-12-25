from __future__ import annotations
import hashlib
import json
import os
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple, Union
import yaml
VERIFIED_EPRESCRIPTION_LABEL = 'verified_eprescription'
VERIFIED_SINGLE_PAGE_LABEL = 'verified_single_page'
EXCLUDED_UNVERIFIED_LABEL = 'excluded_unverified'

@dataclass
class KBDocument:
    doc_id: str
    text: str
    source_type: str = 'pbk_case'
    parent_id: Optional[str] = None
    parent_text: Optional[str] = None
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_inference_case(self) -> Dict[str, Any]:
        safe_meta_keys = ('patient_uid', 'visit_seq', 'visit_date', 'cohort_era', 'cancer_subtype', 'cancer_subtype_at_visit', 'wm_phases', 'modern_therapies', 'has_metastasis', 'is_followup', 'eval_tier', 'prev_visit_herbs', 'prev_visit_patents', 'prev_visit_syndromes')
        safe_meta = {k: self.metadata[k] for k in safe_meta_keys if k in self.metadata}
        return {'sample_id': self.sample_id, 'patient_uid': self.patient_uid, 'visit_seq': self.visit_seq, 'query_text': self.query_text, 'history_summary': self.history_summary, 'wm_context_dict': dict(self.wm_context_dict), 'prev_visit_herbs': list(self.prev_visit_herbs), 'visit_date': self.visit_date, 'is_followup': self.is_followup, 'cancer_subtype': self.cancer_subtype, 'eval_tier': self.eval_tier, 'metadata': safe_meta}

    def to_dict(self) -> Dict[str, Any]:
        return {'doc_id': self.doc_id, 'text': self.text, 'source_type': self.source_type, 'parent_id': self.parent_id or self.doc_id, 'parent_text': self.parent_text or self.text, 'metadata': dict(self.metadata)}

@dataclass
class EvalCase:
    sample_id: str
    patient_uid: str
    visit_seq: int
    query_text: str
    history_summary: str = ''
    wm_context_dict: Dict[str, Any] = field(default_factory=dict)
    ground_truth: Dict[str, Any] = field(default_factory=dict)
    gt_herbs: List[str] = field(default_factory=list)
    gt_patent_medicines: List[str] = field(default_factory=list)
    gt_syndromes: List[str] = field(default_factory=list)
    gt_decision_type: Optional[str] = None
    prev_visit_herbs: List[str] = field(default_factory=list)
    visit_date: str = ''
    is_followup: bool = False
    cancer_subtype: str = ''
    eval_tier: Optional[str] = None
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_inference_case(self) -> Dict[str, Any]:
        safe_meta_keys = ('patient_uid', 'visit_seq', 'visit_date', 'cohort_era', 'cancer_subtype', 'cancer_subtype_at_visit', 'wm_phases', 'modern_therapies', 'has_metastasis', 'is_followup', 'eval_tier', 'prev_visit_herbs', 'prev_visit_patents', 'prev_visit_syndromes')
        safe_meta = {k: self.metadata[k] for k in safe_meta_keys if k in self.metadata}
        return {'sample_id': self.sample_id, 'patient_uid': self.patient_uid, 'visit_seq': self.visit_seq, 'query_text': self.query_text, 'history_summary': self.history_summary, 'wm_context_dict': dict(self.wm_context_dict), 'prev_visit_herbs': list(self.prev_visit_herbs), 'visit_date': self.visit_date, 'is_followup': self.is_followup, 'cancer_subtype': self.cancer_subtype, 'eval_tier': self.eval_tier, 'metadata': safe_meta}

    def to_dict(self) -> Dict[str, Any]:
        return {'sample_id': self.sample_id, 'patient_uid': self.patient_uid, 'visit_seq': self.visit_seq, 'query_text': self.query_text, 'history_summary': self.history_summary, 'wm_context_dict': dict(self.wm_context_dict), 'ground_truth': dict(self.ground_truth), 'gt_herbs': list(self.gt_herbs), 'gt_patent_medicines': list(self.gt_patent_medicines), 'gt_syndromes': list(self.gt_syndromes), 'gt_decision_type': self.gt_decision_type, 'prev_visit_herbs': list(self.prev_visit_herbs), 'visit_date': self.visit_date, 'is_followup': self.is_followup, 'cancer_subtype': self.cancer_subtype, 'eval_tier': self.eval_tier, 'metadata': dict(self.metadata)}

def load_benchmark_config(config_path: Optional[Union[str, Path]]=None) -> Tuple[Dict[str, Any], Path]:
    if config_path is None:
        resolved = Path(__file__).resolve().parent.parent / 'config' / 'benchmark_config.yaml'
    else:
        resolved = Path(config_path).resolve()
    with resolved.open('r', encoding='utf-8') as f:
        cfg = yaml.safe_load(f) or {}
    return (cfg, resolved)

def resolve_data_root(cfg: Dict[str, Any], config_path: Path) -> Path:
    paths_cfg = cfg.get('paths', {})
    env_name = paths_cfg.get('data_root_env', 'PBK_DATA_ROOT')
    env_val = os.environ.get(env_name, '').strip()
    if env_val and Path(env_val).exists():
        return Path(env_val).resolve()
    repo_root = config_path.resolve().parent.parent
    candidates = [repo_root / 'data', (repo_root / paths_cfg.get('default_data_root', '..')).resolve(), Path(paths_cfg.get('colab_data_root', 'data'))]
    dev_rel = paths_cfg.get('dev_cases_json', 'data/dev_cohort/cases_dev.json')
    for cand in candidates:
        if (cand / dev_rel).is_file():
            return cand.resolve()
        if (cand / Path(dev_rel).name).is_file():
            return cand.resolve()
    raise FileNotFoundError(f'Cannot locate PBK lung cancer datasets. Set {env_name} or verify paths under {candidates}')

def _resolve_data_file(data_root: Path, rel_path: str) -> Path:
    p = data_root / rel_path
    if p.is_file():
        return p
    flat = data_root / Path(rel_path).name
    if flat.is_file():
        return flat
    raise FileNotFoundError(f'Required dataset file not found: tried {p} and {flat}')
_BOILERPLATE_PATTERNS = ['本诊按中医肿瘤门诊路径进行纯中医辨证施治与阶段性调理，并建议结合肿瘤专科规律随访监测。', '（注：以上参考剂量源自名老中医临床医案记录，实际临床用药及最终克数须由执业中医师四诊合参后核定。）', '原病历未单独记录证型/治法，结合四诊径予处方。']

def _strip_boilerplate(text: str) -> str:
    out = str(text or '')
    for pat in _BOILERPLATE_PATTERNS:
        out = re.sub(pat, '', out)
    out = re.sub('\\n{3,}', '\n\n', out)
    return out.strip()

def _format_herb_entry(h: Any) -> Tuple[str, str]:
    if isinstance(h, dict):
        name = str(h.get('std_name') or h.get('name') or h.get('raw_name') or '').strip()
        dv = h.get('dose_value')
        du = str(h.get('dose_unit') or 'g').strip()
        if dv is not None and str(dv) != '':
            try:
                num = float(dv)
                dv_s = str(int(num)) if num.is_integer() else f'{num:.1f}'
            except (TypeError, ValueError):
                dv_s = str(dv)
            return (name, f'{name}{dv_s}{du}')
        return (name, name)
    s = str(h or '').strip()
    return (s, s)

def _format_patent_entry(p: Any) -> Tuple[str, str]:
    if isinstance(p, dict):
        name = str(p.get('std_name') or p.get('name') or p.get('raw_name') or '').strip()
        cat = str(p.get('category') or p.get('prep_type') or '').strip()
        usage = str(p.get('usage') or p.get('dosage') or '').strip()
        label = name
        if cat:
            label += f'({cat})'
        if usage:
            label += f' {usage}'
        return (name, label.strip())
    s = str(p or '').strip()
    return (s, s)

def _build_visit_clinical_input_text(patient: Dict[str, Any], visit: Dict[str, Any]) -> str:
    demo = patient.get('demographics') or {}
    wm = visit.get('wm_context') or {}
    tcm_in = visit.get('tcm_input') or {}
    subtype = wm.get('visit_known_cancer_subtype') or patient.get('cancer_subtype') or '肺癌'
    vseq = int(visit.get('visit_seq', 1))
    vdate = str(visit.get('visit_date') or '')
    lines: List[str] = []
    sex = demo.get('sex') or '未知'
    age = demo.get('age_at_first_visit') or demo.get('age')
    age_s = f'{age}岁' if age not in (None, '') else '年龄未记'
    lines.append(f"【患者特征】性别：{sex}；年龄：{age_s}；肺癌病理/分型：{subtype}；就诊序号：第{vseq}诊{('（复诊）' if vseq > 1 else '（初诊）')}{('；日期：' + vdate if vdate else '')}。")
    if wm.get('wm_diagnosis'):
        lines.append(f"【西医诊断】{wm['wm_diagnosis']}")
    phases = wm.get('wm_treatment_phases') or []
    if phases:
        lines.append(f"【西医治疗阶段】{'、'.join((str(x) for x in phases))}")
    mod = wm.get('modern_therapies') or []
    if mod:
        lines.append(f"【现代抗肿瘤治疗】{'、'.join((str(x) for x in mod))}")
    mets = wm.get('metastasis_sites') or []
    if mets:
        lines.append(f"【转移部位】{'、'.join((str(x) for x in mets))}")
    if wm.get('pleural_effusion_flag'):
        lines.append('【胸腔积液】有')
    if wm.get('chief_complaint'):
        lines.append(f"【主诉】{wm['chief_complaint']}")
    if wm.get('history_present_illness'):
        lines.append(f"【现病史】{wm['history_present_illness']}")
    if wm.get('labs_and_imaging_clean'):
        lines.append(f"【检验与影像】{wm['labs_and_imaging_clean']}")
    if wm.get('past_history_clean'):
        lines.append(f"【既往史/过敏】{wm['past_history_clean']}")
    if tcm_in.get('symptoms_clean'):
        lines.append(f"【刻下症】{tcm_in['symptoms_clean']}")
    tongue = tcm_in.get('tongue_clean') or ''
    pulse = tcm_in.get('pulse_clean') or ''
    if tongue or pulse:
        lines.append(f"【舌脉】舌象：{tongue or '未记'}；脉象：{pulse or '未记'}")
    return '\n'.join(lines).strip()

def _build_prior_history_summary(prior_visits: Sequence[Dict[str, Any]]) -> Tuple[str, List[str]]:
    if not prior_visits:
        return ('', [])
    recent = list(prior_visits[-2:])
    parts: List[str] = []
    for pv in recent:
        pv_seq = pv.get('visit_seq')
        pv_date = pv.get('visit_date') or ''
        pv_in = pv.get('tcm_input') or {}
        pv_out = pv.get('tcm_output') or {}
        herbs_fmt = [_format_herb_entry(h)[1] for h in pv_out.get('decoction_herbs') or []]
        patents_fmt = [_format_patent_entry(p)[0] for p in pv_out.get('patent_medicines') or []]
        syns = pv_out.get('tcm_syndromes_std') or []
        sym_snip = str(pv_in.get('symptoms_clean') or '')[:120]
        seg = [f'第{pv_seq}诊({pv_date})']
        if syns:
            seg.append(f"证型:{'、'.join(syns)}")
        if sym_snip:
            seg.append(f'症:{sym_snip}')
        if herbs_fmt:
            seg.append(f"前次汤剂({len(herbs_fmt)}味): {'、'.join(herbs_fmt)}")
        if patents_fmt:
            seg.append(f"前次成药: {'、'.join(patents_fmt)}")
        parts.append('；'.join(seg))
    last_out = prior_visits[-1].get('tcm_output') or {}
    prev_herbs = [_format_herb_entry(h)[0] for h in last_out.get('decoction_herbs') or [] if _format_herb_entry(h)[0]]
    return ('\n'.join(parts), prev_herbs)

def _build_compact_kb_case_text(patient: Dict[str, Any], visit: Dict[str, Any], rag_row: Optional[Dict[str, Any]]=None) -> Tuple[str, str]:
    vignette = _strip_boilerplate(rag_row.get('retrieval_text', '')) if rag_row and rag_row.get('retrieval_text') else _build_visit_clinical_input_text(patient, visit)
    tcm_out = visit.get('tcm_output') or {}
    delta = visit.get('longitudinal_delta') or {}
    rx_lines: List[str] = ['=== 朴炳奎教授肺癌辨证处方记录 ===']
    syns = tcm_out.get('tcm_syndromes_std') or []
    methods = tcm_out.get('treatment_methods_std') or []
    if syns or methods:
        rx_lines.append(f"【中医辨证与治法】证型：{('、'.join(syns) if syns else '原病历未单列证型')}；治法：{('、'.join(methods) if methods else '随症施治')}。")
    herbs_raw = tcm_out.get('decoction_herbs') or []
    herbs_fmt = [_format_herb_entry(h)[1] for h in herbs_raw if _format_herb_entry(h)[0]]
    if herbs_fmt:
        rx_lines.append(f"【核心汤剂组成（{len(herbs_fmt)}味）】{'，'.join(herbs_fmt)}。")
    patents_raw = tcm_out.get('patent_medicines') or []
    patents_fmt = [_format_patent_entry(p)[1] for p in patents_raw if _format_patent_entry(p)[0]]
    cohort_era = str(patient.get('cohort_era') or '')
    if patents_fmt:
        rx_lines.append(f"【协同中成药/院内制剂】{'；'.join(patents_fmt)}。")
    elif 'ehr' in cohort_era.lower():
        rx_lines.append('【协同中成药/院内制剂】本诊仅予汤剂，未协同开具中成药或院内制剂。')
    else:
        rx_lines.append('【协同中成药/院内制剂】原始记录未单列中成药。')
    dec = delta.get('decision_type')
    if dec and dec != 'initial':
        added = delta.get('added_herbs') or []
        removed = delta.get('removed_herbs') or []
        jac = delta.get('jaccard_similarity')
        jac_s = f'(Jaccard={jac:.2f})' if isinstance(jac, (int, float)) else ''
        rx_lines.append(f"【复诊调方轨迹】策略：{dec}{jac_s}；加药：{('、'.join(added) if added else '无')}；减药：{('、'.join(removed) if removed else '无')}。")
    full_text = vignette + '\n\n' + '\n'.join(rx_lines)
    return (full_text.strip(), vignette.strip())

def _load_rag_jsonl_map(path: Path) -> Dict[str, Dict[str, Any]]:
    mapping: Dict[str, Dict[str, Any]] = {}
    if not path.is_file():
        return mapping
    with path.open('r', encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            did = str(row.get('doc_id') or '')
            if did:
                mapping[did] = row
    return mapping

def _patients_to_kb_docs(patients: Sequence[Dict[str, Any]], rag_map: Dict[str, Dict[str, Any]], allowed_patient_uids: Optional[Set[str]]=None) -> List[KBDocument]:
    docs: List[KBDocument] = []
    for patient in patients:
        puid = str(patient['patient_uid'])
        if allowed_patient_uids is not None and puid not in allowed_patient_uids:
            continue
        cohort_era = str(patient.get('cohort_era') or 'unknown')
        visits = sorted(patient.get('visits') or [], key=lambda v: int(v.get('visit_seq', 0)))
        for idx, visit in enumerate(visits):
            vseq = int(visit.get('visit_seq', 1))
            doc_id = f'{puid}_V{vseq:02d}'
            rag_row = rag_map.get(doc_id)
            full_text, vignette = _build_compact_kb_case_text(patient, visit, rag_row)
            clean_vignette = re.split('\\n?【(?:前诊|既往诊次|历史诊次)摘要】', vignette, maxsplit=1)[0].strip()
            prior_summary, prev_herbs = _build_prior_history_summary(visits[:idx])
            prev_patents: List[str] = []
            if idx > 0:
                prev_out = visits[idx - 1].get('tcm_output') or {}
                prev_patents = [_format_patent_entry(p)[0] for p in prev_out.get('patent_medicines') or [] if _format_patent_entry(p)[0]]
            wm = visit.get('wm_context') or {}
            tcm_out = visit.get('tcm_output') or {}
            delta = visit.get('longitudinal_delta') or {}
            herbs_std = [_format_herb_entry(h)[0] for h in tcm_out.get('decoction_herbs') or [] if _format_herb_entry(h)[0]]
            patents_std = [_format_patent_entry(p)[0] for p in tcm_out.get('patent_medicines') or [] if _format_patent_entry(p)[0]]
            subtype = wm.get('visit_known_cancer_subtype') or patient.get('cancer_subtype') or '肺癌'
            transition_index_text = clean_vignette
            if vseq > 1 and prior_summary:
                transition_index_text = f'{clean_vignette}\n【前诊状态】{prior_summary}'
            meta = {'patient_uid': puid, 'visit_seq': vseq, 'visit_date': str(visit.get('visit_date') or ''), 'cohort_era': cohort_era, 'cancer_subtype_at_visit': subtype, 'cancer_subtype': subtype, 'wm_phases': list(wm.get('wm_treatment_phases') or []), 'modern_therapies': list(wm.get('modern_therapies') or []), 'has_metastasis': bool(wm.get('metastasis_sites')), 'is_followup': vseq > 1, 'is_clean_for_sft': bool(visit.get('is_clean_for_sft', True)), 'tcm_syndromes_std': list(tcm_out.get('tcm_syndromes_std') or []), 'treatment_methods_std': list(tcm_out.get('treatment_methods_std') or []), 'decoction_herbs': herbs_std, 'patent_medicines': patents_std, 'has_patent_med': bool(patents_std), 'patent_status': 'recorded_used' if patents_std else 'recorded_none' if 'ehr' in cohort_era.lower() else 'patent_unrecorded', 'decision_type': delta.get('decision_type'), 'added_herbs': list(delta.get('added_herbs') or []), 'removed_herbs': list(delta.get('removed_herbs') or []), 'prev_visit_herbs': prev_herbs, 'prev_visit_patents': prev_patents, 'prior_summary': prior_summary, 'retrieval_text': clean_vignette, 'transition_index_text': transition_index_text}
            docs.append(KBDocument(doc_id=doc_id, text=full_text, source_type='pbk_case', parent_id=doc_id, parent_text=full_text, metadata=meta))
    return docs

def _patients_to_eval_cases(patients: Sequence[Dict[str, Any]], rag_map: Dict[str, Dict[str, Any]], allowed_patient_uids: Optional[Set[str]]=None, tier_filter: Optional[str]=None) -> List[EvalCase]:
    cases: List[EvalCase] = []
    for patient in patients:
        puid = str(patient['patient_uid'])
        if allowed_patient_uids is not None and puid not in allowed_patient_uids:
            continue
        cohort_era = str(patient.get('cohort_era') or 'unknown')
        visits = sorted(patient.get('visits') or [], key=lambda v: int(v.get('visit_seq', 0)))
        for idx, visit in enumerate(visits):
            vseq = int(visit.get('visit_seq', idx + 1))
            eval_tier = visit.get('eval_tier')
            is_gold = visit.get('is_gold_eval_clean')
            if tier_filter and tier_filter != 'all':
                tf = tier_filter.lower()
                if tf == 'verified':
                    if not is_gold and eval_tier not in (VERIFIED_EPRESCRIPTION_LABEL, VERIFIED_SINGLE_PAGE_LABEL):
                        continue
                elif tf in ('tier_a', 'tiera', VERIFIED_EPRESCRIPTION_LABEL.lower()):
                    if eval_tier != VERIFIED_EPRESCRIPTION_LABEL:
                        continue
                elif tf in ('tier_b', 'tierb', VERIFIED_SINGLE_PAGE_LABEL.lower()):
                    if eval_tier != VERIFIED_SINGLE_PAGE_LABEL:
                        continue
            sample_id = f'{puid}_V{vseq:02d}'
            rag_row = rag_map.get(sample_id)
            raw_query = _strip_boilerplate(rag_row.get('retrieval_text', '')) if rag_row and rag_row.get('retrieval_text') else _build_visit_clinical_input_text(patient, visit)
            query_text = re.split('\\n?【(?:前诊|既往诊次|历史诊次)摘要】', raw_query, maxsplit=1)[0].strip()
            prior_visits = visits[:idx]
            history_summary, prev_herbs = _build_prior_history_summary(prior_visits)
            prev_patents: List[str] = []
            prev_syndromes: List[str] = []
            if prior_visits:
                last_out = prior_visits[-1].get('tcm_output') or {}
                prev_patents = [_format_patent_entry(p)[0] for p in last_out.get('patent_medicines') or [] if _format_patent_entry(p)[0]]
                prev_syndromes = list(last_out.get('tcm_syndromes_std') or [])
            wm = visit.get('wm_context') or {}
            tcm_out = visit.get('tcm_output') or {}
            delta = visit.get('longitudinal_delta') or {}
            gt_herbs = [_format_herb_entry(h)[0] for h in tcm_out.get('decoction_herbs') or [] if _format_herb_entry(h)[0]]
            gt_herbs_with_dose = [{'std_name': _format_herb_entry(h)[0], 'dose_value': h.get('dose_value') if isinstance(h, dict) else None, 'dose_unit': h.get('dose_unit', 'g') if isinstance(h, dict) else 'g'} for h in tcm_out.get('decoction_herbs') or [] if _format_herb_entry(h)[0]]
            gt_patents = [_format_patent_entry(p)[0] for p in tcm_out.get('patent_medicines') or [] if _format_patent_entry(p)[0]]
            gt_syndromes = list(tcm_out.get('tcm_syndromes_std') or [])
            gt_methods = list(tcm_out.get('treatment_methods_std') or [])
            gt_decision = delta.get('decision_type')
            subtype = wm.get('visit_known_cancer_subtype') or patient.get('cancer_subtype') or '肺癌'
            wm_context_dict = {'cancer_subtype_at_visit': subtype, 'wm_diagnosis': wm.get('wm_diagnosis'), 'wm_phases': list(wm.get('wm_treatment_phases') or []), 'modern_therapies': list(wm.get('modern_therapies') or []), 'metastasis_sites': list(wm.get('metastasis_sites') or []), 'pleural_effusion_flag': bool(wm.get('pleural_effusion_flag', False)), 'has_metastasis': bool(wm.get('metastasis_sites')), 'past_history_clean': wm.get('past_history_clean')}
            ground_truth = {'decoction_herbs': gt_herbs, 'decoction_herbs_detail': gt_herbs_with_dose, 'patent_medicines': gt_patents, 'tcm_syndromes_std': gt_syndromes, 'treatment_methods_std': gt_methods, 'decision_type': gt_decision, 'jaccard_similarity': delta.get('jaccard_similarity'), 'added_herbs': list(delta.get('added_herbs') or []), 'removed_herbs': list(delta.get('removed_herbs') or [])}
            meta = {'patient_uid': puid, 'visit_seq': vseq, 'visit_date': str(visit.get('visit_date') or ''), 'cohort_era': cohort_era, 'cancer_subtype': subtype, 'cancer_subtype_at_visit': subtype, 'wm_phases': list(wm.get('wm_treatment_phases') or []), 'modern_therapies': list(wm.get('modern_therapies') or []), 'has_metastasis': bool(wm.get('metastasis_sites')), 'is_followup': vseq > 1, 'eval_tier': eval_tier, 'is_gold_eval_clean': is_gold, 'is_clean_for_sft': bool(visit.get('is_clean_for_sft', True)), 'tcm_syndromes_std': gt_syndromes, 'decision_type': gt_decision, 'prev_visit_herbs': prev_herbs, 'prev_visit_patents': prev_patents, 'prev_visit_syndromes': prev_syndromes}
            cases.append(EvalCase(sample_id=sample_id, patient_uid=puid, visit_seq=vseq, query_text=query_text, history_summary=history_summary, wm_context_dict=wm_context_dict, ground_truth=ground_truth, gt_herbs=gt_herbs, gt_patent_medicines=gt_patents, gt_syndromes=gt_syndromes, gt_decision_type=gt_decision, prev_visit_herbs=prev_herbs, visit_date=str(visit.get('visit_date') or ''), is_followup=vseq > 1, cancer_subtype=subtype, eval_tier=eval_tier, metadata=meta))
    return cases

def get_cv5_fold_data(fold: int, config_path: Optional[Union[str, Path]]=None, config: Optional[Dict[str, Any]]=None) -> Tuple[List[KBDocument], List[EvalCase]]:
    if fold not in (0, 1, 2, 3, 4):
        raise ValueError(f'fold must be in 0..4, got {fold}')
    cfg, resolved_cfg_path = (config, Path(config_path).resolve()) if config and config_path else load_benchmark_config(config_path)
    data_root = resolve_data_root(cfg, resolved_cfg_path)
    paths_cfg = cfg.get('paths', {})
    dev_cases_path = _resolve_data_file(data_root, paths_cfg['dev_cases_json'])
    dev_rag_path = _resolve_data_file(data_root, paths_cfg['dev_rag_corpus_jsonl'])
    splits_path = _resolve_data_file(data_root, paths_cfg['dev_5fold_splits_json'])
    with dev_cases_path.open('r', encoding='utf-8') as f:
        dev_data = json.load(f)
    with splits_path.open('r', encoding='utf-8') as f:
        splits_data = json.load(f)
    patients = dev_data['patients']
    folds_dict = splits_data['folds']
    val_key = f'fold_{fold}'
    if val_key not in folds_dict:
        raise KeyError(f"Fold key '{val_key}' missing from {splits_path}")
    val_uids: Set[str] = set(folds_dict[val_key]['patient_uids'])
    train_uids: Set[str] = set()
    for fk, fobj in folds_dict.items():
        if fk != val_key:
            train_uids.update(fobj['patient_uids'])
    overlap = train_uids & val_uids
    assert not overlap, f'LEAKAGE VIOLATION in CV5 fold {fold}: {len(overlap)} overlapping patient_uids: {sorted(overlap)[:5]}'
    rag_map = _load_rag_jsonl_map(dev_rag_path)
    kb_docs = _patients_to_kb_docs(patients, rag_map, allowed_patient_uids=train_uids)
    val_cases = _patients_to_eval_cases(patients, rag_map, allowed_patient_uids=val_uids)
    kb_pids = {d.metadata['patient_uid'] for d in kb_docs}
    val_pids = {c.patient_uid for c in val_cases}
    assert not kb_pids & val_pids, f'LEAKAGE VIOLATION after doc/case build in fold {fold}'
    return (kb_docs, val_cases)

def get_external_eval_data(tier_filter: str='verified', config_path: Optional[Union[str, Path]]=None, config: Optional[Dict[str, Any]]=None) -> Tuple[List[KBDocument], List[EvalCase]]:
    cfg, resolved_cfg_path = (config, Path(config_path).resolve()) if config and config_path else load_benchmark_config(config_path)
    data_root = resolve_data_root(cfg, resolved_cfg_path)
    paths_cfg = cfg.get('paths', {})
    dev_cases_path = _resolve_data_file(data_root, paths_cfg['dev_cases_json'])
    dev_rag_path = _resolve_data_file(data_root, paths_cfg['dev_rag_corpus_jsonl'])
    ext_cases_path = _resolve_data_file(data_root, paths_cfg['ext_cases_json'])
    ext_rag_path = _resolve_data_file(data_root, paths_cfg['ext_rag_eval_jsonl'])
    with dev_cases_path.open('r', encoding='utf-8') as f:
        dev_patients = json.load(f)['patients']
    with ext_cases_path.open('r', encoding='utf-8') as f:
        ext_patients = json.load(f)['patients']
    dev_uids = {str(p['patient_uid']) for p in dev_patients}
    ext_uids = {str(p['patient_uid']) for p in ext_patients}
    overlap = dev_uids & ext_uids
    assert not overlap, f'LEAKAGE VIOLATION between dev and ext2026: {sorted(overlap)[:5]}'
    dev_rag_map = _load_rag_jsonl_map(dev_rag_path)
    ext_rag_map = _load_rag_jsonl_map(ext_rag_path)
    kb_docs = _patients_to_kb_docs(dev_patients, dev_rag_map)
    ext_cases = _patients_to_eval_cases(ext_patients, ext_rag_map, tier_filter=tier_filter)
    return (kb_docs, ext_cases)

def compute_corpus_sha256_manifest(config_path: Optional[Union[str, Path]]=None, config: Optional[Dict[str, Any]]=None) -> Dict[str, str]:
    cfg, resolved_cfg_path = (config, Path(config_path).resolve()) if config and config_path else load_benchmark_config(config_path)
    data_root = resolve_data_root(cfg, resolved_cfg_path)
    paths_cfg = cfg.get('paths', {})
    keys = ('dev_cases_json', 'dev_rag_corpus_jsonl', 'dev_5fold_splits_json', 'ext_cases_json', 'ext_rag_eval_jsonl')
    manifest: Dict[str, str] = {}
    for k in keys:
        rel = paths_cfg.get(k)
        if not rel:
            continue
        p = _resolve_data_file(data_root, rel)
        h = hashlib.sha256()
        with p.open('rb') as f:
            for chunk in iter(lambda: f.read(65536), b''):
                h.update(chunk)
        manifest[k] = h.hexdigest()
    return manifest
