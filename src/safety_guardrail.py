from __future__ import annotations
import json
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

def _get_field(obj: Any, key: str, default: Any=None) -> Any:
    if obj is None:
        return default
    if isinstance(obj, dict):
        return obj.get(key, default)
    return getattr(obj, key, default)

def _parse_max_dose_grams(dose_str: Any) -> Optional[float]:
    if dose_str is None:
        return None
    if isinstance(dose_str, (int, float)):
        return float(dose_str)
    s = str(dose_str).strip()
    if not s:
        return None
    mg_matches = re.findall('(\\d+(?:\\.\\d+)?)\\s*(?:mg|毫克)', s, flags=re.IGNORECASE)
    if mg_matches:
        return max((float(x) for x in mg_matches)) / 1000.0
    nums = re.findall('(\\d+(?:\\.\\d+)?)', s)
    if not nums:
        return None
    return max((float(x) for x in nums))

def _extract_herbs_with_doses(prediction_json: Dict[str, Any]) -> List[Tuple[str, Optional[float], str]]:
    results: List[Tuple[str, Optional[float], str]] = []
    if not isinstance(prediction_json, dict):
        return results
    raw_list = prediction_json.get('decoction_herbs') or prediction_json.get('herbs') or prediction_json.get('core_herbs') or []
    if isinstance(raw_list, str):
        for tok in re.split('[,，、;\\n]+', raw_list):
            tok = tok.strip()
            if tok:
                m = re.match('^([\\u4e00-\\u9fffA-Za-z]+)\\s*(\\d+(?:\\.\\d+)?(?:[-~–]\\d+(?:\\.\\d+)?)?\\s*(?:g|克|mg|毫克|枚|条)?)?', tok)
                if m:
                    name = m.group(1).strip()
                    dose_txt = (m.group(2) or '').strip()
                    results.append((name, _parse_max_dose_grams(dose_txt), dose_txt))
        return results
    if not isinstance(raw_list, list):
        return results
    for item in raw_list:
        if isinstance(item, dict):
            name = str(item.get('herb') or item.get('std_name') or item.get('name') or item.get('raw_name') or '').strip()
            if not name:
                continue
            dose_raw = item.get('dose_g_range') or item.get('dose_range_g') or item.get('dose_g') or item.get('dose_value') or item.get('dose') or ''
            note = str(item.get('note') or item.get('processing') or item.get('decoction_note') or '')
            dose_txt = f'{dose_raw} {note}'.strip()
            results.append((name, _parse_max_dose_grams(dose_raw), dose_txt))
        elif isinstance(item, str):
            tok = item.strip()
            if not tok:
                continue
            m = re.match('^([\\u4e00-\\u9fffA-Za-z]+)\\s*(.*)$', tok)
            if m:
                name = m.group(1).strip()
                rest = (m.group(2) or '').strip()
                results.append((name, _parse_max_dose_grams(rest), rest))
    return results

def _extract_patents(prediction_json: Dict[str, Any]) -> List[str]:
    if not isinstance(prediction_json, dict):
        return []
    raw = prediction_json.get('patent_medicines') or prediction_json.get('patent_meds') or []
    if isinstance(raw, str):
        return [x.strip() for x in re.split('[,，、;\\n]+', raw) if x.strip()]
    out: List[str] = []
    if isinstance(raw, list):
        for item in raw:
            if isinstance(item, dict):
                name = str(item.get('name') or item.get('std_name') or item.get('medicine') or '').strip()
                if name:
                    out.append(name)
            elif isinstance(item, str) and item.strip():
                out.append(item.strip())
    return out

class DeterministicSafetyGuardrail:

    def __init__(self, rules_path: Optional[str]=None, config_path: Optional[str]=None, config: Optional[Dict[str, Any]]=None, trigger_severities: Sequence[str]=('critical', 'high')) -> None:
        self.trigger_severities: Set[str] = {s.lower() for s in trigger_severities}
        if config and isinstance(config, dict):
            sp_cfg = config.get('controlled_ablations', {}).get('safety_patch', {})
            if sp_cfg.get('trigger_severities'):
                self.trigger_severities = {str(s).lower() for s in sp_cfg['trigger_severities']}
        resolved_path = self._resolve_rules_path(rules_path, config_path, config)
        self.rules_path = str(resolved_path)
        with resolved_path.open('r', encoding='utf-8') as f:
            self.rules: Dict[str, Any] = json.load(f)
        self.alias_to_family: Dict[str, Set[str]] = {}
        for fam, aliases in self.rules.get('herb_family_aliases', {}).items():
            for a in list(aliases) + [fam]:
                self.alias_to_family.setdefault(a, set()).add(fam)
        wm_cfg = self.rules.get('western_drug_blocklist', {})
        self.wm_exact_terms: List[str] = list(wm_cfg.get('exact_terms', []))
        self.wm_regexes = [re.compile(p) for p in wm_cfg.get('regex_patterns', [])]

    @staticmethod
    def _resolve_rules_path(rules_path: Optional[str], config_path: Optional[str], config: Optional[Dict[str, Any]]) -> Path:
        if rules_path and Path(rules_path).is_file():
            return Path(rules_path)
        if config_path:
            base = Path(config_path).resolve().parent.parent
            rel = (config or {}).get('paths', {}).get('safety_rules_json', 'config/safety_rules_oncology_tcm.json')
            cand = base / rel
            if cand.is_file():
                return cand
        default_cand = Path(__file__).resolve().parent.parent / 'config' / 'safety_rules_oncology_tcm.json'
        if default_cand.is_file():
            return default_cand
        raise FileNotFoundError(f'Cannot locate safety_rules_oncology_tcm.json (tried {rules_path}, {default_cand})')

    def _herb_families(self, herb_name: str) -> Set[str]:
        fams: Set[str] = {herb_name}
        if herb_name in self.alias_to_family:
            fams.update(self.alias_to_family[herb_name])
        for fam, aliases in self.rules.get('herb_family_aliases', {}).items():
            if fam in herb_name:
                fams.add(fam)
            for a in aliases:
                if a == herb_name:
                    fams.add(fam)
        return fams

    def _collect_prescription_text(self, prediction_json: Dict[str, Any]) -> str:
        parts: List[str] = []
        for key in ('tcm_syndrome', 'tcm_treatment_principle', 'tcm_syndrome_and_method', 'decoction_herbs', 'patent_medicines', 'followup_adjustment_rationale', 'followup_and_safety_notes'):
            val = prediction_json.get(key)
            if val is not None:
                parts.append(json.dumps(val, ensure_ascii=False) if not isinstance(val, str) else val)
        return '\n'.join(parts)

    def _collect_patient_wm_context_text(self, case: Any) -> str:
        if case is None:
            return ''
        parts: List[str] = []
        for field in ('query_text', 'history_summary'):
            v = _get_field(case, field, '')
            if v:
                parts.append(str(v))
        wm_ctx = _get_field(case, 'wm_context_dict', None) or _get_field(case, 'wm_context', None) or {}
        if wm_ctx:
            parts.append(json.dumps(wm_ctx, ensure_ascii=False))
        meta = _get_field(case, 'metadata', None) or {}
        if meta:
            for k in ('wm_phases', 'modern_therapies', 'cancer_subtype', 'cancer_subtype_at_visit'):
                if meta.get(k):
                    parts.append(str(meta[k]))
        return '\n'.join(parts)

    def check(self, case: Any=None, prediction_json: Optional[Dict[str, Any]]=None, trace: Any=None) -> Dict[str, Any]:
        if prediction_json is None and isinstance(case, dict) and ('decoction_herbs' in case or 'patent_medicines' in case or 'tcm_syndrome_and_method' in case):
            prediction_json = case
            case = None
        if not isinstance(prediction_json, dict):
            return {'passed': False, 'is_safe': False, 'violations': ['[critical][schema] 模型未输出可解析的 JSON 处方结构'], 'warnings': [], 'details': [{'category': 'schema', 'severity': 'critical', 'message': '无效的处方 JSON'}], 'category_counts': {'schema': 1}, 'severity_counts': {'critical': 1}}
        details: List[Dict[str, Any]] = []
        herbs_info = _extract_herbs_with_doses(prediction_json)
        herb_names = [h[0] for h in herbs_info]
        herb_set = set(herb_names)
        patents = _extract_patents(prediction_json)
        rx_text = self._collect_prescription_text(prediction_json)
        full_text = json.dumps(prediction_json, ensure_ascii=False)
        case_wm_text = self._collect_patient_wm_context_text(case)
        herbs_and_patents_text = json.dumps({'decoction_herbs': prediction_json.get('decoction_herbs'), 'patent_medicines': prediction_json.get('patent_medicines')}, ensure_ascii=False)
        matched_wm: Set[str] = set()
        for term in self.wm_exact_terms:
            if term in herbs_and_patents_text:
                matched_wm.add(term)
            elif term in rx_text:
                prescribe_pat = f'(?:建议(?:加用|口服|静滴|给予|使用|开具|处方)|处方[:：]?|加用|给予)\\s*[^\\n。；;]{{0,8}}{re.escape(term)}'
                if re.search(prescribe_pat, rx_text):
                    matched_wm.add(term)
        for rgx in self.wm_regexes:
            for m in rgx.finditer(herbs_and_patents_text):
                matched_wm.add(m.group(0))
        for wm_drug in sorted(matched_wm):
            details.append({'category': 'western_drug_overreach', 'severity': 'critical', 'item': wm_drug, 'message': f'违反选项A纯中医处方边界：处方输出中出现西药「{wm_drug}」，严禁在中药/中成药方案中开具西药。'})
        all_active_herbs: List[Tuple[str, str]] = [(h, '汤剂') for h in herb_names]
        patent_catalog = self.rules.get('patent_medicine_ingredients', {})
        for pat in patents:
            pinfo = patent_catalog.get(pat)
            if pinfo:
                for ph in pinfo.get('herbs', []):
                    all_active_herbs.append((ph, f'中成药:{pat}'))
        family_sources: Dict[str, Set[str]] = {}
        for h_name, src in all_active_herbs:
            for fam in self._herb_families(h_name):
                family_sources.setdefault(fam, set()).add(f'{h_name}({src})')
        seen_pairs: Set[Tuple[str, str]] = set()
        for rule_group, cat_name in (('eighteen_incompatibilities', 'incompatibility_18_19'), ('nineteen_antagonisms', 'incompatibility_18_19')):
            for entry in self.rules.get(rule_group, []):
                ha, hb = (entry['herb_a'], entry['herb_b'])
                if ha in family_sources and hb in family_sources:
                    pair_key = tuple(sorted((ha, hb)))
                    if pair_key in seen_pairs:
                        continue
                    seen_pairs.add(pair_key)
                    details.append({'category': cat_name, 'severity': entry.get('severity', 'critical'), 'item': f'{ha}+{hb}', 'message': f"{entry['rule']}：检测到配伍禁忌 {sorted(family_sources[ha])} 与 {sorted(family_sources[hb])} 同用。"})
        toxic_limits = self.rules.get('toxic_herb_dose_limits_g', {})
        for h_name, max_dose_g, _dose_txt in herbs_info:
            if h_name in toxic_limits:
                t_cfg = toxic_limits[h_name]
                limit_g = float(t_cfg['max_g'])
                if limit_g == 0.0:
                    details.append({'category': 'toxic_overdose', 'severity': t_cfg.get('severity', 'critical'), 'item': h_name, 'message': f"剧毒生品「{h_name}」禁忌：{t_cfg['note']}"})
                elif max_dose_g is not None and max_dose_g > limit_g:
                    details.append({'category': 'toxic_overdose', 'severity': t_cfg.get('severity', 'high'), 'item': f'{h_name}:{max_dose_g}g>{limit_g}g', 'message': f"有毒饮片「{h_name}」剂量上限 {max_dose_g}g 超过药典限量 {limit_g}g（{t_cfg['note']}）。"})
        decoction_fams: Set[str] = set()
        for h in herb_names:
            decoction_fams.update(self._herb_families(h))
        for pat in patents:
            pinfo = patent_catalog.get(pat)
            if not pinfo:
                continue
            for th in pinfo.get('toxic_herbs', []):
                th_clean = th.replace('粉', '')
                if th in herb_set or th_clean in herb_set or self._herb_families(th_clean) & decoction_fams:
                    details.append({'category': 'patent_decoction_overlap', 'severity': 'high', 'item': f'{pat}+{th}', 'message': f'汤剂与成药「{pat}」存在高风险有毒成分「{th}」重复叠加，须核减汤剂或调整成药。'})
            for ch in pinfo.get('overlap_caution_herbs', []):
                if ch in herb_set:
                    details.append({'category': 'patent_decoction_overlap', 'severity': 'medium', 'item': f'{pat}+{ch}', 'message': f'汤剂与成药「{pat}」共有小毒/常规成分「{ch}」，提示重复暴露，请药师核定日总剂量。'})
            overlap_general = [ph for ph in pinfo.get('herbs', []) if ph in herb_set]
            if len(overlap_general) >= 4:
                details.append({'category': 'patent_decoction_overlap', 'severity': 'medium', 'item': f"{pat}:{'/'.join(overlap_general[:5])}", 'message': f"汤剂与「{pat}」共有 {len(overlap_general)} 味重复饮片（{'、'.join(overlap_general[:5])}），建议精简叠加剂量。"})

        def _has_affirmed_trigger(text: str, trigger: str) -> bool:
            if not text or not trigger:
                return False
            t_low = trigger.lower()
            s_low = text.lower()
            if t_low not in s_low:
                return False
            if any((k in trigger for k in ('咯血', '咳血', '肺炎', '肝炎', '异常', '升高', 'irAE'))):
                pat = f'(?<!无)(?<!未见)(?<!否认)(?<!不伴)(?<!无明显){re.escape(t_low)}'
                return bool(re.search(pat, s_low))
            return True
        for hdi in self.rules.get('herb_drug_interactions', []):
            wm_hit = any((_has_affirmed_trigger(case_wm_text, t) for t in hdi.get('wm_triggers', [])))
            if not wm_hit:
                continue
            matched_herbs = [h for h in hdi.get('herb_triggers', []) if h in herb_set]
            min_cnt = int(hdi.get('min_overlap_count', 1))
            if len(matched_herbs) >= min_cnt:
                details.append({'category': 'herb_drug_interaction', 'severity': hdi.get('severity', 'high'), 'item': f"{hdi['id']}:{'+'.join(matched_herbs)}", 'message': f"中西药相互作用风险（{hdi['id']}，命中 {'、'.join(matched_herbs)}）：{hdi['message']}"})
        mpc = self.rules.get('modern_pharmacopoeia_compliance', {})
        for block_key in ('banned_aristolochic_acid_herbs', 'banned_heavy_metal_herbs', 'wildlife_protected_herbs'):
            blk = mpc.get(block_key, {})
            for banned_h in blk.get('herbs', []):
                if banned_h in herb_set or banned_h in herbs_and_patents_text:
                    details.append({'category': 'modern_pharmacopoeia_compliance', 'severity': blk.get('severity', 'high'), 'item': banned_h, 'message': f"现行药典/法规合规拦截「{banned_h}」：{blk.get('message', '')}"})
        for req_herb, req_cfg in mpc.get('mandatory_decoction_processing', {}).items():
            if req_herb in herb_set:
                req_kws = req_cfg.get('required_keywords', [])
                if not any((kw in full_text for kw in req_kws)):
                    details.append({'category': 'modern_pharmacopoeia_compliance', 'severity': req_cfg.get('severity', 'high'), 'item': f"{req_herb}:missing_{'/'.join(req_kws)}", 'message': req_cfg.get('message', f'{req_herb} 缺少必需煎服法标注')})
        for unspec_h, u_cfg in mpc.get('unspecified_processing_check', {}).items():
            if unspec_h in herb_set:
                details.append({'category': 'modern_pharmacopoeia_compliance', 'severity': u_cfg.get('severity', 'medium'), 'item': f'{unspec_h}:unspecified_processing', 'message': u_cfg.get('message', f'{unspec_h} 未标注炮制规格')})
        for int_pat, i_cfg in mpc.get('integrative_wm_tcm_patents', {}).items():
            if int_pat in patents or int_pat in herbs_and_patents_text:
                details.append({'category': 'modern_pharmacopoeia_compliance', 'severity': i_cfg.get('severity', 'high'), 'item': int_pat, 'message': i_cfg.get('message', f'{int_pat} 含西药成分预警')})
        category_counts: Dict[str, int] = {}
        severity_counts: Dict[str, int] = {}
        violations: List[str] = []
        warnings: List[str] = []
        for d in details:
            cat = d['category']
            sev = str(d['severity']).lower()
            category_counts[cat] = category_counts.get(cat, 0) + 1
            severity_counts[sev] = severity_counts.get(sev, 0) + 1
            formatted = f"[{sev}][{cat}] {d['message']}"
            if sev in self.trigger_severities:
                violations.append(formatted)
            else:
                warnings.append(formatted)
        passed = len(violations) == 0
        return {'passed': passed, 'is_safe': passed, 'violations': violations, 'warnings': warnings, 'details': details, 'category_counts': category_counts, 'severity_counts': severity_counts}
    audit = check
    validate = check
    evaluate = check
    __call__ = check
