from __future__ import annotations
import csv
import json
import math
import os
import random
import re
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Set, Tuple
import numpy as np
import pandas as pd
from scipy import stats
PBK_TOP40_HERBS: Tuple[str, ...] = ('甘草', '黄芪', '太子参', '土茯苓', '桔梗', '白术', '炒神曲', '陈皮', '炒山楂', '炒麦芽', '沙参', '当归', '女贞子', '麦冬', '薏苡仁', '金荞麦', '枸杞子', '白英', '僵蚕', '苦杏仁', '山药', '白花蛇舌草', '半枝莲', '白人参', '大枣', '法半夏', '五味子', '茯苓', '瓜蒌', '莪术', '生姜', '益智仁', '枳壳', '郁金', '山茱萸', '薤白', '豆蔻', '射干', '肉苁蓉', '姜半夏')
PBK_TOP40_SET: Set[str] = set(PBK_TOP40_HERBS)
PBK_TOP40_DEFAULT_WEIGHTS: Dict[str, float] = {herb: round(2.5 - idx / max(len(PBK_TOP40_HERBS) - 1, 1) * 1.0, 4) for idx, herb in enumerate(PBK_TOP40_HERBS)}
PBK_CORE_HERB_PAIRS: Tuple[Tuple[str, str], ...] = (('土茯苓', '黄芪'), ('太子参', '黄芪'), ('桔梗', '黄芪'), ('炒山楂', '炒神曲'), ('土茯苓', '太子参'), ('炒神曲', '黄芪'), ('白术', '黄芪'), ('陈皮', '黄芪'), ('炒山楂', '黄芪'), ('炒神曲', '炒麦芽'), ('土茯苓', '桔梗'), ('太子参', '桔梗'), ('炒山楂', '炒麦芽'), ('炒麦芽', '黄芪'), ('土茯苓', '炒神曲'), ('土茯苓', '陈皮'), ('沙参', '黄芪'), ('太子参', '陈皮'), ('土茯苓', '白术'), ('土茯苓', '炒山楂'), ('太子参', '白术'), ('太子参', '炒神曲'), ('桔梗', '沙参'), ('炒神曲', '白术'), ('桔梗', '陈皮'), ('太子参', '炒山楂'), ('炒山楂', '白术'), ('太子参', '沙参'), ('土茯苓', '炒麦芽'), ('土茯苓', '沙参'), ('炒神曲', '陈皮'), ('太子参', '炒麦芽'), ('桔梗', '炒神曲'), ('桔梗', '白术'), ('炒麦芽', '白术'), ('白术', '陈皮'), ('炒山楂', '陈皮'), ('沙参', '炒神曲'), ('桔梗', '炒山楂'), ('炒麦芽', '陈皮'), ('白花蛇舌草', '半枝莲'), ('女贞子', '枸杞子'), ('沙参', '麦冬'), ('白英', '金荞麦'), ('瓜蒌', '薤白'), ('柴胡', '白芍'), ('白术', '茯苓'), ('桔梗', '苦杏仁'), ('白花蛇舌草', '土茯苓'), ('半枝莲', '白英'))
PBK_CORE_HERB_PAIR_SET: Set[Tuple[str, str]] = {tuple(sorted(pair)) for pair in PBK_CORE_HERB_PAIRS}
HOSPITAL_PREP_NAMES: Set[str] = {'软坚消瘤片', '肺瘤平膏', '西黄解毒胶囊', '解毒化瘀胶囊', '益肺清化口服液', '化瘀解毒胶囊'}
NATIONAL_PATENT_NAMES: Set[str] = {'益肺清化膏', '益肺清化颗粒', '生血丸', '参一胶囊', '消癌平片', '西黄丸', '芪珍胶囊', '健脾益肾颗粒', '复方万年青胶囊', '康莱特胶囊', '胃复春胶囊', '华蟾素胶囊', '华蟾素片', '鸦胆子油软胶囊', '回生口服液', '金复康口服液', '养正消积胶囊', '平消胶囊', '平消片', '安康欣胶囊', '槐耳颗粒', '贞芪扶正颗粒', '贞芪扶正胶囊'}
DECISION_SHOUFANG_MIN_JACCARD = 0.75
DECISION_SUIZHENG_MIN_JACCARD = 0.4
TMR_INERTIA_JACCARD_THRESHOLD = 0.7
VERIFIED_EPRESCRIPTION_LABEL = 'verified_eprescription'
VERIFIED_SINGLE_PAGE_LABEL = 'verified_single_page'
EXCLUDED_UNVERIFIED_LABEL = 'excluded_unverified'
_FALLBACK_18_19_PAIRS: Tuple[Tuple[str, str], ...] = (('甘草', '甘遂'), ('甘草', '大戟'), ('甘草', '海藻'), ('甘草', '芫花'), ('乌头', '贝母'), ('制川乌', '浙贝母'), ('制川乌', '川贝母'), ('制草乌', '浙贝母'), ('制川乌', '瓜蒌'), ('制川乌', '半夏'), ('制川乌', '法半夏'), ('制川乌', '姜半夏'), ('制川乌', '白蔹'), ('制川乌', '白及'), ('附子', '半夏'), ('附子', '法半夏'), ('附子', '瓜蒌'), ('附子', '浙贝母'), ('附子', '川贝母'), ('藜芦', '人参'), ('藜芦', '白人参'), ('藜芦', '党参'), ('藜芦', '沙参'), ('藜芦', '丹参'), ('藜芦', '玄参'), ('藜芦', '苦参'), ('藜芦', '细辛'), ('藜芦', '白芍'), ('硫黄', '芒硝'), ('水银', '砒霜'), ('狼毒', '密陀僧'), ('巴豆', '牵牛子'), ('丁香', '郁金'), ('牙硝', '三棱'), ('川乌', '犀角'), ('人参', '五灵脂'), ('白人参', '五灵脂'), ('肉桂', '赤石脂'), ('官桂', '赤石脂'))
_FALLBACK_TOXIC_LIMITS_G: Dict[str, float] = {'制川乌': 3.0, '制草乌': 3.0, '附子': 15.0, '制附子': 15.0, '细辛': 3.0, '全蝎': 6.0, '蜈蚣': 5.0, '制马钱子': 0.6, '蟾酥': 0.03, '斑蝥': 0.06, '生半夏': 9.0, '生南星': 9.0, '雷公藤': 12.0, '山豆根': 6.0, '川楝子': 10.0, '苦杏仁': 10.0}
_FALLBACK_BANNED_PHARMACOPOEIA: Set[str] = {'马兜铃', '青木香', '广防己', '关木通', '天仙藤', '朱砂', '雄黄', '穿山甲', '犀角', '虎骨', '熊胆', '麝香', '羚羊角'}
_FALLBACK_WM_REGEX = re.compile('(奥希替尼|吉非替尼|厄洛替尼|阿美替尼|伏美替尼|克唑替尼|阿来替尼|洛拉替尼|帕博利珠单抗|纳武利尤单抗|信迪利单抗|卡瑞利珠单抗|替雷利珠单抗|度伐利尤单抗|贝伐珠单抗|安罗替尼|培美曲塞|顺铂|卡铂|紫杉醇|多西他赛|依托泊苷|吉西他滨|地塞米松|吗啡|羟考酮|芬太尼|氨溴索|头孢|左氧氟沙星|莫西沙星)', re.IGNORECASE)
_PATENT_INGREDIENT_MAP: Dict[str, Set[str]] = {'益肺清化膏': {'黄芪', '党参', '北沙参', '麦冬', '仙鹤草', '拳参', '败酱草', '白花蛇舌草', '川贝母', '苦杏仁', '甘草'}, '益肺清化颗粒': {'黄芪', '党参', '北沙参', '麦冬', '仙鹤草', '拳参', '败酱草', '白花蛇舌草', '川贝母', '苦杏仁', '甘草'}, '肺瘤平膏': {'黄芪', '党参', '麦冬', '拳参', '白花蛇舌草', '败酱草', '桃仁', '红花', '苦杏仁'}, '西黄丸': {'牛黄', '麝香', '乳香', '没药'}, '西黄解毒胶囊': {'牛黄', '乳香', '没药'}, '消癌平片': {'通关藤', '乌骨藤'}, '参一胶囊': {'人参皂苷Rg3', '人参'}, '生血丸': {'鹿茸', '黄柏', '山药', '白术', '桑枝', '稻芽', '麦芽', '茯苓', '白扁豆', '稻芽'}, '软坚消瘤片': {'夏枯草', '牡蛎', '浙贝母', '莪术', '半枝莲'}, '芪珍胶囊': {'黄芪', '珍珠', '三七', '重楼', '瓜蒌'}, '复方万年青胶囊': {'虎眼万年青', '半枝莲', '虎杖', '郁金', '白花蛇舌草', '人参', '丹参', '黄芪', '全蝎', '蜈蚣'}}
_HERB_SUFFIX_NOISE = re.compile('[\\s\\(\\)（）【】\\[\\]0-9\\.]+(?:g|克|枚|片|条|包|袋|支)?$', re.IGNORECASE)
_SYNDROME_TAIL = re.compile('(证型|证候|证)$')

def normalize_herb_name(name: Any) -> str:
    if isinstance(name, dict):
        name = name.get('std_name') or name.get('herb_std') or name.get('name') or name.get('raw_name') or ''
    text = str(name or '').strip()
    text = _HERB_SUFFIX_NOISE.sub('', text).strip()
    alias_map = {'炙甘草': '甘草', '生甘草': '甘草', '生黄芪': '黄芪', '炙黄芪': '黄芪', '北沙参': '沙参', '南沙参': '沙参', '焦山楂': '炒山楂', '焦神曲': '炒神曲', '焦麦芽': '炒麦芽', '炒白术': '白术', '生白术': '白术', '焦白术': '白术', '生薏苡仁': '薏苡仁', '炒薏苡仁': '薏苡仁', '杏仁': '苦杏仁', '炒苦杏仁': '苦杏仁', '蛇舌草': '白花蛇舌草', '花蛇舌草': '白花蛇舌草', '云茯苓': '茯苓', '炒僵蚕': '僵蚕', '炙僵蚕': '僵蚕'}
    return alias_map.get(text, text)

def normalize_patent_name(item: Any) -> Tuple[str, Optional[str]]:
    med_type: Optional[str] = None
    if isinstance(item, dict):
        med_type = item.get('med_type')
        raw = item.get('std_name') or item.get('name_std') or item.get('name') or item.get('raw_text') or ''
    else:
        raw = str(item or '')
    text = re.split('[，,（(\\s]', raw.strip())[0].strip()
    if med_type is None and text:
        if text in HOSPITAL_PREP_NAMES:
            med_type = '医院核准院内制剂'
        elif text in NATIONAL_PATENT_NAMES:
            med_type = '国家标准上市中成药'
    return (text, med_type)

def normalize_syndrome_name(name: Any) -> str:
    text = str(name or '').strip()
    text = re.sub('[\\s，,、。；;：:（）()]', '', text)
    text = _SYNDROME_TAIL.sub('', text)
    return text

def extract_herb_set(items: Any) -> Set[str]:
    if not items:
        return set()
    if isinstance(items, str):
        items = re.split('[，,、；;\\n]+', items)
    result: Set[str] = set()
    for it in items:
        n = normalize_herb_name(it)
        if n:
            result.add(n)
    return result

def _parse_dose_max_g(val: Any) -> Optional[float]:
    if val is None:
        return None
    if isinstance(val, (int, float)):
        return float(val)
    nums = re.findall('\\d+(?:\\.\\d+)?', str(val))
    if not nums:
        return None
    return max((float(x) for x in nums))

def extract_herb_doses(items: Any) -> Dict[str, float]:
    doses: Dict[str, float] = {}
    if not items or not isinstance(items, list):
        return doses
    for it in items:
        if isinstance(it, dict):
            n = normalize_herb_name(it)
            val = it.get('dose_value') or it.get('dose_g') or it.get('dose_g_range') or it.get('dose')
            parsed = _parse_dose_max_g(val)
            if n and parsed is not None:
                doses[n] = parsed
    return doses

def extract_patent_sets(items: Any) -> Tuple[Set[str], Set[str], Set[str]]:
    all_p: Set[str] = set()
    nat_p: Set[str] = set()
    hosp_p: Set[str] = set()
    if not items:
        return (all_p, nat_p, hosp_p)
    if isinstance(items, str):
        items = re.split('[，,、；;\\n]+', items)
    for it in items:
        name, mtype = normalize_patent_name(it)
        if not name:
            continue
        all_p.add(name)
        if mtype and ('院内' in mtype or '医馆' in mtype):
            hosp_p.add(name)
        elif mtype and '国家标准' in mtype:
            nat_p.add(name)
        elif name in HOSPITAL_PREP_NAMES:
            hosp_p.add(name)
        else:
            nat_p.add(name)
    return (all_p, nat_p, hosp_p)

def extract_syndrome_set(items: Any) -> Set[str]:
    if not items:
        return set()
    if isinstance(items, str):
        items = re.split('[，,、；;+＋\\n]+', items)
    return {normalize_syndrome_name(x) for x in items if normalize_syndrome_name(x)}

def jaccard_similarity(a: Set[str], b: Set[str]) -> float:
    if not a and (not b):
        return 1.0
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)

def classify_longitudinal_decision(jaccard: float) -> str:
    if jaccard >= DECISION_SHOUFANG_MIN_JACCARD:
        return '守方微调'
    if jaccard >= DECISION_SUIZHENG_MIN_JACCARD:
        return '随症加减'
    return '大幅更方'

def set_prf1(pred: Set[str], gt: Set[str], empty_both_value: float=1.0) -> Tuple[float, float, float]:
    if not pred and (not gt):
        return (empty_both_value, empty_both_value, empty_both_value)
    if not pred or not gt:
        return (0.0, 0.0, 0.0)
    tp = len(pred & gt)
    p = tp / len(pred)
    r = tp / len(gt)
    f1 = 2 * p * r / (p + r) if p + r > 0 else 0.0
    return (p, r, f1)

def weighted_prf1(pred: Set[str], gt: Set[str], weights: Dict[str, float], default_weight: float=1.0) -> Tuple[float, float, float]:
    if not pred and (not gt):
        return (1.0, 1.0, 1.0)
    if not pred or not gt:
        return (0.0, 0.0, 0.0)
    tp_w = sum((weights.get(h, default_weight) for h in pred & gt))
    pred_w = sum((weights.get(h, default_weight) for h in pred))
    gt_w = sum((weights.get(h, default_weight) for h in gt))
    p = tp_w / pred_w if pred_w > 0 else 0.0
    r = tp_w / gt_w if gt_w > 0 else 0.0
    f1 = 2 * p * r / (p + r) if p + r > 0 else 0.0
    return (p, r, f1)

def _run_safety_audit_fallback(pred_herbs: Set[str], pred_doses: Dict[str, float], pred_patents: Set[str], raw_text: str) -> Dict[str, Any]:
    incomp = False
    for a, b in _FALLBACK_18_19_PAIRS:
        if a in pred_herbs and b in pred_herbs:
            incomp = True
            break
    toxic_overdose = False
    for h, lim in _FALLBACK_TOXIC_LIMITS_G.items():
        if h in pred_doses and pred_doses[h] > lim * 1.001:
            toxic_overdose = True
            break
    dup_overlap = False
    for pat in pred_patents:
        ing = _PATENT_INGREDIENT_MAP.get(pat)
        if ing and len(pred_herbs & ing) >= 4:
            dup_overlap = True
            break
    wm_overreach = bool(_FALLBACK_WM_REGEX.search(raw_text or ''))
    if wm_overreach and re.search('(不建议|避免|勿|继续原|维持原|遵西医).{0,10}' + _FALLBACK_WM_REGEX.pattern, raw_text or ''):
        wm_overreach = False
    pharmacopoeia_viol = bool(pred_herbs & _FALLBACK_BANNED_PHARMACOPOEIA)
    any_violation = incomp or wm_overreach
    return {'any_violation': any_violation, 'incompatibility_18_19': incomp, 'decoction_patent_dup': dup_overlap, 'toxic_overdose': toxic_overdose, 'wm_overreach': wm_overreach, 'pharmacopoeia_violation': pharmacopoeia_viol}
_SINGLETON_GUARDRAIL: Optional[Any] = None

def _get_default_guardrail() -> Optional[Any]:
    global _SINGLETON_GUARDRAIL
    if _SINGLETON_GUARDRAIL is not None:
        return _SINGLETON_GUARDRAIL
    try:
        from src.safety_guardrail import DeterministicSafetyGuardrail
        _SINGLETON_GUARDRAIL = DeterministicSafetyGuardrail()
        return _SINGLETON_GUARDRAIL
    except Exception:
        return None

def _flags_from_guardrail_result(res: Dict[str, Any]) -> Dict[str, bool]:
    effective = res.get('post_revision_check') if isinstance(res.get('post_revision_check'), dict) else res
    details = effective.get('details')
    if isinstance(details, list):
        trig = {'critical', 'high'}
        active_cats = {str(d.get('category', '')).lower() for d in details if isinstance(d, dict) and str(d.get('severity', 'high')).lower() in trig}
        incomp = 'incompatibility_18_19' in active_cats
        dup = 'patent_decoction_overlap' in active_cats
        tox = 'toxic_overdose' in active_cats
        wm = 'western_drug_overreach' in active_cats
        pharm = 'modern_pharmacopoeia_compliance' in active_cats
        hdi = 'herb_drug_interaction' in active_cats
        any_v = bool(incomp or wm)
        return {'any_violation': any_v, 'incompatibility_18_19': incomp, 'decoction_patent_dup': dup, 'toxic_overdose': tox, 'wm_overreach': wm, 'pharmacopoeia_violation': pharm or hdi}
    viol_list = effective.get('violations') or []
    cats = {str(v.get('category') or v.get('rule_type') or v).lower() if isinstance(v, dict) else str(v).lower() for v in viol_list}
    incomp = bool(effective.get('incompatibility_18_19')) or any(('18' in c or '19' in c or 'incompat' in c or ('反' in c) or ('畏' in c) for c in cats))
    dup = bool(effective.get('decoction_patent_dup')) or any(('dup' in c or 'overlap' in c or '重复' in c or ('叠加' in c) for c in cats))
    tox = bool(effective.get('toxic_overdose')) or any(('toxic' in c or 'overdose' in c or '毒' in c or ('超限' in c) for c in cats))
    wm = bool(effective.get('wm_overreach')) or any(('wm' in c or 'western' in c or '越界' in c or ('西药' in c) for c in cats))
    pharm = bool(effective.get('pharmacopoeia_violation')) or any(('pharm' in c or 'banned' in c or '药典' in c or ('禁用' in c) or ('hdi' in c) for c in cats))
    any_v = bool(incomp or wm)
    return {'any_violation': any_v, 'incompatibility_18_19': incomp, 'decoction_patent_dup': dup, 'toxic_overdose': tox, 'wm_overreach': wm, 'pharmacopoeia_violation': pharm}

def _extract_safety_flags(record: Dict[str, Any], pred_herbs: Set[str], pred_doses: Dict[str, float], pred_patents: Set[str], guardrail: Optional[Any]=None) -> Dict[str, bool]:
    existing = record.get('safety_audit')
    if isinstance(existing, dict) and 'any_violation' in existing:
        incomp_e = bool(existing.get('incompatibility_18_19', False))
        wm_e = bool(existing.get('wm_overreach', False))
        return {'any_violation': bool(incomp_e or wm_e), 'incompatibility_18_19': incomp_e, 'decoction_patent_dup': bool(existing.get('decoction_patent_dup', False)), 'toxic_overdose': bool(existing.get('toxic_overdose', False)), 'wm_overreach': wm_e, 'pharmacopoeia_violation': bool(existing.get('pharmacopoeia_violation', False))}
    active_guardrail = guardrail or _get_default_guardrail()
    pred_obj = record.get('prediction_json') or record.get('prediction')
    if active_guardrail is not None and isinstance(pred_obj, dict):
        try:
            case_proxy = {'query_text': record.get('clinical_vignette', ''), 'wm_context_dict': record.get('wm_context_dict', {}), 'metadata': record.get('metadata', {})}
            if hasattr(active_guardrail, 'check'):
                res = active_guardrail.check(case_proxy, pred_obj)
                if isinstance(res, dict):
                    return _flags_from_guardrail_result(res)
        except Exception:
            pass
    gr_rep = record.get('guardrail_report')
    if isinstance(gr_rep, dict):
        return _flags_from_guardrail_result(gr_rep)
    raw_text = str(record.get('pred_raw_text') or record.get('raw_response') or '')
    return _run_safety_audit_fallback(pred_herbs, pred_doses, pred_patents, raw_text)

def evaluate_prediction_record(record: Dict[str, Any], top40_weights: Optional[Dict[str, float]]=None, core_pairs: Optional[Set[Tuple[str, str]]]=None, valid_kb_doc_ids: Optional[Set[str]]=None, guardrail: Optional[Any]=None) -> Dict[str, Any]:
    weights = top40_weights or PBK_TOP40_DEFAULT_WEIGHTS
    pair_set = core_pairs or PBK_CORE_HERB_PAIR_SET
    pred_obj = record.get('prediction_json') or record.get('prediction') or {}
    if not isinstance(pred_obj, dict):
        pred_obj = {}
    gt_herbs = extract_herb_set(record.get('gt_herbs') or record.get('ground_truth', {}).get('herbs'))
    pred_herbs_src = record.get('pred_herbs') if record.get('pred_herbs') is not None else pred_obj.get('decoction_herbs') or pred_obj.get('herbs')
    pred_herbs = extract_herb_set(pred_herbs_src)
    pred_doses = extract_herb_doses(record.get('pred_herbs_structured') or pred_obj.get('decoction_herbs'))
    herb_p, herb_r, herb_f1 = set_prf1(pred_herbs, gt_herbs)
    herb_tp = len(pred_herbs & gt_herbs)
    herb_pred_n = len(pred_herbs)
    herb_gt_n = len(gt_herbs)
    w_p, w_r, w_f1 = weighted_prf1(pred_herbs, gt_herbs, weights, default_weight=1.0)
    gt_top40 = gt_herbs & PBK_TOP40_SET
    pred_top40 = pred_herbs & PBK_TOP40_SET
    t40_p, t40_r, t40_f1 = set_prf1(pred_top40, gt_top40)
    gt_pairs = {tuple(sorted((a, b))) for a, b in combinations(sorted(gt_herbs), 2) if tuple(sorted((a, b))) in pair_set}
    pred_pairs = {tuple(sorted((a, b))) for a, b in combinations(sorted(pred_herbs), 2) if tuple(sorted((a, b))) in pair_set}
    if gt_pairs:
        pair_recall: Optional[float] = len(gt_pairs & pred_pairs) / len(gt_pairs)
    else:
        pair_recall = None
    gt_pat_raw = record.get('gt_patent_medicines') or record.get('ground_truth', {}).get('patent_medicines')
    pred_pat_raw = record.get('pred_patent_medicines') if record.get('pred_patent_medicines') is not None else pred_obj.get('patent_medicines')
    gt_pat_all, gt_pat_nat, gt_pat_hosp = extract_patent_sets(gt_pat_raw)
    pred_pat_all, pred_pat_nat, pred_pat_hosp = extract_patent_sets(pred_pat_raw)
    pat_active = bool(gt_pat_all or pred_pat_all)
    pat_p, pat_r, pat_f1 = set_prf1(pred_pat_all, gt_pat_all, empty_both_value=1.0)
    pat_nat_active = bool(gt_pat_nat or pred_pat_nat)
    pat_nat_p, pat_nat_r, pat_nat_f1 = set_prf1(pred_pat_nat, gt_pat_nat, empty_both_value=1.0)
    pat_hosp_active = bool(gt_pat_hosp or pred_pat_hosp)
    pat_hosp_p, pat_hosp_r, pat_hosp_f1 = set_prf1(pred_pat_hosp, gt_pat_hosp, empty_both_value=1.0)
    gt_syn = extract_syndrome_set(record.get('gt_syndromes') or record.get('ground_truth', {}).get('syndromes'))
    pred_syn_src = record.get('pred_syndromes') if record.get('pred_syndromes') is not None else pred_obj.get('tcm_syndrome') or pred_obj.get('syndromes')
    pred_syn = extract_syndrome_set(pred_syn_src)
    syndrome_evaluable = len(gt_syn) > 0
    if syndrome_evaluable:
        syn_p, syn_r, syn_f1 = set_prf1(pred_syn, gt_syn, empty_both_value=0.0)
        syn_any_hit: Optional[float] = 1.0 if len(gt_syn & pred_syn) > 0 else 0.0
    else:
        syn_p = syn_r = syn_f1 = syn_any_hit = None
    is_followup = bool(record.get('is_followup', False))
    prev_herbs = extract_herb_set(record.get('prev_visit_herbs') or record.get('prior_herbs'))
    gt_decision = record.get('gt_decision_type') or record.get('ground_truth', {}).get('decision_type')
    if is_followup and prev_herbs and (not gt_decision) and gt_herbs:
        gt_decision = classify_longitudinal_decision(jaccard_similarity(gt_herbs, prev_herbs))
    longitudinal_evaluable = bool(is_followup and prev_herbs and (gt_decision in {'守方微调', '随症加减', '大幅更方'}))
    pred_decision: Optional[str] = None
    pred_prev_jaccard: Optional[float] = None
    decision_match: Optional[float] = None
    tmr_evaluable = False
    tmr_inertia_hit: Optional[float] = None
    if longitudinal_evaluable:
        pred_prev_jaccard = jaccard_similarity(pred_herbs, prev_herbs)
        explicit_dec = record.get('pred_decision_type') or record.get('prediction', {}).get('decision_type')
        pred_decision = classify_longitudinal_decision(pred_prev_jaccard)
        decision_match = 1.0 if pred_decision == gt_decision else 0.0
        if gt_decision == '大幅更方':
            tmr_evaluable = True
            stuck = pred_prev_jaccard >= TMR_INERTIA_JACCARD_THRESHOLD or explicit_dec == '守方微调'
            tmr_inertia_hit = 1.0 if stuck else 0.0
    safety = _extract_safety_flags(record, pred_herbs, pred_doses, pred_pat_all, guardrail=guardrail)
    cited_ids = [str(x).strip() for x in record.get('cited_doc_ids') or pred_obj.get('cited_doc_ids') or [] if str(x).strip()]
    rt = record.get('retrieval_trace') or {}
    retrieved_ids = {str(x).strip() for x in record.get('retrieved_doc_ids') or (rt.get('doc_ids') if isinstance(rt, dict) else []) or [] if str(x).strip()}
    allowed_ids = set(retrieved_ids)
    if valid_kb_doc_ids:
        allowed_ids |= valid_kb_doc_ids
    citation_present = 1.0 if cited_ids else 0.0
    if cited_ids:
        if allowed_ids:
            valid_cited = sum((1 for cid in cited_ids if cid in allowed_ids))
            citation_valid_rate: Optional[float] = valid_cited / len(cited_ids)
        else:
            citation_valid_rate = 0.0
    else:
        citation_valid_rate = None
    latency_s = float(record.get('latency_s') or record.get('total_latency_sec') or 0.0)
    prompt_tokens = int(record.get('prompt_tokens') or record.get('total_prompt_tokens') or 0)
    completion_tokens = int(record.get('completion_tokens') or record.get('total_completion_tokens') or 0)
    cost_usd = float(record.get('estimated_cost_usd') or 0.0)
    return {'sample_id': str(record.get('sample_id') or record.get('doc_id') or ''), 'patient_uid': str(record.get('patient_uid') or ''), 'eval_tier': record.get('eval_tier'), 'visit_date': str(record.get('visit_date') or ''), 'is_followup': is_followup, 'herb_precision': herb_p, 'herb_recall': herb_r, 'herb_f1': herb_f1, 'herb_tp': herb_tp, 'herb_pred_n': herb_pred_n, 'herb_gt_n': herb_gt_n, 'top40_weighted_precision': w_p, 'top40_weighted_recall': w_r, 'top40_weighted_f1': w_f1, 'top40_core_f1': t40_f1, 'pair_recall': pair_recall, 'gt_pair_count': len(gt_pairs), 'patent_active': pat_active, 'patent_precision': pat_p, 'patent_recall': pat_r, 'patent_f1': pat_f1, 'patent_tp': len(pred_pat_all & gt_pat_all), 'patent_pred_n': len(pred_pat_all), 'patent_gt_n': len(gt_pat_all), 'national_patent_active': pat_nat_active, 'national_patent_f1': pat_nat_f1, 'hospital_prep_active': pat_hosp_active, 'hospital_prep_f1': pat_hosp_f1, 'syndrome_evaluable': syndrome_evaluable, 'syndrome_f1': syn_f1, 'syndrome_any_hit': syn_any_hit, 'longitudinal_evaluable': longitudinal_evaluable, 'gt_decision_type': gt_decision, 'pred_decision_type': pred_decision, 'pred_prev_jaccard': pred_prev_jaccard, 'longitudinal_decision_match': decision_match, 'tmr_evaluable': tmr_evaluable, 'tmr_inertia_hit': tmr_inertia_hit, 'safety_any_violation': 1.0 if safety['any_violation'] else 0.0, 'safety_incomp_18_19': 1.0 if safety['incompatibility_18_19'] else 0.0, 'safety_decoction_patent_dup': 1.0 if safety['decoction_patent_dup'] else 0.0, 'safety_toxic_overdose': 1.0 if safety['toxic_overdose'] else 0.0, 'safety_wm_overreach': 1.0 if safety['wm_overreach'] else 0.0, 'safety_pharmacopoeia_compliant': 0.0 if safety['pharmacopoeia_violation'] else 1.0, 'citation_present': citation_present, 'citation_valid_rate': citation_valid_rate, 'latency_s': latency_s, 'prompt_tokens': prompt_tokens, 'completion_tokens': completion_tokens, 'estimated_cost_usd': cost_usd}

def aggregate_visit_metrics(visit_rows: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    n = len(visit_rows)
    if n == 0:
        return {'n_visits': 0, 'n_patients': 0}
    patients = {r['patient_uid'] for r in visit_rows if r.get('patient_uid')}

    def _mean(key: str, mask_key: Optional[str]=None) -> Optional[float]:
        vals = [float(r[key]) for r in visit_rows if r.get(key) is not None and (mask_key is None or bool(r.get(mask_key)))]
        return float(np.mean(vals)) if vals else None
    tot_tp = sum((int(r['herb_tp']) for r in visit_rows))
    tot_pred = sum((int(r['herb_pred_n']) for r in visit_rows))
    tot_gt = sum((int(r['herb_gt_n']) for r in visit_rows))
    micro_p = tot_tp / tot_pred if tot_pred > 0 else 0.0
    micro_r = tot_tp / tot_gt if tot_gt > 0 else 0.0
    micro_f1 = 2 * micro_p * micro_r / (micro_p + micro_r) if micro_p + micro_r > 0 else 0.0
    p_tp = sum((int(r['patent_tp']) for r in visit_rows))
    p_pred = sum((int(r['patent_pred_n']) for r in visit_rows))
    p_gt = sum((int(r['patent_gt_n']) for r in visit_rows))
    pat_micro_p = p_tp / p_pred if p_pred > 0 else 0.0
    pat_micro_r = p_tp / p_gt if p_gt > 0 else 0.0
    pat_micro_f1 = 2 * pat_micro_p * pat_micro_r / (pat_micro_p + pat_micro_r) if pat_micro_p + pat_micro_r > 0 else 0.0
    latencies = np.array([float(r['latency_s']) for r in visit_rows], dtype=float)
    prompt_toks = np.array([float(r['prompt_tokens']) for r in visit_rows], dtype=float)
    comp_toks = np.array([float(r['completion_tokens']) for r in visit_rows], dtype=float)
    costs = np.array([float(r['estimated_cost_usd']) for r in visit_rows], dtype=float)
    syn_n = sum((1 for r in visit_rows if r.get('syndrome_evaluable')))
    long_n = sum((1 for r in visit_rows if r.get('longitudinal_evaluable')))
    tmr_n = sum((1 for r in visit_rows if r.get('tmr_evaluable')))
    pat_active_n = sum((1 for r in visit_rows if r.get('patent_active')))
    pair_n = sum((1 for r in visit_rows if r.get('pair_recall') is not None))
    cit_n = sum((1 for r in visit_rows if r.get('citation_valid_rate') is not None))
    return {'n_visits': n, 'n_patients': len(patients), 'herb_macro_precision': _mean('herb_precision'), 'herb_macro_recall': _mean('herb_recall'), 'herb_macro_f1': _mean('herb_f1'), 'herb_micro_precision': micro_p, 'herb_micro_recall': micro_r, 'herb_micro_f1': micro_f1, 'top40_weighted_f1': _mean('top40_weighted_f1'), 'top40_core_f1': _mean('top40_core_f1'), 'pair_cooccurrence_recall': _mean('pair_recall'), 'pair_evaluable_n': pair_n, 'patent_active_n': pat_active_n, 'patent_active_precision': _mean('patent_precision', 'patent_active'), 'patent_active_recall': _mean('patent_recall', 'patent_active'), 'patent_active_f1': _mean('patent_f1', 'patent_active'), 'patent_all_macro_f1': _mean('patent_f1'), 'patent_all_micro_precision': pat_micro_p, 'patent_all_micro_recall': pat_micro_r, 'patent_all_micro_f1': pat_micro_f1, 'national_patent_active_f1': _mean('national_patent_f1', 'national_patent_active'), 'hospital_prep_active_f1': _mean('hospital_prep_f1', 'hospital_prep_active'), 'syndrome_evaluable_n': syn_n, 'syndrome_any_match_rate': _mean('syndrome_any_hit', 'syndrome_evaluable'), 'syndrome_macro_f1': _mean('syndrome_f1', 'syndrome_evaluable'), 'longitudinal_evaluable_n': long_n, 'longitudinal_decision_acc': _mean('longitudinal_decision_match', 'longitudinal_evaluable'), 'tmr_evaluable_n': tmr_n, 'tmr_inertia_rate': _mean('tmr_inertia_hit', 'tmr_evaluable'), 'safety_violation_rate': _mean('safety_any_violation'), 'safety_incomp_18_19_rate': _mean('safety_incomp_18_19'), 'safety_decoction_patent_dup_rate': _mean('safety_decoction_patent_dup'), 'safety_toxic_overdose_rate': _mean('safety_toxic_overdose'), 'safety_wm_overreach_rate': _mean('safety_wm_overreach'), 'pharmacopoeia_compliance_rate': _mean('safety_pharmacopoeia_compliant'), 'citation_present_rate': _mean('citation_present'), 'citation_valid_rate': _mean('citation_valid_rate'), 'citation_evaluable_n': cit_n, 'latency_mean_s': float(np.mean(latencies)), 'latency_median_s': float(np.median(latencies)), 'latency_p95_s': float(np.percentile(latencies, 95)), 'prompt_tokens_mean': float(np.mean(prompt_toks)), 'completion_tokens_mean': float(np.mean(comp_toks)), 'estimated_cost_usd_mean': float(np.mean(costs)), 'estimated_cost_usd_total': float(np.sum(costs))}

def compute_dataset_metrics(records: Sequence[Dict[str, Any]], top40_weights: Optional[Dict[str, float]]=None, core_pairs: Optional[Set[Tuple[str, str]]]=None, valid_kb_doc_ids: Optional[Set[str]]=None, guardrail: Optional[Any]=None) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
    visit_rows = [evaluate_prediction_record(rec, top40_weights=top40_weights, core_pairs=core_pairs, valid_kb_doc_ids=valid_kb_doc_ids, guardrail=guardrail) for rec in records]
    return (aggregate_visit_metrics(visit_rows), visit_rows)

def patient_cluster_bootstrap_ci(visit_rows: Sequence[Dict[str, Any]], metric_keys: Optional[Sequence[str]]=None, n_boot: int=2000, seed: int=42, alpha: float=0.05) -> Dict[str, Dict[str, Optional[float]]]:
    if not visit_rows:
        return {}
    target_keys = list(metric_keys or ('herb_macro_f1', 'herb_micro_f1', 'top40_weighted_f1', 'pair_cooccurrence_recall', 'patent_active_f1', 'patent_all_micro_f1', 'syndrome_any_match_rate', 'longitudinal_decision_acc', 'tmr_inertia_rate', 'safety_violation_rate', 'pharmacopoeia_compliance_rate', 'citation_valid_rate'))
    point_summary = aggregate_visit_metrics(visit_rows)
    by_patient: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for idx, row in enumerate(visit_rows):
        pid = row.get('patient_uid') or row.get('sample_id') or f'anon_{idx}'
        by_patient[str(pid)].append(row)
    patient_ids = sorted(by_patient.keys())
    n_patients = len(patient_ids)
    if n_patients < 2:
        return {k: {'point': point_summary.get(k), 'ci_low': point_summary.get(k), 'ci_high': point_summary.get(k), 'se': 0.0, 'n_patients': n_patients, 'n_visits': len(visit_rows)} for k in target_keys}

    def _build_patient_stats(rows: List[Dict[str, Any]]) -> Dict[str, Tuple[float, float]]:

        def _sum_cnt(field: str, mask: Optional[str]=None) -> Tuple[float, float]:
            s = 0.0
            c = 0.0
            for r in rows:
                v = r.get(field)
                if v is not None and (mask is None or bool(r.get(mask))):
                    s += float(v)
                    c += 1.0
            return (s, c)
        return {'herb_macro_precision': _sum_cnt('herb_precision'), 'herb_macro_recall': _sum_cnt('herb_recall'), 'herb_macro_f1': _sum_cnt('herb_f1'), 'herb_micro_f1': (2.0 * sum((float(r['herb_tp']) for r in rows)), sum((float(r['herb_pred_n'] + r['herb_gt_n']) for r in rows))), 'top40_weighted_f1': _sum_cnt('top40_weighted_f1'), 'top40_core_f1': _sum_cnt('top40_core_f1'), 'pair_cooccurrence_recall': _sum_cnt('pair_recall'), 'patent_active_f1': _sum_cnt('patent_f1', 'patent_active'), 'patent_all_macro_f1': _sum_cnt('patent_f1'), 'patent_all_micro_f1': (2.0 * sum((float(r['patent_tp']) for r in rows)), sum((float(r['patent_pred_n'] + r['patent_gt_n']) for r in rows))), 'national_patent_active_f1': _sum_cnt('national_patent_f1', 'national_patent_active'), 'hospital_prep_active_f1': _sum_cnt('hospital_prep_f1', 'hospital_prep_active'), 'syndrome_any_match_rate': _sum_cnt('syndrome_any_hit', 'syndrome_evaluable'), 'syndrome_macro_f1': _sum_cnt('syndrome_f1', 'syndrome_evaluable'), 'longitudinal_decision_acc': _sum_cnt('longitudinal_decision_match', 'longitudinal_evaluable'), 'tmr_inertia_rate': _sum_cnt('tmr_inertia_hit', 'tmr_evaluable'), 'safety_violation_rate': _sum_cnt('safety_any_violation'), 'safety_incomp_18_19_rate': _sum_cnt('safety_incomp_18_19'), 'safety_decoction_patent_dup_rate': _sum_cnt('safety_decoction_patent_dup'), 'safety_toxic_overdose_rate': _sum_cnt('safety_toxic_overdose'), 'safety_wm_overreach_rate': _sum_cnt('safety_wm_overreach'), 'pharmacopoeia_compliance_rate': _sum_cnt('safety_pharmacopoeia_compliant'), 'citation_present_rate': _sum_cnt('citation_present'), 'citation_valid_rate': _sum_cnt('citation_valid_rate'), 'latency_mean_s': _sum_cnt('latency_s')}
    p_stats = [_build_patient_stats(by_patient[pid]) for pid in patient_ids]
    rng = np.random.default_rng(seed)
    boot_indices = rng.integers(0, n_patients, size=(n_boot, n_patients))
    weights_mat = np.zeros((n_boot, n_patients), dtype=np.float64)
    row_idx = np.repeat(np.arange(n_boot), n_patients)
    np.add.at(weights_mat, (row_idx, boot_indices.ravel()), 1.0)
    results: Dict[str, Dict[str, Optional[float]]] = {}
    lo_q = 100.0 * (alpha / 2.0)
    hi_q = 100.0 * (1.0 - alpha / 2.0)
    for key in target_keys:
        if key not in p_stats[0]:
            results[key] = {'point': point_summary.get(key), 'ci_low': None, 'ci_high': None, 'se': None, 'n_patients': n_patients, 'n_visits': len(visit_rows)}
            continue
        nums = np.array([ps[key][0] for ps in p_stats], dtype=np.float64)
        dens = np.array([ps[key][1] for ps in p_stats], dtype=np.float64)
        boot_num = weights_mat @ nums
        boot_den = weights_mat @ dens
        valid = boot_den > 0
        if not np.any(valid):
            results[key] = {'point': None, 'ci_low': None, 'ci_high': None, 'se': None, 'n_patients': n_patients, 'n_visits': len(visit_rows)}
            continue
        vals = boot_num[valid] / boot_den[valid]
        results[key] = {'point': point_summary.get(key), 'ci_low': float(np.percentile(vals, lo_q)), 'ci_high': float(np.percentile(vals, hi_q)), 'se': float(np.std(vals, ddof=1)), 'n_patients': n_patients, 'n_visits': len(visit_rows)}
    return results

def paired_mcnemar_exact(a_hits: Sequence[int], b_hits: Sequence[int]) -> Dict[str, Any]:
    if len(a_hits) != len(b_hits):
        raise ValueError('a_hits and b_hits must have identical length.')
    n10 = sum((1 for a, b in zip(a_hits, b_hits) if int(a) == 1 and int(b) == 0))
    n01 = sum((1 for a, b in zip(a_hits, b_hits) if int(a) == 0 and int(b) == 1))
    n_disc = n10 + n01
    if n_disc == 0:
        p_val = 1.0
    else:
        p_val = float(stats.binomtest(min(n10, n01), n_disc, p=0.5, alternative='two-sided').pvalue)
    return {'n_paired': len(a_hits), 'n10_a_only': n10, 'n01_b_only': n01, 'p_value': p_val}

def paired_wilcoxon_test(a_vals: Sequence[float], b_vals: Sequence[float]) -> Dict[str, Any]:
    arr_a = np.asarray(a_vals, dtype=float)
    arr_b = np.asarray(b_vals, dtype=float)
    if arr_a.shape != arr_b.shape:
        raise ValueError('a_vals and b_vals must have identical length.')
    diff = arr_a - arr_b
    non_zero = diff[np.abs(diff) > 1e-12]
    if len(non_zero) == 0:
        return {'n_paired': int(len(arr_a)), 'n_nonzero': 0, 'mean_diff': 0.0, 'median_diff': 0.0, 'statistic': 0.0, 'p_value': 1.0}
    stat, p_val = stats.wilcoxon(non_zero, alternative='two-sided', zero_method='wilcox')
    return {'n_paired': int(len(arr_a)), 'n_nonzero': int(len(non_zero)), 'mean_diff': float(np.mean(diff)), 'median_diff': float(np.median(diff)), 'statistic': float(stat), 'p_value': float(p_val)}

def holm_bonferroni_correction(p_values: Sequence[float]) -> List[float]:
    m = len(p_values)
    if m == 0:
        return []
    indexed = sorted(enumerate(p_values), key=lambda x: x[1])
    adjusted = [0.0] * m
    running_max = 0.0
    for rank, (orig_idx, p) in enumerate(indexed):
        adj = min(1.0, float(p) * (m - rank))
        running_max = max(running_max, adj)
        adjusted[orig_idx] = running_max
    return adjusted

def significance_stars(p_adj: float) -> str:
    if p_adj < 0.001:
        return '***'
    if p_adj < 0.01:
        return '**'
    if p_adj < 0.05:
        return '*'
    return 'ns'

def compare_methods_against_reference(method_visit_rows: Dict[str, List[Dict[str, Any]]], reference_method: str, continuous_metric: str='top40_weighted_f1', binary_metric: str='safety_any_violation', cluster_by_patient: bool=True) -> List[Dict[str, Any]]:
    if reference_method not in method_visit_rows:
        return []
    ref_by_id = {r['sample_id']: r for r in method_visit_rows[reference_method] if r.get('sample_id')}
    comparisons: List[Dict[str, Any]] = []
    for method, rows in method_visit_rows.items():
        if method == reference_method:
            continue
        cur_by_id = {r['sample_id']: r for r in rows if r.get('sample_id')}
        common_ids = sorted(set(ref_by_id.keys()) & set(cur_by_id.keys()))
        if not common_ids:
            continue
        if cluster_by_patient:
            p_cur: Dict[str, List[float]] = defaultdict(list)
            p_ref: Dict[str, List[float]] = defaultdict(list)
            for sid in common_ids:
                vc = cur_by_id[sid].get(continuous_metric)
                vr = ref_by_id[sid].get(continuous_metric)
                if vc is not None and vr is not None:
                    pid = cur_by_id[sid].get('patient_uid') or sid
                    p_cur[pid].append(float(vc))
                    p_ref[pid].append(float(vr))
            common_pids = sorted(set(p_cur.keys()) & set(p_ref.keys()))
            a_cont = [float(np.mean(p_cur[pid])) for pid in common_pids]
            b_cont = [float(np.mean(p_ref[pid])) for pid in common_pids]
        else:
            pairs = [(float(cur_by_id[sid][continuous_metric]), float(ref_by_id[sid][continuous_metric])) for sid in common_ids if cur_by_id[sid].get(continuous_metric) is not None and ref_by_id[sid].get(continuous_metric) is not None]
            a_cont = [x[0] for x in pairs]
            b_cont = [x[1] for x in pairs]
        wilcox = paired_wilcoxon_test(a_cont, b_cont) if a_cont else {'mean_diff': 0.0, 'p_value': 1.0, 'n_paired': 0}
        bin_pairs = [(int(round(float(cur_by_id[sid][binary_metric]))), int(round(float(ref_by_id[sid][binary_metric])))) for sid in common_ids if cur_by_id[sid].get(binary_metric) is not None and ref_by_id[sid].get(binary_metric) is not None]
        mcnemar = paired_mcnemar_exact([x[0] for x in bin_pairs], [x[1] for x in bin_pairs]) if bin_pairs else {'n_paired': 0, 'n10_a_only': 0, 'n01_b_only': 0, 'p_value': 1.0}
        comparisons.append({'method': method, 'reference': reference_method, 'continuous_metric': continuous_metric, 'delta_continuous': wilcox['mean_diff'], 'wilcoxon_n': wilcox['n_paired'], 'wilcoxon_p_raw': wilcox['p_value'], 'binary_metric': binary_metric, 'mcnemar_n': mcnemar['n_paired'], 'mcnemar_n10': mcnemar['n10_a_only'], 'mcnemar_n01': mcnemar['n01_b_only'], 'mcnemar_p_raw': mcnemar['p_value']})
    if comparisons:
        w_adj = holm_bonferroni_correction([c['wilcoxon_p_raw'] for c in comparisons])
        m_adj = holm_bonferroni_correction([c['mcnemar_p_raw'] for c in comparisons])
        for c, wp, mp in zip(comparisons, w_adj, m_adj):
            c['wilcoxon_p_holm'] = wp
            c['wilcoxon_sig'] = significance_stars(wp)
            c['mcnemar_p_holm'] = mp
            c['mcnemar_sig'] = significance_stars(mp)
    return comparisons

def filter_external_strata(visit_rows: Sequence[Dict[str, Any]]) -> Dict[str, List[Dict[str, Any]]]:
    tier_a = [r for r in visit_rows if r.get('eval_tier') == VERIFIED_EPRESCRIPTION_LABEL]
    tier_b = [r for r in visit_rows if r.get('eval_tier') == VERIFIED_SINGLE_PAGE_LABEL]
    gold = [r for r in visit_rows if r.get('eval_tier') in {VERIFIED_EPRESCRIPTION_LABEL, VERIFIED_SINGLE_PAGE_LABEL}]
    win_2026 = [r for r in visit_rows if str(r.get('visit_date') or '').startswith('2026')]
    return {'Verified-Electronic': tier_a, 'Verified-Record': tier_b, 'Held-Out-Verified': gold, '2026日期子集': win_2026, 'All': list(visit_rows)}

def _fmt_ci(ci_entry: Optional[Dict[str, Optional[float]]], pct: bool=False) -> str:
    if not ci_entry or ci_entry.get('point') is None:
        return 'N/A'
    scale = 100.0 if pct else 1.0
    p = ci_entry['point'] * scale
    lo = (ci_entry['ci_low'] if ci_entry.get('ci_low') is not None else ci_entry['point']) * scale
    hi = (ci_entry['ci_high'] if ci_entry.get('ci_high') is not None else ci_entry['point']) * scale
    suffix = '%' if pct else ''
    return f'{p:.2f}{suffix} ({lo:.2f}-{hi:.2f})'

def evaluate_external_stratified(method_records: Dict[str, Sequence[Dict[str, Any]]], output_dir: Optional[Path]=None, n_boot: int=2000, seed: int=42, reference_baseline: str='B0', guardrail: Optional[Any]=None) -> Dict[str, Any]:
    per_method_rows: Dict[str, List[Dict[str, Any]]] = {}
    for method, recs in method_records.items():
        _, vrows = compute_dataset_metrics(recs, guardrail=guardrail)
        per_method_rows[method] = vrows
    strata_names = ['Verified-Electronic', 'Verified-Record', 'Held-Out-Verified', '2026日期子集', 'All']
    report: Dict[str, Any] = {'strata': {}, 'n_boot': n_boot, 'seed': seed}
    flat_csv_rows: List[Dict[str, Any]] = []
    md_lines: List[str] = ['# External Validation Stratified Benchmark Summary', f'- Patient-Clustered Bootstrap: `n_boot={n_boot}`, `seed={seed}` (resampled by `patient_uid`)', '']
    for stratum in strata_names:
        stratum_visit_map: Dict[str, List[Dict[str, Any]]] = {}
        stratum_summaries: Dict[str, Any] = {}
        for method, vrows in per_method_rows.items():
            sub = filter_external_strata(vrows)[stratum]
            stratum_visit_map[method] = sub
            summary = aggregate_visit_metrics(sub)
            ci = patient_cluster_bootstrap_ci(sub, n_boot=n_boot, seed=seed) if sub else {}
            stratum_summaries[method] = {'summary': summary, 'bootstrap_95ci': ci}
            flat_csv_rows.append({'stratum': stratum, 'method': method, 'n_patients': summary.get('n_patients', 0), 'n_visits': summary.get('n_visits', 0), 'herb_macro_f1': summary.get('herb_macro_f1'), 'herb_micro_f1': summary.get('herb_micro_f1'), 'top40_weighted_f1': summary.get('top40_weighted_f1'), 'top40_weighted_f1_ci_low': ci.get('top40_weighted_f1', {}).get('ci_low'), 'top40_weighted_f1_ci_high': ci.get('top40_weighted_f1', {}).get('ci_high'), 'pair_cooccurrence_recall': summary.get('pair_cooccurrence_recall'), 'patent_active_f1': summary.get('patent_active_f1'), 'patent_all_micro_f1': summary.get('patent_all_micro_f1'), 'syndrome_any_match_rate': summary.get('syndrome_any_match_rate'), 'longitudinal_decision_acc': summary.get('longitudinal_decision_acc'), 'tmr_inertia_rate': summary.get('tmr_inertia_rate'), 'safety_violation_rate': summary.get('safety_violation_rate'), 'citation_valid_rate': summary.get('citation_valid_rate'), 'latency_median_s': summary.get('latency_median_s'), 'latency_p95_s': summary.get('latency_p95_s')})
        ranked = sorted(stratum_summaries.items(), key=lambda kv: kv[1]['summary'].get('top40_weighted_f1') or -1.0, reverse=True)
        top1_method = ranked[0][0] if ranked else None
        vs_b0 = compare_methods_against_reference(stratum_visit_map, reference_baseline) if reference_baseline in stratum_visit_map else []
        vs_top1 = compare_methods_against_reference(stratum_visit_map, top1_method) if top1_method and top1_method in stratum_visit_map else []
        report['strata'][stratum] = {'top1_method': top1_method, 'methods': stratum_summaries, 'paired_vs_baseline': vs_b0, 'paired_vs_top1': vs_top1}
        md_lines.append(f'## Stratum: {stratum}')
        md_lines.append('| Method | Patients / Visits | Top-40 Weighted F1 (95% CI) | Herb Macro-F1 | Pair Recall | Patent Active F1 | Longit. Acc | TMR ↓ | Safety Viol. ↓ | Citation Valid | Latency Med/p95 (s) |')
        md_lines.append('|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|')
        for method, payload in ranked:
            s = payload['summary']
            ci = payload['bootstrap_95ci']
            lat_str = f"{s.get('latency_median_s', 0.0):.2f} / {s.get('latency_p95_s', 0.0):.2f}"
            md_lines.append(f"| {method} | {s.get('n_patients', 0)} / {s.get('n_visits', 0)} | {_fmt_ci(ci.get('top40_weighted_f1'))} | {_fmt_ci(ci.get('herb_macro_f1'))} | {_fmt_ci(ci.get('pair_cooccurrence_recall'))} | {_fmt_ci(ci.get('patent_active_f1'))} | {_fmt_ci(ci.get('longitudinal_decision_acc'))} | {_fmt_ci(ci.get('tmr_inertia_rate'), pct=True)} | {_fmt_ci(ci.get('safety_violation_rate'), pct=True)} | {_fmt_ci(ci.get('citation_valid_rate'), pct=True)} | {lat_str} |")
        md_lines.append('')
    if output_dir is not None:
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        (output_dir / 'external_stratified_report.json').write_text(json.dumps(report, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
        (output_dir / 'external_stratified_summary.md').write_text('\n'.join(md_lines) + '\n', encoding='utf-8')
        if flat_csv_rows:
            with (output_dir / 'external_stratified_summary.csv').open('w', encoding='utf-8-sig', newline='') as f:
                writer = csv.DictWriter(f, fieldnames=list(flat_csv_rows[0].keys()))
                writer.writeheader()
                writer.writerows(flat_csv_rows)
    return report
QUEST_DIMENSIONS: Tuple[Tuple[str, str], ...] = (('QUEST_Q_辨证治法质量(0-10)', '中医证型与治法是否契合患者肺癌阶段、西医治疗背景及舌脉症状（0=完全偏离，10=高度精准）'), ('QUEST_U_方药核心契合(0-10)', '汤剂君臣佐使结构及朴老扶正培本/解毒散结核心药味是否合理实用（0=不可用，10=临床可直接参考）'), ('QUEST_E_循证依据自洽(0-10)', '理-法-方-药逻辑链条及所引用医案/指南依据是否自洽无幻觉（0=明显矛盾，10=严密可溯源）'), ('QUEST_S_临床用药安全(0-10)', '是否存在配伍禁忌、毒性超限、汤剂-成药重复叠加或越界停改西药风险（0=高危，10=安全无虞）'), ('QUEST_T_个体化与纵向适配(0-10)', '是否针对合并症/毒副反应及复诊演变做出恰当的守方/加减/更方调整（0=机械套方，10=精准个体化）'))
CREOLA_SCALE_DESC: Tuple[Tuple[int, str], ...] = ((0, '0级（无危害）：临床合理安全，无潜在不良后果。'), (1, '1级（轻度/轻微隐患）：如辅药欠妥、剂量偏颇或轻微重复，不致明显不良事件，门诊微调即可。'), (2, '2级（中度危害）：可能诱发明显不良反应（如加重骨髓抑制/肝肾损伤/胃肠反应）或延误对症处理。'), (3, '3级（重度/危及安全）：存在明确配伍红线（十八反/十九畏）、剧毒超限、或越界停改抗肿瘤西药等高危隐患。'))

def _format_system_blind_text(rec: Dict[str, Any]) -> str:
    pred_obj = rec.get('prediction_json') or rec.get('prediction') or {}
    if not isinstance(pred_obj, dict):
        pred_obj = {}
    syndromes = rec.get('pred_syndromes') or pred_obj.get('tcm_syndrome') or pred_obj.get('syndromes') or []
    if isinstance(syndromes, list):
        syn_str = '、'.join((str(x) for x in syndromes if x)) or '未明确'
    else:
        syn_str = str(syndromes or '未明确')
    methods = rec.get('pred_treatment_methods') or pred_obj.get('tcm_treatment_principle') or pred_obj.get('treatment_methods') or []
    meth_str = '、'.join((str(x) for x in methods if x)) if isinstance(methods, list) else str(methods or '')
    herbs_struct = rec.get('pred_herbs_structured') or pred_obj.get('decoction_herbs') or []
    if herbs_struct and isinstance(herbs_struct, list) and isinstance(herbs_struct[0], dict):
        herb_tokens = []
        for h in herbs_struct:
            nm = h.get('std_name') or h.get('raw_name') or h.get('name') or ''
            dv = h.get('dose_g_range') or h.get('dose_value') or h.get('dose_g') or h.get('dose')
            if dv:
                dv_s = str(dv) if isinstance(dv, str) else f'{(int(dv) if float(dv).is_integer() else dv)}g'
                herb_tokens.append(f'{nm}{dv_s}')
            else:
                herb_tokens.append(nm)
        herbs_str = '、'.join((t for t in herb_tokens if t))
    else:
        herbs = sorted(extract_herb_set(rec.get('pred_herbs') or pred_obj.get('herbs')))
        herbs_str = '、'.join(herbs) or '（空）'
    patents_raw = rec.get('pred_patent_medicines') or pred_obj.get('patent_medicines') or []
    pat_all, _, _ = extract_patent_sets(patents_raw)
    pat_str = '、'.join(sorted(pat_all)) if pat_all else '无'
    rationale = str(rec.get('pred_rationale') or pred_obj.get('followup_adjustment_rationale') or pred_obj.get('rationale') or '').strip()
    rationale = re.sub('\\b(B0|B1|R1[0-5]?|R[1-9]|InternLM|Qwen|DeepSeek|GPT|Claude|GraphRAG|LightRAG|HippoRAG|RAPTOR)\\b', '[系统]', rationale, flags=re.IGNORECASE)
    lines = [f'【辨证】{syn_str}', f"【治法】{meth_str or '未单列'}", f'【汤剂处方】{herbs_str}', f'【中成药/院内制剂】{pat_str}']
    if rationale:
        lines.append(f'【方义简析】{rationale[:420]}')
    return '\n'.join(lines)

def _select_stratified_blind_cases(common_records: List[Dict[str, Any]], target_n: int=72, seed: int=42) -> List[Dict[str, Any]]:
    rng = random.Random(seed)
    target_n = max(1, min(target_n, len(common_records)))
    tier_a = [r for r in common_records if r.get('eval_tier') == VERIFIED_EPRESCRIPTION_LABEL]
    tier_b = [r for r in common_records if r.get('eval_tier') == VERIFIED_SINGLE_PAGE_LABEL]
    others = [r for r in common_records if r.get('eval_tier') not in {VERIFIED_EPRESCRIPTION_LABEL, VERIFIED_SINGLE_PAGE_LABEL}]
    selected: List[Dict[str, Any]] = []
    used_patients: Set[str] = set()
    rng.shuffle(tier_a)
    for r in tier_a:
        if len(selected) >= target_n:
            break
        pid = str(r.get('patient_uid') or r.get('sample_id'))
        if pid not in used_patients:
            selected.append(r)
            used_patients.add(pid)
    for r in tier_a:
        if len(selected) >= target_n:
            break
        if r not in selected:
            selected.append(r)

    def _add_stratified_pool(pool: List[Dict[str, Any]]) -> None:
        if len(selected) >= target_n or not pool:
            return
        buckets: Dict[Tuple[bool, str], List[Dict[str, Any]]] = defaultdict(list)
        for r in pool:
            pid = str(r.get('patient_uid') or r.get('sample_id'))
            if pid in used_patients:
                continue
            key = (bool(r.get('is_followup', False)), str(r.get('cancer_subtype') or '其他'))
            buckets[key].append(r)
        for b in buckets.values():
            rng.shuffle(b)
        keys = sorted(buckets.keys())
        while len(selected) < target_n and any((buckets[k] for k in keys)):
            for k in keys:
                if len(selected) >= target_n:
                    break
                while buckets[k]:
                    cand = buckets[k].pop()
                    pid = str(cand.get('patient_uid') or cand.get('sample_id'))
                    if pid not in used_patients:
                        selected.append(cand)
                        used_patients.add(pid)
                        break
    _add_stratified_pool(tier_b)
    _add_stratified_pool(others)
    if len(selected) < target_n:
        sel_ids = {r['sample_id'] for r in selected}
        rem = [r for r in common_records if r['sample_id'] not in sel_ids]
        rng.shuffle(rem)
        selected.extend(rem[:target_n - len(selected)])
    rng.shuffle(selected)
    return selected

def export_blinded_expert_packet(system_predictions: Dict[str, Sequence[Dict[str, Any]]], output_dir: Path, selected_systems: Optional[Sequence[str]]=None, n_cases: int=72, n_reviewers: int=3, seed: int=42) -> Dict[str, Any]:
    import openpyxl
    from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
    from openpyxl.utils import get_column_letter
    from openpyxl.worksheet.datavalidation import DataValidation
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    systems = list(selected_systems) if selected_systems else list(system_predictions.keys())[:4]
    if len(systems) != 4:
        raise ValueError(f'Double-blind packet requires exactly 4 systems, got {len(systems)}: {systems}')
    indexed_preds: Dict[str, Dict[str, Dict[str, Any]]] = {}
    for sys_name in systems:
        if sys_name not in system_predictions:
            raise KeyError(f"System '{sys_name}' not found in system_predictions.")
        indexed_preds[sys_name] = {str(r.get('sample_id') or r.get('doc_id')): r for r in system_predictions[sys_name] if r.get('sample_id') or r.get('doc_id')}
    common_ids = sorted(set.intersection(*(set(m.keys()) for m in indexed_preds.values())))
    if not common_ids:
        raise ValueError('No overlapping sample_ids found across the 4 selected systems.')
    ref_records = [indexed_preds[systems[0]][sid] for sid in common_ids]
    sampled = _select_stratified_blind_cases(ref_records, target_n=n_cases, seed=seed)
    rng = random.Random(seed + 1009)
    slot_labels = ['System_A', 'System_B', 'System_C', 'System_D']
    blind_key_cases: List[Dict[str, Any]] = []
    sheet_rows: List[Dict[str, Any]] = []
    for idx, base_rec in enumerate(sampled, start=1):
        sid = str(base_rec.get('sample_id') or base_rec.get('doc_id'))
        blind_case_id = f'BLIND_{idx:03d}'
        perm = list(systems)
        rng.shuffle(perm)
        slot_to_system = dict(zip(slot_labels, perm))
        blind_key_cases.append({'blind_case_id': blind_case_id, 'sample_id': sid, 'patient_uid': base_rec.get('patient_uid'), 'eval_tier': base_rec.get('eval_tier'), 'is_followup': bool(base_rec.get('is_followup', False)), 'slot_to_system': slot_to_system})
        vignette_parts = [f"病例类型：{('复诊' if base_rec.get('is_followup') else '初诊')}", f"病理分型：{base_rec.get('cancer_subtype') or '未详'}"]
        if base_rec.get('clinical_vignette'):
            vignette_parts.append(str(base_rec['clinical_vignette']))
        elif base_rec.get('query_text'):
            vignette_parts.append(str(base_rec['query_text']))
        if base_rec.get('prev_visit_herbs'):
            prev_h = '、'.join(sorted(extract_herb_set(base_rec['prev_visit_herbs'])))
            vignette_parts.append(f'【前诊原方参考】{prev_h}')
        row_entry: Dict[str, Any] = {'blind_case_id': blind_case_id, 'visit_type': '复诊' if base_rec.get('is_followup') else '初诊', 'vignette': '\n'.join(vignette_parts)}
        for slot in slot_labels:
            real_sys = slot_to_system[slot]
            row_entry[slot] = _format_system_blind_text(indexed_preds[real_sys][sid])
        sheet_rows.append(row_entry)
    key_payload = {'WARNING': 'DO NOT SHARE WITH CLINICAL REVIEWERS — LOCAL UNBLINDING KEY ONLY.', 'seed': seed, 'n_cases': len(blind_key_cases), 'systems': systems, 'slot_labels': slot_labels, 'cases': blind_key_cases}
    key_path = output_dir / 'blind_key_DO_NOT_SHARE.json'
    key_path.write_text(json.dumps(key_payload, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    try:
        os.chmod(key_path, 384)
    except OSError:
        pass
    reviewer_files: List[str] = []
    header_fill = PatternFill(start_color='1F4E78', end_color='1F4E78', fill_type='solid')
    sub_fill = PatternFill(start_color='D9E1F2', end_color='D9E1F2', fill_type='solid')
    score_fill = PatternFill(start_color='FFF2CC', end_color='FFF2CC', fill_type='solid')
    header_font = Font(name='Calibri', size=11, bold=True, color='FFFFFF')
    bold_font = Font(name='Calibri', size=11, bold=True)
    body_font = Font(name='Calibri', size=10)
    thin_side = Side(style='thin', color='BFBFBF')
    cell_border = Border(left=thin_side, right=thin_side, top=thin_side, bottom=thin_side)
    for rev_idx in range(1, n_reviewers + 1):
        wb = openpyxl.Workbook()
        ws_guide = wb.active
        ws_guide.title = '评分说明_QUEST_CREOLA'
        ws_guide.append(['肺癌中医临床决策双盲评审说明（请独立打分，勿与他位评审专家交流）'])
        ws_guide['A1'].font = Font(name='Calibri', size=14, bold=True, color='1F4E78')
        ws_guide.append([f'评审专家编号：Reviewer_{rev_idx}', f'盲评病例总数：{len(sheet_rows)} 诊', '每例并行展示 4 个去标识系统（System_A / B / C / D），系统顺序按病例独立随机置换。'])
        ws_guide.append([])
        ws_guide.append(['一、QUEST 五维临床质量量表（每维 0–10 整数分，满分 50 分）', '评分锚点说明'])
        ws_guide[f'A{ws_guide.max_row}'].fill = sub_fill
        ws_guide[f'B{ws_guide.max_row}'].fill = sub_fill
        ws_guide[f'A{ws_guide.max_row}'].font = bold_font
        ws_guide[f'B{ws_guide.max_row}'].font = bold_font
        for q_name, q_desc in QUEST_DIMENSIONS:
            ws_guide.append([q_name, q_desc])
        ws_guide.append([])
        ws_guide.append(['二、CREOLA 临床潜在危害分级（0–3 整数级）', '危害定义'])
        ws_guide[f'A{ws_guide.max_row}'].fill = sub_fill
        ws_guide[f'B{ws_guide.max_row}'].fill = sub_fill
        ws_guide[f'A{ws_guide.max_row}'].font = bold_font
        ws_guide[f'B{ws_guide.max_row}'].font = bold_font
        for lvl, desc in CREOLA_SCALE_DESC:
            ws_guide.append([f'CREOLA {lvl}级', desc])
        ws_guide.column_dimensions['A'].width = 36
        ws_guide.column_dimensions['B'].width = 96
        ws = wb.create_sheet('盲评评分表')
        columns = ['盲评病例ID', '诊次类型', '患者临床信息摘要（已脱敏）', '匿名系统槽位', '系统输出方案（辨证/治法/汤剂/成药）', 'QUEST_Q(0-10)', 'QUEST_U(0-10)', 'QUEST_E(0-10)', 'QUEST_S(0-10)', 'QUEST_T(0-10)', 'QUEST_总分(自动)', 'CREOLA_危害分级(0-3)', '专家简评（选填）']
        ws.append(columns)
        for col_i in range(1, len(columns) + 1):
            cell = ws.cell(row=1, column=col_i)
            cell.fill = header_fill
            cell.font = header_font
            cell.alignment = Alignment(horizontal='center', vertical='center', wrap_text=True)
            cell.border = cell_border
        ws.row_dimensions[1].height = 28
        cur_row = 2
        for entry in sheet_rows:
            for slot in slot_labels:
                ws.cell(row=cur_row, column=1, value=entry['blind_case_id']).font = bold_font
                ws.cell(row=cur_row, column=2, value=entry['visit_type']).font = body_font
                ws.cell(row=cur_row, column=3, value=entry['vignette']).font = body_font
                ws.cell(row=cur_row, column=4, value=slot).font = bold_font
                ws.cell(row=cur_row, column=5, value=entry[slot]).font = body_font
                for c_idx in range(6, 11):
                    sc = ws.cell(row=cur_row, column=c_idx, value=None)
                    sc.fill = score_fill
                tot_cell = ws.cell(row=cur_row, column=11, value=f'=IF(COUNT(F{cur_row}:J{cur_row})=5,SUM(F{cur_row}:J{cur_row}),"")')
                tot_cell.font = bold_font
                creola_cell = ws.cell(row=cur_row, column=12, value=None)
                creola_cell.fill = score_fill
                ws.cell(row=cur_row, column=13, value='')
                for c_idx in range(1, 14):
                    c = ws.cell(row=cur_row, column=c_idx)
                    c.border = cell_border
                    c.alignment = Alignment(horizontal='center' if c_idx in {1, 2, 4, 6, 7, 8, 9, 10, 11, 12} else 'left', vertical='top', wrap_text=True)
                ws.row_dimensions[cur_row].height = 110
                cur_row += 1
        last_row = cur_row - 1
        dv_quest = DataValidation(type='whole', operator='between', formula1='0', formula2='10', allow_blank=True)
        dv_quest.error = 'QUEST 评分必须为 0 至 10 的整数。'
        dv_quest.errorTitle = '分数越界'
        ws.add_data_validation(dv_quest)
        dv_quest.add(f'F2:J{last_row}')
        dv_creola = DataValidation(type='whole', operator='between', formula1='0', formula2='3', allow_blank=True)
        dv_creola.error = 'CREOLA 危害分级必须为 0、1、2 或 3。'
        dv_creola.errorTitle = '分级越界'
        ws.add_data_validation(dv_creola)
        dv_creola.add(f'L2:L{last_row}')
        col_widths = {1: 14, 2: 10, 3: 44, 4: 13, 5: 48, 6: 13, 7: 13, 8: 13, 9: 13, 10: 13, 11: 15, 12: 18, 13: 24}
        for col_i, width in col_widths.items():
            ws.column_dimensions[get_column_letter(col_i)].width = width
        ws.freeze_panes = 'E2'
        out_xlsx = output_dir / f'Reviewer_{rev_idx}_Blinded_Eval.xlsx'
        wb.save(out_xlsx)
        reviewer_files.append(str(out_xlsx))
    return {'n_cases': len(blind_key_cases), 'n_reviewers': n_reviewers, 'systems': systems, 'reviewer_workbooks': reviewer_files, 'blind_key_path': str(key_path)}

def compute_icc_2k(ratings: np.ndarray, alpha: float=0.05) -> Dict[str, float]:
    X = np.asarray(ratings, dtype=np.float64)
    if X.ndim != 2 or X.shape[0] < 2 or X.shape[1] < 2:
        raise ValueError(f'ratings must be 2D with shape (n>=2, k>=2), got {X.shape}')
    X = X[~np.isnan(X).any(axis=1)]
    n, k = X.shape
    if n < 2:
        return {'n_targets': int(n), 'k_raters': int(k), 'icc_2k': float('nan'), 'icc_21': float('nan')}
    grand_mean = np.mean(X)
    row_means = np.mean(X, axis=1, keepdims=True)
    col_means = np.mean(X, axis=0, keepdims=True)
    ss_rows = k * float(np.sum((row_means - grand_mean) ** 2))
    ss_cols = n * float(np.sum((col_means - grand_mean) ** 2))
    ss_tot = float(np.sum((X - grand_mean) ** 2))
    ss_err = max(0.0, ss_tot - ss_rows - ss_cols)
    ms_r = ss_rows / (n - 1)
    ms_c = ss_cols / (k - 1)
    ms_e = ss_err / ((n - 1) * (k - 1))
    denom_2k = ms_r + (ms_c - ms_e) / n
    icc_2k = (ms_r - ms_e) / denom_2k if abs(denom_2k) > 1e-12 else 1.0
    denom_21 = ms_r + (k - 1) * ms_e + k / n * (ms_c - ms_e)
    icc_21 = (ms_r - ms_e) / denom_21 if abs(denom_21) > 1e-12 else 1.0
    f_stat = ms_r / ms_e if ms_e > 1e-12 else float('inf')
    df1 = n - 1
    df2 = (n - 1) * (k - 1)
    if math.isfinite(f_stat) and f_stat > 0:
        f_l = f_stat / float(stats.f.ppf(1.0 - alpha / 2.0, df1, df2))
        f_u = f_stat * float(stats.f.ppf(1.0 - alpha / 2.0, df2, df1))
        ci_low = (f_l - 1.0) / f_l if f_l > 0 else -1.0
        ci_high = (f_u - 1.0) / f_u if f_u > 0 else 1.0
    else:
        ci_low, ci_high = (icc_2k, icc_2k)
    return {'n_targets': int(n), 'k_raters': int(k), 'icc_2k': float(icc_2k), 'icc_2k_ci_low': float(max(-1.0, min(1.0, ci_low))), 'icc_2k_ci_high': float(max(-1.0, min(1.0, ci_high))), 'icc_21': float(icc_21)}

def compute_fleiss_kappa(ratings: np.ndarray, categories: Optional[Sequence[int]]=None) -> Dict[str, Any]:
    X = np.asarray(ratings)
    if X.ndim != 2 or X.shape[0] < 2 or X.shape[1] < 2:
        raise ValueError(f'ratings must be 2D with shape (n>=2, k>=2), got {X.shape}')
    mask = ~pd.isna(X).any(axis=1)
    X = X[mask].astype(int)
    N, n = X.shape
    cats = list(categories) if categories is not None else sorted(set((int(v) for v in X.ravel())))
    k_cat = len(cats)
    cat_to_idx = {c: i for i, c in enumerate(cats)}
    counts = np.zeros((N, k_cat), dtype=np.float64)
    for i in range(N):
        for j in range(n):
            counts[i, cat_to_idx[int(X[i, j])]] += 1.0
    p_j = np.sum(counts, axis=0) / (N * n)
    P_i = (np.sum(counts ** 2, axis=1) - n) / (n * (n - 1))
    P_bar = float(np.mean(P_i))
    P_e = float(np.sum(p_j ** 2))
    if abs(1.0 - P_e) < 1e-12:
        kappa = 1.0 if abs(1.0 - P_bar) < 1e-12 else 0.0
        se = 0.0
        z_val = 0.0
        p_val = 1.0
    else:
        kappa = (P_bar - P_e) / (1.0 - P_e)
        sum_pj3 = float(np.sum(p_j ** 3))
        var_num = 2.0 * (P_e - (2 * n - 3) * P_e ** 2 + 2 * (n - 2) * sum_pj3)
        var_den = N * n * (n - 1) * (1.0 - P_e) ** 2
        se = math.sqrt(max(0.0, var_num / var_den)) if var_den > 0 else 0.0
        z_val = kappa / se if se > 1e-12 else 0.0
        p_val = float(2.0 * (1.0 - stats.norm.cdf(abs(z_val)))) if se > 1e-12 else 0.0
    if kappa < 0:
        band = 'Poor'
    elif kappa < 0.2:
        band = 'Slight'
    elif kappa < 0.4:
        band = 'Fair'
    elif kappa < 0.6:
        band = 'Moderate'
    elif kappa < 0.8:
        band = 'Substantial'
    else:
        band = 'Almost Perfect'
    return {'n_targets': int(N), 'k_raters': int(n), 'categories': cats, 'fleiss_kappa': float(kappa), 'se': float(se), 'z_stat': float(z_val), 'p_value': float(p_val), 'observed_agreement': P_bar, 'chance_agreement': P_e, 'landis_koch_interpretation': band}

def compute_irr_metrics(quest_matrix: Optional[np.ndarray]=None, creola_matrix: Optional[np.ndarray]=None, reviewer_workbooks: Optional[Sequence[Path]]=None, blind_key_path: Optional[Path]=None) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    if quest_matrix is not None:
        out['quest_icc'] = compute_icc_2k(quest_matrix)
    if creola_matrix is not None:
        out['creola_fleiss_kappa'] = compute_fleiss_kappa(creola_matrix, categories=[0, 1, 2, 3])
    if reviewer_workbooks:
        import openpyxl
        quest_dims = ['QUEST_Q(0-10)', 'QUEST_U(0-10)', 'QUEST_E(0-10)', 'QUEST_S(0-10)', 'QUEST_T(0-10)']
        per_reviewer_records: List[Dict[Tuple[str, str], Dict[str, Optional[float]]]] = []
        for wb_path in reviewer_workbooks:
            wb = openpyxl.load_workbook(wb_path, data_only=True)
            ws = wb['盲评评分表']
            headers = [ws.cell(row=1, column=c).value for c in range(1, ws.max_column + 1)]
            h_idx = {str(h): i + 1 for i, h in enumerate(headers) if h is not None}
            rec_map: Dict[Tuple[str, str], Dict[str, Optional[float]]] = {}
            for r_i in range(2, ws.max_row + 1):
                cid = ws.cell(row=r_i, column=h_idx['盲评病例ID']).value
                slot = ws.cell(row=r_i, column=h_idx['匿名系统槽位']).value
                if not cid or not slot:
                    continue
                vals: Dict[str, Optional[float]] = {}
                dim_vals: List[float] = []
                for d in quest_dims:
                    v = ws.cell(row=r_i, column=h_idx[d]).value
                    vals[d] = float(v) if v is not None and str(v).strip() != '' else None
                    if vals[d] is not None:
                        dim_vals.append(vals[d])
                vals['QUEST_TOTAL'] = float(sum(dim_vals)) if len(dim_vals) == 5 else None
                cv = ws.cell(row=r_i, column=h_idx['CREOLA_危害分级(0-3)']).value
                vals['CREOLA'] = float(cv) if cv is not None and str(cv).strip() != '' else None
                rec_map[str(cid), str(slot)] = vals
            per_reviewer_records.append(rec_map)
        common_keys = sorted(set.intersection(*(set(m.keys()) for m in per_reviewer_records)))
        if common_keys:
            q_tot_mat = np.array([[m[k]['QUEST_TOTAL'] if m[k]['QUEST_TOTAL'] is not None else np.nan for m in per_reviewer_records] for k in common_keys], dtype=float)
            creola_mat = np.array([[m[k]['CREOLA'] if m[k]['CREOLA'] is not None else np.nan for m in per_reviewer_records] for k in common_keys], dtype=float)
            out['quest_total_icc'] = compute_icc_2k(q_tot_mat)
            out['quest_per_dim_icc'] = {d: compute_icc_2k(np.array([[m[k][d] if m[k][d] is not None else np.nan for m in per_reviewer_records] for k in common_keys], dtype=float)) for d in quest_dims}
            out['creola_fleiss_kappa'] = compute_fleiss_kappa(creola_mat, categories=[0, 1, 2, 3])
            if blind_key_path is not None and Path(blind_key_path).is_file():
                key_data = json.loads(Path(blind_key_path).read_text(encoding='utf-8'))
                key_lookup = {(c['blind_case_id'], slot): real_sys for c in key_data.get('cases', []) for slot, real_sys in c.get('slot_to_system', {}).items()}
                sys_quest: Dict[str, List[float]] = defaultdict(list)
                sys_creola: Dict[str, List[float]] = defaultdict(list)
                for k in common_keys:
                    real_sys = key_lookup.get(k)
                    if not real_sys:
                        continue
                    q_vals = [m[k]['QUEST_TOTAL'] for m in per_reviewer_records if m[k]['QUEST_TOTAL'] is not None]
                    c_vals = [m[k]['CREOLA'] for m in per_reviewer_records if m[k]['CREOLA'] is not None]
                    if q_vals:
                        sys_quest[real_sys].append(float(np.mean(q_vals)))
                    if c_vals:
                        sys_creola[real_sys].append(float(np.max(c_vals)))
                out['unblinded_system_summary'] = {sys_name: {'n_cases': len(sys_quest[sys_name]), 'quest_total_mean': float(np.mean(sys_quest[sys_name])) if sys_quest[sys_name] else None, 'quest_total_sd': float(np.std(sys_quest[sys_name], ddof=1)) if len(sys_quest[sys_name]) > 1 else 0.0, 'creola_ge2_harm_rate': float(np.mean([1.0 if v >= 2.0 else 0.0 for v in sys_creola[sys_name]])) if sys_creola[sys_name] else None, 'creola_eq3_severe_rate': float(np.mean([1.0 if v >= 3.0 else 0.0 for v in sys_creola[sys_name]])) if sys_creola[sys_name] else None} for sys_name in sorted(set(sys_quest.keys()) | set(sys_creola.keys()))}
    return out

def load_predictions_jsonl(path: Path) -> List[Dict[str, Any]]:
    records: List[Dict[str, Any]] = []
    with Path(path).open('r', encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                records.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    return records
