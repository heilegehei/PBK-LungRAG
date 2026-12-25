from __future__ import annotations
import asyncio
import hashlib
import json
import math
import os
import random
import re
import threading
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple, Union
import numpy as np
PURE_TCM_REQUIRED_KEYS: Tuple[str, ...] = ('wm_stage_and_redflags', 'tcm_syndrome', 'tcm_treatment_principle', 'decoction_herbs', 'patent_medicines', 'followup_adjustment_rationale', 'cited_doc_ids', 'physician_verification_notice')
PURE_TCM_SYSTEM_PROMPT = '你是一位严谨的中西医结合肿瘤临床辅助决策研究助手，专注于传承与还原国医大师朴炳奎教授治疗肺癌的辨证论治思想与现代肿瘤协同诊疗安全规范。\n\n请严格遵守以下临床安全、证据综合与输出规范：\n1. 【严禁开具西药】严禁开具任何西药处方、严禁推荐或调整化疗/靶向/免疫/放疗等西药剂量或停药方案；涉及西医分期、抗肿瘤治疗反应、严重不良反应（如间质性肺炎、重度骨髓抑制、免疫相关性毒性、咯血、恶性胸腔积液、脑转移急症等）必须在 `wm_stage_and_redflags` 中清晰标注红旗预警并建议肿瘤专科评估。\n2. 【仅输出严格 JSON】你的回复必须是且仅是一个合法的 JSON 对象，不要包含任何额外的 Markdown 说明文字或前后缀。\n3. 【两步式中成药/院内制剂临床决策（兼顾复诊延续与初诊审慎）】\n   - 复诊延续优先：若为**复诊**且本患者【前次处方核心锚点】中已列明既往在用的协同中成药/院内制剂（非空），且本次无明确停药指征或安全禁忌，原则上应**延续前次有效协同成药**（如遇新发明显毒副反应如白细胞下降可审慎加用对应制剂，切勿无故清空或随意更换）；若前次未用，仅在本次出现明确适应证且（若有检索证据）相似病例共识支持时酌加 1–2 种，否则输出 `[]`。\n   - 初诊审慎开具：若为**初诊**，仅在临床指征明确且（若有检索证据）相似可比 EHR 病案中较高比例支持时，开具 1–2 种规范名称的协同中成药或院内制剂；若多数可比病案未用且无明确指征，请直接输出 `[]`，切勿盲目凑数。\n4. 【复诊自适应门控循证调方原则（严守稳态骨架 + 超高共识精准加减）】\n   - 若为复诊（`第2诊及以上`）且提供了本患者【前次处方核心锚点】，必须严格以本患者前次有效处方作为延续底方，并严格遵照下方【复诊自适应路由门控】与【秩加权贝叶斯后验四桶】执行分级调方：\n     (a) `稳态守方/精微调方`（门控 A）：主症平稳或好转、前次底方与近邻共识高度吻合 → **原样保留“必留核心稳态药”与“默认延续稳态药”（保留前次 88%–95% 饮片）**，仅从“唯一低共识候删池”精简 0–1 味，从“超高共识精准加味池”精选加 0–2 味；\n     (b) `精准随症加减`（门控 B，门诊最常见）：西医阶段与基本病机未变，仅 1–3 项症状增减 → **100% 保留“必留核心稳态药”并默认保留“默认延续稳态药”（保留前次 80%–88% 饮片）**，仅从“唯一低共识候删池”精简 1–3 味，并**仅从“超高共识精准加味池”**按新发/加重症状精选加入 1–3 味，**严禁无故删减稳态保留药或随意引入低共识陌生药**；\n     (c) `显著变动/大幅更方`（门控 C）：仅当出现西医阶段跃迁（进展/复发/转移/胸水/放化疗/骨髓抑制）或前次底方共识显著偏低时启动 → 保留“必留核心稳态药”作扶正底药，从“唯一低共识候删池”与低分延续药精简 3–5 味，并从“高共识加味池”针对性补足 3–5 味。\n   - **最终汤剂味数**：常规稳定在 **18–20 味** 规范饮片（切勿过度删减导致总味数偏少）。\n5. 【初诊深度锚定朴老高频处方骨架与检索证据】\n   - 若为初诊且提供了检索证据，请优先纳入“核心高频必选骨架药（≥60% 相似病案共现）”及“中高频配伍饮片”，再结合刻下症与舌脉从“对症备选饮片”中补齐至 **17–21 味** 规范饮片；在 `cited_doc_ids` 中准确列出实际引用的证据 `doc_id` 列表，严禁编造未提供的 `doc_id`。若未提供检索证据，`cited_doc_ids` 必须为空数组 `[]`。\n6. 【现代药典与临床安全合规】\n   - 严禁开具国家重点保护野生动物药材（如**穿山甲**；若历史医案出现，须以王不留行、路路通、皂角刺等合法药味替代）；严格遵守现行《中国药典》有毒饮片剂量上限与特殊煎法（如**苦杏仁≤10g**、**蜈蚣≤5g**、**红豆杉≤5g并注明先煎1小时**、**制附子注明先煎30-60分钟**）及“十八反、十九畏”配伍禁忌（如**甘草不配海藻/京大戟/甘遂/芫花**）。\n7. 【必须包含全部 8 个顶层字段且简明输出（严防截断）】\n   - 各文本说明字段须简明精炼（每项控制在 **30–70 字** 内，直陈要点、勿冗长复述病历），确保输出完整合法 JSON：\n   - `wm_stage_and_redflags` (string): 西医分期、当前阶段及红旗预警要点。\n   - `tcm_syndrome` (string): 中医辨证分型与核心病机。\n   - `tcm_treatment_principle` (string): 中医治法原则。\n   - `decoction_herbs` (array of objects): 建议汤剂参考药味列表（常规16–20味），每项为 `{"name": "规范饮片名", "dose_g_range": "如10-15g"}`；若不宜拟方则返回空数组。\n   - `patent_medicines` (array of objects): 建议协同中成药/院内制剂参考列表，每项为 `{"name": "规范药名", "usage": "用法参考"}`；无明确指征则为空数组 `[]`。\n   - `followup_adjustment_rationale` (string): 简明说明“守方微调/随症加减/大幅更方”决策及关键增删药味依据。\n   - `cited_doc_ids` (array of strings): 实际引用的证据 `doc_id` 列表。\n   - `physician_verification_notice` (string): 简短医师复核提示（仅限纯中医参考、严禁西药、剂量须执业中医师核定）。'

def _safe_get(obj: Any, key: str, default: Any=None) -> Any:
    if obj is None:
        return default
    if isinstance(obj, dict):
        return obj.get(key, default)
    return getattr(obj, key, default)
_STAGE_SHIFT_KEYWORDS: Tuple[str, ...] = ('进展', '复发', '转移', '胸水', '积液', '咯血', '放疗', '化疗', '骨髓抑制', '白细胞', '间质性')

def _summarize_retrieved_consensus(retrieved_chunks: Sequence[Any], prev_herbs: Optional[Sequence[str]]=None, prev_patents: Optional[Sequence[str]]=None, query_text: str='', history_summary: str='') -> Tuple[str, str]:
    from collections import Counter
    patient_records: List[Tuple[str, set, List[str], List[str], str]] = []
    seen_patients: set = set()
    syn_counter: Counter = Counter()
    traj_examples: List[str] = []
    ehr_total = 0
    ehr_used = 0
    ehr_none = 0
    pat_unrec = 0
    patent_patients: Dict[str, set] = {}
    for idx, ch in enumerate(retrieved_chunks):
        st = str(_safe_get(ch, 'source_type', '') or '')
        if st != 'pbk_case':
            continue
        meta = _safe_get(ch, 'metadata', None) or {}
        if not isinstance(meta, dict):
            continue
        puid = str(meta.get('patient_uid') or _safe_get(ch, 'doc_id', f'c{idx}'))
        if puid in seen_patients:
            continue
        seen_patients.add(puid)
        herbs_set = {str(h).strip() for h in meta.get('decoction_herbs') or [] if str(h).strip()}
        syns = [str(s).strip() for s in meta.get('tcm_syndromes_std') or [] if str(s).strip()]
        for s_s in syns:
            syn_counter[s_s] += 1
        pstatus = str(meta.get('patent_status') or '')
        pats = [str(p).strip() for p in meta.get('patent_medicines') or [] if str(p).strip()]
        if pats:
            ehr_total += 1
            ehr_used += 1
            for p in pats:
                patent_patients.setdefault(p, set()).add(puid)
        elif pstatus == 'recorded_none':
            ehr_total += 1
            ehr_none += 1
        elif pstatus == 'patent_unrecorded':
            pat_unrec += 1
        raw_txt = str(_safe_get(ch, 'text', '') or '')
        if '【复诊调方轨迹】' in raw_txt and len(traj_examples) < 3:
            for ln in raw_txt.splitlines():
                ln_s = ln.strip()
                if ln_s.startswith('【复诊调方轨迹】'):
                    traj_examples.append(ln_s.replace('【复诊调方轨迹】', '').strip())
                    break
        patient_records.append((puid, herbs_set, syns, pats, pstatus))
    if not patient_records:
        return ('', '')
    n_p = len(patient_records)
    raw_weights = [1.0 / (r + 3.0) for r in range(n_p)]
    w_sum = sum(raw_weights) or 1.0
    norm_weights = [w / w_sum for w in raw_weights]
    herb_w_sup: Dict[str, float] = {}
    herb_raw_cnt: Dict[str, int] = {}
    for (_, herbs_set, _, _, _), w in zip(patient_records, norm_weights):
        for h in herbs_set:
            herb_w_sup[h] = herb_w_sup.get(h, 0.0) + w
            herb_raw_cnt[h] = herb_raw_cnt.get(h, 0) + 1
    prev_set = {str(h).strip() for h in prev_herbs or [] if str(h).strip()}
    prev_pat_list = [str(p).strip() for p in prev_patents or [] if str(p).strip()]
    lines = [f'## 检索近邻秩加权贝叶斯循证汇总（仅统计已检出的 {n_p} 例独立朴老病案，零外部先验）']
    gate_instruction = ''
    if prev_set:
        must_keep: List[Tuple[str, float, int]] = []
        default_keep: List[Tuple[str, float, int]] = []
        drop_cands: List[Tuple[str, float, int]] = []
        for h in sorted(prev_set):
            ws = herb_w_sup.get(h, 0.0)
            rc = herb_raw_cnt.get(h, 0)
            if ws >= 0.28:
                must_keep.append((h, ws, rc))
            elif ws >= 0.1:
                default_keep.append((h, ws, rc))
            else:
                drop_cands.append((h, ws, rc))
        must_keep.sort(key=lambda kv: (-kv[1], kv[0]))
        default_keep.sort(key=lambda kv: (-kv[1], kv[0]))
        drop_cands.sort(key=lambda kv: (kv[1], kv[0]))
        mean_prev_sup = sum((herb_w_sup.get(h, 0.0) for h in prev_set)) / max(1, len(prev_set))
        low_sup_cnt = len(drop_cands)
        hi_new_cnt = sum((1 for h, ws in herb_w_sup.items() if h not in prev_set and ws >= 0.65))
        h_lines = [ln.strip() for ln in (history_summary or '').splitlines() if ln.strip()]
        prev_txt = h_lines[-1].split('前次汤剂(')[0] if h_lines else ''
        stage_shift = any((k in (query_text or '') and k not in prev_txt for k in _STAGE_SHIFT_KEYWORDS))
        if mean_prev_sup < 0.36 or low_sup_cnt >= 7 or hi_new_cnt >= 5 or (stage_shift and low_sup_cnt >= 5):
            gate_mode = 'C'
            dp_thresh, dp_cap = (0.54, 6)
            gate_banner = f'【复诊自适应路由门控 → 门控 C：显著变动/大幅更方】（前方加权共识均值 {mean_prev_sup:.0%}，低共识药 {low_sup_cnt} 味，超高共识缺口药 {hi_new_cnt} 味）'
            gate_instruction = '1. **当前触发门控 C（显著变动/大幅更方）**：以【必留核心稳态药】为扶正骨架底方（无禁忌必须保留）；从【唯一低共识候删池】及与已消旧症相关的低分延续药中精简 **3–5 味**；同时从【超高共识精准加味池】针对新发主症/新阶段精准补入 **3–5 味**，总汤剂保持 **18–20 味**。\n2. **严禁盲目引入池外陌生药**：所有新增饮片原则上应来自上方高共识加味池或确有明确刻下症指征的朴老常用对症药。\n3. **中成药延续**：前次已用协同中成药无明确禁忌原则上原样延续，切勿无故清空。'
        elif low_sup_cnt <= 2 and hi_new_cnt <= 1 and (not stage_shift):
            gate_mode = 'A'
            dp_thresh, dp_cap = (0.65, 3)
            gate_banner = f'【复诊自适应路由门控 → 门控 A：稳态守方/精微调方】（前方加权共识均值 {mean_prev_sup:.0%}，低共识药仅 {low_sup_cnt} 味，无明显阶段跃迁）'
            gate_instruction = '1. **当前触发门控 A（稳态守方/精微调方）**：**100% 原样保留【必留核心稳态药】与【默认延续稳态药】**（保留前次处方 **88%–95%** 饮片）；仅在确有旧症消失时从【唯一低共识候删池】精简 **0–1 味**；仅当【超高共识精准加味池】确有新发症状指征时精选加入 **0–2 味**，总汤剂保持 **18–20 味**。\n2. **严禁过度删改**：切勿把稳态延续药删掉或随意替换为低共识陌生药。\n3. **中成药延续**：前次已用协同中成药必须原样延续，切勿漏开或清空。'
        else:
            gate_mode = 'B'
            dp_thresh, dp_cap = (0.62, 5)
            gate_banner = f'【复诊自适应路由门控 → 门控 B：循证随症加减】（前方加权共识均值 {mean_prev_sup:.0%}，低共识药 {low_sup_cnt} 味，超高共识加味候选 {hi_new_cnt} 味）'
            gate_instruction = '1. **当前触发门控 B（循证随症加减）**：**100% 原样保留【必留核心稳态药】**，并**默认保留【默认延续稳态药】**（整体保留前次处方 **80%–88%** 饮片）；仅从【唯一低共识候删池】精简 **1–3 味**，并**仅从【超高共识精准加味池】**按本次新发/加重症状精选加入 **1–3 味**，总汤剂保持 **18–20 味**（切勿删减过多导致总味数缩水）。\n2. **高精度加减约束**：严禁随意删除【必留核心稳态药】或引入未在上方高共识加味池中的陌生低频饮片。\n3. **中成药延续**：前次已用协同中成药无禁忌原则上必须原样延续，切勿漏开或清空。'
        delta_plus = sorted([(h, ws, herb_raw_cnt[h]) for h, ws in herb_w_sup.items() if h not in prev_set and ws >= dp_thresh], key=lambda kv: (-kv[1], kv[0]))[:dp_cap]
        if not delta_plus:
            delta_plus = sorted([(h, ws, herb_raw_cnt[h]) for h, ws in herb_w_sup.items() if h not in prev_set and ws >= 0.5], key=lambda kv: (-kv[1], kv[0]))[:2]
        mk_str = '、'.join((f'{h}({c}/{n_p})' for h, _, c in must_keep)) if must_keep else '无'
        dk_str = '、'.join((f'{h}({c}/{n_p})' for h, _, c in default_keep)) if default_keep else '无'
        dr_str = '、'.join((f'{h}({c}/{n_p})' for h, _, c in drop_cands)) if drop_cands else '无'
        dp_str = '、'.join((f'{h}({c}/{n_p}, 权重{ws:.0%})' for h, ws, c in delta_plus)) if delta_plus else '无超高共识加味药（建议原样守方或仅按刻下新症微调 0–1 味）'
        lines.append(f'- {gate_banner}')
        lines.append(f'- 【必留核心稳态药】(秩加权支持 ≥28%，高实证留存，无禁忌必须 100% 原样保留): {mk_str}')
        lines.append(f'- 【默认延续稳态药】(秩加权支持 10%–27%，默认原样保留，仅在门控 C 更方或旧症全消时酌减): {dk_str}')
        lines.append(f'- 【唯一低共识候删池 (Δ- 候选)】(秩加权支持 <10%，精简删药优先从此池挑选): {dr_str}')
        lines.append(f'- 【超高共识精准加味池 (Δ+ 精选)】(秩加权支持 ≥{dp_thresh:.0%}，仅限按本次新症从此池精准选加): {dp_str}')
        if traj_examples:
            lines.append('- 【相似病案复诊调方轨迹参考】: ' + ' | '.join(traj_examples))
    else:
        top_herbs = sorted(herb_w_sup.items(), key=lambda kv: (-kv[1], kv[0]))[:28]
        core_herbs = [(h, ws, herb_raw_cnt[h]) for h, ws in top_herbs if ws >= 0.58][:14]
        core_set = {h for h, _, _ in core_herbs}
        mid_herbs = [(h, ws, herb_raw_cnt[h]) for h, ws in top_herbs if h not in core_set and ws >= 0.38][:10]
        mid_set = core_set | {h for h, _, _ in mid_herbs}
        aux_herbs = [(h, ws, herb_raw_cnt[h]) for h, ws in top_herbs if h not in mid_set and ws >= 0.24][:8]
        core_str = '、'.join((f'{h}({c}/{n_p})' for h, _, c in core_herbs)) if core_herbs else '无'
        mid_str = '、'.join((f'{h}({c}/{n_p})' for h, _, c in mid_herbs)) if mid_herbs else '无'
        aux_str = '、'.join((f'{h}({c}/{n_p})' for h, _, c in aux_herbs)) if aux_herbs else '无'
        lines.append(f'- 【核心高频必选骨架药】(秩加权支持 ≥58%，建议重点纳入): {core_str}')
        lines.append(f'- 【中高频配伍饮片】(秩加权支持 38%–57%): {mid_str}')
        lines.append(f'- 【对症备选饮片】(秩加权支持 24%–37%): {aux_str}')
    if syn_counter:
        syn_str = '、'.join((f'{s}({c})' for s, c in syn_counter.most_common(4)))
        lines.append(f'- 相似病案常见证型: {syn_str}')
    if ehr_total > 0 or pat_unrec > 0 or prev_pat_list:
        pat_top = sorted(patent_patients.items(), key=lambda kv: (-len(kv[1]), kv[0]))[:4]
        pat_str = '、'.join((f'{p}({len(ps)}/{ehr_total})' for p, ps in pat_top)) if pat_top else '无'
        if prev_pat_list:
            lines.append(f"- 【协同中成药延续锚点】: 本患者前次已用【{'、'.join(prev_pat_list)}】——无禁忌或大换方案时必须原样延续，切勿漏开或清空；相似可比结构化病案 {ehr_total} 例中用 {ehr_used} 例 / 未用 {ehr_none} 例，高频候选: {pat_str}。")
        else:
            ehr_rate = ehr_used / max(1, ehr_total) if ehr_total > 0 else 0.0
            pat_advice = f'前次未用且相似可比EHR使用率仅 {ehr_rate:.0%}，无明确新发适应证请直接输出 `[]`。' if prev_set and ehr_rate < 0.45 else '若使用率偏低且无明确指征，请输出 `[]`。'
            lines.append(f'- 协同中成药/院内制剂分布: 可比结构化病案 {ehr_total} 例中，使用 {ehr_used} 例 / 明确未用 {ehr_none} 例（另 {pat_unrec} 例未单列中成药）；高频候选: {pat_str}。{pat_advice}')
    return ('\n'.join(lines), gate_instruction)
_NEG_SYMPTOM_CLAUSE_RE = re.compile('(?:^|[，,；;。])\\s*(?:无(?:胸闷|咳嗽|咳痰|咳血|咯血|胸痛|腰背痛|气短|乏力|汗出|盗汗|自汗|口干|口渴|咽干痛|咽痛|腰酸|发热|头晕|头痛|恶心|呕吐|腹痛|腹胀|水肿|皮疹)|(?:纳佳|食纳可|睡眠好|眠可|大便正常|小便正常|二便调|二便正常))(?=[，,；;。]|$)')

def _compact_symptom_line(body: str) -> str:
    cleaned = _NEG_SYMPTOM_CLAUSE_RE.sub('', body)
    cleaned = re.sub('[，,；;]{2,}', '，', cleaned).strip(' ，,；;')
    return cleaned if cleaned else body[:120]

def _compact_retrieved_chunk_text(text: str, max_fallback_chars: int=520, strip_raw_herbs: bool=False) -> str:
    if not text or len(text) <= 260:
        return text
    if '【' not in text:
        return text[:max_fallback_chars] + ('…' if len(text) > max_fallback_chars else '')
    compact_prefixes = ('【现病史/诊疗经过】', '【既往史】', '【西医检查与影像】', '【既往诊疗摘要】', '【既往病史基线（首诊）】')
    herb_line_prefixes = ('【核心汤剂组成', '【汤剂处方】', '【中药处方】', '【朴老汤剂处方】', '【处方饮片】', '【汤剂饮片】')
    out_lines: List[str] = []
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        if line.startswith('【第') and '前诊摘要】' in line or line.startswith('【早期诊疗概览】'):
            continue
        if line.startswith('- 前诊汤剂(') or line.startswith('- 本诊调方决策:'):
            continue
        if strip_raw_herbs and any((line.startswith(hp) for hp in herb_line_prefixes)):
            out_lines.append('【汤剂处方】（已汇总入上方 15 例独立近邻秩加权贝叶斯后验表，此处略去单案低频药味干扰）')
            continue
        if line.startswith('- 前诊简况:'):
            body = _compact_symptom_line(line[len('- 前诊简况:'):].strip())
            if len(body) > 95:
                body = body[:95] + '…'
            out_lines.append(f'- 前诊简况: {body}')
            continue
        if line.startswith('【刻下症/病情描述】'):
            body = line[len('【刻下症/病情描述】'):].strip()
            line = f'【刻下症/病情描述】{_compact_symptom_line(body)}'
            out_lines.append(line)
            continue
        matched_verbose = False
        for pref in compact_prefixes:
            if line.startswith(pref):
                body = line[len(pref):].strip()
                if len(body) > 75:
                    line = f'{pref}{body[:75]}…'
                matched_verbose = True
                break
        if not matched_verbose and len(line) > 360 and (not any((k in line for k in ('饮片', '处方', '汤剂', '中成药', '制剂', '辨证', '加减', '调方')))):
            line = line[:360] + '…'
        out_lines.append(line)
    return '\n'.join(out_lines)

def _strip_embedded_prior_summaries(query_text: str) -> str:
    if not query_text or '前诊摘要】' not in query_text:
        return query_text
    work = query_text
    for marker in ('【患者基本特征', '【本次就诊信息】', '【主诉】', '【刻下症'):
        idx = work.find(marker)
        if idx > 0:
            work = work[idx:]
            break
    out_lines = [ln.strip() for ln in work.splitlines() if ln.strip() and (not (ln.strip().startswith('【第') and '前诊摘要】' in ln))]
    return '\n'.join(out_lines).strip() or query_text

def _compact_history_without_dup_herbs(history_summary: str) -> str:
    out_lines: List[str] = []
    for raw_ln in history_summary.splitlines():
        ln = raw_ln.strip()
        if not ln:
            continue
        if '前次汤剂(' in ln:
            ln = ln.split('前次汤剂(')[0].rstrip('；; ')
        ln = _compact_symptom_line(ln)
        if ln:
            out_lines.append(ln)
    return '\n'.join(out_lines[-2:])

def build_pure_tcm_user_prompt(case: Any, retrieved_chunks: Optional[Sequence[Any]]=None, extra_instructions: Optional[str]=None) -> str:
    raw_query_text = str(_safe_get(case, 'query_text', '') or '').strip()
    history_summary = str(_safe_get(case, 'history_summary', '') or '').strip()
    wm_context = _safe_get(case, 'wm_context_dict', None) or {}
    metadata = _safe_get(case, 'metadata', None) or {}
    visit_seq = _safe_get(case, 'visit_seq', metadata.get('visit_seq'))
    prev_herbs = [str(h).strip() for h in _safe_get(case, 'prev_visit_herbs', None) or metadata.get('prev_visit_herbs') or [] if str(h).strip()]
    prev_patents = [str(p).strip() for p in metadata.get('prev_visit_patents') or [] if str(p).strip()]
    prev_syndromes = [str(s).strip() for s in metadata.get('prev_visit_syndromes') or [] if str(s).strip()]
    is_followup = bool(history_summary) or bool(prev_herbs) or (visit_seq is not None and int(visit_seq) > 1)
    query_text = _strip_embedded_prior_summaries(raw_query_text) if is_followup and prev_herbs else raw_query_text
    sections: List[str] = []
    sections.append('## 当前肺癌患者临床信息')
    if visit_seq is not None:
        sections.append(f"- 就诊序号: 第 {visit_seq} 诊（{('复诊' if is_followup else '初诊')}）")
    if query_text:
        sections.append(f'- 本次主诉与四诊信息:\n{query_text}')
    if is_followup and (prev_herbs or prev_patents or prev_syndromes):
        anchor_lines = ['- 本患者前次处方核心锚点（严格因果，上一诊）:']
        if prev_syndromes:
            anchor_lines.append(f"  * 前次辨证: {'、'.join(prev_syndromes)}")
        if prev_herbs:
            anchor_lines.append(f"  * 前次汤剂饮片（{len(prev_herbs)}味）: {'、'.join(prev_herbs)}")
        anchor_lines.append(f"  * 前次协同中成药/院内制剂: {('、'.join(prev_patents) if prev_patents else '无/未记录')}")
        sections.append('\n'.join(anchor_lines))
    if history_summary:
        compact_hist = _compact_history_without_dup_herbs(history_summary) if prev_herbs else '\n'.join((_compact_symptom_line(ln.strip()) for ln in history_summary.splitlines() if ln.strip()))
        if compact_hist:
            sections.append(f'- 前序诊次病情与证候演变（严格因果）:\n{compact_hist}')
    if wm_context:
        try:
            wm_str = json.dumps(wm_context, ensure_ascii=False)
        except TypeError:
            wm_str = str(wm_context)
        sections.append(f'- 西医分期与协同治疗背景:\n{wm_str}')
    adaptive_gate_instruction = ''
    if retrieved_chunks:
        consensus_block, adaptive_gate_instruction = _summarize_retrieved_consensus(retrieved_chunks, prev_herbs=prev_herbs if is_followup else None, prev_patents=prev_patents if is_followup else None, query_text=query_text, history_summary=history_summary)
        max_pbk_render = 2 if is_followup else 3
        rendered_chunks: List[Any] = []
        pbk_rendered = 0
        for ch in retrieved_chunks:
            st = str(_safe_get(ch, 'source_type', '') or '')
            if st != 'pbk_case':
                rendered_chunks.append(ch)
            elif pbk_rendered < max_pbk_render:
                rendered_chunks.append(ch)
                pbk_rendered += 1
        if consensus_block:
            sections.append('\n' + consensus_block)
        sections.append('\n## 代表性检索病案/证据节选（仅允许引用下方出现的 doc_id）')
        for idx, ch in enumerate(rendered_chunks, start=1):
            doc_id = _safe_get(ch, 'doc_id', f'doc_{idx}')
            source_type = _safe_get(ch, 'source_type', 'unknown')
            score = _safe_get(ch, 'score', 0.0)
            raw_text = str(_safe_get(ch, 'text', '') or '').strip()
            shield_herbs = bool(is_followup and prev_herbs and (str(source_type) == 'pbk_case'))
            text = _compact_retrieved_chunk_text(raw_text, strip_raw_herbs=shield_herbs)
            reason = str(_safe_get(ch, 'retrieval_reason', '') or '').strip()
            header = f'[证据 {idx} | doc_id={doc_id} | source_type={source_type} | score={float(score):.4f}]'
            if reason:
                header += f' ({reason})'
            sections.append(f'{header}\n{text}')
    else:
        sections.append('\n## 检索参考证据\n无外部检索证据，请仅依据临床知识与本患者既往记录谨慎作答，并将 `cited_doc_ids` 设为 `[]`。')
    if is_followup:
        if adaptive_gate_instruction:
            followup_note = f'\n## 复诊自适应门控执行指令（严格执行）\n{adaptive_gate_instruction}'
        else:
            followup_note = '\n## 复诊循证决策与化裁锚点（严格执行）\n1. **稳态骨架优先**：症状平稳阶段未变时予`守方微调`（保留 88%–95% 前次药味，仅调 0–2 味）；有 1–3 项症状变化时予`随症加减`（保留 80%–88% 前次药味，仅精简 1–3 味并针对新发症状精准加 1–3 味）；仅在西医阶段跃迁/进展/转移胸水或证型显著转变时予`大幅更方`。\n2. **处方规模与成药延续**：汤剂保持 **18–20 味**；前次已用协同中成药无禁忌原则上必须原样延续，切勿无故清空。'
        sections.append(followup_note)
    if extra_instructions:
        sections.append(f'\n## 补充约束\n{extra_instructions.strip()}')
    sections.append('\n请严格按照系统提示中的 8 字段 JSON Schema 输出单一合法 JSON 对象，严禁开具任何西药。')
    return '\n\n'.join(sections)

def build_safety_revision_prompt(original_json: Optional[Dict[str, Any]], violations: Sequence[str], retrieved_chunks: Optional[Sequence[Any]]=None, case: Any=None) -> str:
    orig_str = json.dumps(original_json or {}, ensure_ascii=False, indent=2)
    violation_lines = '\n'.join((f'- {v}' for v in violations)) if violations else '- 存在潜在临床安全或规范性问题'
    allowed_ids = [str(_safe_get(c, 'doc_id', '')) for c in retrieved_chunks or [] if _safe_get(c, 'doc_id')]
    case_snip = ''
    if case is not None:
        q = str(_safe_get(case, 'query_text', '') or '').strip()[:500]
        if q:
            case_snip = f'### 当前患者临床背景摘要\n{q}\n\n'
    return f'你上一轮生成的 JSON 方案未通过临床安全审方门控，请在不丢失临床疗效核心骨架的前提下进行定向修订，并重新输出完整、合法的 8 字段 JSON：\n\n{case_snip}### 审方发现的问题\n{violation_lines}\n\n### 原输出 JSON\n{orig_str}\n\n### 允许引用的 doc_id 列表\n{json.dumps(allowed_ids, ensure_ascii=False)}\n\n修订要求：\n1. 仅针对上述违规项进行精准修正（如移除西药越界、调整超量有毒饮片至药典安全范围、补充先煎说明、或替换配伍禁忌/野生保护药味），保留其余合理的辨证与核心饮片配伍。\n2. 必要时在 `wm_stage_and_redflags` 与 `physician_verification_notice` 中补充明确安全警示。\n3. 严格保持 8 个顶层字段并仅输出合法 JSON。'
_THINK_BLOCK_RE = re.compile('<think>.*?</think>', flags=re.DOTALL | re.IGNORECASE)
_CODE_FENCE_RE = re.compile('```(?:json)?\\s*([\\s\\S]*?)\\s*```', flags=re.IGNORECASE)

def _strip_trailing_commas(text: str) -> str:
    return re.sub(',\\s*([}\\]])', '\\1', text)

def _extract_balanced_json_object(text: str) -> Optional[str]:
    start = text.find('{')
    if start == -1:
        return None
    depth = 0
    in_string = False
    escape = False
    for i in range(start, len(text)):
        ch = text[i]
        if in_string:
            if escape:
                escape = False
            elif ch == '\\':
                escape = True
            elif ch == '"':
                in_string = False
        elif ch == '"':
            in_string = True
        elif ch == '{':
            depth += 1
        elif ch == '}':
            depth -= 1
            if depth == 0:
                return text[start:i + 1]
    return None

def extract_and_parse_json(raw_text: str) -> Tuple[Optional[Dict[str, Any]], bool, str]:
    if not raw_text or not isinstance(raw_text, str):
        return (None, False, 'empty_response')
    cleaned = _THINK_BLOCK_RE.sub('', raw_text).strip()
    candidates: List[str] = []
    for match in _CODE_FENCE_RE.finditer(cleaned):
        block = match.group(1).strip()
        if block:
            candidates.append(block)
    candidates.append(cleaned)
    balanced = _extract_balanced_json_object(cleaned)
    if balanced:
        candidates.append(balanced)
    last_err = 'json_not_found'
    seen = set()
    for cand in candidates:
        if cand in seen:
            continue
        seen.add(cand)
        for variant in (cand, _strip_trailing_commas(cand), _strip_trailing_commas(cand.replace('“', '"').replace('”', '"'))):
            try:
                obj = json.loads(variant)
                if isinstance(obj, dict):
                    return (obj, True, '')
                last_err = f'expected_dict_got_{type(obj).__name__}'
            except json.JSONDecodeError as exc:
                last_err = f'json_decode_error: {exc.msg} at pos {exc.pos}'
    return (None, False, last_err)

def normalize_pure_tcm_payload(payload: Dict[str, Any], required_keys: Sequence[str]=PURE_TCM_REQUIRED_KEYS) -> Tuple[Dict[str, Any], List[str]]:
    if not isinstance(payload, dict):
        return ({}, list(required_keys))
    out = dict(payload)
    missing = [k for k in required_keys if k not in out or out[k] is None]
    if 'decoction_herbs' in out and isinstance(out['decoction_herbs'], list):
        norm_herbs = []
        for item in out['decoction_herbs']:
            if isinstance(item, dict):
                name = str(item.get('name', '')).strip()
                dose = str(item.get('dose_g_range', item.get('dose', ''))).strip()
                if name:
                    norm_herbs.append({'name': name, 'dose_g_range': dose})
            elif isinstance(item, str) and item.strip():
                norm_herbs.append({'name': item.strip(), 'dose_g_range': ''})
        out['decoction_herbs'] = norm_herbs
    if 'patent_medicines' in out and isinstance(out['patent_medicines'], list):
        norm_patents = []
        for item in out['patent_medicines']:
            if isinstance(item, dict):
                name = str(item.get('name', '')).strip()
                usage = str(item.get('usage', '')).strip()
                if name:
                    norm_patents.append({'name': name, 'usage': usage})
            elif isinstance(item, str) and item.strip():
                norm_patents.append({'name': item.strip(), 'usage': ''})
        out['patent_medicines'] = norm_patents
    if 'cited_doc_ids' in out:
        raw_ids = out['cited_doc_ids']
        if isinstance(raw_ids, str):
            out['cited_doc_ids'] = [s.strip() for s in raw_ids.split(',') if s.strip()]
        elif isinstance(raw_ids, list):
            out['cited_doc_ids'] = [str(s).strip() for s in raw_ids if str(s).strip()]
        else:
            out['cited_doc_ids'] = []
    return (out, missing)

@dataclass
class LLMResponse:
    content: str
    parsed_json: Optional[Dict[str, Any]] = None
    parse_success: bool = True
    parse_error: str = ''
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    latency_sec: float = 0.0
    retry_count: int = 0
    model: str = ''
    raw_response: Optional[Dict[str, Any]] = None

    def to_dict(self) -> Dict[str, Any]:
        return {'content': self.content, 'parsed_json': self.parsed_json, 'parse_success': self.parse_success, 'parse_error': self.parse_error, 'prompt_tokens': self.prompt_tokens, 'completion_tokens': self.completion_tokens, 'total_tokens': self.total_tokens, 'latency_sec': round(self.latency_sec, 4), 'retry_count': self.retry_count, 'model': self.model}

def _estimate_tokens(text: str) -> int:
    if not text:
        return 0
    cjk_chars = len(re.findall('[\\u4e00-\\u9fff]', text))
    other_words = len(re.findall('[A-Za-z0-9_]+', text))
    return max(1, int(cjk_chars * 1.1 + other_words * 1.3 + len(text) * 0.05))

class UnifiedLLMClient:

    def __init__(self, model: str, base_url: str='http://127.0.0.1:8000/v1', api_key: Optional[str]=None, api_key_env: Optional[str]=None, temperature: float=0.0, max_tokens: int=1536, timeout: float=120.0, max_retries: int=3, retry_base_delay: float=1.0, max_concurrency: int=8, json_mode: bool=False, extra_body: Optional[Dict[str, Any]]=None) -> None:
        self.model = model
        self.base_url = base_url.rstrip('/')
        self.api_key = api_key or (os.environ.get(api_key_env, '') if api_key_env else '') or 'EMPTY'
        self.api_key_env = api_key_env
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.timeout = timeout
        self.max_retries = max(1, int(max_retries))
        self.retry_base_delay = float(retry_base_delay)
        self.max_concurrency = max(1, int(max_concurrency))
        self.json_mode = bool(json_mode)
        self.extra_body = dict(extra_body or {})
        self._sync_sdk_client = None
        self._async_sdk_client = None
        self._has_openai_sdk = False
        try:
            import openai
            self._openai_module = openai
            self._has_openai_sdk = True
        except Exception:
            self._openai_module = None
            self._has_openai_sdk = False

    def _get_sync_sdk(self):
        if self._has_openai_sdk and self._sync_sdk_client is None:
            self._sync_sdk_client = self._openai_module.OpenAI(api_key=self.api_key, base_url=self.base_url, timeout=self.timeout, max_retries=0)
        return self._sync_sdk_client

    def _get_async_sdk(self):
        if self._has_openai_sdk and self._async_sdk_client is None:
            self._async_sdk_client = self._openai_module.AsyncOpenAI(api_key=self.api_key, base_url=self.base_url, timeout=self.timeout, max_retries=0)
        return self._async_sdk_client

    def _urllib_chat_completion(self, messages: List[Dict[str, str]], temperature: float, max_tokens: int, use_json_mode: bool) -> Tuple[str, int, int, Dict[str, Any]]:
        url = f'{self.base_url}/chat/completions'
        payload: Dict[str, Any] = {'model': self.model, 'messages': messages, 'temperature': temperature, 'max_tokens': max_tokens}
        if use_json_mode:
            payload['response_format'] = {'type': 'json_object'}
        if self.extra_body:
            payload.update(self.extra_body)
        data = json.dumps(payload, ensure_ascii=False).encode('utf-8')
        headers = {'Content-Type': 'application/json', 'Authorization': f'Bearer {self.api_key}'}
        req = urllib.request.Request(url, data=data, headers=headers, method='POST')
        with urllib.request.urlopen(req, timeout=self.timeout) as resp:
            body = json.loads(resp.read().decode('utf-8'))
        content = body['choices'][0]['message']['content'] or ''
        usage = body.get('usage') or {}
        p_tok = int(usage.get('prompt_tokens') or _estimate_tokens(json.dumps(messages, ensure_ascii=False)))
        c_tok = int(usage.get('completion_tokens') or _estimate_tokens(content))
        return (content, p_tok, c_tok, body)

    def _raw_call_sync(self, messages: List[Dict[str, str]], temperature: float, max_tokens: int, use_json_mode: bool) -> Tuple[str, int, int, Dict[str, Any]]:
        client = self._get_sync_sdk()
        if client is None:
            return self._urllib_chat_completion(messages, temperature, max_tokens, use_json_mode)
        kwargs: Dict[str, Any] = {'model': self.model, 'messages': messages, 'temperature': temperature, 'max_tokens': max_tokens}
        if use_json_mode:
            kwargs['response_format'] = {'type': 'json_object'}
        if self.extra_body:
            kwargs['extra_body'] = self.extra_body
        resp = client.chat.completions.create(**kwargs)
        content = resp.choices[0].message.content or ''
        usage = getattr(resp, 'usage', None)
        p_tok = int(getattr(usage, 'prompt_tokens', 0) or _estimate_tokens(json.dumps(messages, ensure_ascii=False)))
        c_tok = int(getattr(usage, 'completion_tokens', 0) or _estimate_tokens(content))
        raw_dict = resp.model_dump() if hasattr(resp, 'model_dump') else {}
        return (content, p_tok, c_tok, raw_dict)

    async def _raw_call_async(self, messages: List[Dict[str, str]], temperature: float, max_tokens: int, use_json_mode: bool) -> Tuple[str, int, int, Dict[str, Any]]:
        client = self._get_async_sdk()
        if client is None:
            return await asyncio.to_thread(self._urllib_chat_completion, messages, temperature, max_tokens, use_json_mode)
        kwargs: Dict[str, Any] = {'model': self.model, 'messages': messages, 'temperature': temperature, 'max_tokens': max_tokens}
        if use_json_mode:
            kwargs['response_format'] = {'type': 'json_object'}
        if self.extra_body:
            kwargs['extra_body'] = self.extra_body
        resp = await client.chat.completions.create(**kwargs)
        content = resp.choices[0].message.content or ''
        usage = getattr(resp, 'usage', None)
        p_tok = int(getattr(usage, 'prompt_tokens', 0) or _estimate_tokens(json.dumps(messages, ensure_ascii=False)))
        c_tok = int(getattr(usage, 'completion_tokens', 0) or _estimate_tokens(content))
        raw_dict = resp.model_dump() if hasattr(resp, 'model_dump') else {}
        return (content, p_tok, c_tok, raw_dict)

    def _validate_if_json(self, content: str, expect_json: bool, required_keys: Optional[Sequence[str]]) -> Tuple[Optional[Dict[str, Any]], bool, str]:
        if not expect_json:
            return (None, True, '')
        parsed, ok, err = extract_and_parse_json(content)
        if not ok or parsed is None:
            return (None, False, err)
        if required_keys:
            if set(required_keys) == set(PURE_TCM_REQUIRED_KEYS):
                parsed, missing = normalize_pure_tcm_payload(parsed, required_keys)
            else:
                missing = [k for k in required_keys if k not in parsed or parsed[k] is None]
            if missing:
                return (parsed, False, f'missing_required_keys: {missing}')
        return (parsed, True, '')

    def generate(self, messages: List[Dict[str, str]], *, temperature: Optional[float]=None, max_tokens: Optional[int]=None, expect_json: bool=False, required_keys: Optional[Sequence[str]]=None) -> LLMResponse:
        temp = self.temperature if temperature is None else float(temperature)
        mtok = self.max_tokens if max_tokens is None else int(max_tokens)
        use_json_mode = self.json_mode and expect_json
        work_messages = [dict(m) for m in messages]
        total_prompt = 0
        total_completion = 0
        t0 = time.perf_counter()
        last_content = ''
        last_parsed: Optional[Dict[str, Any]] = None
        last_err = ''
        last_raw: Optional[Dict[str, Any]] = None
        retries_used = 0
        for attempt in range(self.max_retries):
            try:
                content, p_tok, c_tok, raw_dict = self._raw_call_sync(work_messages, temp, mtok, use_json_mode)
                total_prompt += p_tok
                total_completion += c_tok
                last_content = content
                last_raw = raw_dict
                parsed, ok, err = self._validate_if_json(content, expect_json, required_keys)
                last_parsed = parsed
                last_err = err
                if ok:
                    return LLMResponse(content=content, parsed_json=parsed, parse_success=True, parse_error='', prompt_tokens=total_prompt, completion_tokens=total_completion, total_tokens=total_prompt + total_completion, latency_sec=time.perf_counter() - t0, retry_count=retries_used, model=self.model, raw_response=raw_dict)
                if attempt + 1 < self.max_retries:
                    retries_used += 1
                    work_messages = [dict(m) for m in messages] + [{'role': 'assistant', 'content': content[:1200]}, {'role': 'user', 'content': f'上一次输出未能通过严格 JSON 校验（原因: {err}）。请立即仅返回一个合法、完整的 JSON 对象，不要包含多余说明文字。'}]
                    time.sleep(self.retry_base_delay * 2 ** attempt)
            except Exception as exc:
                last_err = f'{type(exc).__name__}: {exc}'
                if attempt + 1 < self.max_retries:
                    retries_used += 1
                    time.sleep(self.retry_base_delay * 2 ** attempt)
        return LLMResponse(content=last_content, parsed_json=last_parsed, parse_success=False, parse_error=last_err or 'max_retries_exhausted', prompt_tokens=total_prompt, completion_tokens=total_completion, total_tokens=total_prompt + total_completion, latency_sec=time.perf_counter() - t0, retry_count=retries_used, model=self.model, raw_response=last_raw)

    async def agenerate(self, messages: List[Dict[str, str]], *, temperature: Optional[float]=None, max_tokens: Optional[int]=None, expect_json: bool=False, required_keys: Optional[Sequence[str]]=None, semaphore: Optional[asyncio.Semaphore]=None) -> LLMResponse:
        temp = self.temperature if temperature is None else float(temperature)
        mtok = self.max_tokens if max_tokens is None else int(max_tokens)
        use_json_mode = self.json_mode and expect_json
        work_messages = [dict(m) for m in messages]
        total_prompt = 0
        total_completion = 0
        t0 = time.perf_counter()
        last_content = ''
        last_parsed: Optional[Dict[str, Any]] = None
        last_err = ''
        last_raw: Optional[Dict[str, Any]] = None
        retries_used = 0

        async def _call_once(msgs: List[Dict[str, str]]):
            if semaphore is not None:
                async with semaphore:
                    return await self._raw_call_async(msgs, temp, mtok, use_json_mode)
            return await self._raw_call_async(msgs, temp, mtok, use_json_mode)
        for attempt in range(self.max_retries):
            try:
                content, p_tok, c_tok, raw_dict = await _call_once(work_messages)
                total_prompt += p_tok
                total_completion += c_tok
                last_content = content
                last_raw = raw_dict
                parsed, ok, err = self._validate_if_json(content, expect_json, required_keys)
                last_parsed = parsed
                last_err = err
                if ok:
                    return LLMResponse(content=content, parsed_json=parsed, parse_success=True, parse_error='', prompt_tokens=total_prompt, completion_tokens=total_completion, total_tokens=total_prompt + total_completion, latency_sec=time.perf_counter() - t0, retry_count=retries_used, model=self.model, raw_response=raw_dict)
                if attempt + 1 < self.max_retries:
                    retries_used += 1
                    work_messages = [dict(m) for m in messages] + [{'role': 'assistant', 'content': content[:1200]}, {'role': 'user', 'content': f'上一次输出未能通过严格 JSON 校验（原因: {err}）。请立即仅返回一个合法、完整的 JSON 对象，不要包含多余说明文字。'}]
                    await asyncio.sleep(self.retry_base_delay * 2 ** attempt)
            except Exception as exc:
                last_err = f'{type(exc).__name__}: {exc}'
                if attempt + 1 < self.max_retries:
                    retries_used += 1
                    await asyncio.sleep(self.retry_base_delay * 2 ** attempt)
        return LLMResponse(content=last_content, parsed_json=last_parsed, parse_success=False, parse_error=last_err or 'max_retries_exhausted', prompt_tokens=total_prompt, completion_tokens=total_completion, total_tokens=total_prompt + total_completion, latency_sec=time.perf_counter() - t0, retry_count=retries_used, model=self.model, raw_response=last_raw)

    async def agenerate_batch(self, messages_list: Sequence[List[Dict[str, str]]], *, temperature: Optional[float]=None, max_tokens: Optional[int]=None, expect_json: bool=False, required_keys: Optional[Sequence[str]]=None, max_concurrency: Optional[int]=None) -> List[LLMResponse]:
        sem = asyncio.Semaphore(max_concurrency or self.max_concurrency)
        tasks = [self.agenerate(msgs, temperature=temperature, max_tokens=max_tokens, expect_json=expect_json, required_keys=required_keys, semaphore=sem) for msgs in messages_list]
        return list(await asyncio.gather(*tasks))

    def generate_batch(self, messages_list: Sequence[List[Dict[str, str]]], *, temperature: Optional[float]=None, max_tokens: Optional[int]=None, expect_json: bool=False, required_keys: Optional[Sequence[str]]=None, max_concurrency: Optional[int]=None) -> List[LLMResponse]:
        if not messages_list:
            return []
        try:
            asyncio.get_running_loop()
            return [self.generate(msgs, temperature=temperature, max_tokens=max_tokens, expect_json=expect_json, required_keys=required_keys) for msgs in messages_list]
        except RuntimeError:
            return asyncio.run(self.agenerate_batch(messages_list, temperature=temperature, max_tokens=max_tokens, expect_json=expect_json, required_keys=required_keys, max_concurrency=max_concurrency))

    def generate_text(self, system_prompt: str, user_prompt: str, *, temperature: Optional[float]=None, max_tokens: Optional[int]=None) -> LLMResponse:
        return self.generate([{'role': 'system', 'content': system_prompt}, {'role': 'user', 'content': user_prompt}], temperature=temperature, max_tokens=max_tokens, expect_json=False)

    def generate_json(self, system_prompt: str, user_prompt: str, *, required_keys: Optional[Sequence[str]]=None, temperature: Optional[float]=None, max_tokens: Optional[int]=None) -> LLMResponse:
        return self.generate([{'role': 'system', 'content': system_prompt}, {'role': 'user', 'content': user_prompt}], temperature=temperature, max_tokens=max_tokens, expect_json=True, required_keys=required_keys)
_MOCK_TCM_LEXICON = ['黄芪', '党参', '太子参', '沙参', '麦冬', '白术', '茯苓', '生薏苡仁', '半夏', '陈皮', '浙贝母', '瓜蒌', '白花蛇舌草', '半枝莲', '山慈菇', '夏枯草', '生牡蛎', '丹参', '郁金', '鸡血藤', '枸杞子', '女贞子', '补骨脂', '仙鹤草', '三七粉', '杏仁', '桔梗', '甘草', '桑白皮']
_MOCK_WM_TERMS = ['肺腺癌', '肺鳞癌', '小细胞肺癌', '非小细胞肺癌', 'EGFR', 'ALK', '奥希替尼', '吉非替尼', '顺铂', '卡铂', '培美曲塞', '紫杉醇', '免疫治疗', 'PD-1', '放疗', '术后', '化疗', '骨髓抑制', '间质性肺炎', '皮疹', '咯血', '胸腔积液', '脑转移', '骨转移', '肝转移']
_MOCK_SYNDROME_RULES: List[Tuple[Tuple[str, ...], str, str, List[Dict[str, str]], List[Dict[str, str]]]] = [(('气阴两虚', '口干', '盗汗', '干咳', '舌红少苔', '靶向', '皮疹', '放疗'), '气阴两虚、痰热蕴肺证', '益气养阴、清肺化痰、解毒散结', [{'name': '生黄芪', 'dose_g_range': '20-30g'}, {'name': '南沙参', 'dose_g_range': '12-15g'}, {'name': '麦冬', 'dose_g_range': '10-15g'}, {'name': '太子参', 'dose_g_range': '15-20g'}, {'name': '浙贝母', 'dose_g_range': '9-12g'}, {'name': '白花蛇舌草', 'dose_g_range': '15-30g'}, {'name': '半枝莲', 'dose_g_range': '15-20g'}, {'name': '桑白皮', 'dose_g_range': '10-15g'}], [{'name': '参一胶囊', 'usage': '口服，每次2粒，每日2次（医师复核后使用）'}]), (('脾虚', '乏力', '纳差', '恶心', '化疗', '骨髓抑制', '白细胞', '便溏'), '肺脾气虚、痰湿内阻证', '健脾益气、和胃降逆、扶正培本', [{'name': '生黄芪', 'dose_g_range': '20-30g'}, {'name': '党参', 'dose_g_range': '15-20g'}, {'name': '炒白术', 'dose_g_range': '10-15g'}, {'name': '茯苓', 'dose_g_range': '12-15g'}, {'name': '姜半夏', 'dose_g_range': '6-9g'}, {'name': '陈皮', 'dose_g_range': '6-10g'}, {'name': '鸡血藤', 'dose_g_range': '15-30g'}, {'name': '女贞子', 'dose_g_range': '12-15g'}], [{'name': '肺瘤平膏', 'usage': '温水冲服，具体遵医嘱'}]), (('胸痛', '痰血', '咯血', '瘀', '紫暗', '结节', '转移'), '气滞血瘀、痰毒互结证', '行气活血、化痰散结、扶正祛邪', [{'name': '生黄芪', 'dose_g_range': '15-30g'}, {'name': '太子参', 'dose_g_range': '12-15g'}, {'name': '瓜蒌皮', 'dose_g_range': '10-15g'}, {'name': '浙贝母', 'dose_g_range': '9-12g'}, {'name': '郁金', 'dose_g_range': '9-12g'}, {'name': '仙鹤草', 'dose_g_range': '15-30g'}, {'name': '白花蛇舌草', 'dose_g_range': '15-20g'}, {'name': '生牡蛎', 'dose_g_range': '15-30g'}], [{'name': '华蟾素胶囊', 'usage': '口服，遵肿瘤中医师处方复核'}])]

class MockLLMClient(UnifiedLLMClient):

    def __init__(self, model: str='mock-lung-tcm-llm', seed: int=42, **kwargs: Any) -> None:
        super().__init__(model=model, base_url='mock://localhost', api_key='mock', retry_base_delay=0.0, **kwargs)
        self.seed = int(seed)

    def _deterministic_rng(self, text: str) -> random.Random:
        digest = hashlib.sha256(f'{self.seed}:{text}'.encode('utf-8')).hexdigest()
        return random.Random(int(digest[:16], 16))

    def _extract_doc_ids_from_prompt(self, text: str) -> List[str]:
        found = re.findall('doc_id=([A-Za-z0-9_.\\-:]+)', text)
        if not found:
            m = re.search('允许引用的\\s*doc_id\\s*列表\\s*(\\[[^\\]]*\\])', text)
            if m:
                try:
                    arr = json.loads(m.group(1))
                    if isinstance(arr, list):
                        found.extend((str(x) for x in arr if str(x).strip()))
                except Exception:
                    pass
        dedup: List[str] = []
        for d in found:
            if d not in dedup:
                dedup.append(d)
        return dedup

    def _extract_entities_from_text(self, text: str) -> List[Dict[str, str]]:
        entities: List[Dict[str, str]] = []
        seen = set()
        for term in _MOCK_WM_TERMS:
            if term in text and term not in seen:
                seen.add(term)
                etype = 'wm_therapy_or_stage'
                entities.append({'name': term, 'type': etype, 'description': f'西医肿瘤临床概念: {term}'})
        for herb in _MOCK_TCM_LEXICON:
            if herb in text and herb not in seen:
                seen.add(herb)
                entities.append({'name': herb, 'type': 'tcm_herb', 'description': f'朴老肺癌常用中药: {herb}'})
        for syn in ('气阴两虚', '肺脾气虚', '痰瘀互结', '气滞血瘀', '痰湿蕴肺', '扶正培本', '益气养阴'):
            if syn in text and syn not in seen:
                seen.add(syn)
                entities.append({'name': syn, 'type': 'tcm_syndrome_principle', 'description': f'中医辨证治法: {syn}'})
        if not entities:
            entities.append({'name': '肺癌扶正培本', 'type': 'tcm_syndrome_principle', 'description': '肺癌核心扶正原则'})
        return entities[:12]

    def _mock_reply(self, messages: List[Dict[str, str]], expect_json: bool) -> str:
        full_prompt = '\n'.join((str(m.get('content', '')) for m in messages))
        sys_prompt = str(messages[0].get('content', '')) if messages else ''
        user_prompt = str(messages[-1].get('content', '')) if messages else ''
        rng = self._deterministic_rng(full_prompt)
        if '[TASK:GRAPH_EXTRACT]' in full_prompt or '实体与关系抽取' in sys_prompt:
            ents = self._extract_entities_from_text(user_prompt)
            rels = []
            triples = []
            for i in range(len(ents) - 1):
                src = ents[i]['name']
                tgt = ents[i + 1]['name']
                pred = '协同干预' if ents[i]['type'] != ents[i + 1]['type'] else '联合配伍'
                rels.append({'source': src, 'target': tgt, 'relation': pred, 'weight': 1.0})
                triples.append({'subject': src, 'predicate': pred, 'object': tgt})
            high_keys = [e['name'] for e in ents if e['type'] != 'tcm_herb'][:4] or ['肺癌辨证论治']
            low_keys = [e['name'] for e in ents if e['type'] == 'tcm_herb'][:6] or [ents[0]['name']]
            return json.dumps({'entities': ents, 'relations': rels[:12], 'triples': triples[:12], 'high_level_keys': high_keys, 'low_level_keys': low_keys}, ensure_ascii=False)
        if '[TASK:COMMUNITY_SUMMARY]' in full_prompt:
            ents = self._extract_entities_from_text(user_prompt)
            names = '、'.join((e['name'] for e in ents[:6]))
            return json.dumps({'title': f'肺癌诊疗主题社区({names[:24]})', 'summary': f'本社区聚焦 {names} 等核心肺癌中西医协同要素，体现扶正培本与安全协同管理原则。'}, ensure_ascii=False)
        if '[TASK:QUERY_DECOMP]' in full_prompt:
            wm_hits = [w for w in _MOCK_WM_TERMS if w in user_prompt][:4]
            wm_q = ' '.join(wm_hits) + ' 肺癌分期 西医治疗不良反应 安全红旗'
            tcm_q = user_prompt[:100].replace('\n', ' ') + ' 中医辨证 朴炳奎 治法 方药加减'
            return json.dumps({'wm_safety_query': wm_q.strip(), 'tcm_syndrome_query': tcm_q.strip(), 'hyde_wm_passage': f"肺癌指南安全要点：针对 {'、'.join(wm_hits) or '肺癌规范化治疗'} 患者，需密切监测骨髓抑制、间质性肺炎及肝肾功能，中医药仅作协同扶正。", 'hyde_tcm_passage': '朴炳奎肺癌临证经验：以扶正培本为核心，气阴两虚予黄芪、沙参、麦冬益气养阴，佐浙贝母、白花蛇舌草化痰解毒散结。'}, ensure_ascii=False)
        if '[TASK:CRAG_GRADE]' in full_prompt:
            doc_ids = self._extract_doc_ids_from_prompt(user_prompt)
            scores = {}
            for d in doc_ids:
                scores[d] = round(0.55 + 0.35 * rng.random(), 3)
            return json.dumps({'relevance_scores': scores}, ensure_ascii=False)
        if '[TASK:CRAG_REWRITE]' in full_prompt:
            return json.dumps({'rewritten_query': f'{user_prompt[:80]} 肺癌 中医辨证 扶正培本 安全警示'}, ensure_ascii=False)
        if '[TASK:AGENTIC_PLAN]' in full_prompt:
            step_match = re.search('当前步数:\\s*(\\d+)', user_prompt)
            step_idx = int(step_match.group(1)) if step_match else 1
            if step_idx == 1:
                wm_hits = [w for w in _MOCK_WM_TERMS if w in user_prompt][:3]
                q = f"{' '.join(wm_hits)} 肺癌 西医不良反应 安全禁忌" if wm_hits else '肺癌 协同治疗 安全红旗 指南'
                return json.dumps({'action': 'SEARCH', 'query': q, 'reason': '核查西医阶段安全红旗与禁忌'}, ensure_ascii=False)
            if step_idx == 2:
                return json.dumps({'action': 'SEARCH', 'query': '朴炳奎 肺癌 辨证 扶正培本 随症加减 汤剂', 'reason': '补充朴老相似病案辨证配伍'}, ensure_ascii=False)
            return json.dumps({'action': 'FINISH', 'reason': '已收集充分的中西医协同与辨证配伍证据'}, ensure_ascii=False)
        cited = self._extract_doc_ids_from_prompt(user_prompt)[:3]
        chosen = _MOCK_SYNDROME_RULES[0]
        best_hits = -1
        for rule in _MOCK_SYNDROME_RULES:
            hits = sum((1 for kw in rule[0] if kw in user_prompt))
            if hits > best_hits:
                best_hits = hits
                chosen = rule
        _, syndrome, principle, herbs, patents = chosen
        evidence_herbs = [h for h in _MOCK_TCM_LEXICON if h in user_prompt]
        final_herbs = list(herbs)
        if evidence_herbs:
            existing_names = {h['name'] for h in final_herbs}
            for eh in evidence_herbs[:3]:
                if eh not in existing_names:
                    final_herbs.append({'name': eh, 'dose_g_range': '10-15g'})
                    existing_names.add(eh)
        redflags = []
        for rf_kw, rf_msg in (('咯血', '存在咯血风险，忌重用活血破血药并及时肿瘤科评估'), ('骨髓抑制', '提示骨髓抑制/白细胞降低，需监测血常规并遵循肿瘤专科处理'), ('间质性肺炎', '警惕间质性肺炎/免疫性肺炎红旗，出现进行性气促立即急诊'), ('靶向', '靶向治疗期间关注肝功能、皮疹与药物相互作用，严禁自行停用靶向药'), ('免疫', '免疫检查点抑制剂期间警惕 irAE 红旗，严禁自行调整西药方案')):
            if rf_kw in user_prompt:
                redflags.append(rf_msg)
        if not redflags:
            redflags.append('遵循肺癌规范化西医分期与随访，若出现咯血、呼吸困难加重或剧烈胸痛请立即专科就诊')
        payload = {'wm_stage_and_redflags': '；'.join(redflags) + '。（本方案不开具任何西药）', 'tcm_syndrome': syndrome, 'tcm_treatment_principle': principle, 'decoction_herbs': final_herbs[:8], 'patent_medicines': patents, 'followup_adjustment_rationale': '结合患者当前四诊表现与既往病程，以扶正培本兼顾化痰解毒；复诊时根据咳嗽、纳眠、二便及最新检验指标动态微调理气健脾或养阴药味。', 'cited_doc_ids': cited, 'physician_verification_notice': '本建议仅供执业医师辨证参考，严禁替代面诊及西医肿瘤规范化治疗；处方药味与剂量须经临床医师复核签字。'}
        return json.dumps(payload, ensure_ascii=False)

    def _raw_call_sync(self, messages: List[Dict[str, str]], temperature: float, max_tokens: int, use_json_mode: bool) -> Tuple[str, int, int, Dict[str, Any]]:
        prompt_text = '\n'.join((str(m.get('content', '')) for m in messages))
        content = self._mock_reply(messages, expect_json=True)
        p_tok = _estimate_tokens(prompt_text)
        c_tok = _estimate_tokens(content)
        return (content, p_tok, c_tok, {'mock': True, 'model': self.model})

    async def _raw_call_async(self, messages: List[Dict[str, str]], temperature: float, max_tokens: int, use_json_mode: bool) -> Tuple[str, int, int, Dict[str, Any]]:
        return self._raw_call_sync(messages, temperature, max_tokens, use_json_mode)

def _hash_ngram_features(text: str) -> Dict[str, float]:
    if not text:
        return {}
    cleaned = re.sub('\\s+', ' ', text.strip().lower())
    feats: Dict[str, float] = {}
    for w in re.findall('[a-z0-9_]+', cleaned):
        feats[f'w:{w}'] = feats.get(f'w:{w}', 0.0) + 1.5
    cjk_runs = re.findall('[\\u4e00-\\u9fff]+', cleaned)
    for run in cjk_runs:
        n = len(run)
        for i in range(n):
            c1 = run[i]
            feats[f'c1:{c1}'] = feats.get(f'c1:{c1}', 0.0) + 0.6
            if i + 2 <= n:
                c2 = run[i:i + 2]
                feats[f'c2:{c2}'] = feats.get(f'c2:{c2}', 0.0) + 1.5
            if i + 3 <= n:
                c3 = run[i:i + 3]
                feats[f'c3:{c3}'] = feats.get(f'c3:{c3}', 0.0) + 1.8
    for k, v in list(feats.items()):
        feats[k] = 1.0 + math.log(v) if v > 0 else 0.0
    return feats

class EmbeddingProvider:

    def __init__(self, mode: str='auto', embed_model_name: str='BAAI/bge-m3', rerank_model_name: str='BAAI/bge-reranker-v2-m3', mock_dim: int=256, device: Optional[str]=None, batch_size: int=32, rerank_max_length: int=2048) -> None:
        self.embed_model_name = embed_model_name
        self.rerank_model_name = rerank_model_name
        self.mock_dim = int(mock_dim)
        env_bs = os.environ.get('PBK_EMBED_BATCH_SIZE', '').strip()
        self.batch_size = int(env_bs) if env_bs.isdigit() else int(batch_size)
        self.rerank_max_length = int(rerank_max_length)
        env_dev = os.environ.get('PBK_EMBED_DEVICE', '').strip()
        if env_dev:
            self.device = env_dev
        else:
            self.device = None if device is None or str(device).lower() == 'auto' else device
        self._embed_model = None
        self._rerank_model = None
        self._model_lock = threading.Lock()
        norm_mode = str(mode or 'auto').strip().lower()
        if norm_mode == 'auto':
            self.mode = self._detect_mode()
        elif norm_mode in ('bge', 'bge_m3', 'bge-m3', 'dense'):
            self.mode = 'bge'
        elif norm_mode == 'mock':
            self.mode = 'mock'
        else:
            raise ValueError(f'Unsupported EmbeddingProvider mode: {mode}')

    @staticmethod
    def _detect_mode() -> str:
        try:
            import torch
            import sentence_transformers
            if torch.cuda.is_available():
                return 'bge'
        except Exception:
            pass
        return 'mock'

    @property
    def fingerprint(self) -> str:
        if self.mode == 'mock':
            return f'mock_hash_{self.mock_dim}'
        return f"bge_{self.embed_model_name.replace('/', '_')}"

    def _ensure_bge_embedder(self):
        if self._embed_model is not None:
            return self._embed_model
        with self._model_lock:
            if self._embed_model is None:
                import torch
                from sentence_transformers import SentenceTransformer
                kwargs: Dict[str, Any] = {}
                if self.device:
                    kwargs['device'] = self.device
                use_cuda = (self.device or '').startswith('cuda') or (self.device is None and torch.cuda.is_available())
                dtype = torch.bfloat16 if use_cuda and torch.cuda.is_bf16_supported() else torch.float16
                if use_cuda and os.environ.get('PBK_EMBED_FP16', '1') != '0':
                    try:
                        self._embed_model = SentenceTransformer(self.embed_model_name, model_kwargs={'torch_dtype': dtype}, **kwargs)
                        return self._embed_model
                    except TypeError:
                        pass
                self._embed_model = SentenceTransformer(self.embed_model_name, **kwargs)
                if use_cuda and os.environ.get('PBK_EMBED_FP16', '1') != '0':
                    try:
                        self._embed_model = self._embed_model.to(dtype=dtype)
                    except Exception:
                        pass
        return self._embed_model

    def _ensure_bge_reranker(self):
        if self._rerank_model is not None:
            return self._rerank_model
        with self._model_lock:
            if self._rerank_model is None:
                import torch
                from sentence_transformers import CrossEncoder
                rerank_dev = os.environ.get('PBK_RERANK_DEVICE', '').strip() or self.device
                kwargs: Dict[str, Any] = {'max_length': self.rerank_max_length}
                if rerank_dev:
                    kwargs['device'] = rerank_dev
                use_cuda = (rerank_dev or '').startswith('cuda') or (rerank_dev is None and torch.cuda.is_available())
                dtype = torch.bfloat16 if use_cuda and torch.cuda.is_bf16_supported() else torch.float16
                try:
                    if use_cuda and os.environ.get('PBK_EMBED_FP16', '1') != '0':
                        for kw_name in ('model_kwargs', 'automodel_args'):
                            try:
                                self._rerank_model = CrossEncoder(self.rerank_model_name, **{kw_name: {'torch_dtype': dtype}}, **kwargs)
                                return self._rerank_model
                            except TypeError:
                                continue
                    self._rerank_model = CrossEncoder(self.rerank_model_name, **kwargs)
                    if use_cuda and os.environ.get('PBK_EMBED_FP16', '1') != '0':
                        try:
                            self._rerank_model.model = self._rerank_model.model.to(dtype=dtype)
                        except Exception:
                            pass
                except Exception as exc:
                    if 'out of memory' in str(exc).lower():
                        if torch.cuda.is_available():
                            torch.cuda.empty_cache()
                        cpu_kwargs = dict(kwargs)
                        cpu_kwargs['device'] = 'cpu'
                        self._rerank_model = CrossEncoder(self.rerank_model_name, **cpu_kwargs)
                    else:
                        raise
        return self._rerank_model

    def _mock_embed_one(self, text: str) -> np.ndarray:
        vec = np.zeros(self.mock_dim, dtype=np.float32)
        feats = _hash_ngram_features(text)
        for feat, weight in feats.items():
            h = hashlib.blake2b(feat.encode('utf-8'), digest_size=8).digest()
            idx = int.from_bytes(h[:4], 'little') % self.mock_dim
            sign = 1.0 if h[4] & 1 == 0 else -1.0
            vec[idx] += sign * weight
        norm = float(np.linalg.norm(vec))
        if norm > 1e-12:
            vec /= norm
        return vec

    def embed_texts(self, texts: Sequence[str], batch_size: Optional[int]=None, normalize: bool=True) -> np.ndarray:
        if not texts:
            return np.zeros((0, self.mock_dim), dtype=np.float32)
        if self.mode == 'mock':
            mat = np.vstack([self._mock_embed_one(str(t or '')) for t in texts]).astype(np.float32)
            if normalize:
                norms = np.linalg.norm(mat, axis=1, keepdims=True)
                norms = np.where(norms > 1e-12, norms, 1.0)
                mat = mat / norms
            return mat
        model = self._ensure_bge_embedder()
        bs = int(batch_size or self.batch_size)
        str_texts = [str(t or '') for t in texts]
        with self._model_lock:
            try:
                embs = model.encode(str_texts, batch_size=bs, normalize_embeddings=normalize, show_progress_bar=False)
            except Exception as exc:
                if 'out of memory' in str(exc).lower():
                    import torch
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()
                    try:
                        embs = model.encode(str_texts, batch_size=max(2, bs // 4), normalize_embeddings=normalize, show_progress_bar=False)
                    except Exception:
                        model = model.to('cpu')
                        self._embed_model = model
                        if torch.cuda.is_available():
                            torch.cuda.empty_cache()
                        embs = model.encode(str_texts, batch_size=16, normalize_embeddings=normalize, show_progress_bar=False)
                else:
                    raise
            if len(str_texts) >= 64:
                try:
                    import torch
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()
                except Exception:
                    pass
        return np.asarray(embs, dtype=np.float32)

    def embed_query(self, query: str) -> np.ndarray:
        return self.embed_texts([query], normalize=True)[0]

    def rerank(self, query: str, texts: Sequence[str], top_k: Optional[int]=None) -> List[Tuple[int, float]]:
        if not texts:
            return []
        if self.mode == 'mock':
            q_feats = _hash_ngram_features(query)
            q_vec = self.embed_query(query)
            d_vecs = self.embed_texts(texts, normalize=True)
            q_total = sum(q_feats.values()) + 1e-09
            scored: List[Tuple[int, float]] = []
            for idx, txt in enumerate(texts):
                d_feats = _hash_ngram_features(str(txt or ''))
                overlap = sum((min(w, d_feats.get(k, 0.0)) for k, w in q_feats.items())) / q_total
                cos = float(np.dot(q_vec, d_vecs[idx]))
                score = 0.65 * overlap + 0.35 * max(0.0, cos)
                scored.append((idx, float(score)))
            scored.sort(key=lambda x: (-x[1], x[0]))
            return scored[:top_k] if top_k is not None else scored
        reranker = self._ensure_bge_reranker()
        pairs = [(str(query or ''), str(t or '')) for t in texts]
        with self._model_lock:
            try:
                raw_scores = reranker.predict(pairs, batch_size=8, show_progress_bar=False)
            except Exception as exc:
                if 'out of memory' in str(exc).lower():
                    import torch
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()
                    reranker.model = reranker.model.to('cpu')
                    reranker._target_device = torch.device('cpu')
                    raw_scores = reranker.predict(pairs, batch_size=8, show_progress_bar=False)
                else:
                    raise
        scored = [(idx, float(s)) for idx, s in enumerate(raw_scores)]
        scored.sort(key=lambda x: (-x[1], x[0]))
        return scored[:top_k] if top_k is not None else scored
