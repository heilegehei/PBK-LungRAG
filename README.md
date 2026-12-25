# PBK-LungRAG

Official code repository, deterministic oncology–Traditional Chinese Medicine (TCM) clinical safety ruleset, statistical verification utilities, and aggregate de-identified evaluation tables for:

> **PBK-LungRAG: Operationalizing Veteran TCM Oncology Heritage for Dynamic Lung Cancer Prescribing Through a 15-Paradigm Retrieval Benchmark and Pharmacological Safety Ablation**

## Repository Structure

```text
PBK-LungRAG/
├── config/
│   ├── benchmark_config.yaml           # Unified configuration for 15 RAG architectures & 4 ablations
│   └── safety_rules_oncology_tcm.json  # Deterministic oncology-TCM clinical safety guardrail ruleset
├── external_guidelines/                # Clinical guidance digests used in unified retrieval pool
├── src/
│   ├── data_loader.py                  # Patient-disjoint cohort loader and vignette builder
│   ├── chunking_and_kb.py              # Structural (C-Struct), fixed-window, and semantic chunking
│   ├── safety_guardrail.py             # Layer-1 rule audit + Layer-2 patent-ingredient graph checks
│   ├── llm_client.py                   # Pure-TCM 8-field JSON contract & OpenAI-compatible client
│   ├── evaluator.py                    # Top-40 wF1, Unweighted F1, PairRec, LongAcc, TMR, HardSafe
│   ├── runner.py                       # Benchmark & controlled engineering ablation runner
│   └── retrievers/                     # All 15 RAG architectures (R1–R15) across 6 families
├── scripts/
│   ├── run_synthetic_demo.py           # Offline smoke test on synthetic schema examples
│   └── verify_statistics.py            # Patient-clustered bootstrap CI, Holm-Wilcoxon, McNemar, Fisher
├── results_summary/                    # Aggregate de-identified evaluation metrics (CSV)
├── sample_data/
│   └── synthetic_toy_cases.jsonl       # Fabricated 3-case toy dataset illustrating expected JSONL schema
├── requirements.txt
└── LICENSE
```

## Quick Start (Offline Verification — No GPU or Private Data Required)

```bash
pip install -r requirements.txt
python3 scripts/run_synthetic_demo.py
python3 scripts/verify_statistics.py
```

## Running the Benchmark on Institutional Data

1. Place approved, strictly de-identified institutional cohort JSON/JSONL files under a local directory (matching the schema in `sample_data/synthetic_toy_cases.jsonl`) and export:
   ```bash
   export PBK_LUNGRAG_DATA_ROOT=./data/private_cohort_root
   ```
2. Serve `InternLM/internlm2_5-7b-chat` locally via vLLM in BF16 precision on port `8000` (optional cloud closed-book comparator keys are read exclusively from environment variables `CLOUD_API_KEY` and `CLOUD_API_BASE` — never stored in code or config).
3. Execute `python3 -m src.runner --config config/benchmark_config.yaml ...`.

## Data Governance & Privacy Notice

Raw outpatient medical records and patient-level clinical trajectories from Guang'anmen Hospital, China Academy of Chinese Medical Sciences are **not** included in this public repository due to patient privacy regulations and institutional data governance policies (Ethics Committee Approval No. 2026-196-KY). Only aggregate de-identified evaluation tables (`results_summary/`), deterministic safety rules (`config/safety_rules_oncology_tcm.json`), and fabricated synthetic schema examples (`sample_data/synthetic_toy_cases.jsonl`) are distributed publicly.

## License

Code and deterministic safety rule definitions are released under the MIT License (see `LICENSE`). All outputs are strictly for academic research and clinical decision-support evaluation and require licensed-physician verification.
