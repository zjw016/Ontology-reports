# Ontology-Reports: OKGM Reproduction Package

This repository is a minimal reproduction package for the paper
*Ontology Knowledge Graph-Anchored Multi-Agent Assessment of Investigative
Completeness in Network-Traffic Forensic Reports* (FSIDI-D-26-00700).

It contains the code path actually used for the reported experiments, the
network-flow forensics ontology, the two case inputs, and the de-identified
student report texts.

## Contents

```text
ontology/                       Five-level Network-Flow Forensics Ontology (Turtle)
data/cases/ann-smtp/            Ann SMTP case: PCAP + instantiated case graph (TTL)
data/cases/http-lab/            HTTP phishing case: PCAP + instantiated case graph (TTL)
data/release/ann-smtp/          De-identified Ann report texts and summary metrics
data/release/http-lab/          De-identified HTTP report texts
src/                            Core pipeline code
  agent/                        LLM configuration, JSON parsing, vision helpers
  lab/                          Agent implementations A_E / A_F / A_P / A_S and scoring
  protocols/                    PCAP-to-graph protocol parsers
scripts/
  rerun_full_pipeline.py        Run A_P process extraction + A_S coverage scoring
  rerun_experiment_anonymized_docx.py  Fusion and full evaluation pipeline
  rerun_tog_flows.py            Run A_E Think-on-Graph evidence-chain mining
  run_http_anonymized_pipeline.py      HTTP pilot pipeline
```

## Pipeline overview

1. **A_E (evidence mining)**: mines feasible evidence chains `Pi_i`, graph-derived
   answers, and one reference procedure per chain from the case knowledge graph.
2. **A_F (report fusion)**: reads an illustrated Word report and transcribes its
   screenshots into a fused report representation.
3. **A_P (process extraction)**: reconstructs an ordered atomic process chain
   `Gamma` from the fused report.
4. **A_S (contrastive scoring)**: judges edge coverage of `Pi_i` by deterministic
   aggregation of contiguous sub-chain verdicts, and separately judges answer
   correctness. The total is `S = 100 * (0.3 * A + 0.7 * P)`.

## Configuration

Copy `.env.example` to `.env` and set your OpenAI-compatible API credentials.
See `pyproject.toml` for the Python dependencies.

## Data notes

- Student identifiers are opaque IDs (`S001` ...); real names and the
  name-to-ID mapping are not included.
- Report texts include fused prose, question answers, and figure transcripts.
- The Ann PCAP is the public "Ann Skips Bail" puzzle from the Network Forensics
  Puzzle Contest (Davidoff & Ham, 2009); the HTTP PCAP is the Unit 42 Wireshark
  tutorial capture.
"# Ontology-reports" 
