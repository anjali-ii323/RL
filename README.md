# Adaptive Phishing & Fraud Detection Environment (OpenEnv)

Production-grade OpenEnv environment for training and evaluating agents on realistic phishing/fraud detection decisions.

## Motivation
Phishing detection is a high-impact real-world cybersecurity workflow. Agents must detect obvious scams, reason about ambiguous signals, and avoid over-triggering false positives.

## Observation Space
Each step emits:
- `message_text: str`
- `url: str`
- `sender: str`
- `extracted_features`:
  - `has_urgent_words: bool`
  - `has_financial_keywords: bool`
  - `suspicious_domain_score: float [0, 1]`
  - `message_length: int`

## Action Space
- `0 = Safe`
- `1 = Fraud`
- `2 = Suspicious`

## Reward Shaping
- Correct classification: `+1.0`
- `Suspicious` on borderline fraud: `+0.6`
- `Suspicious` on borderline safe: `+0.3`
- Wrong classification: `-1.0`
- Repeated wrong action: `-0.2`
- Correct streak bonus (>=3): `+0.2`
- Suspicious overuse penalty (>60%): `-0.1`

## Tasks
Deterministic datasets in `fraud_env/tasks`:
1. Easy (obvious scams)
2. Medium (mixed social engineering)
3. Hard (near-legit phishing)

Each task contains 15 samples and deterministic labels.

## API Methods
- `reset(task_name=None)`
- `step(action)`
- `state()`

## Run Locally
```bash
python -m venv .venv
source .venv/bin/activate
pip install -e .
openenv validate
```

Start server:
```bash
server
```

## Baseline Inference
```bash
export OPENAI_API_KEY=...
export MODEL_NAME=gpt-4o-mini
python inference.py
```

Expected logs:
- `[START]`
- `[STEP]`
- `[END] Final Score: ...`

## Docker
```bash
docker build -t fraud-openenv .
docker run --rm -p 7860:7860 fraud-openenv
```

## Hugging Face Spaces
This repo includes:
- root `Dockerfile`
- root `openenv.yaml`
- `server/app.py` with `/reset`, `/step`, `/state`

These satisfy deployment and validation requirements for OpenEnv submissions.
