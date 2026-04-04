# Adaptive Phishing & Fraud Detection Environment (OpenEnv)

A production-grade OpenEnv environment for training and benchmarking AI agents on evolving phishing/fraud detection.

## Why this matters
Phishing and payment fraud remain two of the highest-impact attack vectors in enterprise security operations. Real-world defense requires more than binary spam filtering: defenders must reason under uncertainty, balance false positives, and adapt as attacker quality improves.

This environment simulates that challenge with deterministic but realistic samples, partial-credit scoring for prudent decisions, and adaptive difficulty that responds to agent performance.

---

## OpenEnv compliance
This project is built for strict OpenEnv compatibility:

- `reset()` implemented
- `step()` implemented
- `state()` implemented
- Typed Pydantic models for Observation, Action, Reward
- `openenv.yaml` metadata included
- Deterministic task data and grading

---

## Project structure

```
fraud_env/
  ├── env.py
  ├── models.py
  ├── tasks/
  │   ├── easy.json
  │   ├── medium.json
  │   └── hard.json
  ├── grader.py
  ├── inference.py
  ├── openenv.yaml
  ├── Dockerfile
  └── README.md
```

---

## Observation space
Each observation includes:

- `message_text: str`
- `url: str`
- `sender: str`
- `extracted_features: dict`
  - `has_urgent_words: bool`
  - `has_financial_keywords: bool`
  - `suspicious_domain_score: float (0–1)`
  - `message_length: int`

## Action space

- `0 = Safe`
- `1 = Fraud`
- `2 = Suspicious`

## State
`state()` returns full internal state:

- current sample + metadata
- step count
- action and reward history
- rolling accuracy
- difficulty level
- repeated-mistake memory

---

## Reward shaping philosophy
Reward is designed to train robust behavior, not just simplistic correctness:

- Correct classification: `+1.0`
- `Suspicious` on borderline fraud: `+0.6`
- `Suspicious` on borderline safe/ambiguous: `+0.3`
- Incorrect classification: `-1.0`

Additional shaping:

- Repeated same mistake: `-0.2`
- Correct streak bonus (>=3): `+0.2`
- Overuse of `Suspicious` (>60% actions): `-0.1`

---

## Dynamic difficulty (competition feature)
The environment tracks rolling accuracy and adjusts `difficulty_level` deterministically:

- rolling accuracy `>= 0.8` -> increase difficulty
- rolling accuracy `<= 0.4` -> decrease difficulty

This simulates adversarial drift and supports curriculum-like training loops.

---

## Tasks
Three deterministic tasks with 15 structured samples each:

1. **EASY**
   - obvious scams, urgency, fake rewards, short-link patterns
2. **MEDIUM**
   - mixed signals, semi-realistic social engineering
3. **HARD**
   - polished tone, subtle domain spoofing, near-legit context

---

## Deterministic grader
`grader.py` computes independent normalized score in `[0, 1]`:

- exact match = `1.0`
- `Suspicious` for borderline item = `0.5`
- `Suspicious` on safe = `0.2`
- otherwise = `0.0`

This is separate from reward shaping, making evaluation stable and fair.

---

## Setup

```bash
python -m venv .venv
source .venv/bin/activate
pip install pydantic openai
```

Run local inference:

```bash
export OPENAI_API_KEY=your_key
export MODEL_NAME=gpt-4o-mini
# optional
export API_BASE_URL=http://localhost:8000/v1
python -m fraud_env.inference
```

---

## Inference logging format
The baseline runner prints exact blocks:

- `[START]` with task name
- `[STEP]` with input, action, reward
- `[END]` with final deterministic score

This ensures reproducibility and easier leaderboard ingestion.

---

## Docker / HF Spaces compatibility
Build and run:

```bash
docker build -f fraud_env/Dockerfile -t fraud-env .
docker run --rm -e OPENAI_API_KEY=$OPENAI_API_KEY fraud-env
```

For APIs using OpenAI-compatible endpoints, set `API_BASE_URL`.

---

## Example output snippet

```text
[START]
Task: easy

[STEP]
Input: {...}
Action: 1
Reward: 1.0

[END]
Final Score: 0.866667
```

---

## Baseline expectations
With a capable instruction-following model at `temperature=0`, performance typically improves from EASY to HARD uncertainty handling through cautious use of `Suspicious`, but overuse is discouraged by reward penalties.
