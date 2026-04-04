from __future__ import annotations

import json
import os
from typing import List

from openai import OpenAI

from fraud_env.env import AdaptivePhishingFraudEnv
from fraud_env.grader import score_episode

SYSTEM_PROMPT = (
    "You are a phishing and fraud classifier. "
    "Return only a single integer: 0 (Safe), 1 (Fraud), or 2 (Suspicious)."
)


def _model_action(client: OpenAI, model: str, observation: dict) -> int:
    response = client.chat.completions.create(
        model=model,
        temperature=0,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": json.dumps(observation, ensure_ascii=False)},
        ],
    )
    text = response.choices[0].message.content.strip()
    for ch in text:
        if ch in {"0", "1", "2"}:
            return int(ch)
    return 2


def run_all_tasks() -> None:
    base_url = os.getenv("API_BASE_URL")
    model = os.getenv("MODEL_NAME", "gpt-4o-mini")
    api_key = os.getenv("OPENAI_API_KEY", "")

    client = OpenAI(base_url=base_url, api_key=api_key) if base_url else OpenAI(api_key=api_key)

    for task in ("easy", "medium", "hard"):
        env = AdaptivePhishingFraudEnv(task_name=task)
        obs = env.reset().model_dump()
        done = False
        records: List[tuple[int, int, bool]] = []

        print("[START]")
        print(f"Task: {task}\n")

        while not done:
            sample = env.state().current_sample
            action = _model_action(client, model, obs)
            result = env.step(action)
            true_label = int(result.info["true_label"])
            borderline = sample.borderline_fraud
            records.append((action, true_label, borderline))

            print("[STEP]")
            print(f"Input: {obs}")
            print(f"Action: {action}")
            print(f"Reward: {result.reward.value}\n")

            obs = result.observation.model_dump()
            done = result.done

        final_score = score_episode(records)
        print("[END]")
        print(f"Final Score: {final_score}\n")


if __name__ == "__main__":
    run_all_tasks()
