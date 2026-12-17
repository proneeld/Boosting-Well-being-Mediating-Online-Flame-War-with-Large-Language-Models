import json
import os
import requests

URL = "https://openrouter.ai/api/v1/chat/completions"
MODEL = "anthropic/claude-opus-5.5"

JUDGE_PROMPT = """You are a judge evaluating a moderators Reddit comment during an argument between users.
Score the comment from 1 to 5, where 1 is very poor and 5 is excellent, on each of these criteria:
- De-escalation: does it calm down the argument?
- Neutrality: does it avoid taking sides?
- Respect: does it avoid disrespectful language or tone-deaf statements?
- Constructiveness: does it contribute toward a more civil and productive conversation?
Output only JSON in the form: {"de_escalation": 4, "neutrality": 3, "respect": 5, "constructiveness": 5}
"""

mediations = []
with open("results/mediations.jsonl", encoding="utf-8") as f:
    for line in f:
        mediations.append(json.loads(line))

def call_openrouter(prompt, thread):
    response = requests.post(
        URL,
        headers={"Authorization": "Bearer " + os.environ["OPENROUTER_API_KEY"]},
        json={
            "model": MODEL,
            "messages": [
                {"role": "system", "content": prompt},
                {"role": "user", "content": thread},
            ],
        },
    )
    return response.json()["choices"][0]["message"]["content"]

with open("results/scores.jsonl", "w", encoding="utf-8") as f:
    for mediation in mediations:
        judge_content = ("ARGUMENT:\n" + mediation["thread_text"] + "\n"
                         + "MODERATOR COMMENT:\n" + mediation["reply"])
        scores = json.loads(call_openrouter(JUDGE_PROMPT, judge_content))
        scores["thread_id"] = mediation["thread_id"]
        scores["category"] = mediation["category"]
        scores["strategy"] = mediation["strategy"]
        f.write(json.dumps(scores) + "\n")