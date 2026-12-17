import json
import os
import requests

URL = "https://openrouter.ai/api/v1/chat/completions"
MODEL = "anthropic/claude-sonnet-5.5"

BASE_PROMPT = """
You are a moderator on a Reddit thread where users are arguing.
Your job is to reduce hostility and guide users toward a constructive conversation by acting as a mediator.

RULES:
1. Before writing: identify the core disagreement, where and why the conversation escalated, and what each user cares about.
2. Only refer to what users actually said; don't make assumptions about intention
3. Stay neutral by avoiding taking sides or framing users as right or wrong.
4. Keep a calm tone and avoid introducing accusations.
5. Steer the users away from hostility towards the actual disagreement and a constructive resolution.
6. End with one question to the users.
7. Output only the comment in 3-5 sentences.
"""

HUMOR_PROMPT = BASE_PROMPT + """
STRATEGY: Humor
1. Focus on using lighthearted, topic-aware, humor to ease the tension.
2. Joke about the situation or at everyone (including yourself), but never about one user (never encourage embarrassing users)
3. Use playful exaggeration and comparisons to ease the tension.
4. Use humor to highlight common ground
"""
EMPATHY_PROMPT = BASE_PROMPT + """
STRATEGY: Empathy
1. Restate each user's main point clearly and concisely so that they feel heard.
2. Acknowledge the feelings that each user expresses without making assumptions.
3. Validate each user's feelings and their right to disagree while remaining impartial.
4. Focus on each user's needs from the conversation.
"""

FLAMEWAR_SAMPLES_PATH = "flamewar_samples.jsonl"

# load each thread into list
threads = []
with open(FLAMEWAR_SAMPLES_PATH, encoding="utf-8") as f:
    for line in f:
        threads.append(json.loads(line))

# format each thread
formatted_threads = []
for thread in threads:
    text = "POST TITLE: " + thread["post_title"] + "\n"
    if thread["post_text"]:
        text += "POST BODY: " + thread["post_text"] +"\n"
    for message in thread["messages"]:
        if message["speaker"]:
            if message["text"]:
                text += message["speaker"] + ": " + message["text"] + "\n"
            else:
                text += message["speaker"] + ": " + "Missing_Text" + "\n"
        elif message["text"]:
            text += "Missing_User: " + message["text"] + "\n"
        else:
            text += "Missing_User: " + "Missing_Text" + "\n"
    formatted_threads.append({"thread_id": thread["thread_id"], "category": thread["category"], "text": text})

# function to call openrouter with the prompt and thread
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

with open("results/mediations.jsonl", "w", encoding="utf-8") as f:
    for thread in formatted_threads:
        humor_reply = call_openrouter(HUMOR_PROMPT, thread["text"])
        empathy_reply = call_openrouter(EMPATHY_PROMPT, thread["text"])
        f.write(json.dumps({"thread_id": thread["thread_id"],
                            "category": thread["category"],
                            "thread_text": thread["text"],
                            "strategy": "humor",
                            "reply": humor_reply}) + "\n")
        f.write(json.dumps({"thread_id": thread["thread_id"],
                            "category": thread["category"],
                            "thread_text": thread["text"],
                            "strategy": "empathy",
                            "reply": empathy_reply}) + "\n")
