import json
import os
import requests
import pandas
import matplotlib.pyplot
import string

scores = []
with open("results/scores.jsonl", encoding="utf-8") as f:
    for line in f:
        scores.append(json.loads(line))
scores = pandas.DataFrame(scores)

# scores by strategy
table = scores.pivot_table(columns="strategy", values=["de_escalation", "neutrality", "respect", "constructiveness"])
table.to_csv("results/average_scores_by_strategy.csv")

table.plot(kind="bar")
matplotlib.pyplot.ylabel("Average Score (1-5)")
matplotlib.pyplot.xlabel("Criteria")
matplotlib.pyplot.ylim(1,5)
matplotlib.pyplot.title("Humor Strategy vs. Empathy Strategy")
matplotlib.pyplot.tight_layout()
matplotlib.pyplot.savefig("results/average_scores_by_strategy.png")

# average scores by strategy across topics
scores["avg"] = scores[["de_escalation",  "neutrality", "respect", "constructiveness"]].mean(axis=1)
table = scores.pivot_table(index="category", columns="strategy", values="avg")
table.to_csv("results/average_scores_by_category.csv")

table.plot(kind="bar")
matplotlib.pyplot.ylabel("Average Score (1-5)")
matplotlib.pyplot.xlabel("Topic")
matplotlib.pyplot.ylim(1,5)
matplotlib.pyplot.title("Humor Strategy vs. Empathy Strategy")
matplotlib.pyplot.tight_layout()
matplotlib.pyplot.savefig("results/average_scores_by_category.png")


mediations = []
with open("results/mediations.jsonl", encoding="utf-8") as f:
    for line in f:
        mediations.append(json.loads(line))
mediations = pandas.DataFrame(mediations)
mediations["words"] = mediations["reply"].str.split().str.len()
mediations["questions"] = mediations["reply"].str.count(r"\?")
mediations["sentences"]= mediations["reply"].str.count(r"[.!?]+")

text_statistics = mediations.pivot_table(columns="strategy", values=["words","questions","sentences"])
text_statistics.to_csv("results/text_statistics.csv")