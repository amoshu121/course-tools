"""Run retrieval locally, or let Gemini choose a tool with --live."""
from collections import Counter
import argparse
import math
import os
import re
from backend.ai_generator import AIGenerator

NOTES = [
    ("01", "Indexing", "Split long documents into overlapping chunks. Keep a stable source ID on every chunk."),
    ("02", "Retrieval", "Rank chunks using term frequency and inverse document frequency. Return the best matching passage."),
    ("03", "Evaluation", "Recall at k measures the share of relevant passages retrieved in the first k results."),
]


def tokens(text):
    return Counter(word for word in re.findall(r"[a-z0-9]+", text.lower())
                   if word not in {"the", "of", "and", "to", "in", "a", "is", "how", "do", "what"})


class Lessons:
    def execute_tool(self, name, **args):
        if name == "get_course_outline":
            return "\n".join(f"[{n}] {title}" for n, title, _ in NOTES)
        if name != "search_course_content":
            raise ValueError("Unknown course tool")
        query = tokens(args["query"])
        docs = [tokens(title + " " + text) for _, title, text in NOTES]
        weights = {w: 1 + math.log((1 + len(docs)) / (1 + sum(w in d for d in docs))) for w in query}
        scores = [sum(weights[w] * min(d[w], query[w]) for w in query) for d in docs]
        if not max(scores):
            return "No matching passage."
        n, title, text = NOTES[scores.index(max(scores))]
        return f"[{n}] {title} — {text}"


TOOLS = [
    {"name": name, "description": desc, "input_schema": {
        "type": "object", "properties": props, "required": list(props)}}
    for name, desc, props in [
        ("search_course_content", "Find one lesson passage", {"query": {"type": "string"}}),
        ("get_course_outline", "List all lesson IDs and titles", {}),
    ]
]


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("query", nargs="?", default="What is recall at k?")
    parser.add_argument("--live", action="store_true")
    args = parser.parse_args()
    lessons = Lessons()
    if args.live:
        generator = AIGenerator(os.environ["GEMINI_API_KEY"], os.environ["GEMINI_MODEL"])
        print(generator.generate_response(args.query, tools=TOOLS, tool_manager=lessons))
    else:
        print(lessons.execute_tool("search_course_content", query=args.query))
