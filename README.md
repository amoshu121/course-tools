# Course Tools

[![Checks](https://github.com/amoshu121/course-tools/actions/workflows/checks.yml/badge.svg)](https://github.com/amoshu121/course-tools/actions/workflows/checks.yml)

A compact tool-calling component extracted from a course Q&A project. A Gemini adapter can select a lesson outline or retrieve a passage, refine the request once, then return an answer. The example uses three short original notes about retrieval.

## Run offline

```sh
python demo.py "What is recall at k?"
python -m pip install pytest
python -m pytest -q
```

The first command runs a local, term-weighted search and returns the matching passage with its lesson ID. Try a term outside the notes to see the no-match result. No API key or embedding download is needed.

## Optional model call

Set `GEMINI_API_KEY` and `GEMINI_MODEL` in your environment, then run `python demo.py --live "Which lesson covers recall?"`. This sends the question and any requested results to Gemini. Provider usage charges may apply.

The [adapter](backend/ai_generator.py) sends the API key in a header and caps tool use at two rounds. The [local tool registry](demo.py) accepts only outline and search requests. [Scripted tests](backend/tests/test_ai_generator.py) cover direct answers, sequential tool requests, budget exhaustion and failures without contacting a provider.

This is the tool integration layer of a learning project. It excludes the original course transcripts and starter application. The offline example uses lexical retrieval.
