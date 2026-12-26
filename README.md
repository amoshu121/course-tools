# Course Tools

Search a set of lesson notes, return the source passage and give Gemini up to two rounds of tool calls to refine a question.

**[▶ Search the notes](https://amoshu121.github.io/course-tools/)**　 · 　[Quick start](#run-offline)　 · 　[Gemini adapter](backend/ai_generator.py)　 · 　[Checks](https://github.com/amoshu121/course-tools/actions/workflows/checks.yml)

[![Local search returns the matching lesson and passage for a question about recall](docs/preview.png)](https://amoshu121.github.io/course-tools/)

*The browser runs keyword retrieval on three original notes. The optional Gemini integration runs from Python.*

### Try three queries

| Search | Expected result |
| --- | --- |
| `overlapping chunks` | **01 · Indexing** explains how to split a long document. |
| `What is recall at k?` | **03 · Evaluation** defines the metric and links it to the first k results. |
| `photosynthesis` | No matching passage. |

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
