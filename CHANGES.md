# Changes from Original Repo

Forked from [anupamlab/RAG-open-source](https://github.com/anupamlab/RAG-open-source).
This document records what was changed to get the project running locally on Windows 11
with Anaconda and Ollama, and why.

## Environment

- Python 3.10, managed via a dedicated conda environment (`rag-project`)
- Ollama models used: `llama3` (generation) and `nomic-embed-text` (embeddings)
- Both models confirmed running on GPU (`ollama ps` showed `100% GPU`)

## Fix 1: `ragas` crashes on import (`ModuleNotFoundError`)

**Symptom:**
```
from langchain_community.chat_models.vertexai import ChatVertexAI
ModuleNotFoundError: No module named 'langchain_community.chat_models.vertexai'
```

**Cause:** `ragas` (as of the installed version) unconditionally imports `ChatVertexAI` from
`langchain_community` inside `ragas/llms/base.py`, even though it's only needed for
Google VertexAI users. That import path was removed/moved in the installed version of
`langchain-community`, so `ragas` fails to import at all — even for local-only setups
that never touch VertexAI.

**Fix applied (patches the installed package, not project code):**

In `<conda env path>/Lib/site-packages/ragas/llms/base.py`:

1. Commented out line 12:
   ```python
   # from langchain_community.chat_models.vertexai import ChatVertexAI
   ```
2. Removed `ChatVertexAI,` from the `MULTIPLE_COMPLETION_SUPPORTED` list (originally line 43),
   since it's only used there for an `isinstance` check and `VertexAI` (non-chat) import was
   unaffected and left intact.

**Important caveat:** this patch lives inside the conda environment's installed `ragas`
package, **not** in this repo's source code. It will be lost if the `rag-project`
environment is recreated or `ragas` is reinstalled/upgraded. If that happens, reapply the
same two edits, or pin `ragas==0.3.9` first and re-check whether the bug still exists in
whatever version resolves.

## Fix 2: Evaluation section was commented out mid-debugging, then restored

While isolating Fix 1, the `ragas` import and evaluation block (`main.py`, roughly lines
24–27 and 128–172) were temporarily commented out to test whether ingestion/generation
worked independently of `ragas`. After confirming the base pipeline worked, all evaluation
code was restored to its original state. No permanent code changes were made to `main.py`
itself — the only lasting change is the package patch above.

## Known limitation: `ground_truth` placeholder

`main.py` line 145 currently contains:
```python
"ground_truth": ["Provide correct expected answer here"]
```
This is a placeholder and was not replaced with real expected answers. The `context_recall`
metric compares the answer against this field, so its score is not meaningful until this
is replaced with an actual correct answer for the test question being asked.

## Performance notes

- Answer generation (single `llama3` call) is fast.
- Full evaluation (`context_precision`, `context_recall`, `faithfulness`, `answer_relevancy`)
  is slow — each metric can involve multiple sequential LLM calls (ragas often scores
  individual statements separately), even though hardware (GPU) is not the bottleneck.
- To speed up evaluation: reduce the number of metrics run at once, or point `eval_llm`
  (line 151) at a smaller/faster model (e.g. `llama3.2:3b`) instead of `llama3`.

## Setup summary (for reference)

```bash
conda create -n rag-project python=3.10 -y
conda activate rag-project
pip install -r requirements.txt
pip install ragas==0.3.9   # then apply the base.py patch above
ollama pull llama3
ollama pull nomic-embed-text
python main.py
```
