# QC-RAG Nestle Social Annotation System

AI-assisted Facebook comment annotation system using:

- CSV-backed RAG from historical annotations
- Online learning loop that appends high-confidence new annotations to the reference CSV
- NVIDIA NIM fallback using `google/gemma-3n-e2b-it`
- Human-in-the-loop correction flow
- Bengali-safe tokenization
- Hashtag cleanup before RAG/LLM prompting
- Strict 1-3 word comment-based keyword extraction
- Fixed brand registry and safer brand matching
- Optional web brand lookup
- Premium local dashboard UI

## Model

Default LLM fallback:

```text
NVIDIA_MODEL=google/gemma-3n-e2b-it
NVIDIA_INVOKE_URL=https://integrate.api.nvidia.com/v1/chat/completions
```

This model is used only when exact cache, near duplicate, RAG, and rule layers are not confident enough.

## Security

Do not hardcode real API keys. Export the key locally:

```bash
export NVIDIA_API_KEY="your-rotated-key"
export NVIDIA_MODEL="google/gemma-3n-e2b-it"
export NVIDIA_INVOKE_URL="https://integrate.api.nvidia.com/v1/chat/completions"
```

## Run Dashboard

```bash
cd /Users/lisan/Documents/codes/QC-RAG
python3 -m qc_rag.web_app \
  --reference /Users/lisan/Downloads/Nestle-Annotations.csv \
  --port 8765
```

Open:

```text
http://127.0.0.1:8765
```

For RAG/rules only:

```bash
python3 -m qc_rag.web_app \
  --reference /Users/lisan/Downloads/Nestle-Annotations.csv \
  --port 8765 \
  --dry-run
```

Optional web search fallback:

```bash
export ENABLE_WEB_SEARCH=1
```

## CLI

```bash
python3 -m qc_rag.cli \
  --reference /Users/lisan/Downloads/Nestle-Annotations.csv \
  --input input.csv \
  --output output.csv
```

## Output Schema

```text
id,postText,comment,subBrandName,sentiment,category,subCategory,emotion,profileTag,checkerId,keyword
```

## Online Learning

When a new post/comment is annotated through NVIDIA NIM, the system appends it to the reference CSV and adds it to the in-memory RAG index immediately.

When RAG resolves a new item with score >= `0.670`, it is also persisted, so future similar comments are served by RAG without API calls.

Human corrections replace the learned/current record in the CSV and active RAG index.

## Optional Teaching Notes

When you reject and correct an annotation, you can optionally add a reason. If left blank, the system learns only the corrected labels. If filled in, the reason is stored in `QC-RAG-Feedback.jsonl` next to the reference CSV, retrieved for similar future comments, and injected into NVIDIA NIM prompts as human correction guidance.

Example note:

```text
The comment compares a competitor; label the brand mentioned in the comment, not the post brand.
```

This is reinforcement-style learning through memory/RAG rather than model weight training.
