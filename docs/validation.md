# Validation report

Executed on 28 November 2026 with local Ollama qwen3:4b, nomic-embed-text and an existing Python 3.14 environment. The Compose image targets Python 3.13. The measured runs processed synthetic records only.

## Evaluation

| Metric | Live Qwen pipeline | Deterministic planner |
| --- | ---: | ---: |
| Task completion | 48/55 | 53/55 |
| Intent accuracy | 42/55 | 54/55 |
| Executed tool selection | 30/30 | 30/30 |
| Checked tool arguments | 30/30 | 30/30 |
| Model-issued calls accepted | 12/30 | 0/30 |
| Retrieval Recall@3 | 10/10 | 10/10 |
| Expected citation | 4/10 | 8/10 |
| Grounded answer check | 4/10 | 8/10 |
| Approval compliance | 6/6 | 6/6 |
| Owner isolation in annotated cases | 3/3 | 3/3 |
| Mean latency per scenario | 4,854 ms | 82 ms |
| Reported LLM tokens | 22,151 | 0 |

Both evaluations use the same real embedding service, fixtures and state graph. The live mode includes deterministic rules for explicit commands and selected policy topics. The deterministic planner generates no LLM tokens. Durations include evaluation checks and are machine-specific. The public scenarios also guided development; these are regression scores, not held-out estimates.

The live pipeline returned correct lookup results in 30 cases. Of those, Qwen issued 12 accepted calls and the validated fallback supplied 18. Retrieval found the reference section in all ten independent top-three checks. Six policy requests took a different route before they could return a cited answer. The remaining task failure concerned a ticket list classified as a general inquiry.

[Live results](../evaluation/results-live.json) · [Fake results](../evaluation/fake-results.json) · [Annotated scenarios](../evaluation/scenarios.json)

Development logs retain the initial 36/55 run, a subsequent 41/55 run and an interrupted 15-case run. The partial run is excluded from the table. All seven failures in the final live run remain in the result JSON.

## Application checks

- Pytest ran with real Ollama enabled. **17 passed, 1 skipped**. The skipped test reconnects a PostgreSQL checkpointer and requires a disposable pgvector database plus the checkpoint adapter. Third-party deprecation warnings were emitted by LangSmith under Python 3.14.
- The local SQLite migration reached revision 001. Repeated seed and ingestion checks preserved row counts. The live embedding index included 16 sections from eight English documents.
- A separate temporary PostgreSQL 18 cluster exercised the relational tables, repeated seeds, customer scope and eight concurrent submissions for the same order. All eight returned the same request. This check excluded the vector table.
- The local API and Streamlit UI ran together. A Streamlit application test entered a demo token and submitted a product question over HTTP. A second UI run displayed warranty excerpts with source IDs, approved order 1001 and showed the resulting request after rerender.
- API checks exercised approval replay, cross-customer denial, post-approval eligibility revalidation and interruption recovery. Compilation, Ruff checks and the Compose configuration check passed.

## Deployment and publication status

Docker Engine denied access to its Windows named pipe. The local PostgreSQL installation lacked the vector extension. The package index was inaccessible from the execution environment. PostgreSQL + pgvector ingestion, PostgresSaver restart recovery, a clean dependency installation, the CPU Sentence Transformers path, OpenAI and the complete Compose startup remain unverified here. The CI job includes the disposable pgvector and restart test.

Git initialized a local repository. Its index could not be written and GitHub CLI reported an invalid login. No commit, GitHub repository, CI run or push was produced. Private publication needs a writable Git index, successful deployment validation and an authenticated account. Renew GitHub CLI authentication with `gh auth login --hostname github.com --git-protocol https --web`.
