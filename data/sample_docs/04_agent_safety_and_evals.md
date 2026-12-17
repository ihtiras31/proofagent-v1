# Agent Tool Safety and Evaluation Metrics

An AI agent extends a static RAG pipeline by choosing when to search the knowledge base, inspect external URLs, or invoke deterministic tools such as a calculator. Autonomy introduces failure modes—infinite loops, code injection, and network abuse—that must be constrained by design.

## Bounded Tool-Calling Loops

To prevent runaway inference on local hardware, the agent loop enforces a strict cap of **`max_agent_steps = 4`**. Each iteration records an explicit `AgentStep` (`thought`, `tool_name`, `tool_args`, `observation`). Because compact open-weight models occasionally wrap JSON tool calls inside Markdown code fences (` ```json `) or add conversational preamble, the parser performs resilient JSON extraction and permits **at most 1 format-repair retry** before falling back safely.

## Deterministic Tool Guardrails

1. **AST-Safe Math (`python_calc`):** Never pass LLM-generated strings to Python's built-in `eval()` or `exec()`. Instead, parse expressions with `ast.parse(..., mode="eval")` and whitelist only numeric constants, basic arithmetic operators (`+`, `-`, `*`, `/`, `//`, `%`, `**`), and safe `math` functions (`sqrt`, `log`, `round`, `abs`). Exponents above `1000` must be rejected to prevent CPU/memory exhaustion attacks like `10**100000`.
2. **SSRF-Protected Web Fetching (`fetch_url`):** Only `http` and `https` schemes are permitted. Before opening any socket, the resolver must block `localhost`, loopback (`127.0.0.0/8`), link-local metadata endpoints (`169.254.169.254`), and RFC 1918 private networks, while enforcing a 5-second timeout and a 200 KB response cap.

## Core Evaluation Metrics

A reliable AI engineering benchmark tracks four complementary dimensions on a golden dataset containing both grounded questions and unanswerable **trap questions**:

- **Faithfulness (%):** Percentage of claims verified as `SUPPORTED` by retrieved evidence.
- **Retrieval Recall@3 (%):** Percentage of answerable questions where the expected ground-truth document appears in the top 3 retrieved results.
- **Trap Abstention Accuracy (%):** Percentage of unanswerable trap questions where the agent refuses to guess and explicitly reports insufficient evidence.
- **Latency & Throughput:** End-to-end wall-clock latency (seconds), generation speed (`tokens/sec`), and peak memory consumption (`MB`).
