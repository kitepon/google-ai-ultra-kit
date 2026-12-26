# decision-router

One file, standard library only: calibrated yes/no, routing and batch judgments from the official Gemini Decisions API
(`POST /v1beta/decisions`, no output tokens).

## Setup (Paid Tier with your monthly developer credit)

1. Activate the monthly Google Cloud credit that comes with your Google AI plan in the Google Developer Program.
2. Link the billing account that receives the credit to the project of your AI Studio API key (this moves the key to the Paid Tier).
3. Add a budget guard: [`../gcp-credit-guard`](../gcp-credit-guard/README.md).
4. `export GEMINI_API_KEY=...` (never commit it).

## Use

```sh
python3 decision_router.py yes-no --question "Does this message ask for a refund?" --input "I want my money back"
python3 decision_router.py route --instructions "Pick the queue" --input "App crashes on start" \
  --criteria '{"bug": "a defect report", "billing": "payments and refunds"}' --fit "Is this a support request?"
python3 decision_router.py mcp   # tools: decide_yes_no, decide_route, decide_batch
```

A probability between the two thresholds is `"unsettled"` (`decision: null`): decide what your program does with it.
Errors are structured (`ok: false`, `code`, `status`, `retryable`); they are never turned into a boolean or a route.
Check the current model names, request limits and prices in the official documentation before relying on them.

Architecture, contracts, and guards: [docs/architecture.md](../../docs/architecture.md).
