# gcp-credit-guard

Checks that a monthly budget alerts you before the Google Cloud credit of your Google AI plan turns into cash charges
($10 per month on Google AI Pro, $40 on Ultra 5x, $100 on Ultra 20x; verify the current amounts for your plan).

```sh
python3 check_credit_budget.py --billing-account "$GCP_BILLING_ACCOUNT_ID" --tier 5x   # pro|5x|20x; exit 0 = guarded
```

Needs an authenticated `gcloud` with `billing.budgets.list`. It changes nothing; it prints the `create` command.
With no budgets yet, USD is assumed: add `--currency JPY` (or your currency) for a non-USD billing account.

**The double-spend trap:** for example on 5x, a $40 budget that *includes* credits counts only the cost left after credits, so its alert
arrives after the $40 credit **and** another $40 of your money. Use `--credit-types-treatment=exclude-all-credits`
(gross cost), or a near-zero budget on net cost.

Limits: it reads budget rules, not this month's spend (that needs the BigQuery billing export), and a budget does not
stop billing by itself. Account-wide monthly budgets only are counted.

Architecture, contracts, and guards: [docs/architecture.md](../../docs/architecture.md).
