# Google AI Ultra: what differs and where people lose value

Checked in December 2026. Plans change often and by country: confirm on the official pages before acting.

## Plans (Japan list prices)

| | Pro | Ultra 5x | Ultra 20x |
|---|---|---|---|
| Monthly price | ¥2,900 | ¥14,500 | ¥32,000 |
| Storage | 5 TB | 20 TB | 30 TB |
| Monthly Google Cloud credit | $10 | $40 | $100 |

Some features are limited to the United States or a few countries even on Ultra. Buying extra Google One AI credits is not
offered in every country (for example not in Japan at the time of checking).

## Traps

| Trap | What to do |
|---|---|
| The Cloud credit does not start by itself | Claim it (AI Studio, "Claim monthly credits", or the Developer Program benefits page) and link a billing account |
| Prepay billing accounts need a paid balance above zero for promotional credits to apply | Keep a small balance |
| Only the primary subscriber gets the credit, Developer Program perks and Colab units | Family members cannot claim them |
| Budgets that include credits alert one credit-amount too late | See [modules/gcp-credit-guard](../modules/gcp-credit-guard/README.md) |
| Each Cloud credit grant lasts 12 months; Colab compute units expire after 90 days | Use the oldest first; do not stockpile |
| Monthly studio credits (Flow) do not roll over | Plan generation inside the month |
| Flow Music benefit appears only after signing in there with the subscribing account | Open it once and check the plan shown before commercial work |
| Separate YouTube or health subscriptions can keep billing next to the included ones | Cancel duplicates yourself |

## Route each job to its own quota

| Job | Official surface |
|---|---|
| Coding agent work | Antigravity and its CLI (subscription quota) |
| API calls from your programs | Gemini API with a key, paid by the Cloud credit (separate from app quotas) |
| GPU work | Colab: notebooks, CLI or Public API, paid by compute units |
| Images, video, music, design | The studios, operated by you |

Sources: [Google AI plans in AI Studio](https://aistudio.google.com/docs/google-ai-plans),
[Google AI Ultra benefits](https://support.google.com/googleone/answer/16286513),
[Google AI Pro benefits](https://support.google.com/googleone/answer/14534406),
[Cloud credits in AI Studio](https://blog.google/innovation-and-ai/technology/developers-tools/google-cloud-credits-gdp-ai-studio/).
