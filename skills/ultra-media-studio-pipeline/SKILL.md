---
name: ultra-media-studio-pipeline
description: Plan store and promo media made by a person in Google's creative studios (Flow, Flow Music, Stitch, Pomelli). The agent prepares briefs, scripts and compositing; the human operates the studios.
---

# Media studio pipeline (human operated)

These studios are used by a person in their own browser. The agent does not drive them.

| Step | Who | Output |
|---|---|---|
| 1. Fix the facts: features, legal text, store asset sizes | agent + human | brief |
| 2. Capture real product screens from your own app | agent | PNG/video captures |
| 3. Layout ideas in Stitch; brand-consistent campaign drafts in Pomelli (availability differs by country) | human | references |
| 4. Background and scene images or clips in Flow (image models such as Nano Banana) | human, with prompts written by the agent | clips |
| 5. Music in Flow Music | human | audio |
| 6. Composite real screens over generated scenes; add text and narration | agent (ffmpeg or similar) | final media |
| 7. Check every frame against the brief and the store rules | agent + human | approval |

Rules: never let a generated image pretend to be your product's UI; composite the real screen. Give scenes enough time to
be read.

## Commercial music checklist (Flow Music)

1. You are signed in with the account that holds the subscription, and the site shows your member benefit **before** you
   generate (open it once and accept the Google One benefit prompt if asked).
2. The benefit page of your plan lists commercial use rights at the time of generation; save a dated copy.
3. You own or are licensed for every input (lyrics, uploaded audio, reference).
4. No imitation of a real artist's voice, name or a protected work.
5. Keep a record per track: date, prompt, inputs, plan. Re-read the current terms before publishing.

This is a working checklist, not legal advice.
