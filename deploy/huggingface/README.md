---
title: Indian Legal Copilot
emoji: ⚖️
colorFrom: indigo
colorTo: gray
sdk: docker
app_port: 7860
pinned: false
license: mit
short_description: Cited answers on BNS/BNSS/BSA + IPC→BNS FIR converter
---

# Indian Legal Copilot

Grounded answers over the Bharatiya Nyaya Sanhita, Bharatiya Nagarik Suraksha Sanhita,
Bharatiya Sakshya Adhiniyam and the Constitution of India, with checked citations, an
IPC/CrPC → BNS/BNSS document converter, old-vs-new comparison and offence classification.

Source code, evaluation and architecture: https://github.com/Jigyashu789/indian-legal-copilot

This Space builds directly from the GitHub repository (see `Dockerfile`). Set the secret
`LLM_API_KEY` (a free Groq key) in the Space settings to enable generated answers; without it,
search, conversion, comparison and offence cards still work.

General legal information from statute text, not legal advice.
