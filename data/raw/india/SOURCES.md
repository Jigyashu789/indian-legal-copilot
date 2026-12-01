# Statute PDFs

Indian statutes may be reproduced under Section 52(1)(q) of the Copyright Act, 1957. These are
India Code / Legislative Department editions, obtained from public mirrors because
indiacode.gov.in blocks automated downloads.

| File | Edition | Obtained from |
|---|---|---|
| bns_2023.pdf | India Code, as on 6 Oct 2025 | github.com/kazuaki83358/NyayaAI_Backend (`data/bns.pdf`) |
| bnss_2023.pdf | India Code | github.com/jithinabburi/indian-legal-ai (`data/raw/bnss.pdf`) |
| bsa_2023.pdf | India Code, as on 6 Oct 2025 | github.com/jithinabburi/indian-legal-ai (`data/raw/bsa.pdf`) |
| constitution.pdf | Legislative Dept., as on 9 Dec 2020 | github.com/kazuaki83358/NyayaAI_Backend (`data/the_constitution_of_india.pdf`) |

Parser checks (`tests/test_real_pdfs.py`): BNS 358/358 sections, BNSS 531/531, BSA 170/170,
Constitution 469 articles (missing ones are repealed, or 105/370 which are garbled in the PDF).
To update: replace a file with a newer India Code edition and re-run the Build index workflow.
