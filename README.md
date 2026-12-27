# Simultaneous Bounds on the Minimum Audience Reallocation Needed to Meet Two Campaign Objectives

This archive contains aggregate research data, code and numerical checks for the anonymous manuscript. The main analysis is in q/. No records identifying individual customers or donors are included. Neither the manuscript nor a title page is needed to run the numerical checks.

## Quick start

Extract into a new directory and work from the extracted root. Keep the original zip because reruns overwrite results. Use Linux with Python 3.12, OpenMP, curl and sha256sum. The analysis used the versions in requirements.txt. In an activated virtual environment run

    python3 -m pip install -r requirements.txt
    export PYTHONPATH="$PWD:$PYTHONPATH"
    python3 q/validate.py
    python3 q/plots.py

To repeat only the simulations run python3 q/sim.py before q/validate.py. For the two smaller field datasets run bash real/get_hill.sh and bash q/fetch.sh followed by python3 q/refit.py. These download and hash-check public releases. No changes to the settings should be made using the fundraising evaluation results. The local analysis plan has a file digest but was not publicly registered. SHA-256 checks integrity, not the date on which the plan was written.

For the full rebuild, additionally run python3 -m pip install --no-deps -r learners.txt and then bash q/run.sh. This includes the original training stages. Use a clean CPU environment with at least 12 GB RAM and several GB of free disk. This may take substantial time. BLAS, processors and tie handling can affect numerical reproduction. q/comparator.py independently recomputes all 1,080 Prefix endpoints with a different accumulation order and adds the exploratory empirical Bernstein benchmark. The verification log records maximum absolute endpoint discrepancies per 100,000. Root scripts, training/ and real/ are inherited analyses that supply the splits, fitted predictions, diagnostics and baselines. Historical plots and logs in those directories are not the current manuscript tables or figures.

## Results

- q/Table1.csv through q/Table5.csv are the reported rounded tables. q/Figure1.pdf through q/Figure3.pdf are the vector figures. q/plots.py draws these from recorded losses, decision limits and simulated replicate outcomes. OpenAI ChatGPT with Codex assisted with the code, analysis and reporting.
- q/criteo.csv, q/email.csv and q/donors.csv record 30 lists x 3 probability specifications x 6 procedures per dataset. C and V are interval widths. L and U prefixes mark lower and upper endpoints in events per 100,000 eligible people. Pairs count both one departure and one entry as one replacement. Decision values are -1 excluded, 0 unresolved and 1 supported. C denotes conversion, purchase or a gift of at least USD 35. V denotes visit or any gift. Opposite is an ablation using the opposite centering choice, not a method chosen using the observed test results. Mixture, Grid, Event, Residual0.25 and Prefix correspond to the manuscript labels. q/bernstein.csv is the additional quadratic comparator.
- q/stress.csv records the three exploratory advertising checks. q/ranks.csv contains dependent comparisons between algorithms, seeds and procedures. q/simulation.csv.gz contains 14,000 generated samples scored by three procedures. The integer 1000000 in the oracle, lower and upper columns is a sentinel for infinity. The five valid regimes, incorrect probability regime and joint misspecification regime are separate. The seventh was added after the first six were examined. q/coverage.csv contains means of the replicate indicators and within-replicate median widths.
- q/citations.csv maps the earlier analysis draft citation numbers to first-use contexts, source IDs and Crossref bibliographic checks. The original numbers in references.tsv are not the new manuscript numbers. q/audit.py uses Crossref and the official Scopus July 2026 source-title workbook (hash in q/audit.log). Re-running the audit requires openpyxl and internet. The status is journal-level coverage by ISSN at that date, not an article-level Scopus retrieval, full-text peer review, retraction check or current rank. Four dataset sources and one preprint are separate. The CSV records the final reference numbers in citation, and the earlier internal numbers in source_no.
## Data and attribution

Criteo Uplift Prediction Dataset v2.1 is available at https://huggingface.co/datasets/criteo/criteo-uplift under CC BY-NC-SA 4.0. See https://creativecommons.org/licenses/by-nc-sa/4.0/. Credit Criteo and Diemert et al., A Large Scale Benchmark for Uplift Modeling, AdKDD 2018. Derived Criteo aggregates and model files retain the same noncommercial share-alike terms. Processing includes random row splitting, fitting response models, fixed-capacity ranking and aggregated policy comparisons.

Kevin Hillstrom's MineThatData challenge is documented at https://blog.minethatdata.com/2008/03/minethatdata-e-mail-analytics-and-data.html. The public scikit-uplift distribution is documented at https://www.uplift-modeling.com/en/latest/api/datasets/fetch_hillstrom.html. The script verifies the downloaded archive against the SHA-256 recorded here. The local analysis refits predictors from the eight pre-intervention features.

Karlan and List, American Economic Review 97 (2007) 1774–1793, https://doi.org/10.1257/aer.97.5.1774. The downloaded replication copy is from https://github.com/rsm-kvootla/ABTest-DonationStrategy-KarlanList. See q/fetch.sh for the hash and URL. Only the measurement fields specified in q/plan.md are used. Consult the original terms before reuse. The raw files and third-party Scopus source list are not redistributed.

## Editorial revision
Use q/Reference_Audit.csv for the current IEEE bibliography. The historical source table q/citations.csv records the original arXiv form of [49]. The revised manuscript cites the peer-reviewed version with DOI 10.1145/3643693. The numerical analyses and protocol are unchanged. Column labels New C and New V in the legacy outputs correspond to Prefix C and Prefix V in the revised manuscript. The plotting code includes the revised line styles and exports portable vector figures and PNG files. The matching audit is for DOI metadata, not a full-text review. No author account keys are included.
