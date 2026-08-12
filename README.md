# OSHA Safety Narrative NLP

ML/NLP project using OSHA Severe Injury Report narratives.

Live report: https://ilyassfcb11-lgtm.github.io/osha-safety-nlp/

## What I built

I used OSHA's public Severe Injury Report data to create a text classifier for workplace incident narratives. The classifier reads the `Final Narrative` field and tags each incident into a safety hazard family such as falls, struck-by, caught-in/between, burns/fire, vehicle/transport, chemical exposure, or overexertion.

The output is a static case report, not a dashboard. The goal is to show how unstructured safety text can be turned into a triage layer for safety teams.

## Dataset

Source: OSHA Severe Injury Reports  
Period used: January 2015 through November 2025  
Rows analyzed: 105,996

The raw OSHA ZIP/CSV is not committed to the repository. It can be downloaded from OSHA's Severe Injury Report dashboard.

## Results

- 90.4% of narratives were tagged into a hazard family.
- 71.9% agreement with OSHA coded event family where comparison was possible.
- Falls were the largest text-tagged hazard group.
- Caught-in / between incidents had the highest amputation rate among major hazard groups.
- Manufacturing had the highest severe injury volume and amputation count in the sample.

## Skills shown

- Python
- pandas / NumPy
- NLP text cleaning
- Rule-based text classification
- Model validation against coded labels
- Public data analysis
- Safety analytics
- Static BI/report design

## Project structure

```text
analysis/       Python code for cleaning, tagging, validation, and chart exports
data/processed/ Aggregated outputs used by the report
docs/           Method notes and metric definitions
nlp_report/     Published HTML/CSS case report
assets/         Generated charts and screenshots
```

## Run locally

```bash
python analysis/build_osha_nlp_report.py
```

The script expects the OSHA CSV in:

```text
data/raw/January2015toNovember2025.csv
```
