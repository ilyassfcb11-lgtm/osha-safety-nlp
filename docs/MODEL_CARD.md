# Model Card

## Model

Rule-based NLP classifier for OSHA severe injury narratives.

## Input

`Final Narrative` from the OSHA Severe Injury Report dataset.

## Output

One hazard family per incident:

- Falls
- Struck by
- Caught in / between
- Burns / fire
- Vehicle / transport
- Chemical / exposure
- Overexertion / strain
- Other / unclear

## Validation

The text tag is compared with a simplified hazard family derived from OSHA's coded `EventTitle`.

Current result:

- Text coverage: 90.4%
- Comparable records: 90,190
- Agreement with OSHA event family: 71.9%

## Intended use

This model is meant for triage and exploration. It helps group incident narratives quickly so a safety team can review patterns faster.

## Not intended for

This model should not replace OSHA coding, compliance decisions, legal review, or a full safety investigation.

## Main limitation

Many incident narratives contain more than one hazard. This prototype assigns only one primary family.
