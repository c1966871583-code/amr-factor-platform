# AMR Factor Platform Collaborator Guide

This repository contains the shared AMR factor registration, classification, input-contract, and price-volume evaluation foundation. It is intended to let price-volume, financial, and macro factor work converge on the same public interfaces.

## Current scope

The common factor categories are:

- `price_volume`
- `financial`
- `macro`

The shared input contracts live in `backend/amr/evaluation_input_contract.py`:

- `FactorType`
- `FactorRecord`
- `PriceVolumeBatch`
- `FinancialBatch`
- `MacroBatch`
- `ForwardReturnBatch`
- `EvaluationInputBundle`

The AMR API is registered from `backend/factor_lab_api.py`. Factor registration and lookup use the `/api/factors` endpoints exposed by the AMR blueprint.

The price-volume path includes validation, alignment, group-return, IC/statistical, stability, and forward-return building blocks. Financial- and macro-specific effectiveness engines are not complete yet; collaborators should reuse the shared contracts and add domain-specific logic behind those contracts.

## Integration rules

1. Reuse the existing category values and contract field names. Do not introduce synonyms for an existing public field.
2. Treat factor formulas and code as data only. The API must not execute arbitrary submitted code.
3. Keep provider-specific loading separate from evaluation logic.
4. Do not couple evaluation code to Supabase, network calls, or a machine-specific filesystem path.
5. The manual CSV provider is a reference/sample provider. It is not a complete all-factor Supabase connector.
6. Keep runtime evidence, generated JSON, logs, caches, and private samples out of Git.

## Local setup and verification

Install the factor-lab dependencies from `requirements-factor-lab.txt`, then run:

```powershell
python -m pytest --ignore=examples --ignore=submissions -v --tb=short
```

The optional real-sample CSV test uses an environment variable instead of a private absolute path:

```powershell
$env:AMR_REFERENCE_SAMPLE_CSV = "<path-to-reference-sample.csv>"
python -m pytest tests/test_manual_csv_provider.py -q
```

When the variable is absent or the file does not exist, only that optional reference-sample test is skipped.

## Collaboration boundary

Publish source code, tests, dependency declarations, license information, and this guide. Do not publish local governance documents, shared-control files, runtime evidence directories, secrets, private datasets, or machine-specific paths.

Before proposing integration, report:

- the exact files changed;
- the targeted and full test results;
- any new public contract or field;
- any remaining dependency on unfinished financial or macro evaluation work.
