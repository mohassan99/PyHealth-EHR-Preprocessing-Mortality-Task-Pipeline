# PyHealth EHR Preprocessing and Mortality Task Pipeline

## Overview
Takes raw, multi-table EHR data and turns it into structured, ML-ready samples using the `pyhealth` library, then defines a custom mortality-prediction task on top of it.

## Dataset loading
- Loads a synthetic MIMIC-III dataset (`DIAGNOSES_ICD`, `PRESCRIPTIONS`, `PROCEDURES_ICD` tables) via `pyhealth.datasets.MIMIC3Dataset`, mapping ICD9CM diagnosis codes to CCSCM for downstream modeling.
- Also loads an OMOP-CDM formatted dataset (`condition_occurrence`, `procedure_occurrence`, `drug_exposure`) via `pyhealth.datasets.OMOPDataset`, showing the same loading pattern against a different, standardized schema. The custom task below is defined and run on the MIMIC-III dataset only.

## Task definition
Built a custom mortality-prediction task function (not the library's built-in one) that, for each patient, walks consecutive visit pairs and:
- Labels each sample using the next visit's discharge status (a status other than 0 or 1 is labeled 0)
- Uses only `PROCEDURES_ICD` and `PRESCRIPTIONS` codes as features for the current visit
- Drops any visit with empty procedures or empty prescriptions, so the model never trains on a sample with missing feature data

The result is a flat list of `{visit_id, patient_id, prescriptions, procedures, label}` samples, ready to feed into any downstream classifier.

## Why this matters
Raw EHR data lives across multiple tables with irregular visit counts per patient and inconsistent coding. Before any model can be trained, someone has to decide what a "sample" even is (here, a visit paired with its outcome at the next visit), what fields become features, and what to do with incomplete records. This pipeline makes those decisions explicit and enforces them consistently, which is the part of an EHR ML project that determines whether the resulting model is trustworthy, not just whether it fits.
