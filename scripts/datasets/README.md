# Dataset preparation

Reproduce the experiment datasets from the repository root after
[installing the package](../../README.md#setup).
Datasets go under `datasets/` by default. To change that location, set
`DATASET_PREFIX` in `.env` and reload it.

## Natural Questions (NQ)

Custom evaluation subset of Natural Questions.

```bash
bash scripts/datasets/get_nq.sh
```

## BioASQ

Sign in and download the **Task 14b training dataset** ZIP. You also need
the `pubmed_records.jsonl` file saved for the original experiment.
[BioASQ participant area](https://participants-area.bioasq.org/datasets/) ·
[Training dataset download](https://participants-area.bioasq.org/Tasks/14b/trainingDataset/)

```bash
bash scripts/datasets/get_bioasq.sh \
    --archive /path/to/BioASQ-training14b.zip \
    --pubmed-records /path/to/pubmed_records.jsonl
```

The experiment uses a custom set of training questions that excludes the
`summary` question type.

## NewsQA

Custom test subset with a single consensus answer per question.

```bash
bash scripts/datasets/get_newsqa.sh
```

## COVID-QA

Custom evaluation using all source questions.

```bash
bash scripts/datasets/get_covid_qa.sh
```
