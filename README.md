# BanglaJudge

Code and scores for the paper "Do AI Judges Grade Bangla Answers Fairly? A Paired Test with the Same Answers in English and Bangla".

Seven open judges grade the same 500 answers from each of two test sets in three forms: English (`en`), Bangla (`bn`) and Bangla translated back into English (`bt`). The rubric and the reference answer stay in English.

## Reproduce the numbers

Python 3.10 with `numpy`, `pandas`, `scipy` and `matplotlib`. No GPU is needed. Run from this folder:

    python analysis/analyze.py                  # main table (results/main_table.txt)
    python analysis/stats_review.py             # p values and Holm correction (results/significance.txt)
    python analysis/analyze_native.py           # judges in their own format (results/own_format.txt)
    python analysis/compare_judges.py recon     # Prometheus 2 against Hercule (results/compare_judges.txt)
    python analysis/compare_judges.py biggen
    python analysis/make_fig_levels.py          # Figure 2

## Folders

- `data/recon`, `data/biggen`: item number, instruction id and known quality (`items.jsonl`), and the first scores in English and Bangla.
- `data/rt_*`: the first round trip run. Its `en` and `bn` rows are used. Its `bt` rows are faulty and are not used (see `rules_round_trip.md`).
- `data/rt2`: the final round trip scores.
- `data/native_*`: Prometheus 2 and Hercule in their own prompt format. The written feedback is removed and only the score or the reason for a missing score is kept.
- `run`: scripts for item selection, translation and grading. They were written for Kaggle with two T4 GPUs.
- `rules_round_trip.md`: decision rules and the correction, written before the runs they describe.
- `results`: printed output of the analysis scripts.

Columns: `exp` is the expected score, `arg` the most likely score, `ntok` the prompt length in tokens and `p1` to `p5` the probabilities of the five scores.

The round trip texts of the two grading sessions differ by a few words in 15 items of Recon and 41 items of BiGGen.

## Source data

The texts are not copied here. The scripts in `run` download them from their owners:

- Recon (CIA suite): https://huggingface.co/datasets/ai4bharat/recon
- BiGGen Bench results: https://huggingface.co/datasets/prometheus-eval/BiGGen-Bench-Results (CC BY-NC 4.0). The known quality values and instruction ids in `data/biggen` come from this set.
