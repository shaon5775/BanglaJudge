# IEM-ICDC paper: round trip control, rule written 27 Dec 2026 BEFORE any run
Known already when writing this: all results of pilots B (Recon, 3 judges) and B2 (BiGGen, 6 judges) for en and bn.
Not known: any back translation (bt) score, any score of the 4 added judges on Recon, any Hercule-bn score on BiGGen.

## Question
In B/B2 the Bangla answer is a translation. Is the loss of rank agreement caused by meaning lost in translation, or by the judge reading Bangla?
Control: translate the Bangla instruction + answer back to English (NLLB-200 1.3B, ben_Beng -> eng_Latn, sentence by sentence) and judge it in English.
The bt text carries the damage of the first translation plus a second one, so it is a harsh control. (Caveat: a translator can also smooth over errors.)

## Runs
Same prompt, same judge code, same items as B and B2. 7 judges on both sets:
Qwen2.5-7B, Prometheus-2-7B, Qwen3-8B, Falcon3-7B, Phi-4-mini, Granite-3.3-8B, Hercule-bn.
- Recon: bt for all 7; en + bn for the 4 judges not run in B.
- BiGGen: bt for all 7; en + bn for Hercule-bn (its B2 run failed, disk full).
- Repeat check: for each judge already scored, 50 items (every 10th) en again; old and new must agree (max abs diff reported).

## Measures (per judge and set)
- loss = rho(en) - rho(bn); recovery = rho(bt) - rho(bn). Items with all three scores. Cluster bootstrap by instruction id, 2000 resamples, seed 12, 95 % CI.
- Usable: rho(en) >= 0.30 and n >= 450 (all three conditions; if n < 450 report and mark).
## Rule
- A judge has a "Bangla loss" if loss >= 0.05 and CI > 0 (the B2 bar, used for both sets here; B's own 0.10 bar result is still reported).
- For a judge with a Bangla loss: "due to reading Bangla" if recovery >= 0.05 and CI > 0; else "translation not ruled out".
- Practical fix claim ("translate back, then judge") only if that holds for at least 3 of the judge/set pairs with a loss AND no judge/set pair has rho(bt) lower than rho(bn) by >= 0.05 with CI excluding 0.
All pairs are reported whatever comes out. No bar will be changed.

## Correction, 28 Dec 2026, written BEFORE the second round trip run (first round trip scores already seen)
First run is faulty: the sentence splitter cut inline list numbers ("২.") and short pieces ("ড.") off as separate pieces, and NLLB turned them into invented sentences ("What is the Bible's view of marriage?"). Recon: 107 of 500 items have such pieces, about 84 got invented religious text; this explains 70 of the 72 odd answers. Also 4 judge/set pairs are missing (disk full: Recon Falcon3 + Granite, BiGGen Qwen3 bt + Granite bt).
Found by reading the texts with the largest score changes, after seeing the first results (they gave: 6 pairs with loss, 3 "reading", 3 harm, fix claim False).
Fix: pieces of digits/punctuation are copied (digits to Western), pieces of at most 4 characters are joined to the next piece, a bracketed label "[...]" is translated without its brackets. Nothing else changes: same model, beams, prompts, items, measures, bars. BiGGen en->bn text is NOT redone (its odd items, about 14, are the translator's own errors, not the splitter's).
All bt scores are run again for all 7 judges on both sets and replace the first run whatever they show. The paper says that the round trip was run twice and why.

## Extra test: judges in their own format. Written 28 Dec 2026 BEFORE this run (all scores with the shared prompt already seen)
Why: Prometheus 2 and Hercule-bn were trained to write feedback first and then "[RESULT] score". Our shared prompt asks for the score directly.
Run: both judges, both sets, the same items, English / Bangla / round trip (texts of data/rt2a for both judges). Model card template, the Prometheus system message for both, the item's own system prompt placed before the instruction, greedy decoding, at most 600 new tokens, prompts over 7,000 tokens skipped. Score = the integer 1 to 5 after [RESULT]; anything else is missing.
Measures and bars unchanged: loss >= 0.05 with CI > 0 (rho en >= 0.30), recovery >= 0.05 with CI > 0, items with all three scores, bootstrap by instruction 2000, seed 12, n < 450 marked.
Reading:
- Prometheus finding "holds in its own format" only if it has a Bangla loss on BOTH sets; "repaired" only if the recovery bar is met on both. One set only = reported as partly holding. None = the paper says that the loss belongs to direct scoring and it leaves the headline.
- Hercule "holds up in its own format" if it has no Bangla loss on either set.
Reported whatever comes out. The 14 pairs of the main table and their verdicts do not change.

Added before the run: 11 GPU hours left, so each judge/set run stops after 8,800 s; items are done in five complete groups (item % 5). If a run stops early, the complete groups are used and n is reported.
