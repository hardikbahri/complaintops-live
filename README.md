# ComplaintOps Live

A daily check on whether the world my [ComplaintOps](https://github.com/hardikbahri/complaintops) complaint-triage model was trained on still looks like the world it would serve.

ComplaintOps classifies US consumer financial complaints into 24 product + issue classes (DistilBERT + LoRA, int8 ONNX, [on Hugging Face](https://huggingface.co/hb-007/complaintops-distilbert-lora-onnx)). Background in the article: [My LLM was confident 99% of the time. It was right 39% of the time.](https://medium.com/@hardik.bahri/my-llm-was-confident-99-of-the-time-it-was-right-39-of-the-time-84c6fc2e34f3)

Every morning a GitHub Actions job:

1. counts the complaints the CFPB received 15 days earlier (late publications have landed by then), by product and issue, from the [public complaint API](https://cfpb.github.io/api/ccdb/),
2. maps every product + issue onto the model's 24 classes, with the same mapping used in training and the class list read from the model's `classes.json`,
3. measures **coverage** (share of complaints the model has a class for) and **label drift** (PSI of the class mix against a 28-day reference window),
4. commits the day's counts, a short report and this dashboard.

Why labels and not predictions: the CFPB has stopped publishing complaint narratives in its public data, so there is no new text to run the model on. The product and issue the consumer picks are still published, and they are exactly what the model predicts. A drop in coverage means new kinds of complaints the model can't name; a rising PSI means the class mix (and the priors behind the model's calibration offsets) has moved, which is the signal to re-check thresholds or retrain.

Reports below are generated automatically by the daily job.

## Dashboard

<!-- LIVE:START -->
**Last run:** 2026-12-26 | **Latest receipt date checked:** 2026-12-11 | **Status:** OK

Reference window: complaints received 2026-09-29 to 2026-10-26 (677,358 complaints, 98.2% covered by the model's classes).

![Trend](reports/trend.png)

| Received | Complaints | Coverage | PSI class mix | Largest class | Status |
| --- | --- | --- | --- | --- | --- |
| [2026-12-11](reports/2026-12-11.md) | 29,510 | 98.0% | 0.005 | Credit reporting / Dispute, accuracy or use of report (92.3%) | OK |
| [2026-12-10](reports/2026-12-10.md) | 31,752 | 98.0% | 0.005 | Credit reporting / Dispute, accuracy or use of report (92.8%) | OK |
| [2026-12-09](reports/2026-12-09.md) | 31,296 | 98.2% | 0.005 | Credit reporting / Dispute, accuracy or use of report (93.0%) | OK |
| [2026-12-08](reports/2026-12-08.md) | 29,239 | 98.3% | 0.006 | Credit reporting / Dispute, accuracy or use of report (93.4%) | OK |
| [2026-12-07](reports/2026-12-07.md) | 23,983 | 98.6% | 0.008 | Credit reporting / Dispute, accuracy or use of report (93.8%) | OK |
| [2026-12-06](reports/2026-12-06.md) | 6,809 | 96.8% | 0.025 | Credit reporting / Dispute, accuracy or use of report (88.6%) | OK |
| [2026-12-05](reports/2026-12-05.md) | 14,859 | 97.5% | 0.010 | Credit reporting / Dispute, accuracy or use of report (89.9%) | OK |
<!-- LIVE:END -->

## Daily model evaluation

The CFPB data no longer has complaint text, so the model is also checked another way: every day the published int8
ONNX model classifies 500 complaints sampled (seeded by the date) from the held-out test split, the newest 15% of the
ComplaintOps data that the model never trained on. This catches a broken model upload, a tokenizer mismatch or a slow
runtime within a day, and tracks CPU latency on a standard GitHub runner.

<!-- EVAL:START -->
**Latest (2026-12-26):** 500 held-out complaints, accuracy 84.0%, answered automatically 73.2% at 94.0% accuracy, 61.7 ms per request (p50, CPU).

![Evaluation trend](reports/eval_trend.png)

| Date | Accuracy | Auto-answered | Accuracy (auto) | p50 ms |
| --- | --- | --- | --- | --- |
| [2026-12-26](reports/eval/2026-12-26.md) | 84.0% | 73.2% | 94.0% | 61.7 |
| [2026-12-25](reports/eval/2026-12-25.md) | 82.4% | 67.6% | 95.3% | 18.7 |
| [2026-12-24](reports/eval/2026-12-24.md) | 81.4% | 69.4% | 92.5% | 15.9 |
| [2026-12-23](reports/eval/2026-12-23.md) | 83.2% | 74.6% | 93.8% | 34.2 |
| [2026-12-22](reports/eval/2026-12-22.md) | 84.8% | 67.4% | 96.4% | 62.4 |
| [2026-12-21](reports/eval/2026-12-21.md) | 84.6% | 68.4% | 96.8% | 10.1 |
| [2026-12-20](reports/eval/2026-12-20.md) | 84.2% | 69.6% | 94.0% | 18.6 |
<!-- EVAL:END -->

## Status rules

| Status | Meaning |
| --- | --- |
| OK | PSI below 0.10 and coverage within 5 points of the reference window |
| WATCH | PSI 0.10 to 0.25, or coverage 5 to 10 points below reference |
| ALERT | PSI above 0.25, or coverage more than 10 points below reference |
| LOW VOLUME | fewer than 200 complaints that day |

## Layout

- `monitor/run.py`: the daily job
- `monitor/labels.py`: maps CFPB product and issue to the model's classes (same mapping as training)
- `data/daily/`: one CSV per receipt date (product, issue, model class, complaint count)
- `reports/`: one markdown report per receipt date, plus `trend.png`
- `history.csv`: one row per receipt date
- `monitor/evaluate.py`, `eval_history.csv`, `reports/eval/`: the daily model evaluation
- `data/eval/test.jsonl.gz`: the held-out test split (CFPB public complaints, already redacted by the CFPB)
- `state/baseline.json`: the frozen reference window

Run it yourself: `pip install -r requirements.txt && python -m monitor.run`
