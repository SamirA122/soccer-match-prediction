# Predicting English Football Match Outcomes
A reproducible three-class classification study using Football-Data.co.uk.
## Run
Python 3.10+ recommended.
```sh
pip install -r requirements.txt
python run.py
```
The script downloads 40 season/division CSVs if absent, constructs ten pre-match features, trains two classifiers and a baseline, and writes results.json and four PNG charts. The dataset is not redistributed; original files are publicly available at https://football-data.co.uk/data.php.
Training: 2015/16–2022/23. Testing: 2023/24–2024/25.
Results use an online historical feature update after each match date; model weights remain fixed.
AI assistance: ChatGPT helped generate the pipeline, execute experiments, and draft the accompanying report.
