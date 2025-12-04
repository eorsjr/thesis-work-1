# thesis-work-1

This repository includes related codes and files to the Thesis Work titled "Investigating Anomalies of Large Language Models in Automated Workflows".

## Installation
`pip install -r requirements.txt`

## Create 1000 sentences file
`python ./generate_data.py`

## Run Translation Game scripts

### OpenAI
`python ./translation_game/openai_translation_game.py`

### LLaMA
`python ./translation_game/llama_translation_game.py`

## Run Translation Game analysis script

`python ./translation_game/translation_game_analysis.py`

## Run Ranking Task scripts

### OpenAI
`python ./ranking/openai_ranking.py`

### LLaMA
`python ./ranking/llama_ranking.py`

### Validate outputs
If you intend to confirm that the generated outputs are in the specified format, run the following command:

`python ./ranking/validator.py`

## Run Ranking Task analysis script

`python ./ranking/ranking_analysis.py`

## Sources
1000 english sentences: https://huggingface.co/datasets/agentlans/high-quality-english-sentences