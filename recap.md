1.Assemblage : 
Créé data/processed/sft_assembled.jsonl  ( 5000 lignes)
Créé data/processed/dpo_assembled.jsonl ( 862 lignes )
Genere les 2 corpus 

2. RGPD : 
Créé sft_rgpd.jsonl et dpo_rgpd.jsonl
Source lang prompt response quality_score sft_id

3. normalisation et validation du schema : 
prend les fichiers rgpd et normalise le format 

cd /home/jo/Documents/uv/Projet_14

.venv/bin/python scripts/normalisation/normalize_jsonl.py \
  --input data/processed/sft_assembled_anon.jsonl \
  --output data/processed/sft_normalized_rgpd.jsonl \
  --kind sft

.venv/bin/python scripts/normalisation/normalize_jsonl.py \
  --input data/processed/dpo_assembled_anon.jsonl \
  --output data/processed/dpo_normalized_rgpd.jsonl \
  --kind dpo
  

4. split de jeu de données

cd /home/jo/Documents/uv/Projet_14

.venv/bin/python scripts/preparation_donnees/split_dataset.py \
  --sft data/processed/sft_normalized_rgpd.jsonl \
  --dpo data/processed/dpo_normalized_rgpd.jsonl \
  --output-dir data/processed/splits \
  --group-key group_id \
  --seed 42

5.  SFT & LORA
Produire l'adaptateur LORA medical 
gele les poids de base et entraine de petites matrices supplémentaires , ecrit le livrable sft : 
adaptateur et tokenizer

6. generation triage_preds sur base, sft et dpo
depuis colab

7. comparaison des scores base, sft et dpo 

colab
  
  
7. evaluation ragas

cd /home/jo/Documents/uv/Projet_14
.venv-mlflow/bin/python scripts/eval_ragas/eval_ragas_to_mlflow.py \
  --gold data/eval/triage_gold.jsonl \
  --preds-dir outputs/eval_comparison \
  --model qwen2.5:3b \
  --max-rows-per-lang 15
cat outputs/eval_comparison/ragas_scores.json

8. import_clean_mlflow.
( changer le prefix avant )

.venv-mlflow/bin/python scripts/tracking_mlflow/import_clean_mlflow.py --prefix V1 --force
