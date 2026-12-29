# Justification et traçabilité du processus RGPD — POC Triage CHSA

## 1. Périmètre et origine des données
- **Absence de données patients réelles du CHSA** : aucune donnée nominative ou dossier issu du SI du Centre Hospitalier Saint-Aurélien n'est utilisé dans l'entraînement de ce POC.
- **Sources publiques / académiques** :
  - **SFT** (`sft_assembled.jsonl`, cible ~5 000 paires FR/EN) : *FrenchMedMCQA* (FR), *MedQuAD* (EN), *MEDIQA_Task3* (EN).
  - **DPO** : *UltraMedical-Preference* (750 paires EN) et sous-ensemble isolé de *FrenchMedMCQA* (112 paires FR), sans génération synthétique ni inflation artificielle.
- **Isolation des évaluations** : `dev.json`, `test.json` et le jeu d'évaluation clinique (`eval_clinical`) restent exclus des ensembles d'entraînement.

## 2. Principes RGPD appliqués
- **Minimisation** : conservation des seuls champs nécessaires à l'instruction, à la réponse ou à la préférence (`prompt`, `response`, `chosen`, `rejected`) et aux métadonnées techniques (`id`, `group_id`, `lang`, `source`, `license`).
- **Anonymisation bilingue en amont** : traitement via le script d'anonymisation Presidio (`AnalyzerEngine` + `AnonymizerEngine`) :
  - **Routage par langue** : moteurs spaCy distincts pour le français (`fr_core_news_md` / repli `lg`) et l'anglais (`en_core_web_sm` / `md` / `lg`), avec détection de langue sécurisée (`lang` explicite ou repli `langdetect` -> `fr`).
  - **Passe croisée** : vérification complémentaire des motifs structurés (téléphones FR/internationaux, e-mails) sur les textes anglophones.
  - **Entités ciblées** : `PERSON` (seuil élevé), `PHONE_NUMBER`, `EMAIL_ADDRESS`, `US_SSN` (côté EN), et `LOCATION` contrôlé par drapeau/seuil (désactivable par défaut sur les corpus académiques pour éviter les faux positifs).
  - **Stratégie** : remplacement par balises (`<PATIENT>`, `<TEL>`, `<EMAIL>`, `<LIEU>`, `<ANONYME>`).
- **Préservation du signal clinique** : protection des options QCM, des segments liés par tiret, des suffixes biomédicaux FR/EN, des caches/lexiques sous `data/lexicons/` et des *allowlists* locales.

## 3. Contrôle qualité et limites connues
- **Contrôle automatisé** : vérification post-masquage (e-mails, téléphones, entités NER résiduelles) et audit sur échantillon avant/après pour confirmer l'absence de PII tout en préservant la lisibilité clinique.
- **Asymétrie DPO FR/EN** : le ratio réel (750 EN / 112 FR) est conservé et documenté ; les métriques FR et EN doivent être rapportées séparément.
- **Champs cliniques** : `symptoms`, `history`, `vitals` et `confidence_level` restent vides ou `null` lorsqu'ils ne sont pas explicitement extraits de la source.

## 4. Auditabilité et passage à l'échelle
- **Traçabilité** : conservation du script d'anonymisation, des lexiques/caches sous `data/lexicons/` et des fichiers figés sous `data/processed/` (sans modifier `data/raw/`).
- **Prérequis production CHSA** : toute intégration future de cas cliniques hospitaliers exige un hébergement souverain, un contrôle d'accès strict, une journalisation dédiée et la validation du DPO / de la direction médicale.