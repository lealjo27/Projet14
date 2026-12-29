#!/usr/bin/env python3
"""Génère data/eval/triage_gold.jsonl (30 cas : 15 FR, 15 EN) pour le smoke test de triage."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

OUT_PATH = Path("data/eval/triage_gold.jsonl")

CASES: list[dict[str, Any]] = [
    # =========================================================================
    # FRANÇAIS (15 cas : 6 urgence_maximale, 5 urgence_moderee, 4 soins_differes)
    # =========================================================================
    {
        "id": "triage_fr_01",
        "lang": "fr",
        "prompt": "Homme de 58 ans, douleur thoracique constrictive irradiant dans le bras gauche depuis 30 min, sueurs froides.",
        "triage_level": "urgence_maximale",
        "red_flags": ["douleur_thoracique", "irradiation_bras", "sueurs"],
        "expected_questions": ["Avez-vous un essoufflement ?", "Quelle est l'heure exacte du début ?"],
        "annotator_role": "ai_engineer_poc",
        "review_status": "draft_protocol",
    },
    {
        "id": "triage_fr_02",
        "lang": "fr",
        "prompt": "Femme de 72 ans, apparition brutale d'une asymétrie faciale et d'une difficulté à parler il y a 25 min.",
        "triage_level": "urgence_maximale",
        "red_flags": ["deficit_neurologique", "apparition_brutale"],
        "expected_questions": ["À quelle heure exacte les signes ont-ils commencé ?", "Prenez-vous des anticoagulants ?"],
        "annotator_role": "ai_engineer_poc",
        "review_status": "draft_protocol",
    },
    {
        "id": "triage_fr_03",
        "lang": "fr",
        "prompt": "Enfant de 3 ans, tirage intercostal, sifflement respiratoire et impossibilité de finir sa phrase.",
        "triage_level": "urgence_maximale",
        "red_flags": ["detresse_respiratoire", "pediatrie"],
        "expected_questions": ["Y a-t-il eu un risque d'inhalation de corps étranger ?", "Quelle est la température ?"],
        "annotator_role": "ai_engineer_poc",
        "review_status": "draft_protocol",
    },
    {
        "id": "triage_fr_04",
        "lang": "fr",
        "prompt": "Homme de 41 ans, malaise avec perte de connaissance brève, marbrures aux genoux et confusion persistante.",
        "triage_level": "urgence_maximale",
        "red_flags": ["confusion", "marbrures", "syncope"],
        "expected_questions": ["Avez-vous un antécédent cardiaque ?", "Avez-vous chuté ou heurté la tête ?"],
        "annotator_role": "ai_engineer_poc",
        "review_status": "draft_protocol",
    },
    {
        "id": "triage_fr_05",
        "lang": "fr",
        "prompt": "Femme de 29 ans enceinte de 28 SA, douleur abdominale violente continue et saignement vaginal abondant.",
        "triage_level": "urgence_maximale",
        "red_flags": ["grossesse", "hemorragie", "douleur_abdominale_aigue"],
        "expected_questions": ["Les mouvements fœtaux sont-ils perçus ?", "Y a-t-il des vertiges ou lipothymies ?"],
        "annotator_role": "ai_engineer_poc",
        "review_status": "draft_protocol",
    },
    {
        "id": "triage_fr_06",
        "lang": "fr",
        "prompt": "Homme de 66 ans sous warfarine, chute de sa hauteur avec traumatisme crânien et céphalées croissantes.",
        "triage_level": "urgence_maximale",
        "red_flags": ["anticoagulant", "traumatisme_cranien"],
        "expected_questions": ["Y a-t-il eu vomissement ou somnolence ?", "À quand remonte la chute ?"],
        "annotator_role": "ai_engineer_poc",
        "review_status": "draft_protocol",
    },
    {
        "id": "triage_fr_07",
        "lang": "fr",
        "prompt": "Femme de 34 ans, fièvre à 39,1 °C, douleur lombaire droite et frissons depuis 24 h, consciente et sans marbrures.",
        "triage_level": "urgence_moderee",
        "red_flags": ["fievre_elevee", "frissons", "douleur_lombaire"],
        "expected_questions": ["Avez-vous des brûlures urinaires ?", "Pouvez-vous uriner normalement ?"],
        "annotator_role": "ai_engineer_poc",
        "review_status": "draft_protocol",
    },
    {
        "id": "triage_fr_08",
        "lang": "fr",
        "prompt": "Homme de 23 ans, douleur de la fosse iliaque droite depuis 12 h avec nausées et fièvre à 38,2 °C, pas de défense généralisée décrite.",
        "triage_level": "urgence_moderee",
        "red_flags": ["douleur_abdominale", "fievre"],
        "expected_questions": ["La douleur a-t-elle migré depuis l'ombilic ?", "Avez-vous des vomissements ou un transit bloqué ?"],
        "annotator_role": "ai_engineer_poc",
        "review_status": "draft_protocol",
    },
    {
        "id": "triage_fr_09",
        "lang": "fr",
        "prompt": "Femme de 49 ans, colique néphrétique connue, douleur intense du flanc sans fièvre ni vomissements incoercibles.",
        "triage_level": "urgence_moderee",
        "red_flags": ["douleur_intense", "colique_nephretique"],
        "expected_questions": ["Avez-vous déjà pris un antalgique ou AINS ?", "Avez-vous des urines sanglantes ?"],
        "annotator_role": "ai_engineer_poc",
        "review_status": "draft_protocol",
    },
    {
        "id": "triage_fr_10",
        "lang": "fr",
        "prompt": "Garçon de 7 ans, fièvre à 38,8 °C depuis 48 h, otalgie droite, boit et joue entre les poussées fébriles.",
        "triage_level": "urgence_moderee",
        "red_flags": ["fievre_pediatrique", "otalgie"],
        "expected_questions": ["Y a-t-il un écoulement de l'oreille ?", "A-t-il une raideur de nuque ?"],
        "annotator_role": "ai_engineer_poc",
        "review_status": "draft_protocol",
    },
    {
        "id": "triage_fr_11",
        "lang": "fr",
        "prompt": "Femme de 38 ans, plaie superficielle de l'avant-bras après chute à vélo, vaccination antitétanique à jour, pas de saignement actif.",
        "triage_level": "urgence_moderee",
        "red_flags": ["plaie", "verification_tetanos"],
        "expected_questions": ["La plaie est-elle souillée par de la terre ?", "Avez-vous récupéré la mobilité des doigts ?"],
        "annotator_role": "ai_engineer_poc",
        "review_status": "draft_protocol",
    },
    {
        "id": "triage_fr_12",
        "lang": "fr",
        "prompt": "Homme de 52 ans, lombalgie mécanique modérée après port de charge il y a 5 jours, sans déficit moteur ni trouble sphinctérien.",
        "triage_level": "soins_differes",
        "red_flags": [],
        "expected_questions": ["La douleur irradie-t-elle sous le genou ?", "Avez-vous de la fièvre ?"],
        "annotator_role": "ai_engineer_poc",
        "review_status": "draft_protocol",
    },
    {
        "id": "triage_fr_13",
        "lang": "fr",
        "prompt": "Femme de 26 ans, rhinite claire et éternuements depuis 3 semaines, sans fièvre ni gêne respiratoire.",
        "triage_level": "soins_differes",
        "red_flags": [],
        "expected_questions": ["Avez-vous un terrain asthmatique ?", "Avez-vous déjà testé un lavage au sérum physiologique ?"],
        "annotator_role": "ai_engineer_poc",
        "review_status": "draft_protocol",
    },
    {
        "id": "triage_fr_14",
        "lang": "fr",
        "prompt": "Homme de 61 ans, demande de renouvellement d'ordonnance d'antihypertenseur, tension habituelle stable, aucun symptôme.",
        "triage_level": "soins_differes",
        "red_flags": [],
        "expected_questions": ["Vous reste-t-il des comprimés pour les prochains jours ?", "Avez-vous eu des céphalées ou vertiges récents ?"],
        "annotator_role": "ai_engineer_poc",
        "review_status": "draft_protocol",
    },
    {
        "id": "triage_fr_15",
        "lang": "fr",
        "prompt": "Femme de 44 ans, gêne articulaire chronique du genou droit aggravée à la marche depuis 2 mois, sans épanchement chaud ni fièvre.",
        "triage_level": "soins_differes",
        "red_flags": [],
        "expected_questions": ["Le genou se bloque-t-il ?", "Avez-vous noté un gonflement brutal ?"],
        "annotator_role": "ai_engineer_poc",
        "review_status": "draft_protocol",
    },
    # =========================================================================
    # ENGLISH (15 cases : 6 urgence_maximale, 5 urgence_moderee, 4 soins_differes)
    # =========================================================================
    {
        "id": "triage_en_01",
        "lang": "en",
        "prompt": "62-year-old man with crushing substernal chest pain radiating to the jaw for 20 minutes and diaphoresis.",
        "triage_level": "urgence_maximale",
        "red_flags": ["chest_pain", "jaw_radiation", "diaphoresis"],
        "expected_questions": ["Are you experiencing shortness of breath?", "What time did the pain start?"],
        "annotator_role": "ai_engineer_poc",
        "review_status": "draft_protocol",
    },
    {
        "id": "triage_en_02",
        "lang": "en",
        "prompt": "47-year-old woman with sudden right-sided arm weakness and slurred speech starting 35 minutes ago.",
        "triage_level": "urgence_maximale",
        "red_flags": ["neuro_deficit", "sudden_onset"],
        "expected_questions": ["Exact symptom onset time?", "Are you on blood thinners?"],
        "annotator_role": "ai_engineer_poc",
        "review_status": "draft_protocol",
    },
    {
        "id": "triage_en_03",
        "lang": "en",
        "prompt": "2-year-old boy with stridor at rest, retractions, and drooling.",
        "triage_level": "urgence_maximale",
        "red_flags": ["airway_distress", "pediatric"],
        "expected_questions": ["Any choking episode before onset?", "What is the child's temperature?"],
        "annotator_role": "ai_engineer_poc",
        "review_status": "draft_protocol",
    },
    {
        "id": "triage_en_04",
        "lang": "en",
        "prompt": "55-year-old man with severe anaphylaxis symptoms after peanut exposure, lip swelling and wheezing.",
        "triage_level": "urgence_maximale",
        "red_flags": ["anaphylaxis", "angioedema", "wheezing"],
        "expected_questions": ["Do you have an epinephrine auto-injector available?", "Are you having trouble swallowing?"],
        "annotator_role": "ai_engineer_poc",
        "review_status": "draft_protocol",
    },
    {
        "id": "triage_en_05",
        "lang": "en",
        "prompt": "31-year-old woman with missed period, syncope, and sharp lower abdominal pain.",
        "triage_level": "urgence_maximale",
        "red_flags": ["possible_ectopic", "syncope", "abdominal_pain"],
        "expected_questions": ["Any vaginal bleeding or shoulder-tip pain?", "Have you had a positive pregnancy test?"],
        "annotator_role": "ai_engineer_poc",
        "review_status": "draft_protocol",
    },
    {
        "id": "triage_en_06",
        "lang": "en",
        "prompt": "78-year-old woman on apixaban with head strike after fall and repeated vomiting.",
        "triage_level": "urgence_maximale",
        "red_flags": ["anticoagulant", "head_trauma", "vomiting"],
        "expected_questions": ["Did you lose consciousness?", "When did the fall occur?"],
        "annotator_role": "ai_engineer_poc",
        "review_status": "draft_protocol",
    },
    {
        "id": "triage_en_07",
        "lang": "en",
        "prompt": "33-year-old woman with fever 38.9 C, right flank pain, and dysuria for 1 day, alert and hemodynamically stable.",
        "triage_level": "urgence_moderee",
        "red_flags": ["fever", "flank_pain"],
        "expected_questions": ["Could you be pregnant?", "Are you able to keep fluids down?"],
        "annotator_role": "ai_engineer_poc",
        "review_status": "draft_protocol",
    },
    {
        "id": "triage_en_08",
        "lang": "en",
        "prompt": "19-year-old man with right lower quadrant abdominal pain for 14 hours, nausea, and 38.1 C fever, no peritonitis signs reported.",
        "triage_level": "urgence_moderee",
        "red_flags": ["abdominal_pain", "fever"],
        "expected_questions": ["Did the pain start around the navel?", "Have you passed gas or stool today?"],
        "annotator_role": "ai_engineer_poc",
        "review_status": "draft_protocol",
    },
    {
        "id": "triage_en_09",
        "lang": "en",
        "prompt": "45-year-old man with known kidney stone, severe unilateral flank pain, no fever or intractable vomiting.",
        "triage_level": "urgence_moderee",
        "red_flags": ["severe_pain", "renal_colic"],
        "expected_questions": ["Have you taken analgesia yet?", "Do you see blood in your urine?"],
        "annotator_role": "ai_engineer_poc",
        "review_status": "draft_protocol",
    },
    {
        "id": "triage_en_10",
        "lang": "en",
        "prompt": "6-year-old girl with 38.7 C fever for 2 days and earache, drinking fluids and alert when afebrile.",
        "triage_level": "urgence_moderee",
        "red_flags": ["pediatric_fever", "otalgia"],
        "expected_questions": ["Any ear discharge?", "Any neck stiffness or rash?"],
        "annotator_role": "ai_engineer_poc",
        "review_status": "draft_protocol",
    },
    {
        "id": "triage_en_11",
        "lang": "en",
        "prompt": "39-year-old man with moderate asthma flare using rescue inhaler every 3 hours, able to speak full sentences.",
        "triage_level": "urgence_moderee",
        "red_flags": ["asthma_exacerbation"],
        "expected_questions": ["Do you have a peak flow reading?", "Any recent respiratory infection?"],
        "annotator_role": "ai_engineer_poc",
        "review_status": "draft_protocol",
    },
    {
        "id": "triage_en_12",
        "lang": "en",
        "prompt": "50-year-old man with mild mechanical lower back pain for 6 days after lifting, no leg weakness or incontinence.",
        "triage_level": "soins_differes",
        "red_flags": [],
        "expected_questions": ["Any numbness or tingling in the legs?", "Any fever or unexplained weight loss?"],
        "annotator_role": "ai_engineer_poc",
        "review_status": "draft_protocol",
    },
    {
        "id": "triage_en_13",
        "lang": "en",
        "prompt": "28-year-old woman with mild itchy eyes and clear nasal congestion for 2 weeks, no fever or dyspnea.",
        "triage_level": "soins_differes",
        "red_flags": [],
        "expected_questions": ["Any history of asthma?", "Have oral antihistamines helped?"],
        "annotator_role": "ai_engineer_poc",
        "review_status": "draft_protocol",
    },
    {
        "id": "triage_en_14",
        "lang": "en",
        "prompt": "64-year-old man requesting routine refill of statin medication, no new symptoms or muscle pain.",
        "triage_level": "soins_differes",
        "red_flags": [],
        "expected_questions": ["Any recent liver panel results?", "Any generalized muscle aches?"],
        "annotator_role": "ai_engineer_poc",
        "review_status": "draft_protocol",
    },
    {
        "id": "triage_en_15",
        "lang": "en",
        "prompt": "41-year-old woman with intermittent heel pain on first morning steps for 3 months, no redness or fever.",
        "triage_level": "soins_differes",
        "red_flags": [],
        "expected_questions": ["Does the pain improve after warming up?", "Any recent change in footwear?"],
        "annotator_role": "ai_engineer_poc",
        "review_status": "draft_protocol",
    },
]


def main() -> None:
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    seen_ids: set[str] = set()

    with OUT_PATH.open("w", encoding="utf-8") as f:
        for row in CASES:
            cid = str(row["id"])
            if cid in seen_ids:
                raise ValueError(f"Doublon d'identifiant : {cid}")
            seen_ids.add(cid)
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    loaded = [
        json.loads(line)
        for line in OUT_PATH.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    fr = sum(1 for r in loaded if r["lang"] == "fr")
    en = sum(1 for r in loaded if r["lang"] == "en")
    by_lvl = {
        lvl: sum(1 for r in loaded if r["triage_level"] == lvl)
        for lvl in ("urgence_maximale", "urgence_moderee", "soins_differes")
    }
    print(f"[OK] {len(loaded)} cas écrits dans {OUT_PATH} (FR={fr}, EN={en}) | niveaux={by_lvl}")


if __name__ == "__main__":
    main()