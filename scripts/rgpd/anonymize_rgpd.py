import json
import re
import time
import unicodedata
from pathlib import Path

from langdetect import LangDetectException, detect
from presidio_analyzer import AnalyzerEngine, Pattern, PatternRecognizer
from presidio_analyzer.nlp_engine import NlpEngineProvider
from presidio_anonymizer import AnonymizerEngine
from presidio_anonymizer.entities import OperatorConfig

# Fichiers d'entrée, de sortie et de lexiques médicaux
INPUT_PATH = Path("/home/jo/Documents/uv/Projet_14/data/processed/dpo_assembled.jsonl")
OUTPUT_PATH = Path("/home/jo/Documents/uv/Projet_14/data/processed/dpo_assembled_anon.jsonl")
LEXICON_DIR = Path("/home/jo/Documents/uv/Projet_14/data/lexicons")
EXTRA_RECURRING_ALLOWLIST_FILE = LEXICON_DIR / "recurring_fp_allowlist.txt"

# Stratégie active parmi : "replace", "mask", "redact"
STRATEGIE = "replace"
SEUIL_SCORE = 0.78
SEUIL_PERSON = 0.88
SEUIL_LOCATION = 0.90
ACTIVER_LOCATION = False  # Mettre True si le corpus contient des adresses/villes à masquer
MAX_LINES = None  # Mets None pour traiter tout le fichier
LOG_EVERY = 50
MAX_SPAN_CHARS = 40
MAX_SPAN_WORDS = 3

CHAMPS_CIBLES = ("prompt", "response", "chosen", "rejected")


def _choisir_modele_spacy(candidats: list[str]) -> str:
    import spacy

    for name in candidats:
        try:
            if spacy.util.is_package(name):
                return name
        except Exception:
            continue
    return candidats[-1]


# 1. Moteurs d'analyse Presidio bilingues (FR + EN)
MODELE_FR = _choisir_modele_spacy(["fr_core_news_md", "fr_core_news_lg"])
MODELE_EN = _choisir_modele_spacy(["en_core_web_sm", "en_core_web_md", "en_core_web_lg"])

phone_pattern = Pattern(
    name="fr_intl_phone_pattern",
    regex=r"(?:(?:\+|00)33[\s.\-]?|0)[1-9](?:[\s.\-]?\d{2}){4}|\b(?:\+?\d{1,3}[\s.\-]?)?\(?\d{3}\)?[\s.\-]?\d{3}[\s.\-]?\d{4}\b",
    score=0.90,
)


def _construire_analyzer(lang_code: str, model_name: str) -> AnalyzerEngine:
    nlp_engine = NlpEngineProvider(
        nlp_configuration={
            "nlp_engine_name": "spacy",
            "models": [{"lang_code": lang_code, "model_name": model_name}],
        }
    ).create_engine()
    engine = AnalyzerEngine(nlp_engine=nlp_engine, supported_languages=[lang_code])
    engine.registry.add_recognizer(
        PatternRecognizer(
            supported_entity="PHONE_NUMBER",
            patterns=[phone_pattern],
            supported_language=lang_code,
        )
    )
    return engine


ANALYZERS = {
    "fr": _construire_analyzer("fr", MODELE_FR),
    "en": _construire_analyzer("en", MODELE_EN),
}

# 2. Moteur d'anonymisation
anonymizer = AnonymizerEngine()

# Entités sensibles ciblées
BASE_ENTITIES_FR = ["PERSON", "PHONE_NUMBER", "EMAIL_ADDRESS"]
BASE_ENTITIES_EN = ["PERSON", "PHONE_NUMBER", "EMAIL_ADDRESS", "US_SSN"]
ENTITIES_BY_LANG = {
    "fr": BASE_ENTITIES_FR + (["LOCATION"] if ACTIVER_LOCATION else []),
    "en": BASE_ENTITIES_EN + (["LOCATION"] if ACTIVER_LOCATION else []),
}
STRICT_PII_TYPES = {"PHONE_NUMBER", "EMAIL_ADDRESS", "US_SSN"}

# 3. Stratégies de masquage
STRATEGIES = {
    "replace": {
        "DEFAULT": OperatorConfig("replace", {"new_value": "<ANONYME>"}),
        "PERSON": OperatorConfig("replace", {"new_value": "<PATIENT>"}),
        "PHONE_NUMBER": OperatorConfig("replace", {"new_value": "<TEL>"}),
        "EMAIL_ADDRESS": OperatorConfig("replace", {"new_value": "<EMAIL>"}),
        "LOCATION": OperatorConfig("replace", {"new_value": "<LIEU>"}),
    },
    "mask": {
        "DEFAULT": OperatorConfig(
            "mask", {"masking_char": "*", "chars_to_mask": 5, "from_end": True}
        ),
        "PERSON": OperatorConfig(
            "mask", {"masking_char": "*", "chars_to_mask": 6, "from_end": False}
        ),
    },
    "redact": {
        "DEFAULT": OperatorConfig("redact", {}),
    },
}

MEDICAL_ACRONYMS = {
    "ECG", "IRM", "PCR", "AVK", "CMH", "HTA",
    "BPCO", "COPD", "NFS", "CRP", "BNP", "HIV", "VIH", "IDM", "AVC",
}

MEDICAL_SUFFIXES = (
    "iase", "iasis", "ase", "ite", "itis", "ose", "osis",
    "pathie", "pathy", "emie", "emia", "algie", "algia",
    "ectomie", "ectomy", "scopie", "scopy", "gramme", "gram",
    "therapie", "therapy", "ome", "oma", "penie", "penia",
)

PROTECTED_CAPITALIZED_CLASSES = {
    "inhibiteur",
    "inhibiteurs",
    "inhibiteurs calciques",
    "inhibiteur calcique",
    "inhibiteurs de l'enzyme de conversion",
    "inhibiteur de l'enzyme de conversion",
    "antihypertenseur",
    "antihypertenseurs",
    "diuretique",
    "diuretiques",
}

MOTS_COURANTS_ET_QCM = {
    "est", "sont", "etre", "être", "a", "ont", "et", "ou", "en", "au", "aux",
    "de", "du", "des", "la", "le", "les", "un", "une", "b12", "lp(a)", "lpa",
    "rh+", "la(les)quelle(s)", "laquelle", "lesquelles", "lesquelle(s)",
    "vraie(s)", "fausse(s)", "proposition(s)", "indication(s)", "trouble(s)",
    "affection(s)", "cocher la(les)", "un(des)", "solvant", "g/l",
    "facteur v", "facteur vii", "benign paroxysmal",
}

MOTS_GRAMMATICAUX_ET_COURANTS = {
    "you", "your", "yours", "yourself", "i", "me", "my", "we", "us", "our",
    "he", "him", "his", "she", "her", "it", "its", "they", "them", "their",
    "this", "that", "these", "those", "who", "which", "what", "when", "where",
    "if", "or", "and", "but", "so", "as", "at", "by", "for", "from", "in",
    "of", "on", "to", "with", "without", "into", "onto", "during", "before",
    "after", "afterward", "afterwards", "then", "however", "although", "because",
    "therefore", "especially", "briefly",
    "is", "am", "are", "was", "were", "be", "been", "being",
    "have", "has", "had", "do", "does", "did", "can", "could", "may",
    "might", "must", "shall", "should", "will", "would",
    "probably", "likely", "possibly", "maybe", "often", "sometimes",
    "usually", "always", "never", "very", "really", "just", "also", "not",
    "no", "yes", "all", "some", "any", "each", "every", "more", "most",
    "called", "known", "asked", "need", "needs", "take", "get", "make",
    "obtaining", "weakened", "decreased", "write", "demonstrate",
    "selectionner", "sélectionner", "capte", "parri", "tests", "system", "water",
    "the", "red", "yellowish", "delivered", "employée", "employee",
    "représente", "represente", "young", "offer", "impaired", "severely",
    "untreated", "secondary", "decreasing", "abnormal", "toddler", "glands",
    "pulse", "growths", "gene",
}

QCM_OPTION_TAIL_RE = re.compile(r"\s*-\s*[A-E]\b", flags=re.IGNORECASE)


def normaliser_terme(texte: str) -> str:
    texte = texte.strip().lower()
    texte = unicodedata.normalize("NFD", texte)
    texte = "".join(ch for ch in texte if unicodedata.category(ch) != "Mn")
    texte = QCM_OPTION_TAIL_RE.sub("", texte)
    return re.sub(r"\s+", " ", texte).strip(" ,.;:()[]{}\"'")


def detecter_langue(record: dict, default: str = "fr") -> str:
    """Utilise le champ lang s'il est valide ('fr'/'en'), sinon détecte via langdetect."""
    explicite = str(record.get("lang", "")).strip().lower()
    if explicite in {"fr", "en"}:
        return explicite

    echantillon = " ".join(
        record[c] for c in CHAMPS_CIBLES if c in record and isinstance(record[c], str)
    ).strip()
    if not echantillon:
        return default
    try:
        return "en" if detect(echantillon[:2000]).startswith("en") else "fr"
    except LangDetectException:
        return default


def charger_termes_medicaux(lexicon_dir: Path = LEXICON_DIR) -> tuple[set[str], set[str], re.Pattern | None]:
    termes: set[str] = {
        normaliser_terme(t)
        for t in (PROTECTED_CAPITALIZED_CLASSES | MOTS_COURANTS_ET_QCM | MOTS_GRAMMATICAUX_ET_COURANTS)
        if normaliser_terme(t)
    }
    sigles: set[str] = set(MEDICAL_ACRONYMS)

    fichiers = [
        "medicaments_dci_classes.txt",
        "maladies.txt",
        "examens.txt",
        "anatomie.txt",
        "medical_allowlist_fr.txt",
        "medical_allowlist_en.txt",
        "custom_allowlist.txt",
        EXTRA_RECURRING_ALLOWLIST_FILE.name,
    ]
    for nom in fichiers:
        chemin = lexicon_dir / nom
        if not chemin.exists():
            continue
        for ligne in chemin.read_text(encoding="utf-8").splitlines():
            propre = ligne.split("#", 1)[0].strip()
            if not propre:
                continue
            if propre.isupper() and 2 <= len(propre) <= 8:
                sigles.add(propre)
            norm = normaliser_terme(propre)
            if norm:
                termes.add(norm)

    expressions = sorted(
        (re.escape(t) for t in termes if " " in t or "-" in t),
        key=len,
        reverse=True,
    )[:2000]
    motif_expressions = (
        re.compile(r"\b(?:" + "|".join(expressions) + r")\b", flags=re.IGNORECASE)
        if expressions
        else None
    )
    return termes, sigles, motif_expressions


TERMES_MEDICAUX, SIGLES_MEDICAUX, MOTIF_EXPRESSIONS_MEDICALES = charger_termes_medicaux()


def est_faux_positif_casse(texte: str, start: int, end: int, entity_type: str) -> bool:
    if entity_type in STRICT_PII_TYPES:
        return False

    span = texte[start:end].strip()
    if not span:
        return False

    norm = normaliser_terme(span)
    protected_all = TERMES_MEDICAUX | {normaliser_terme(t) for t in PROTECTED_CAPITALIZED_CLASSES}

    if norm in protected_all:
        return True

    tokens = [
        normaliser_terme(tok)
        for tok in re.split(r"[\s/\-,'’]+", norm)
        if len(normaliser_terme(tok)) >= 3
    ]
    if any(tok in protected_all for tok in tokens):
        return True

    prefix_context = texte[max(0, start - 6) : start]
    starts_with_cap = len(span) >= 3 and span[0].isupper() and not span.isupper()
    at_clause_start = (
        start == 0
        or bool(re.search(r"(?:^|\n|\s[-•*]|:)\s*$", prefix_context))
    )
    if starts_with_cap and at_clause_start and norm in protected_all:
        return True

    return False


def est_faux_positif_medical(texte: str, start: int, end: int, entity_type: str, score: float = 1.0) -> bool:
    if entity_type in STRICT_PII_TYPES:
        return False

    if entity_type == "PERSON" and score < SEUIL_PERSON:
        return True
    if entity_type == "LOCATION" and (not ACTIVER_LOCATION or score < SEUIL_LOCATION):
        return True

    if est_faux_positif_casse(texte, start, end, entity_type):
        return True

    span = texte[start:end].strip()
    if len(span) <= 2:
        return True

    if len(span) > MAX_SPAN_CHARS or len(span.split()) > MAX_SPAN_WORDS:
        return True

    if span.isupper() and span in SIGLES_MEDICAUX:
        return True

    avant = texte[start - 1] if start > 0 else ""
    apres = texte[end] if end < len(texte) else ""
    if avant == "-" or apres == "-":
        return True

    norm = normaliser_terme(span)
    if not norm or norm in MOTS_COURANTS_ET_QCM:
        return True

    mots_norm = [w.strip("'’") for w in norm.split() if w.strip("'’")]
    if mots_norm and all(w in MOTS_GRAMMATICAUX_ET_COURANTS for w in mots_norm):
        return True

    if norm in TERMES_MEDICAUX:
        return True

    if MOTIF_EXPRESSIONS_MEDICALES and (
        MOTIF_EXPRESSIONS_MEDICALES.fullmatch(norm)
        or MOTIF_EXPRESSIONS_MEDICALES.search(norm)
    ):
        return True

    if any(tok in TERMES_MEDICAUX for tok in re.split(r"[\s/\-+]+", norm) if len(tok) >= 3):
        return True

    if " " not in norm and len(norm) >= 6 and norm.endswith(MEDICAL_SUFFIXES):
        return True

    return False


def anonymiser_texte(
    texte: str,
    lang: str = "fr",
    strategie: str = STRATEGIE,
    seuil: float = SEUIL_SCORE,
) -> str:
    if not texte:
        return texte

    effective_lang = "en" if lang == "en" else "fr"
    entites_ner = list(
        ANALYZERS[effective_lang].analyze(
            text=texte,
            language=effective_lang,
            entities=ENTITIES_BY_LANG[effective_lang],
            score_threshold=seuil,
        )
    )

    # Passe croisée FR sur les textes EN pour capter téléphones FR et e-mails
    if effective_lang == "en":
        entites_ner.extend(
            ANALYZERS["fr"].analyze(
                text=texte,
                language="fr",
                entities=["PHONE_NUMBER", "EMAIL_ADDRESS"],
                score_threshold=0.5,
            )
        )

    entites_filtrees = [
        res
        for res in entites_ner
        if not est_faux_positif_medical(texte, res.start, res.end, res.entity_type, res.score)
    ]
    if not entites_filtrees:
        return texte

    return anonymizer.anonymize(
        text=texte,
        analyzer_results=entites_filtrees,
        operators=STRATEGIES[strategie],
    ).text


def controler_qualite(texte_masque: str, lang: str = "fr") -> dict:
    effective_lang = "en" if lang == "en" else "fr"
    restes_ner = ANALYZERS[effective_lang].analyze(
        text=texte_masque,
        language=effective_lang,
        entities=["PERSON", "PHONE_NUMBER", "EMAIL_ADDRESS"],
        score_threshold=0.5,
    )
    return {
        "emails": re.findall(r"[\w.+-]+@[\w-]+\.[\w.-]+", texte_masque),
        "telephones": re.findall(r"(?:\+33|0)[1-9](?:[\s.-]?\d{2}){4}", texte_masque),
        "ner_restant": [texte_masque[r.start : r.end] for r in restes_ner],
    }


def afficher_progression(
    total: int,
    nb_lignes_cible: int | None,
    modifiees: int,
    alertes_total: int,
    debut: float,
) -> None:
    ecoule = time.perf_counter() - debut
    debit = total / ecoule if ecoule > 0 else 0.0

    if nb_lignes_cible and nb_lignes_cible > 0:
        pct = (total / nb_lignes_cible) * 100
        reste_s = max(0.0, (nb_lignes_cible - total) / debit) if debit > 0 else 0.0
        print(
            f"[Progression] {total}/{nb_lignes_cible} ({pct:.1f}%) | "
            f"modifiées: {modifiees} | alertes: {alertes_total} | "
            f"{debit:.1f} l/s | reste ~{reste_s:.0f}s",
            flush=True,
        )
    else:
        print(
            f"[Progression] {total} lignes | "
            f"modifiées: {modifiees} | alertes: {alertes_total} | "
            f"{debit:.1f} l/s | {ecoule:.1f}s",
            flush=True,
        )


def traiter_fichier(
    input_path: Path = INPUT_PATH,
    output_path: Path = OUTPUT_PATH,
    max_lines: int | None = MAX_LINES,
    log_every: int = LOG_EVERY,
) -> None:
    print(f"Modèles actifs — FR: {MODELE_FR} | EN: {MODELE_EN}", flush=True)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    raw_total = sum(
        1 for raw_line in input_path.open("r", encoding="utf-8") if raw_line.strip()
    )
    nb_lignes_cible = min(raw_total, max_lines) if max_lines is not None else raw_total
    step = max(1, min(log_every, nb_lignes_cible // 10)) if nb_lignes_cible else log_every

    total = 0
    modifiees = 0
    alertes_total = 0
    debut = time.perf_counter()

    with input_path.open("r", encoding="utf-8") as fin, output_path.open("w", encoding="utf-8") as fout:
        for line in fin:
            if max_lines is not None and total >= max_lines:
                break

            line = line.strip()
            if not line:
                continue

            record = json.loads(line)
            lang = detecter_langue(record, default="fr")
            record["lang"] = lang
            ligne_modifiee = False

            for champ in CHAMPS_CIBLES:
                if champ in record and isinstance(record[champ], str):
                    avant = record[champ]
                    apres = anonymiser_texte(avant, lang=lang)
                    if apres != avant:
                        ligne_modifiee = True
                    record[champ] = apres

                    qc = controler_qualite(apres, lang=lang)
                    if qc["emails"] or qc["telephones"] or qc["ner_restant"]:
                        alertes_total += 1

            fout.write(json.dumps(record, ensure_ascii=False) + "\n")
            total += 1
            if ligne_modifiee:
                modifiees += 1

            if total % step == 0 or (nb_lignes_cible and total == nb_lignes_cible):
                afficher_progression(total, nb_lignes_cible, modifiees, alertes_total, debut)

    duree = time.perf_counter() - debut
    print(
        f"Terminé en {duree:.1f}s : {total} lignes traitées, {modifiees} modifiées, "
        f"{alertes_total} alertes au contrôle qualité -> {output_path}",
        flush=True,
    )


if __name__ == "__main__":
    traiter_fichier()