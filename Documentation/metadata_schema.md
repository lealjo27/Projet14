{
  "$schema": "https://json-schema.org/draft/2020-12/schema",
  "title": "Projet 14 Medical JSONL Record",
  "type": "object",
  "required": ["id", "group_id", "split", "lang", "source", "clinical_metadata", "confidence_level", "audit"],
  "properties": {
    "id": { "type": "string", "minLength": 1 },
    "group_id": { "type": "string", "minLength": 1 },
    "split": { "type": "string", "enum": ["train", "val", "test", "eval_clinical"] },
    "lang": { "type": "string", "enum": ["fr", "en"] },
    "source": {
      "type": "object",
      "required": ["dataset", "license"],
      "properties": {
        "dataset": { "type": "string", "minLength": 1 },
        "record_id": { "type": ["string", "null"] },
        "license": { "type": "string", "minLength": 1 }
      }
    },
    "clinical_metadata": {
      "type": "object",
      "required": ["symptoms", "history", "vitals"],
      "properties": {
        "symptoms": { "type": "array", "items": { "type": "string", "minLength": 1 } },
        "history": { "type": "array", "items": { "type": "string", "minLength": 1 } },
        "vitals": {
          "type": "object",
          "required": ["hr_bpm", "bp_sys_mmhg", "bp_dia_mmhg", "spo2_pct", "temp_c", "rr_rpm"],
          "properties": {
            "hr_bpm": { "type": ["number", "null"] },
            "bp_sys_mmhg": { "type": ["number", "null"] },
            "bp_dia_mmhg": { "type": ["number", "null"] },
            "spo2_pct": { "type": ["number", "null"] },
            "temp_c": { "type": ["number", "null"] },
            "rr_rpm": { "type": ["number", "null"] }
          }
        },
        "triage_level": {
          "type": ["string", "null"],
          "enum": [null, "urgence_maximale", "urgence_moderee", "soins_differes"]
        }
      }
    },
    "confidence_level": {
      "type": "object",
      "required": ["overall", "method"],
      "properties": {
        "overall": { "type": "string", "enum": ["high", "medium", "low"] },
        "method": { "type": "string", "enum": ["human_review", "ner_rule", "llm_extracted", "none"] },
        "score": { "type": ["number", "null"], "minimum": 0.0, "maximum": 1.0 }
      }
    },
    "audit": {
      "type": "object",
      "required": ["anonymized", "pipeline_version", "timestamp"],
      "properties": {
        "anonymized": { "type": "boolean" },
        "pipeline_version": { "type": "string", "minLength": 1 },
        "timestamp": { "type": "string", "format": "date-time" }
      }
    }
  }
}