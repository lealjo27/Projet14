from pathlib import Path
import xml.etree.ElementTree as ET
import pandas as pd

DATA_DIR = Path("/home/jo/Documents/uv/Projet_14/data")
FOLDERS = [
    "frenchmedmcqa",
    "medquad",
    "mediqa",
    "ultramedical-preference",
]


def inspect_tabular(file_path: Path, max_rows: int = 500) -> None:
    suffix = file_path.suffix.lower()
    if suffix == ".parquet":
        df = pd.read_parquet(file_path)
    elif suffix == ".jsonl":
        df = pd.read_json(file_path, lines=True, nrows=max_rows)
    elif suffix == ".json":
        df = pd.read_json(file_path)
    elif suffix == ".csv":
        df = pd.read_csv(file_path, nrows=max_rows)
    else:
        return

    if len(df) > max_rows:
        df = df.iloc[:max_rows]

    print(f"  [TAB] {file_path.name} | lignes (aperçu): {len(df)} | colonnes: {list(df.columns)}")
    if len(df) > 0:
        sample = {k: str(v)[:100] for k, v in df.iloc[0].to_dict().items()}
        print(f"        exemple 0: {sample}")


def inspect_xml(file_path: Path) -> None:
    try:
        root = ET.parse(file_path).getroot()
    except Exception as exc:
        print(f"  [XML] {file_path.name} | erreur de lecture: {exc}")
        return

    children = list(root)
    print(f"  [XML] {file_path.name} | racine: <{root.tag}> | enfants directs: {len(children)}")
    if children:
        first = children[0]
        sub_tags = [elem.tag for elem in first.iter()]
        print(f"        premier enfant: <{first.tag}> | balises: {sub_tags[:12]}")


def main() -> None:
    for name in FOLDERS:
        folder = DATA_DIR / name
        print(f"=== {name} ({folder}) ===")
        if not folder.exists():
            print("  Dossier absent.")
            continue

        files = sorted(p for p in folder.rglob("*") if p.is_file())
        if not files:
            print("  Aucun fichier trouvé.")
            continue

        for f in files[:5]:
            if f.suffix.lower() in {".parquet", ".jsonl", ".json", ".csv"}:
                inspect_tabular(f)
            elif f.suffix.lower() == ".xml":
                inspect_xml(f)
            else:
                print(f"  [AUTRE] {f.name} ({f.stat().st_size} octets)")
        if len(files) > 5:
            print(f"  ... (+ {len(files) - 5} autre(s) fichier(s))")


if __name__ == "__main__":
    main()