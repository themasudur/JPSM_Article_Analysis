"""Rank citation records and build a DOI-deduplicated modeling corpus."""
import argparse
import csv
import json
import re
import shutil
import subprocess
import unicodedata
from collections import defaultdict
from itertools import chain
from pathlib import Path

import pandas as pd

STUDY = Path(__file__).resolve().parent / "study"
WINDOWS = {"d1": range(2005, 2015), "d2": range(2015, 2025)}
DOI_PATTERN = r"10\.\d{4,9}/[-._;()/:a-z0-9]+"
INTRO = re.compile(r"(?im)^\s*(?:Introduction|Background)\s*\n")


def doi_key(value):
    value = re.sub(r"^(?:https?://(?:dx\.)?doi\.org/|doi:\s*)", "", str(value).strip(), flags=re.I)
    return value.lower() if re.fullmatch(DOI_PATTERN, value, re.I) else ""


def clean(text):
    """Historical BERTopic cleanup before embedding."""
    text = unicodedata.normalize("NFKC", text).replace("\u00ad", "")
    text = re.sub(r"([A-Za-z])-\s*\n\s*([a-z])", r"\1\2", text)
    text = re.sub(r"([a-z])([A-Z])", r"\1 \2", text)
    text = re.sub(r"(?im)^.*(?:Journal of Pain and Symptom Management|All rights reserved|Downloaded from|https?://|www\.).*$", " ", text)
    return re.split(r"(?im)^\s*(?:References|Acknowledg(?:e?ments?|ments)|Disclosures and Acknowledgments|Appendix|Supplementary Material)\s*\n", text)[0]


def body_start(text):
    match = INTRO.search(text)
    return text[match.start():] if match else text


def tokenize(text, stop, normalization):
    return [
        normalization.get(w, w)
        for w in re.findall(r"[a-z]{3,}", clean(text).lower())
        if w not in stop and normalization.get(w, w) not in stop and len(w) < 30
    ]


def as_rows(path, sheet=None):
    if path.suffix.lower() == ".xlsx":
        return pd.read_excel(path, sheet_name=sheet, dtype=str).fillna("").to_dict("records")
    for enc in ("utf-8-sig", "cp1252"):
        try:
            with path.open(encoding=enc, newline="") as f:
                csv.field_size_limit(10_000_000)
                return list(csv.DictReader(f))
        except UnicodeDecodeError:
            if enc == "cp1252":
                raise
    raise AssertionError("Unreachable")


def write_csv(path, rows, headers):
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=headers, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def textkey(title):
    title = str(title).replace("â€”", "—").replace("Â", "")
    return " ".join(unicodedata.normalize("NFKC", title).casefold().split())


def load_citations(path, citation_sheet, doi_sheet):
    rows = as_rows(path, citation_sheet)
    if not rows or "Document Title" not in rows[0]:
        raise ValueError("Citation data must contain the Document Title column")
    if path.suffix.lower() == ".xlsx":
        lookup = defaultdict(set)
        for row in as_rows(path, doi_sheet):
            if key := doi_key(row.get("DOI", "")):
                lookup[textkey(row["Title"])].add(key)
        for row in rows:
            if not doi_key(row.get("DOI", "")):
                matches = lookup.get(textkey(row["Document Title"]), set())
                if len(matches) == 1:
                    row["DOI"] = next(iter(matches))
    missing_columns = {f"Citations {year}" for ys in WINDOWS.values() for year in ys} - rows[0].keys()
    if missing_columns:
        raise ValueError(f"Missing annual citation columns: {sorted(missing_columns)}")
    return rows


def year_counts(row, window):
    out = []
    for year in WINDOWS[window]:
        raw = str(row.get(f"Citations {year}", "") or "").strip()
        value = float(raw.replace(",", "")) if raw else 0.0
        if not value >= 0 or not value.is_integer():
            raise ValueError(f"Invalid citation count for {row.get('DOI')} in {year}: {raw}")
        out.append(int(value))
    return out


def group_dois(rows):
    groups = defaultdict(list)
    for row in rows:
        if key := doi_key(row.get("DOI", "")):
            groups[key].append(row)
    return groups


def rank_windows(groups, n, include_ties):
    memberships = defaultdict(dict)
    for window in WINDOWS:
        scores = [(d, max(sum(year_counts(r, window)) for r in rs)) for d, rs in groups.items()]
        scores.sort(key=lambda pair: (-pair[1], pair[0]))
        if include_ties and len(scores) >= n:
            selected = [pair for pair in scores if pair[1] >= scores[n - 1][1]]
        else:
            selected = scores[:n]
        for i, (d, _) in enumerate(selected, 1):
            memberships[d][f"rank_{window}"] = i
    return memberships


def rank_study():
    rows = as_rows(STUDY / "roster.csv")
    roster = {r["doi"]: r for r in rows}
    assert len(roster) == len(rows) == 177
    for window in WINDOWS:
        assert sorted(int(r[f"rank_{window}"]) for r in rows if r[f"rank_{window}"]) == list(range(1, 103))
    return roster


def pdf_text(path, first_page=False):
    args = ["pdftotext", "-enc", "UTF-8"]
    if first_page:
        args += ["-f", "1", "-l", "1"]
    return subprocess.run(args + [str(path), "-"], check=True, capture_output=True, text=True,
                          encoding="utf-8", timeout=120).stdout


def archive_text(path, selected, named_files):
    if not path:
        return {}
    by_name = {}
    by_doi = {}
    records = json.loads(path.read_text(encoding="utf-8-sig"))
    for record in records:
        name = Path(record["file_name"]).name.casefold()
        content = str(record.get("content") or "")
        by_name[name] = content
        key = named_files.get(name)
        if not key:
            keys = [doi_key(s.rstrip(".,;)]")) for s in re.findall(DOI_PATTERN, content[:5000], re.I)]
            # Front matter can contain related DOIs; only use an unambiguous match.
            match = set(keys) & selected
            key = next(iter(match)) if len(match) == 1 else None
        if key in selected and len(content) > len(by_doi.get(key, "")):
            by_doi[key] = content
    return by_name | by_doi


def pdf_index(directory, selected, named_files):
    """Match exact known filenames first, then scan page 1 for a selected DOI."""
    found = defaultdict(list)
    errors = []
    if directory:
        if not directory.is_dir() or not shutil.which("pdftotext"):
            raise ValueError("--pdf-dir requires an existing directory and Poppler pdftotext")
        for path in sorted(p for p in directory.rglob("*") if p.is_file() and p.suffix.lower() == ".pdf"):
            key = named_files.get(path.name.casefold())
            if not key:
                try:
                    first_page = pdf_text(path, first_page=True)
                    keys = [doi_key(s.rstrip(".,;)]")) for s in re.findall(DOI_PATTERN, first_page, re.I)]
                    key = next((k for k in keys if k in selected), None)
                except (subprocess.SubprocessError, OSError) as exc:
                    errors.append({"file": path.name, "reason": type(exc).__name__})
            if key in selected:
                found[key].append(path)
    return found, errors


def choose_text(legacy_rows, paths, pdf_name, doi, archive, prefer_pdf, stop, normalization):
    def pdf_candidates():
        for p in paths:
            try:
                yield body_start(pdf_text(p)), f"local_pdf:{p.name}"
            except (subprocess.SubprocessError, OSError):
                continue

    def others():
        for r in legacy_rows:
            pre = r.get("intro2con", "")
            if pre and len(pre.split()) >= 200:
                yield pre, "ranked_csv:intro2con"
        for r in legacy_rows:
            full = r.get("paper_text", "")
            if full and len(full.split()) >= 200:
                yield body_start(full), "ranked_csv:paper_text"
        if full := (archive.get(pdf_name.casefold()) or archive.get(doi)):
            yield body_start(full), "pdf_text_archive"

    sources = (pdf_candidates(), others()) if prefer_pdf else (others(), pdf_candidates())
    for raw, source in chain(*sources):
        cleaned = clean(raw)
        if len(tokenize(cleaned, stop, normalization)) >= 100:
            return cleaned, source
    return "", ""


def run(args):
    if args.top_n < 1:
        raise ValueError("--top-n must be positive")
    if (args.ranked_d1 is None) != (args.ranked_d2 is None):
        raise ValueError("Supply both ranked CSV files or neither")
    citations = load_citations(args.citations, args.citation_sheet, args.doi_sheet)
    groups = group_dois(citations)
    if not groups:
        raise ValueError("No DOI-linked citation records were found")
    membership = rank_study() if args.study else rank_windows(groups, args.top_n, args.include_ties)
    missing = set(membership) - groups.keys()
    if missing:
        raise ValueError(f"Missing citations for selected DOIs: {sorted(missing)}")
    legacy = defaultdict(list)
    for src in (args.ranked_d1, args.ranked_d2):
        if src:
            for row in as_rows(src):
                if (key := doi_key(row.get("DOI", ""))) in membership:
                    legacy[key].append(row)
    names = {}
    for key, item in membership.items():
        values = [item.get("pdf_file")] + [r.get("pdf_file") for r in legacy[key] + groups[key]]
        for v in values:
            if v:
                name = Path(v).name.casefold()
                if name in names and names[name] != key:
                    raise ValueError(f"Conflicting DOI-to-filename mapping: {name}")
                names[name] = key
    paths, pdf_errors = pdf_index(args.pdf_dir, membership, names)
    archive = archive_text(args.text_archive, set(membership), names)
    cfg = json.loads((STUDY / "preprocessing.json").read_text())
    stop, normalization = set(cfg["stopwords"]), cfg["normalization"]
    out = args.output
    out.mkdir(parents=True, exist_ok=True)
    roster, corpus, failures = [], [], []
    for d in sorted(membership):
        ranks = membership[d]
        available = groups[d]
        source = max(available, key=lambda r: sum(sum(year_counts(r, w)) for w in WINDOWS))
        title_source = legacy[d][0] if legacy[d] else source
        pdf_name = ranks.get("pdf_file") or next((r.get("pdf_file") for r in legacy[d] + available if r.get("pdf_file")), "")
        prefer_pdf = ranks.get("prefer_local_pdf") == "true"
        article = {
            "doi": d, "title": title_source["Document Title"],
            "publication_year": title_source.get("Publication Year", ""),
            "rank_d1": ranks.get("rank_d1") or None, "rank_d2": ranks.get("rank_d2") or None,
            **{f"citations_{w}": max(sum(year_counts(r, w)) for r in available) for w in WINDOWS},
            "pdf_file": pdf_name or (paths[d][0].name if paths[d] else ""),
        }
        # Historical expanded run used replacement PDFs for its 12 new documents.
        ls = [] if prefer_pdf and args.study else legacy[d]
        text, where = choose_text(ls, paths[d], pdf_name, d, {} if prefer_pdf and args.study else archive,
                                  prefer_pdf, stop, normalization)
        article.update(text_source=where, word_count=len(text.split()) if text else None)
        roster.append(article)
        if text:
            corpus.append({**article, "text": text})
        else:
            failures.append({**article, "reason": "no usable text; need 100 retained tokens"})
    write_csv(out / "ranked_articles.csv", roster, list(roster[0]))
    write_csv(out / "missing_text.csv", failures, [*roster[0], "reason"])
    summary = {
        "study_roster": args.study, "unique_selected": len(roster), "unique_modeled": len(corpus),
        "shared_selected": sum(bool(r["rank_d1"] and r["rank_d2"]) for r in roster),
        "missing_text": len(failures), "records_without_valid_doi": sum(not doi_key(r.get("DOI", "")) for r in citations),
        "duplicate_dois_in_citation_source": sum(len(v) > 1 for v in groups.values()), "pdf_index_errors": pdf_errors,
        "windows": {},
    }
    for w in WINDOWS:
        rank_key = f"rank_{w}"
        selected = [r for r in roster if r[rank_key]]
        included = [r for r in corpus if r[rank_key]]
        write_csv(out / f"{w}_ranked.csv", sorted(selected, key=lambda r: int(r[rank_key])), list(roster[0]))
        summary["windows"][w] = {
            "selected": len(selected), "modeled": len(included),
            "mean_citations_selected": sum(r[f"citations_{w}"] for r in selected) / len(selected) if selected else None,
            "mean_article_words_modeled": sum(r["word_count"] for r in included) / len(included) if included else None,
        }
    (out / "extraction_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    with (out / "corpus.jsonl").open("w", encoding="utf-8") as f:
        for r in corpus:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(json.dumps(summary, indent=2))
    if (args.study or not args.allow_missing) and failures:
        raise SystemExit("Extraction incomplete; see missing_text.csv")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--citations", type=Path, required=True, help="Original XLSX workbook or annual citation CSV")
    p.add_argument("--citation-sheet", default="Citations by Year")
    p.add_argument("--doi-sheet", default="Scopus")
    p.add_argument("--pdf-dir", type=Path, help="Directory of local PDFs, including any restored articles")
    p.add_argument("--text-archive", type=Path, help="Original JSON list of file_name/content records")
    p.add_argument("--ranked-d1", type=Path, help="Original top100_citationD1.csv with extracted text")
    p.add_argument("--ranked-d2", type=Path, help="Original top100_citationD2.csv with extracted text")
    p.add_argument("--study", action="store_true", help="Use the frozen expanded 102 + 102 study lists")
    p.add_argument("--top-n", type=int, default=100)
    p.add_argument("--include-ties", action="store_true")
    p.add_argument("--allow-missing", action="store_true", help="Allow missing text in a general rerun")
    p.add_argument("--output", type=Path, default=Path("data/processed"))
    run(p.parse_args())


if __name__ == "__main__":
    main()
