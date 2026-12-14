"""Audit and prepare paired Arabic-script / Arabizi data for CMPS 364."""
import argparse
import csv
import hashlib
import json
import math
import random
import re
import statistics
import sys
import unicodedata as ud
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from urllib.request import urlopen


ATAR_REV = "4fc68afde58ec39f7681acb621ce31552e94e573"
LEBANESE_REV = "f554007a8f59437c3db15923a43f8b40adce82b2"
VAR_REV = "b03652fa3bde31882d3ecd744aaae47c26ade3fe"
DEFAULT_URLS = {
    "atar.xlsx": (
        "https://raw.githubusercontent.com/bashartalafha/Arabizi-Transliteration/"
        f"{ATAR_REV}/Arabizi-Arabic%20Parallel%20corpora.xlsx"
    ),
    **{
        f"lebanese_{split}.parquet": (
            "https://huggingface.co/datasets/akhanafer/arabic-to-arabizi/resolve/"
            f"{LEBANESE_REV}/data/{split}-00000-of-00001.parquet"
        )
        for split in ("train", "test")
    },
    "variants.tsv": (
        f"https://huggingface.co/datasets/VARabi/VARabiziCues/resolve/{VAR_REV}/"
        "VARabiziCues_transliterations.tsv"
    ),
}
DIGITS = "2356789"
DIGRAPHS = ("sh", "kh", "gh", "ch", "ou", "aa", "ee", "oo")
BIDI_CONTROLS = dict.fromkeys(map(ord, "\u061c\u200e\u200f\u202a\u202b\u202c\u202d\u202e\u2066\u2067\u2068\u2069\ufeff"))
REVIEW_COLUMNS = ("same_utterance", "dialect_fit", "spelling_natural", "manual_language_notes", "review_notes")


@dataclass(frozen=True)
class Pair:
    id: str
    corpus: str
    original_split: str
    arabizi: str
    arabic: str
    source_group: str = ""
    split: str = ""
    group_id: str = ""


def clean(value):
    """Preserve spelling and casing. Canonicalize Unicode and whitespace."""
    if value is None:
        return ""
    if isinstance(value, float) and value.is_integer():
        value = int(value)
    return " ".join(ud.normalize("NFC", str(value)).translate(BIDI_CONTROLS).split())


def script_letter(char, script):
    return ud.category(char).startswith("L") and script in ud.name(char, "")


def overlap_key(text):
    """Comparison only. Ignore punctuation, Arabic diacritics and case."""
    text = ud.normalize("NFKC", text).casefold().replace("ـ", "")
    return " ".join(
        "".join(
            "" if ud.category(char).startswith("M")
            else char if char.isalnum() else " "
            for char in text
        ).split()
    )


def pair_keys(pair):
    keys = [("arabizi", overlap_key(pair.arabizi)), ("arabic", overlap_key(pair.arabic))]
    if pair.source_group:
        keys.append((f"{pair.corpus}:group", pair.source_group))
    return [(kind, value) for kind, value in keys if value]


def read_delimited(path, required, delimiter=","):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream, delimiter=delimiter)
        missing = set(required) - set(reader.fieldnames or [])
        if missing:
            raise ValueError(f"{path.name} is missing columns: {', '.join(sorted(missing))}")
        yield from reader


def read_atar(path):
    from openpyxl import load_workbook

    book = load_workbook(path, read_only=True, data_only=True)
    try:
        rows = book["Sheet1"].values
        if next(rows)[:3] != ("Arabize", "Arabic", "checked_word"):
            raise ValueError("Unexpected ATAR workbook header")
        for index, row in enumerate(rows, start=2):
            arabizi, arabic = (tuple(row) + (None, None))[:2]
            yield Pair(f"atar:{index}", "atar", "unsplit", clean(arabizi), clean(arabic))
    finally:
        book.close()


def read_lebanese(path, split):
    from pyarrow.parquet import read_table

    rows = read_table(path, columns=["arabizi", "arabic"]).to_pylist()
    for index, row in enumerate(rows):
        yield Pair(
            f"lebanese:{split}:{index}", "lebanese", split,
            clean(row["arabizi"]), clean(row["arabic"]),
        )


def read_variants(path):
    columns = ("index", "sentence", "Lebanon_E", "Lebanon_F")
    for row in read_delimited(path, columns, delimiter="\t"):
        group = clean(row["index"])
        for column in columns[2:]:
            arabizi = clean(row[column])
            if arabizi:
                yield Pair(
                    f"varabizicues:{group}:{column}", "varabizicues", "diagnostic",
                    arabizi, clean(row["sentence"]), group,
                )


def read_gold(path):
    for index, row in enumerate(read_delimited(path, ("arabizi", "arabic")), start=2):
        yield Pair(
            f"gold:{index}", "gold", "test", clean(row["arabizi"]),
            clean(row["arabic"]), clean(row.get("group_id")),
        )


def rejection_reason(pair):
    if not pair.arabizi or not pair.arabic:
        return "missing_side"
    if not any(script_letter(c, "LATIN") for c in pair.arabizi):
        return "no_latin_input"
    if not any(script_letter(c, "ARABIC") for c in pair.arabic):
        return "no_arabic_target"
    return ""


def quality_flags(pair):
    if any(script_letter(c, "ARABIC") for c in pair.arabizi):
        yield "arabic_in_input"
    if any(script_letter(c, "LATIN") for c in pair.arabic):
        yield "latin_in_target"
    if re.search(r"https?://|www\.|(?<!\w)@\w+", pair.arabizi + " " + pair.arabic, re.I):
        yield "url_or_handle"
    source_words = len(pair.arabizi.split())
    target_words = len(pair.arabic.split())
    if max(source_words, target_words) >= 3 * min(source_words, target_words):
        yield "word_count_ratio_ge_3"


def valid_unique(rows):
    # Source test rows are loaded first so a cross-split duplicate stays in test.
    kept, removed = [], []
    seen = set()
    for pair in rows:
        duplicate_key = (pair.corpus, pair.arabizi.casefold(), pair.arabic)
        reason = rejection_reason(pair)
        if not reason and duplicate_key in seen:
            reason = "duplicate_pair"
        if reason:
            removed.append((pair, reason))
        else:
            seen.add(duplicate_key)
            kept.append(pair)
    return kept, removed


def grouped_split(rows, seed, validation_fraction):
    """Union rows sharing an input, target, or explicit group before splitting."""
    parent = list(range(len(rows)))

    def root(index):
        while parent[index] != index:
            parent[index] = parent[parent[index]]
            index = parent[index]
        return index

    first = {}
    for index, pair in enumerate(rows):
        for key in pair_keys(pair):
            prior = first.setdefault(key, index)
            parent[root(index)] = root(prior)
    groups = defaultdict(list)
    for index in range(len(rows)):
        groups[root(index)].append(index)

    order = list(groups)
    random.Random(seed).shuffle(order)
    target = round(len(rows) * validation_fraction)
    validation_rows = 0
    assigned = {}
    for number, group in enumerate(order):
        indices = groups[group]
        use_validation = (
            number < len(order) - 1
            and validation_rows < target
            and abs(target - validation_rows - len(indices)) <= target - validation_rows
        )
        split = "validation" if use_validation else "train"
        if use_validation:
            validation_rows += len(indices)
        group_id = rows[indices[0]].id
        for index in indices:
            assigned[index] = replace(rows[index], split=split, group_id=group_id)
    return [assigned[index] for index in range(len(rows))]


def prepare(kept, seed, validation_fraction):
    assigned = []
    for corpus in sorted({pair.corpus for pair in kept}):
        rows = [pair for pair in kept if pair.corpus == corpus]
        pool = [pair for pair in rows if pair.original_split in ("unsplit", "train")]
        assigned.extend(grouped_split(pool, seed, validation_fraction))
        assigned.extend(
            replace(pair, split=pair.original_split, group_id=pair.source_group or pair.id)
            for pair in rows if pair.original_split in ("test", "diagnostic")
        )
    held_out = [
        pair for pair in assigned if pair.split in ("test", "diagnostic")
    ]
    holdout_keys = {key for pair in held_out for key in pair_keys(pair)}
    lebanese_dev_keys = {
        key for pair in assigned if pair.corpus == "lebanese" and pair.split == "validation"
        for key in pair_keys(pair)
    }
    blocked_groups = {}
    for pair in assigned:
        if pair.split not in ("train", "validation"):
            continue
        keys = set(pair_keys(pair))
        if keys & holdout_keys:
            blocked_groups[pair.group_id] = "overlap_with_test_or_diagnostic"
        elif pair.corpus == "atar" and keys & lebanese_dev_keys:
            blocked_groups.setdefault(pair.group_id, "atar_overlap_with_lebanese_validation")
    remaining, removed = [], []
    for pair in assigned:
        reason = blocked_groups.get(pair.group_id)
        if pair.split in ("train", "validation") and reason:
            removed.append((pair, reason))
        else:
            remaining.append(pair)
    return remaining, removed


def count_presence(rows, markers):
    return {marker: sum(marker in pair.arabizi.casefold() for pair in rows) for marker in markers}


def length_stats(values):
    if not values:
        return {}
    values = sorted(values)
    return {
        "median": statistics.median(values), "p95": values[math.ceil(0.95 * len(values)) - 1],
        "max": values[-1],
    }


def describe(rows):
    if not rows:
        return {"pairs": 0}
    source_forms = defaultdict(set)
    target_forms = defaultdict(set)
    for pair in rows:
        source_forms[overlap_key(pair.arabizi)].add(overlap_key(pair.arabic))
        target_forms[overlap_key(pair.arabic)].add(overlap_key(pair.arabizi))
    source_bytes = [len(pair.arabizi.encode("utf-8")) + 1 for pair in rows]
    target_bytes = [len(pair.arabic.encode("utf-8")) + 1 for pair in rows]
    return {
        "pairs": len(rows),
        "single_word_inputs": sum(len(pair.arabizi.split()) == 1 for pair in rows),
        "unique_inputs_by_key": len(source_forms),
        "unique_targets_by_key": len(target_forms),
        "normalized_inputs_with_multiple_targets": sum(len(v) > 1 for v in source_forms.values()),
        "normalized_targets_with_multiple_inputs": sum(len(v) > 1 for v in target_forms.values()),
        "rows_with_any_ascii_digit": sum(bool(re.search(r"[0-9]", pair.arabizi)) for pair in rows),
        "digit_row_counts": count_presence(rows, DIGITS),
        "digraph_row_counts": count_presence(rows, DIGRAPHS),
        "source_words": length_stats([len(pair.arabizi.split()) for pair in rows]),
        "target_words": length_stats([len(pair.arabic.split()) for pair in rows]),
        "source_codepoints": length_stats([len(pair.arabizi) for pair in rows]),
        "target_codepoints": length_stats([len(pair.arabic) for pair in rows]),
        "source_bytes_plus_eos": length_stats(source_bytes),
        "target_bytes_plus_eos": length_stats(target_bytes),
        "source_over_128_bytes_plus_eos": sum(n > 128 for n in source_bytes),
        "target_over_128_bytes_plus_eos": sum(n > 128 for n in target_bytes),
        "source_over_256_bytes_plus_eos": sum(n > 256 for n in source_bytes),
        "target_over_256_bytes_plus_eos": sum(n > 256 for n in target_bytes),
        "quality_flag_counts": dict(sorted(Counter(flag for row in rows for flag in quality_flags(row)).items())),
    }


def save_csv(path, rows, columns):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def review_rows(rows, seed, sample_size):
    rng = random.Random(seed)
    buckets = defaultdict(list)
    for pair in rows:
        buckets[(pair.corpus, pair.split)].append(pair)
    for bucket in sorted(buckets):
        pairs = buckets[bucket]
        for pair in rng.sample(pairs, min(sample_size, len(pairs))):
            yield dict(asdict(pair), sample_type="random", flags=" / ".join(quality_flags(pair)))
        flagged = [pair for pair in pairs if tuple(quality_flags(pair))]
        for pair in rng.sample(flagged, min(sample_size, len(flagged))):
            yield dict(asdict(pair), sample_type="flagged", flags=" / ".join(quality_flags(pair)))


def gold_matches(rows):
    seen = defaultdict(set)
    for pair in rows:
        if pair.corpus != "gold":
            for key in pair_keys(pair):
                seen[key].add((pair.corpus, pair.original_split, pair.id))
    for pair in rows:
        if pair.corpus == "gold":
            for key in pair_keys(pair):
                for corpus, split, identifier in sorted(seen.get(key, ())):
                    yield {
                        "gold_id": pair.id, "matched_on": key[0], "other_corpus": corpus,
                        "other_original_split": split, "other_id": identifier,
                    }


def save_plots(out, by_corpus):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import PercentFormatter

    labels = {"atar": "ATAR", "lebanese": "Lebanese pairs", "varabizicues": "VARabiziCues", "gold": "Lebanese gold"}
    colors = ("#226a73", "#9d3a18", "#384e84", "#776327")
    corpora = [name for name, info in by_corpus.items() if info["audit"]["pairs"]]
    fig, (length_ax, digit_ax) = plt.subplots(1, 2, figsize=(10, 4), layout="constrained")
    for index, name in enumerate(corpora):
        counts = by_corpus[name]["count_by_input_word_count"]
        audit = by_corpus[name]["audit"]
        label = f"{labels[name]} (n={audit['pairs']:,})"
        color = colors[index]
        total = audit["pairs"]
        lengths, values = list(counts), list(counts.values())
        cumulative = [sum(values[:i + 1]) / total for i in range(len(values))]
        length_ax.step([0, *lengths, max(32, lengths[-1] + 1)], [0, *cumulative, 1], where="post", label=label, color=color)
        share = [audit["digit_row_counts"][marker] / total for marker in DIGITS]
        offset = (index - (len(corpora) - 1) / 2) * 0.19
        digit_ax.bar([i + offset for i in range(len(DIGITS))], share, width=0.18, color=color)
    length_ax.set(title="Input length", xlabel="Maximum words per input", ylabel="Cumulative share of inputs")
    digit_ax.set(title="Digit coverage", xlabel="Digit found in input", ylabel="Share of inputs containing digit")
    digit_ax.set_xticks(range(len(DIGITS)), list(DIGITS))
    for ax in (length_ax, digit_ax):
        ax.yaxis.set_major_formatter(PercentFormatter(1))
        ax.spines[["top", "right"]].set_visible(False)
        ax.set_axisbelow(True)
        ax.grid(axis="y", alpha=0.25)
    length_ax.legend(loc="lower right", frameon=False, fontsize=8)
    fig.savefig(out / "lengths_and_digits.pdf")
    plt.close(fig)


def save_outputs(out, raw, kept, final, removed, provenance, args):
    pair_fields = tuple(Pair.__dataclass_fields__)
    corpora = sorted({pair.corpus for pair in raw})
    by_corpus = {}
    table = []
    for corpus in corpora:
        splits = {}
        for split in sorted({pair.split for pair in final if pair.corpus == corpus}):
            pairs = [pair for pair in final if pair.corpus == corpus and pair.split == split]
            splits[split] = describe(pairs)
            save_csv(out / f"{corpus}_{split}.csv", map(asdict, pairs), pair_fields)
        audit_rows = [pair for pair in kept if pair.corpus == corpus]
        stats = describe(audit_rows)
        counts = {
            "raw_rows": sum(pair.corpus == corpus for pair in raw),
            "valid_unique_before_split_guards": len(audit_rows),
            "excluded_by_reason": dict(sorted(Counter(reason for pair, reason in removed if pair.corpus == corpus).items())),
            "count_by_input_word_count": dict(sorted(Counter(len(pair.arabizi.split()) for pair in audit_rows).items())),
            "audit": stats,
            "splits": splits,
        }
        by_corpus[corpus] = counts
        table.append({
            "corpus": corpus,
            "raw_rows": counts["raw_rows"],
            "valid_unique_before_split_guards": len(audit_rows),
            **{split: splits.get(split, {}).get("pairs", 0) for split in ("train", "validation", "test", "diagnostic")},
            "single_word_inputs": stats.get("single_word_inputs", 0),
            "rows_with_any_ascii_digit": stats.get("rows_with_any_ascii_digit", 0),
            "source_words_p50": stats.get("source_words", {}).get("median"),
            "source_bytes_plus_eos_p95": stats.get("source_bytes_plus_eos", {}).get("p95"),
            "target_bytes_plus_eos_p95": stats.get("target_bytes_plus_eos", {}).get("p95"),
        })
    summary = {
        "seed": args.seed, "target_validation_fraction": args.validation_fraction,
        "gold_supplied": args.gold is not None, "inputs": provenance, "corpora": by_corpus,
        "notes": [
            "The main audit statistics use valid unique rows before split guards.",
            "VARabiziCues raw rows count nonblank Lebanon_E/F cells, after reshaping.",
            "Byte lengths include one EOS position, with zero task-prefix bytes.",
            "Digit and digraph counts measure substring presence, not phonetic alignments or language labels.",
            "Spacing, case and diacritics can affect exact scoring. Audit keys never replace the emitted text.",
        ],
    }
    (out / "audit.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    save_csv(out / "summary.csv", table, tuple(table[0]))
    save_csv(out / "exclusions.csv", (dict(asdict(pair), reason=reason) for pair, reason in removed), pair_fields + ("reason",))
    save_csv(out / "review_sample.csv", review_rows(final, args.seed, args.sample_size), pair_fields + ("sample_type", "flags") + REVIEW_COLUMNS)
    if args.gold is not None:
        save_csv(out / "gold_overlap.csv", gold_matches(kept), ("gold_id", "matched_on", "other_corpus", "other_original_split", "other_id"))
    markers = [
        {"corpus": corpus, "marker_type": kind, "marker": marker, "rows": count, "pairs": details["audit"].get("pairs", 0)}
        for corpus, details in by_corpus.items()
        for kind in ("digit", "digraph")
        for marker, count in details["audit"].get(f"{kind}_row_counts", {}).items()
    ]
    save_csv(out / "orthography.csv", markers, ("corpus", "marker_type", "marker", "rows", "pairs"))
    if args.plots:
        save_plots(out, by_corpus)
    print((out / "summary.csv").read_text(encoding="utf-8"), end="")


def source_path(raw_dir, name):
    path = raw_dir / name
    if not path.exists():
        raw_dir.mkdir(parents=True, exist_ok=True)
        print(f"Downloading {name}", file=sys.stderr)
        with urlopen(DEFAULT_URLS[name], timeout=35) as response:
            data = response.read()
        if not data:
            raise ValueError(f"Empty download for {name}")
        path.write_bytes(data)
    return path


def checksum(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("arabizi_audit"))
    parser.add_argument("--raw-dir", type=Path, default=Path("arabizi_raw"))
    parser.add_argument("--datasets", nargs="+", choices=("atar", "lebanese", "varabizicues"), default=["atar", "lebanese", "varabizicues"])
    parser.add_argument("--gold", type=Path, help="Local CSV with arabizi, arabic, and optional group_id")
    parser.add_argument("--seed", type=int, default=364)
    parser.add_argument("--validation-fraction", type=float, default=0.1)
    parser.add_argument("--sample-size", type=int, default=15, help="Per corpus and split, for each sample type")
    parser.add_argument("--plots", action="store_true", help="Write a PDF figure (requires matplotlib)")
    args = parser.parse_args()
    if not 0 < args.validation_fraction < 1:
        parser.error("--validation-fraction must be between 0 and 1")
    if args.sample_size < 0:
        parser.error("--sample-size must be nonnegative")
    if args.out.exists() and (not args.out.is_dir() or any(args.out.iterdir())):
        parser.error("--out must be a new or empty directory")

    raw, provenance = [], {}

    def add(name, reader, *reader_args):
        path = source_path(args.raw_dir, name)
        provenance[name] = {"upstream_url": DEFAULT_URLS[name], "sha256": checksum(path)}
        raw.extend(reader(path, *reader_args))

    try:
        if "atar" in args.datasets:
            add("atar.xlsx", read_atar)
        if "lebanese" in args.datasets:
            for split in ("test", "train"):
                add(f"lebanese_{split}.parquet", read_lebanese, split)
        if "varabizicues" in args.datasets:
            add("variants.tsv", read_variants)
        if args.gold is not None:
            provenance["gold"] = {"local_file": args.gold.name, "sha256": checksum(args.gold)}
            raw.extend(read_gold(args.gold))
        if not raw:
            raise ValueError("No rows loaded")
        kept, duplicates_or_invalid = valid_unique(raw)
        final, overlaps = prepare(kept, args.seed, args.validation_fraction)
    except (OSError, ValueError, ImportError) as error:
        parser.exit(1, f"Could not prepare datasets: {error}\n")
    args.out.mkdir(parents=True, exist_ok=True)
    save_outputs(args.out, raw, kept, final, duplicates_or_invalid + overlaps, provenance, args)
    if args.gold and not any(pair.corpus == "gold" for pair in final):
        print("No valid gold rows survived the audit. Review exclusions.csv.", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
