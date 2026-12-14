from collections import Counter, defaultdict
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
import csv
import json
import random
import re
import unicodedata as ud

HERE = Path(__file__).resolve().parent
OUT = HERE / 'generated'
from audit_arabizi import clean, read_atar, script_letter

REFERENCE = HERE / 'sources'
ANNOTATIONS = HERE / 'annotations'
INPUTS = {
    'ar-rbz': REFERENCE / 'ar-rbz.txt',
    'rbz-ar': REFERENCE / 'rbz-ar.txt',
    'negations': ANNOTATIONS / 'negations_arabizi_to_arabic.tsv',
    'stop_words': ANNOTATIONS / 'stop_words_arabizi_to_arabic.tsv',
    'atar': REFERENCE / 'atar.xlsx',
}
LEBANESE = {'ar-rbz', 'rbz-ar', 'negations', 'stop_words'}
KNOWN_FOREIGN = {
    'logiquement', 'bonjour', 'bonsoir', 'salut', 'merci', 'beaucoup',
    'sorry', 'thanks', 'please', 'hello', 'goodbye', 'goodnight',
    'because', 'however', 'okay', 'ok', 'yes', 'no',
}
REVIEW_EXCLUSIONS = {'23joubi', 'falastine'}
SOURCE_RANK = {'negations': 0, 'stop_words': 1, 'rbz-ar': 2, 'ar-rbz': 3, 'atar': 4}
ROMAN = re.compile(r"[a-z0-9']+\Z")
ROMAN_REPEAT = re.compile(r'([a-z0-9])\1+')
FORM_KEYS = str.maketrans({'’':"'", '‘':"'", 'ʼ':"'", '′':"'"})
TARGET_GROUP_FOLD = str.maketrans('أإآٱىة', 'اااايه')
FIELDS = ('id','arabizi','arabic','split','dialect','group_id','source_datasets')
SEED = 364


@dataclass(frozen=True)
class Candidate:
    source: str
    x: str
    y: str


@dataclass(frozen=True)
class Entry:
    x: str
    y: str
    sources: frozenset

    @property
    def from_lebanon(self):
        return bool(self.sources & LEBANESE)


def roman(value):
    return ud.normalize('NFKC', clean(value)).casefold().translate(FORM_KEYS)


def target_key(value):
    text = ud.normalize('NFKC', value).replace('ـ', '')
    return ''.join(c for c in text if not c.isspace() and not ud.category(c).startswith('M'))


def label_identity(x, y):
    label = target_key(y)
    if x in {'halla2', 'hala2'} and label in {'هلق', 'هلأ'}:
        return 'هلق'
    return label


def group_input(value):
    return ROMAN_REPEAT.sub(r'\1', value)


def group_target(value):
    label = target_key(value)
    if label in {'هلق', 'هلأ'}:
        return 'هلق'
    return label.translate(TARGET_GROUP_FOLD)


def digest(value):
    return sha256(value.encode('utf-8')).hexdigest()[:16]


def load_inputs():
    raw = Counter()
    rejects = defaultdict(Counter)
    uncertain = set()
    raw_list_status = {}
    candidates = []
    for source in ('ar-rbz','rbz-ar'):
        lines = INPUTS[source].read_text(encoding='utf-8-sig').splitlines()
        for line in lines:
            raw[source] += 1
            fields = clean(line).split()
            if len(fields) != 2:
                rejects[source]['malformed_pair'] += 1
                continue
            x, y = reversed(fields) if source == 'ar-rbz' else fields
            candidates.append(Candidate(source, x, y))
    for source in ('negations','stop_words'):
        with INPUTS[source].open(encoding='utf-8-sig', newline='') as stream:
            rows = list(csv.DictReader(stream, delimiter='\t'))
        raw[source] = len(rows)
        raw_list_status[source] = dict(Counter(row['status'] for row in rows))
        for row in rows:
            if row['status'] != 'ready' or row['alternatives'].strip():
                rejects[source]['unresolved_or_multiple_forms_in_lists'] += 1
                uncertain.add(roman(row['arabizi']))
            else:
                candidates.append(Candidate(source, row['arabizi'], row['arabic']))
    for pair in read_atar(INPUTS['atar']):
        raw['atar'] += 1
        candidates.append(Candidate('atar', pair.arabizi, pair.arabic))
    return raw, rejects, uncertain, raw_list_status, candidates


def accepted_candidates(candidates, uncertain, rejects, normalizations):
    candidates_by_input = defaultdict(list)
    for row in candidates:
        x, y = roman(row.x), clean(row.y).replace('ـ','')
        if row.source == 'atar' and '$' in x and x.count('$') <= y.count('ش'):
            x = x.replace('$', 'sh')
            normalizations['atar_dollar_to_sh'] += 1
        if not x or not y:
            rejects[row.source]['missing_side'] += 1
        elif x in uncertain:
            rejects[row.source]['unresolved_input_from_lists'] += 1
        elif x in KNOWN_FOREIGN:
            rejects[row.source]['known_foreign_form'] += 1
        elif x in REVIEW_EXCLUSIONS:
            rejects[row.source]['questionable_alignment_spot_check'] += 1
        elif not ROMAN.fullmatch(x) or not any('a' <= c <= 'z' for c in x):
            rejects[row.source]['invalid_or_nonword_romanization'] += 1
        elif not any(script_letter(c,'ARABIC') for c in y) or any(
            c != ' ' and not script_letter(c, 'ARABIC')
            and not (ud.category(c).startswith('M') and 'ARABIC' in ud.name(c,''))
            for c in y
        ):
            rejects[row.source]['invalid_arabic_script'] += 1
        else:
            candidates_by_input[x].append(Candidate(row.source, x, y))
    return candidates_by_input


def resolve_pairs(groups, rejects):
    cleaned = []
    ambiguity = Counter()
    duplicates_within_source = Counter()
    for x, rows in sorted(groups.items()):
        targets = {label_identity(x, row.y) for row in rows}
        if len(targets) > 1:
            source_set = {r.source for r in rows}
            exists_both = bool(source_set & LEBANESE) and 'atar' in source_set
            ambiguity['cross_source_with_atar' if exists_both else 'within_lebanese_or_atar'] += 1
            for row in rows:
                rejects[row.source]['competing_arabic_targets'] += 1
            continue
        selected = min(rows, key=lambda row: (
            SOURCE_RANK[row.source], sum(ud.category(c).startswith('M') for c in row.y), row.y,
        ))
        for source, count in Counter(row.source for row in rows).items():
            duplicates_within_source[source] += count - 1
        cleaned.append(Entry(x, selected.y, frozenset(row.source for row in rows)))
    return cleaned, ambiguity, duplicates_within_source


def group_entries(entries):
    parent = list(range(len(entries)))
    seen = {}

    def root(index):
        while parent[index] != index:
            parent[index] = parent[parent[index]]
            index = parent[index]
        return index

    for index, row in enumerate(entries):
        for key in (('input', group_input(row.x)), ('target', group_target(row.y))):
            before = root(seen.setdefault(key, index))
            after = root(index)
            parent[max(before, after)] = min(before, after)
    result = defaultdict(list)
    for index, row in enumerate(entries):
        result[root(index)].append(row)
    return list(result.values())


def take_groups(groups, count, weight, seed):
    order = list(groups)
    random.Random(seed).shuffle(order)
    selected, remaining = [], []
    selected_weight = 0
    for group in order:
        add = weight(group)
        if selected_weight < count and abs(count - (selected_weight + add)) <= count - selected_weight:
            selected.append(group)
            selected_weight += add
        else:
            remaining.append(group)
    return selected, remaining


def export(entries):
    groups = group_entries(entries)
    lebanese_groups = [g for g in groups if any(e.from_lebanon for e in g)]
    jordanian_only = [g for g in groups if not any(e.from_lebanon for e in g)]
    lebanese_weight = lambda g: sum(e.from_lebanon for e in g)
    lebanese_count = sum(lebanese_weight(g) for g in lebanese_groups)
    count_each = round(.1 * lebanese_count)
    test, remaining = take_groups(lebanese_groups, count_each, lebanese_weight, SEED)
    val, train = take_groups(remaining, count_each, lebanese_weight, SEED + 1)
    available_atar = sum('atar' in e.sources for g in train + jordanian_only for e in g)
    atar_val, atar_train = take_groups(jordanian_only, round(.1 * available_atar), len, SEED + 2)
    result = []
    removed_atar = 0
    for split, group_list in (('train', train + atar_train), ('validation', val), ('test', test), ('atar_validation', atar_val)):
        for group in group_list:
            group_id = 'g_' + digest('\n'.join(e.x for e in group))
            for e in group:
                sources = e.sources
                if split in ('validation','test') and 'atar' in sources:
                    removed_atar += 1
                    sources = sources - {'atar'}
                if not sources:
                    continue
                dialect = 'both' if 'atar' in sources and sources & LEBANESE else (
                    'jordanian' if 'atar' in sources else 'lebanese'
                )
                result.append(dict(
                    id='p_' + digest(e.x), arabizi=e.x, arabic=e.y, split=split, dialect=dialect,
                    group_id=group_id, source_datasets='|'.join(sorted(sources)),
                ))
    return result, removed_atar


def write_csv(name, rows):
    path = OUT / name
    with path.open('w', encoding='utf-8', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=FIELDS, lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)
    return sha256(path.read_bytes()).hexdigest()


def describe(rows):
    counts = defaultdict(Counter)
    for r in rows:
        counts[r['split']][r['dialect']] += 1
    return {
        'rows':len(rows),
        'distinct_arabic_labels':len({r['arabic'] for r in rows}),
        'multi_token_targets':sum(len(r['arabic'].split())>1 for r in rows),
        'group_counts':{s:len({r['group_id'] for r in rows if r['split']==s}) for s in counts},
        'split_dialect':{s:dict(val) for s,val in counts.items()},
        'digit_coverage':{
            d:sum(bool(re.search(rf'[a-z]{d}|{d}[a-z]',r['arabizi'])) for r in rows)
            for d in '2356789'
        },
        'bytes_with_eos_max':{
            a:max(len(r[a].encode('utf-8'))+1 for r in rows) for a in ('arabizi','arabic')
        },
        'source_contributions':dict(Counter(src for r in rows for src in r['source_datasets'].split('|'))),
    }


def main():
    OUT.mkdir(exist_ok=True)
    raw, rejects, uncertain, raw_list_status, input_rows = load_inputs()
    normalizations = Counter()
    by_input = accepted_candidates(input_rows, uncertain, rejects, normalizations)
    entries, ambiguity, duplicates_within_source = resolve_pairs(by_input, rejects)
    mixed, removed_atar = export(entries)
    lebanese = []
    for r in mixed:
        sources = set(r['source_datasets'].split('|')) & LEBANESE
        if sources:
            lebanese.append(dict(r, dialect='lebanese', source_datasets='|'.join(sorted(sources))))
    lebanese_hash = write_csv('Lebanese_Arabizi_to_Arabic.csv', lebanese)
    mixed_hash = write_csv('Jordanian_Lebanese_Arabizi_to_Arabic.csv', mixed)
    pre_split_sources = Counter(src for e in entries for src in e.sources)
    for src,n in raw.items():
        assert n == sum(rejects[src].values()) + duplicates_within_source[src] + pre_split_sources[src], src
    assert pre_split_sources['atar'] == removed_atar + sum(r['dialect'] in {'jordanian','both'} for r in mixed)

    metadata = {
        'seed': SEED,
        'sources':{
            src:{
                'sha256':sha256(file.read_bytes()).hexdigest(),
                'raw':raw[src],
                'exclusions_by_reason':dict(rejects[src]),
                'repeated_rows_same_source':duplicates_within_source[src],
                'accepted_unique_before_holdouts':pre_split_sources[src],
            }
            for src,file in INPUTS.items()
        },
        'raw_list_status':raw_list_status,
        'normalizations':dict(normalizations),
        'distinct_ambiguous_source_forms_removed':dict(ambiguity),
        'unresolved_list_forms':len(uncertain),
        'atar_suppressed_for_lebanese_holdouts':removed_atar,
        'lebanese':dict(describe(lebanese), sha256=lebanese_hash),
        'joint':dict(describe(mixed), sha256=mixed_hash),
    }
    (OUT/'stats.json').write_text(json.dumps(metadata,indent=2,ensure_ascii=False)+'\n',encoding='utf-8')
    print(json.dumps(metadata,indent=2,ensure_ascii=False))


if __name__ == '__main__':
    main()
