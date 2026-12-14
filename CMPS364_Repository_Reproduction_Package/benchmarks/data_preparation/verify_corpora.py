from build_corpora import *

meta = json.loads((OUT / 'stats.json').read_text())
def load(name):
    with (OUT/name).open(encoding='utf-8', newline='') as f:
        return list(csv.DictReader(f))

l = load('Lebanese_Arabizi_to_Arabic.csv')
j = load('Jordanian_Lebanese_Arabizi_to_Arabic.csv')
lists = {'negations','stop_words'}
rbz = {'ar-rbz','rbz-ar'}
with_lists = [r for r in l if lists & set(r['source_datasets'].split('|'))]
list_only = [r for r in with_lists if not rbz & set(r['source_datasets'].split('|'))]
print('wordlists unique',len(with_lists),'added over RBZ',len(list_only))
uncertain = load_inputs()[2]
for k, data in [('lebanese',l),('joint',j)]:
    forms = defaultdict(set)
    groups = defaultdict(set)
    source_groups = defaultdict(set)
    target_groups = defaultdict(set)
    for r in data:
        forms[r['arabizi']].add(label_identity(r['arabizi'],r['arabic']))
        groups[r['group_id']].add(r['split'])
        source_groups[group_input(r['arabizi'])].add(r['split'])
        target_groups[group_target(r['arabic'])].add(r['split'])
        assert ROMAN.fullmatch(r['arabizi']) and r['arabic'] and '$' not in r['arabizi']
    assert len({r['id'] for r in data}) == len(forms) == len(data)
    assert all(len(v)==1 for index in (forms,groups,source_groups,target_groups) for v in index.values())
    assert not {r['arabizi'] for r in data} & uncertain
    assert {r['split'] for r in data} == ({'train','validation','test'} if k=='lebanese' else {'train','validation','test','atar_validation'})
    print(k,'verified',len(data),'rows')
joined = {r['id']:r for r in j if r['dialect'] in {'lebanese','both'}}
assert len(joined)==len(l)
for r in l:
    other = joined[r['id']]
    assert all(other[key]==r[key] for key in ('id','arabizi','arabic','split','group_id'))
    assert set(r['source_datasets'].split('|'))==set(other['source_datasets'].split('|'))-{'atar'}
for row in j:
    if row['split'] in {'validation','test'}:
        assert row['dialect']=='lebanese'
    if row['split']=='atar_validation':
        assert row['dialect']=='jordanian'
meta['lebanese']['list_only_rows']=len(list_only)
meta['lebanese']['confirmed_by_lists_and_rbz']=len(with_lists)-len(list_only)
meta['runs']={'atar_train':sum(r['split']=='train' and r['dialect'] in {'jordanian','both'} for r in j),
 'joint_train':sum(r['split']=='train' for r in j), 'lebanese_train':sum(r['split']=='train' for r in l)}
(OUT/'report_stats.json').write_text(json.dumps(meta,indent=2,ensure_ascii=False)+'\n')
print(meta['runs'])
