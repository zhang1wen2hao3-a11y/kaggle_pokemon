import csv, glob, os
from collections import Counter

card = {}
for r in csv.DictReader(open('/home/zhang/code/kaggle/the-pokemon-company/port_repo/data/EN_Card_Data.csv', encoding='utf-8-sig')):
    try:
        card[int(r['Card ID'])] = r['Card Name']
    except Exception:
        pass

keys = ['Blaziken ex', 'Mega Lopunny ex', 'Mega Froslass ex', 'Clefairy ex', 'Zoroark ex', 'Cornerstone Mask Ogerpon ex', 'Raging Bolt ex']
for key in keys:
    found = []
    for p in glob.glob('/home/zhang/code/kaggle/the-pokemon-company/decks/pool_field/*.csv') + glob.glob('/home/zhang/code/kaggle/the-pokemon-company/decks/pool_final/*.csv'):
        ids = [int(x) for x in open(p) if x.strip()]
        if any(card.get(i) == key for i in ids):
            found.append(os.path.basename(p))
    print(key, len(found), found[:15])
