# HVWE x VSI-Bench — проверка карты полушария против правды БЕЗ LLM.
# Вопрос: карта сама неверна («глаза») или карта верна, а LLM ею не воспользовалась («подача»)?
# Запуск в Colab (CPU достаточно, ничего не скачивается):  %run /content/hvwe_mapcheck_colab_cell.py
# Читает готовые файлы прогона из /content/drive/MyDrive/hvwe_vsibench (или папки из HVWE_OUT):
#   hvwe_cache_pf16/<сцена>.json + .png, test.jsonl, answers_nf16_pf16_Qwen3-VL-2B-Instruct.jsonl
# Пишет mapcheck.csv и mapcheck_examples.png туда же.
import warnings
warnings.filterwarnings('ignore', message='Mean of empty slice')
import os, sys, json, csv, re, glob, math, collections

OUT = os.environ.get('HVWE_OUT', '/content/drive/MyDrive/hvwe_vsibench')
if OUT.startswith('/content/drive') and not os.path.isdir('/content/drive/MyDrive'):
    try:
        from google.colab import drive
        drive.mount('/content/drive')
    except ImportError:
        pass

import numpy as np
import matplotlib
try:
    get_ipython()                                   # noqa: F821  (в Colab/Jupyter рисуем прямо в выводе)
except NameError:
    matplotlib.use('Agg')
import matplotlib.pyplot as plt
from PIL import Image


def die(msg):
    print('\n!!! ' + msg)
    raise SystemExit(msg)


if not os.path.isdir(OUT):
    die(f'Папка с результатами не найдена: {OUT}. Подключи Google Drive (или задай HVWE_OUT).')

# ---------------------------------------------------------------- файлы
caches = sorted([p for p in glob.glob(os.path.join(OUT, 'hvwe_cache*')) if os.path.isdir(p)], key=lambda p: (not p.endswith('pf16'), p))
if not caches:
    die(f'Не найдена папка с картами hvwe_cache_pf16 в {OUT}.')
CACHE = caches[0]
ansf = sorted(glob.glob(os.path.join(OUT, 'answers_nf16_pf16_*.jsonl'))) or sorted(glob.glob(os.path.join(OUT, 'answers_*.jsonl')))
if not ansf:
    die(f'Не найден файл ответов answers_nf16_pf16_*.jsonl в {OUT}.')
ANS = ansf[0]
tj = os.path.join(OUT, 'test.jsonl')
if not os.path.exists(tj):
    die(f'Не найден {tj} (вопросы VSI-Bench с правильными ответами).')
print('папка:', OUT, '| карты:', os.path.basename(CACHE), '| ответы:', os.path.basename(ANS))

ROWS = {}
for l in open(tj, encoding='utf-8'):
    if l.strip():
        r = json.loads(l); ROWS[r['id']] = r
DONE = {}
for l in open(ANS, encoding='utf-8'):
    try:
        r = json.loads(l); DONE[(int(r['id']), r['cond'])] = r
    except Exception:
        pass
IDS = list(dict.fromkeys(i for i, _ in DONE))
missing_q = [i for i in IDS if i not in ROWS]
if missing_q:
    die(f'В test.jsonl нет {len(missing_q)} вопросов из файла ответов, например {missing_q[:3]}.')
print(f'вопросов в файле ответов: {len(IDS)}; сцен: {len({DONE[k]["scene"] for k in DONE})}')

# ---------------------------------------------------------------- официальная оценка (как в ячейке прогона)
NA_TYPES = {'object_abs_distance', 'object_counting', 'object_size_estimation', 'room_size_estimation'}
TYPES = ['object_counting', 'object_abs_distance', 'object_size_estimation', 'room_size_estimation',
         'object_rel_distance', 'object_rel_direction', 'route_planning', 'obj_appearance_order']
SKIP = {'object_rel_direction', 'route_planning'}          # нужны рассуждения о точке зрения — по карте не считаем
RU = {'object_counting': 'подсчёт объектов', 'object_abs_distance': 'расстояние, м', 'object_size_estimation': 'размер объекта',
      'room_size_estimation': 'площадь комнаты', 'object_rel_distance': 'что ближе', 'object_rel_direction': 'направление',
      'route_planning': 'маршрут', 'obj_appearance_order': 'порядок появления'}
CAP = 40                                                    # потолок числа объектов на карте


def grp(t):
    return 'object_rel_direction' if t.startswith('object_rel_direction') else t


def fuzzy(pred):
    return pred.split(' ')[0].rstrip('.').strip()


def mra(pred, gt):
    th = np.linspace(0.5, 0.95, int((0.95 - 0.5) / 0.05 + 2))
    return float((abs(pred - gt) / gt <= 1 - th).mean())


def score(q, pred):
    p = fuzzy(str(pred))
    if q['question_type'] in NA_TYPES:
        try:
            return mra(float(p), float(q['ground_truth']))
        except Exception:
            return 0.0
    return 1.0 if p.lower() == str(q['ground_truth']).lower() else 0.0


def type_score(items):
    """items: [(подтип, балл)]. Официально: среднее; для направления — среднее трёх подтипов."""
    if not items:
        return float('nan')
    if items[0][0].startswith('object_rel_direction'):
        subs = collections.defaultdict(list)
        for s, v in items:
            subs[s].append(v)
        return 100 * float(np.mean([np.mean(v) for v in subs.values()]))
    return 100 * float(np.mean([v for _, v in items]))


# ---------------------------------------------------------------- словарь: названия из вопросов -> классы детектора (VOCAB ячейки прогона)
VOCAB = ['door', 'table', 'chair', 'tv', 'sofa', 'window', 'refrigerator', 'trash bin', 'bed', 'stove', 'backpack', 'telephone',
         'lamp', 'ceiling light', 'stool', 'pillow', 'keyboard', 'monitor', 'toilet', 'mirror', 'heater', 'whiteboard', 'bookshelf',
         'microwave', 'printer', 'computer mouse', 'nightstand', 'washing machine', 'fireplace', 'laptop', 'clock', 'towel', 'closet',
         'radiator', 'kettle', 'bathtub', 'plant', 'basket', 'dishwasher', 'fan', 'suitcase', 'cup', 'power strip', 'counter',
         'blanket', 'cutting board', 'computer tower', 'exhaust fan', 'shoes', 'pan', 'coat rack', 'shoe rack', 'sink', 'bowl', 'crate',
         'guitar', 'piano', 'bag', 'headphones', 'bucket', 'cabinet', 'desk', 'oven', 'cushion', 'shower', 'wardrobe', 'curtain',
         'picture', 'person', 'box', 'bottle', 'book']
SYN = {                                                     # синонимы названий VSI-Bench -> классы детектора
    'trash can': ['trash bin'], 'washer': ['washing machine'], 'table lamp': ['lamp'], 'paper bag': ['bag'],
    'mattress': ['bed'], 'couch': ['sofa'], 'television': ['tv'], 'fridge': ['refrigerator'],
    'table': ['table', 'desk'], 'desk': ['desk', 'table'],     # стол и письменный стол детектор путает
    'cabinet': ['cabinet', 'closet', 'wardrobe'], 'closet': ['closet', 'wardrobe', 'cabinet'],
    'wardrobe': ['wardrobe', 'closet', 'cabinet'], 'stove': ['stove', 'oven'], 'oven': ['oven', 'stove'],
    'heater': ['heater', 'radiator'], 'radiator': ['radiator', 'heater'],
    'pillow': ['pillow', 'cushion'], 'cushion': ['cushion', 'pillow'],
    'lamp': ['lamp', 'ceiling light'], 'monitor': ['monitor', 'tv'],
}


def norm(s):
    return re.sub(r'\s+', ' ', s.strip().lower().rstrip('.'))


def classes_for(name):
    n = norm(name)
    return SYN.get(n, [n])


def find(J, name):
    """Сначала точное совпадение класса; синонимы — только если точного класса на карте нет."""
    objs = J.get('objects', [])
    exact = [o for o in objs if norm(o['cls']) == norm(name)]
    if exact:
        return exact
    cl = classes_for(name)
    return [o for o in objs if norm(o['cls']) in cl]


def center(o):
    return np.array(o['center'][:3], float)


def d3(a, b):
    return float(np.linalg.norm(center(a) - center(b)))


def opt_parts(q):
    out = []
    for o in q['options'] or []:
        m = re.match(r'\s*([A-Z])\.\s*(.*)', o)
        out.append((m.group(1), m.group(2).strip()) if m else ('?', o.strip()))
    return out


# ---------------------------------------------------------------- ответ только по карте
NOMAP = 'нет на карте'


def map_answer(q, J):
    """-> (ответ или None, статус, примечание, число для отношения карта/правда)."""
    t = q['question_type']; txt = q['question']
    if t == 'room_size_estimation':
        a = J.get('room', {}).get('mapped_floor_area_m2')
        if a is None:
            return None, NOMAP, 'на карте нет площади', None
        return f'{a:.1f}', 'ok', 'room.mapped_floor_area_m2', float(a)
    if t == 'object_counting':
        m = re.search(r'How many (.+?)(?:\(s\))? are in this room', txt)
        if not m:
            return None, 'не разобран вопрос', '', None
        n = len(find(J, m.group(1)))
        return str(n), ('ok' if n else NOMAP), f'{norm(m.group(1))}: {n} на карте', float(n)
    if t == 'object_size_estimation':
        m = re.search(r'of the (.+?), measured in', txt)
        if m and 'of the ' in m.group(1):
            m = re.search(r'.*of the (.+)', m.group(1))   # берём последнее «of the X»
        if not m:
            return None, 'не разобран вопрос', '', None
        objs = find(J, m.group(1))
        if not objs:
            return None, NOMAP, norm(m.group(1)), None
        best = max(objs, key=lambda o: o.get('views', 0))      # при нескольких экземплярах — самый часто видимый
        v = 100 * max(best['size_lwh'])
        return f'{v:.0f}', 'ok', f'{norm(m.group(1))}: id {best["id"]} из {len(objs)}', v
    if t == 'object_abs_distance':
        m = re.search(r'distance between the (.+?) and the (.+?) \(in meters\)', txt)
        if not m:
            return None, 'не разобран вопрос', '', None
        A, B = find(J, m.group(1)), find(J, m.group(2))
        miss = [norm(n) for n, L in ((m.group(1), A), (m.group(2), B)) if not L]
        if miss:
            return None, NOMAP, 'нет: ' + ', '.join(miss), None
        d = min(d3(a, b) for a in A for b in B)                # ближайшая пара центров; правда VSI — между ближайшими точками
        return f'{d:.2f}', 'ok', f'центры, ближайшая пара из {len(A)}x{len(B)}', d
    if t == 'object_rel_distance':
        m = re.search(r'closest to the (.+?)\?', txt)
        ref = find(J, m.group(1)) if m else []
        if not ref:
            return None, NOMAP, 'нет опорного: ' + (norm(m.group(1)) if m else '?'), None
        best, absent = [], []
        for letter, name in opt_parts(q):
            objs = [o for o in find(J, name) if o not in ref] or find(J, name)
            if not objs:
                absent.append(name); continue
            best.append((min(d3(a, b) for a in ref for b in objs), letter))
        if not best:
            return None, NOMAP, 'нет ни одного варианта', None
        best.sort()
        return best[0][1], 'ok', ('нет на карте варианты: ' + ', '.join(absent)) if absent else '', None
    if t == 'obj_appearance_order':
        first = {}
        names = set()
        for _, seq in opt_parts(q):
            names |= {norm(x) for x in seq.split(',')}
        miss = []
        for n in names:
            objs = find(J, n)
            if objs:
                first[n] = min(float(o['first_seen_s']) for o in objs)
            else:
                miss.append(n)
        if miss:
            return None, NOMAP, 'нет: ' + ', '.join(sorted(miss)), None
        for letter, seq in opt_parts(q):
            ts = [first[norm(x)] for x in seq.split(',')]
            if all(ts[i] <= ts[i + 1] for i in range(len(ts) - 1)):
                return letter, 'ok', '', None
        return None, 'порядок на карте не совпал ни с одним вариантом', '', None
    return None, 'не считаем', 'нужна точка зрения', None


# ---------------------------------------------------------------- карты
MAPS, NOPNG = {}, []
scenes = sorted({(ROWS[i]['dataset'], ROWS[i]['scene_name']) for i in IDS})
no_map = []
for d, s in scenes:
    p = os.path.join(CACHE, f'{d}_{s}.json')
    if os.path.exists(p):
        try:
            MAPS[(d, s)] = json.load(open(p, encoding='utf-8'))
        except Exception as e:
            print('  не читается карта', p, type(e).__name__)
    if (d, s) not in MAPS:
        no_map.append(f'{d}/{s}')
if no_map:
    print(f'ВНИМАНИЕ: нет карты для {len(no_map)} сцен: {", ".join(no_map[:8])}{" ..." if len(no_map) > 8 else ""}')
if not MAPS:
    die('Ни одной карты не найдено — проверять нечего.')

# ---------------------------------------------------------------- по вопросам
out_rows = []
for i in IDS:
    q = ROWS[i]; k = (q['dataset'], q['scene_name']); t = grp(q['question_type'])
    J = MAPS.get(k)
    if t in SKIP:
        ans, st, note, val = None, 'не считаем', 'нужна точка зрения', None
    elif J is None:
        ans, st, note, val = None, 'нет карты сцены', '', None
    else:
        ans, st, note, val = map_answer(q, J)
    sc = 0.0 if (ans is None or t in SKIP) else score(q, ans)
    gt = float(q['ground_truth']) if q['question_type'] in NA_TYPES else None
    ratio = (val / gt) if (val is not None and gt) else None
    row = {'id': i, 'scene': '/'.join(k), 'type': t, 'sub': q['question_type'], 'question': q['question'].replace('\n', ' '),
           'gt': q['ground_truth'], 'map_answer': '' if ans is None else ans, 'map_status': st, 'map_score': '' if t in SKIP else round(sc, 3),
           'map_over_gt': '' if ratio is None else round(ratio, 3), 'note': note,
           'scale': (J or {}).get('_meta', {}).get('scale', ''), 'n_objects': len((J or {}).get('objects', [])) if J else ''}
    for c in 'ABC':
        r = DONE.get((i, c))
        row['pred_' + c] = r['pred'] if r else ''
        row[c] = '' if not r else (r['score'] if isinstance(r.get('score'), (int, float)) else score(q, r['pred']))
    out_rows.append(row)

csv_path = os.path.join(OUT, 'mapcheck.csv')
try:
    with open(csv_path, 'w', newline='', encoding='utf-8-sig') as f:
        w = csv.DictWriter(f, fieldnames=list(out_rows[0].keys())); w.writeheader(); w.writerows(out_rows)
except OSError as e:
    csv_path = None; print('не удалось записать CSV:', e)

# ---------------------------------------------------------------- таблица
by_t = collections.defaultdict(list)
for r in out_rows:
    by_t[r['type']].append(r)


def cond_score(rs, c):
    it = [(r['sub'], float(r[c])) for r in rs if r[c] != '']
    return type_score(it) if it else float('nan')


def fmap(x, f='{:6.1f}'):
    return '     —' if x is None or (isinstance(x, float) and math.isnan(x)) else f.format(x)


print('\n' + '=' * 104)
print('Ответ ТОЛЬКО ПО КАРТЕ (без LLM) против A / B / C. Баллы 0–100: MRA для чисел, точность для вариантов.')
print('«нет на карте» = нужного объекта нет среди объектов карты, ответ засчитан как 0. Отношение = медиана (карта / правда).')
hdr = f'{"тип":20s}{"N":>4s}{"карта":>8s}{"A":>8s}{"B":>8s}{"C":>8s}{"нет на карте":>14s}{"карта/правда":>14s}'
print(hdr); print('-' * len(hdr))
S = {}
for t in TYPES:
    rs = by_t.get(t, [])
    if not rs:
        continue
    ms = None if t in SKIP else type_score([(r['sub'], float(r['map_score'])) for r in rs])
    miss = None if t in SKIP else 100 * np.mean([r['map_status'] in (NOMAP, 'нет карты сцены') for r in rs])
    ratios = [r['map_over_gt'] for r in rs if r['map_over_gt'] != '']
    rat = float(np.median(ratios)) if ratios else None
    S[t] = {'n': len(rs), 'map': ms, 'A': cond_score(rs, 'A'), 'B': cond_score(rs, 'B'), 'C': cond_score(rs, 'C'), 'miss': miss, 'ratio': rat}
    print(f'{RU[t]:20s}{len(rs):4d}{(fmap(ms) if ms is not None else "не счит"):>8s}{fmap(S[t]["A"]):>8s}{fmap(S[t]["B"]):>8s}'
          f'{fmap(S[t]["C"]):>8s}{(fmap(miss, "{:5.0f}%") if miss is not None else "     —"):>14s}'
          f'{(fmap(rat, "x{:5.2f}") if rat is not None else "     —"):>14s}')
print('-' * len(hdr))
calc = [t for t in TYPES if t in S and S[t]['map'] is not None]
for name, ts in (('среднее посчитанных', calc), ('из них пространств.', [t for t in calc if t != 'object_counting'])):
    if ts:
        m = lambda key: float(np.nanmean([S[t][key] for t in ts]))
        print(f'{name + f" ({len(ts)})":20s}{"":4s}{fmap(m("map")):>8s}{fmap(m("A")):>8s}{fmap(m("B")):>8s}{fmap(m("C")):>8s}')

# ---------------------------------------------------------------- масштаб и потолок 40 объектов
sc_area = []
for r in out_rows:
    if r['type'] == 'room_size_estimation' and r['map_over_gt'] != '' and r['scale'] != '':
        sc_area.append((float(r['scale']), float(r['map_over_gt']), r['scene']))
print()
scales = [float(J['_meta']['scale']) for J in MAPS.values() if 'scale' in J.get('_meta', {})]
if scales:
    print(f'Масштаб карт (_meta.scale): мин x{min(scales):.2f}, медиана x{float(np.median(scales)):.2f}, макс x{max(scales):.2f} ({len(scales)} сцен)')
if len({a for a, _, _ in sc_area}) > 2:
    x, y = np.array([a for a, _, _ in sc_area]), np.array([b for _, b, _ in sc_area])
    pr = float(np.corrcoef(x, y)[0, 1]); sr = float(np.corrcoef(np.argsort(np.argsort(x)), np.argsort(np.argsort(y)))[0, 1])
    lx, ly = np.log(np.clip(x, 1e-6, None)), np.log(np.clip(y, 1e-6, None))
    lr = float(np.corrcoef(lx, ly)[0, 1]) if lx.std() > 0 and ly.std() > 0 else float('nan')
    print(f'Связь масштаба и ошибки площади (карта/правда), {len(x)} сцен: Пирсон r={pr:+.2f}, в логарифмах r={lr:+.2f}, Спирмен r={sr:+.2f}')
    print('  Если связь сильная и положительная — площадь завышена там, где завышен масштаб: виноват масштаб.')
else:
    print('Связь масштаба и ошибки площади: мало сцен с площадью.')
nob = {f'{d}/{s}': len(J.get('objects', [])) for (d, s), J in MAPS.items()}
capped = [k for k, n in nob.items() if n >= CAP]
print(f'Сцен с потолком {CAP} объектов: {len(capped)} из {len(nob)}; медиана объектов на карте: {float(np.median(list(nob.values()))):.0f}')
cnt_rows = [r for r in out_rows if r['type'] == 'object_counting']
if cnt_rows:
    cc = [r for r in cnt_rows if r['n_objects'] != '' and r['n_objects'] >= CAP]
    und = [r for r in cnt_rows if r['map_over_gt'] != '' and r['map_over_gt'] < 1]
    zero = [r for r in cnt_rows if r['map_status'] == NOMAP]
    print(f'Подсчёт: вопросов в сценах с потолком {CAP}: {len(cc)} из {len(cnt_rows)}; карта насчитала меньше правды: {len(und)}; '
          f'категории нет на карте совсем: {len(zero)}')
unp = [r for r in out_rows if r['map_status'] == 'не разобран вопрос']
if unp:
    print('Не удалось разобрать вопрос:', len(unp), [r['id'] for r in unp[:5]])

# ---------------------------------------------------------------- вывод по типам
print('\nВЫВОД ПО ТИПАМ (ориентир, по 25 вопросам на тип — шумно):')
for t in TYPES:
    if t not in S:
        continue
    s = S[t]
    if s['map'] is None:
        print(f'  {RU[t]:20s} не считаем: нужен учёт точки зрения; C здесь {fmap(s["C"]).strip()}, A {fmap(s["A"]).strip()}')
        continue
    m, b, a = s['map'], s['B'], s['A']
    extra = f'; нет на карте {s["miss"]:.0f}%' if s['miss'] else ''
    extra += f'; карта/правда x{s["ratio"]:.2f}' if s['ratio'] is not None else ''
    if not math.isnan(b) and m >= b + 5:
        v = 'LLM не воспользовалась картой (проблема подачи): сама карта отвечает лучше, чем B'
    elif m < 30 or (not math.isnan(a) and m < a - 5):
        v = 'карта сама неверна (проблема глаз)'
        if not math.isnan(b) and m >= b - 5:
            v += '; B примерно на уровне карты — LLM ей и следовала'
    elif not math.isnan(b) and m >= b - 5:
        v = 'карта и B на одном уровне: LLM, похоже, следовала карте; карта не лучше A'
    else:
        v = 'неоднозначно: карта средняя, но B ниже карты — отчасти подача'
    print(f'  {RU[t]:20s} карта {m:.1f}, A {fmap(a).strip()}, B {fmap(b).strip()} -> {v}{extra}')

# ---------------------------------------------------------------- примеры сцен
room_gt = {}
for r in ROWS.values():
    if r['question_type'] == 'room_size_estimation':
        room_gt[(r['dataset'], r['scene_name'])] = float(r['ground_truth'])
cand = [k for k in MAPS if k in room_gt and room_gt[k] > 0 and MAPS[k].get('room', {}).get('mapped_floor_area_m2') is not None]
cand.sort(key=lambda k: MAPS[k]['room']['mapped_floor_area_m2'] / room_gt[k])
pick = []
if cand:
    pick = list(dict.fromkeys([cand[len(cand) // 2], cand[-1], cand[0]])) if len(cand) > 2 else cand
for k in MAPS:
    if len(pick) >= 3:
        break
    if k not in pick:
        pick.append(k)
pick = pick[:3]


def scene_text(k):
    J = MAPS[k]; L = [f'{k[0]}/{k[1]}']
    mt = J.get('_meta', {})
    L.append(f'масштаб x{mt.get("scale", float("nan")):.2f}, объектов {len(J.get("objects", []))}'
             + (f' (ПОТОЛОК {CAP})' if len(J.get('objects', [])) >= CAP else '') + f', кадров {mt.get("frames", "?")}')
    a = J.get('room', {}).get('mapped_floor_area_m2')
    if k in room_gt:
        L.append(f'площадь: правда {room_gt[k]:.1f} м², карта {a} м²' + (f' (x{a / room_gt[k]:.2f})' if a else ''))
    elif a:
        L.append(f'площадь по карте {a} м² (правды в test.jsonl нет)')
    qs = [r for r in ROWS.values() if (r['dataset'], r['scene_name']) == k]
    L.append('правда по этой сцене (весь test.jsonl) | карта:')
    for r in sorted([r for r in qs if r['question_type'] == 'object_counting'], key=lambda r: r['question']):
        cat = re.search(r'How many (.+?)(?:\(s\))? are', r['question']).group(1)
        L.append(f'  сколько {cat}: {r["ground_truth"]} | {len(find(J, cat))}')
    for r in sorted([r for r in qs if r['question_type'] == 'object_size_estimation'], key=lambda r: r['question']):
        cat = r['question'].split(', measured in')[0].split('of the ')[-1]
        objs = find(J, cat)
        mv = f'{100 * max(max(o["size_lwh"]) for o in objs):.0f}..{100 * min(max(o["size_lwh"]) for o in objs):.0f}' if len(objs) > 1 else \
             (f'{100 * max(objs[0]["size_lwh"]):.0f}' if objs else '—')
        L.append(f'  размер {cat}: {r["ground_truth"]} см | {mv}')
    for r in sorted([r for r in qs if r['question_type'] == 'object_abs_distance'], key=lambda r: r['question'])[:6]:
        m = re.search(r'distance between the (.+?) and the (.+?) \(in meters\)', r['question'])
        A, B = find(J, m.group(1)), find(J, m.group(2))
        dd = f'{min(d3(x, y) for x in A for y in B):.2f}' if A and B else '—'
        L.append(f'  расст. {m.group(1)}–{m.group(2)}: {r["ground_truth"]} м | {dd}')
    cls = collections.Counter(norm(o['cls']) for o in J.get('objects', []))
    L.append('классы на карте: ' + ', '.join(f'{c}×{n}' for c, n in cls.most_common()))
    return '\n'.join(L)


if pick:
    fig, axes = plt.subplots(len(pick), 2, figsize=(14, 6.6 * len(pick)), gridspec_kw={'width_ratios': [1, 1.25]})
    axes = np.atleast_2d(axes)
    for ax_i, k in zip(axes, pick):
        p = os.path.join(CACHE, f'{k[0]}_{k[1]}.png')
        if os.path.exists(p):
            ax_i[0].imshow(Image.open(p).convert('RGB'))
        else:
            ax_i[0].text(0.5, 0.5, 'нет картинки карты', ha='center')
        ax_i[0].axis('off'); ax_i[0].set_title(f'{k[0]}/{k[1]}', fontsize=10)
        ax_i[1].axis('off')
        ax_i[1].text(0, 1, scene_text(k), va='top', ha='left', fontsize=10, family='DejaVu Sans Mono')
    with __import__('warnings').catch_warnings():
        __import__('warnings').simplefilter('ignore')
        fig.tight_layout(w_pad=1.0)
    try:
        fig.savefig(os.path.join(OUT, 'mapcheck_examples.png'), dpi=90)
    except OSError:
        pass
    if matplotlib.get_backend().lower() != 'agg':
        plt.show()
    else:
        plt.close(fig)
    print('\nПримеры: средняя, самая завышенная и самая заниженная по площади сцена. '
          'Размеры на карте — наибольший габарит объекта (для нескольких экземпляров — диапазон).')

print('\nГотово.' + (f' Построчная таблица: {csv_path}' if csv_path else ''))
