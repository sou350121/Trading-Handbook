"""Offline dating audit: rounded paper aggregates and a constructed paired control."""
from __future__ import annotations

import argparse
from bisect import bisect_left
import csv
import hashlib
import io
import json
from decimal import Decimal, InvalidOperation
from pathlib import Path

SOURCE = 'https://arxiv.org/html/2612.28838v1'
DEFAULT_CSV = Path(__file__).with_suffix('.csv')
PAPER_SHA256 = '59e9c1a9e32cb1cdbfd803271bb71b5111be92fa814cb9146b07744034c264bc'
FIELDS = ('preset','model','mask','sample_n','up_n','correct_year_n','wrong_year_n',
          'correct_ba_pct','wrong_ba_pct','year_gap_pp','year_ci_low','year_ci_high',
          'overall_ba_pct','following_pp','follow_ci_low','follow_ci_high','source')
COUNTS = FIELDS[3:7]
PCTS = FIELDS[7:16]


def decimal_tenth(text, field):
    try:
        value = Decimal(str(text))
    except InvalidOperation as exc:
        raise ValueError(f'{field}: numeric value required') from exc
    if not value.is_finite() or abs(value) > 100 or value * 10 != (value * 10).to_integral_value():
        raise ValueError(f'{field}: finite one-decimal percentage in [-100,100] required')
    return float(value)


def group_extrema(n, ba, population_up, population_down):
    """Enumerate integer confusion counts compatible with inclusive half-unit rounding.

    Objective numerator is TP*population_down + TN*population_up.
    Endpoints retain witnesses; no independence or subgroup-prevalence assumption.
    """
    q = int(Decimal(str(ba)) * 10)
    result = {}
    for up in range(max(1, n-population_down), min(n-1, population_up)+1):
        down = n-up
        low = (2*q-1)*up*down
        high = (2*q+1)*up*down
        candidates = []
        for tp in range(up+1):
            denominator = 1000*up
            lower = max(0, -(-(low-1000*tp*down)//denominator))
            upper = min(down, (high-1000*tp*down)//denominator)
            if lower <= upper:
                for tn in range(lower, upper+1):
                    objective = tp*population_down + tn*population_up
                    candidates.append((objective, {'up':up,'down':down,'tp':tp,'tn':tn}))
        if candidates:
            result[up] = (min(candidates,key=lambda x:x[0]), max(candidates,key=lambda x:x[0]),
                          sorted({candidate[0] for candidate in candidates}))
    return result


def denominator_bounds(row):
    """Sharp feasible endpoints given subgroup rounded BA, n and total class counts."""
    total, up = row['sample_n'], row['up_n']
    down = total-up
    missing = total-row['correct_year_n']-row['wrong_year_n']
    correct = group_extrema(row['correct_year_n'],row['correct_ba_pct'],up,down)
    wrong = group_extrema(row['wrong_year_n'],row['wrong_ba_pct'],up,down)
    low, high, low_witness, high_witness = None,None,None,None
    allocations = 0
    overall_feasible = 'overall_ba_pct' not in row
    missing_support = {}
    if not overall_feasible:
        q = int(Decimal(str(row['overall_ba_pct']))*10)
        overall_low = -(-((2*q-1)*up*down)//1000)
        overall_high = ((2*q+1)*up*down)//1000
    for cu, (cl,ch,cs) in correct.items():
        for wu,(wl,wh,ws) in wrong.items():
            mu = up-cu-wu
            if not 0 <= mu <= missing:
                continue
            allocations += 1
            md = missing-mu
            if not overall_feasible:
                # Check discrete attainability, not merely membership in the
                # enclosing interval: small samples can have substantial holes.
                if (mu,md) not in missing_support:
                    missing_support[mu,md] = {tp*down+tn*up
                        for tp in range(mu+1) for tn in range(md+1)}
                for objective in cs:
                    for remainder in missing_support[mu,md]:
                        index = bisect_left(ws,overall_low-objective-remainder)
                        if index < len(ws) and objective+remainder+ws[index] <= overall_high:
                            overall_feasible = True
                            break
                    if overall_feasible:
                        break
            candidate_low = cl[0]+wl[0]
            candidate_high = ch[0]+wh[0]+mu*down+md*up
            if low is None or candidate_low < low:
                low = candidate_low
                low_witness = {'correct':cl[1],'wrong':wl[1],
                               'unreadable':{'up':mu,'down':md,'tp':0,'tn':0}}
            if high is None or candidate_high > high:
                high = candidate_high
                high_witness = {'correct':ch[1],'wrong':wh[1],
                                'unreadable':{'up':mu,'down':md,'tp':mu,'tn':md}}
    if low is None:
        raise ValueError('No integer confusion matrices match counts and rounded accuracies')
    factor = 50/(up*down)
    return {'interval':[low*factor,high*factor], 'allocations':allocations,
            'low_witness':low_witness,'high_witness':high_witness,
            'overall_rounded_feasible':overall_feasible}


def load_rows(path):
    canonical = Path(path).read_text(encoding='utf-8-sig').replace('\r\n','\n').replace('\r','\n')
    reader = csv.DictReader(io.StringIO(canonical), strict=True)
    if reader.fieldnames != list(FIELDS):
        raise ValueError('CSV header must be '+','.join(FIELDS))
    try:
        records = list(reader)
    except csv.Error as exc:
        raise ValueError('Malformed CSV: '+str(exc)) from exc
    rows, seen = [], set()
    for line, record in enumerate(records,2):
        if None in record or any(v is None or not v.strip() for v in record.values()):
            raise ValueError(f'row {line}: missing or extra fields')
        row = {k:v.strip() for k,v in record.items()}
        if row['preset'] in seen:
            raise ValueError('duplicate preset '+row['preset'])
        seen.add(row['preset'])
        for field in COUNTS:
            if not row[field].isascii() or not row[field].isdigit():
                raise ValueError(f'{field}: unsigned integer required')
            row[field] = int(row[field])
        for field in PCTS:
            row[field] = decimal_tenth(row[field],field)
        n = row['sample_n']
        if not 4 <= n <= 1000 or not 2 <= row['up_n'] <= n-2:
            raise ValueError('sample_n must be 4..1000; each outcome needs at least two observations')
        if min(row['correct_year_n'],row['wrong_year_n']) < 2 or row['correct_year_n']+row['wrong_year_n'] > n:
            raise ValueError('year groups must each contain >=2 and sum to <=sample_n')
        if any(row[f] < 0 for f in ('correct_ba_pct','wrong_ba_pct','overall_ba_pct')):
            raise ValueError('accuracy cannot be negative')
        if abs(row['correct_ba_pct']-row['wrong_ba_pct']-row['year_gap_pp']) > .150000001:
            raise ValueError('reported year gap is inconsistent with rounded group accuracies')
        for estimate,left,right in [('year_gap_pp','year_ci_low','year_ci_high'),
                                    ('following_pp','follow_ci_low','follow_ci_high')]:
            if not row[left] <= row[estimate] <= row[right]:
                raise ValueError('interval must contain estimate')
        bounds = denominator_bounds(row)
        if not bounds['overall_rounded_feasible']:
            raise ValueError('overall accuracy incompatible with subgroup counts and rounded accuracies')
        row['_bounds'] = bounds
        rows.append(row)
    if not rows:
        raise ValueError('CSV must contain at least one row')
    return rows,hashlib.sha256(canonical.encode()).hexdigest()


def paper_result(row,digest):
    valid = row['correct_year_n']+row['wrong_year_n']
    return {
        'preset':row['preset'], 'data_status':('paper_rounded_aggregate_transcription'
                    if digest==PAPER_SHA256 else 'user_data_not_paper_reproduction'),
        'source':row['source'], 'sha256':digest, 'model':row['model'], 'mask':row['mask'],
        'sample_n':row['sample_n'], 'correct_year_n':row['correct_year_n'],
        'wrong_year_n':row['wrong_year_n'], 'undated_year_n':row['sample_n']-valid,
        'correct_ba_pct':row['correct_ba_pct'], 'wrong_ba_pct':row['wrong_ba_pct'],
        'year_gap_pp':row['year_gap_pp'],
        'year_gap_ci95_pp':[row['year_ci_low'],row['year_ci_high']],
        'overall_ba_pct':row['overall_ba_pct'],
        'naive_count_weighted_ba_pct':(row['correct_ba_pct']*row['correct_year_n']+
                                      row['wrong_ba_pct']*row['wrong_year_n'])/valid,
        'feasible_overall_ba_pct':row['_bounds']['interval'],
        'bound_witnesses':{'low':row['_bounds']['low_witness'],'high':row['_bounds']['high_witness']},
        'feasible_class_allocations':row['_bounds']['allocations'],
        'following_pp':row['following_pp'],
        'following_ci95_pp':[row['follow_ci_low'],row['follow_ci_high']],
        'date_change_rate_pct':None,
        'interval_status':('paper_reported_month_cluster_not_recomputed'
                           if digest==PAPER_SHA256 else 'user_supplied_interval_method_unverified'),
        'bound_status':'sharp_under_inclusive_0.05pp_rounding_given_counts_only',
        'causal_leakage_identified':False,
    }


def balanced_accuracy(events, prediction, target):
    rates = []
    for outcome in (-1,1):
        group = [e for e in events if e[target]==outcome]
        if not group:
            raise ValueError('Both target outcomes are required for balanced accuracy')
        rates.append(sum(e[prediction]==e[target] for e in group)/len(group))
    return 50*sum(rates)


def content_control():
    # Content quality causes both dating success and forecast skill. The forecaster
    # never reads the date. This is a specified data-generating counterexample.
    events = []
    for correct,hits in [(True,16),(False,10)]:
        for content_signal in (-1,1):
            for i in range(20):
                # Fix the forecast from content before assigning any outcomes.
                prediction = content_signal
                truth = content_signal if i<hits else -content_signal
                events.append({'correct':correct,'truth':truth,'shifted_truth':-truth,
                               'undated':prediction,'dated':prediction})
    cb = balanced_accuracy([e for e in events if e['correct']],'undated','truth')
    wb = balanced_accuracy([e for e in events if not e['correct']],'undated','truth')
    overall = balanced_accuracy(events,'undated','truth')
    changed = sum(e['dated'] != e['undated'] for e in events)
    following = balanced_accuracy(events,'dated','shifted_truth')-balanced_accuracy(events,'undated','shifted_truth')
    return {'preset':'content-control','data_status':'constructed_counterexample_not_paper',
        'source':None,'sample_n':80,'correct_year_n':40,'wrong_year_n':40,'undated_year_n':0,
        'correct_ba_pct':cb,'wrong_ba_pct':wb,'year_gap_pp':cb-wb,'year_gap_ci95_pp':None,
        'overall_ba_pct':overall,'naive_count_weighted_ba_pct':overall,
        'feasible_overall_ba_pct':[overall,overall], 'following_pp':following,
        'following_ci95_pp':None,
        'date_change_rate_pct':100*changed/len(events),
        'interval_status':'not_inferred_for_constructed_data',
        'bound_status':'observed_constructed_event_counts',
        'causal_leakage_identified':False,
        'paired_counts':{'unchanged':len(events)-changed,'changed':changed},
        'control_mechanism':'content_quality_common_cause; forecast_ignores_dates'}


def main():
    parser = argparse.ArgumentParser(description='日期辨識與洩漏：表格分母審計及無洩漏配對反例')
    parser.add_argument('--preset',default='opus-primary',help='opus-primary / opus-strong / gpt-strong / content-control; custom CSV row id')
    parser.add_argument('--csv',type=Path,help='同欄位自訂彙總 CSV；改動內容不標為論文重現')
    parser.add_argument('--json',action='store_true')
    args = parser.parse_args()
    try:
        if args.preset == 'content-control':
            if args.csv:
                raise ValueError('--csv cannot be combined with constructed content-control')
            result = content_control()
        else:
            rows,digest = load_rows(args.csv or DEFAULT_CSV)
            if args.csv is None and digest != PAPER_SHA256:
                raise ValueError('Bundled paper CSV changed; pass --csv explicitly to label it user data')
            matches = [r for r in rows if r['preset']==args.preset]
            if not matches:
                raise ValueError('Unknown preset: '+args.preset)
            result = paper_result(matches[0],digest)
    except (ValueError,OSError,UnicodeError,csv.Error) as exc:
        parser.error(str(exc))
    if args.json:
        print(json.dumps(result,ensure_ascii=True,indent=2,allow_nan=False))
    else:
        print(f"資料：{result['data_status']}")
        print(f"年份組差距：{result['year_gap_pp']:.1f} pp；日期 following：{result['following_pp']:.1f} pp")
        print(f"整體 BA 可行範圍：{result['feasible_overall_ba_pct']}")
        print('年份組差距本身不能識別洩漏；論文區間僅轉錄，未重算。')


if __name__ == '__main__':
    main()
