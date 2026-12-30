#!/usr/bin/env python3
"""Run the twelve public commands and check the offline figures in evidence.html."""
import argparse
import collections
import json
import math
from pathlib import Path
import subprocess
import sys

HERE = Path(__file__).resolve().parent
PAGE = HERE / 'evidence.html'
START = '<script id="snapshots" type="application/json">'
CASES = {
    'baserate': [
        '--universe nasdaq --horizon 2',
        '--universe nasdaq --horizon 2 --omit-fold 2',
        '--universe nasdaq --horizon 128',
        '--universe sp500 --horizon 128',
    ],
    'dating': ['--preset ' + p for p in
               ('opus-primary', 'opus-strong', 'gpt-strong', 'content-control')],
    'trust': ['--series', '--series --rho 0', '--series --rho 0.95',
              '--series --safe-shock 0.4 --shock-row 700'],
}


def pick(data, *keys):
    return {key: data[key] for key in keys}


def forecast(raw):
    result = raw['paper_audit']
    output = pick(result, 'model_accuracy', 'always_up_accuracy', 'always_down_accuracy', 'excess_accuracy',
                  'n_windows', 'omitted_folds', 'weighting')
    if raw['evidence_kind'] != 'author_fold_summary':
        raise ValueError('Unexpected forecast source')
    output['folds'] = [pick(r, 'fold', 'n_windows', 'excess_accuracy') for r in result['fold_rows']]
    return output


def news(raw):
    return pick(raw, 'data_status', 'sample_n', 'correct_year_n', 'wrong_year_n',
                'undated_year_n', 'correct_ba_pct', 'wrong_ba_pct', 'year_gap_pp',
                'year_gap_ci95_pp', 'following_pp', 'following_ci95_pp',
                'date_change_rate_pct', 'overall_ba_pct')


def account(raw):
    """Monthly maxima retain the worst daily drawdown even in a short crash."""
    series = raw['series']
    if len(series) != raw['observations']:
        raise ValueError('Incomplete account series')
    maximum = collections.defaultdict(float)
    peak = 1.0
    for row in series:
        key = row['date'][:7]
        peak = max(peak, row['protected_wealth'])
        drawdown = (1 - row['protected_wealth'] / peak) * 100
        if not math.isclose(drawdown, row['protected_drawdown_pct'], abs_tol=1e-9):
            raise ValueError('Daily drawdown mismatch')
        maximum[key] = max(maximum[key], drawdown)
    metrics = raw['metrics']
    if not math.isclose(max(maximum.values()), metrics['max_drawdown_pct'], abs_tol=1e-9):
        raise ValueError('Chart omitted the worst drawdown')
    result = pick(metrics, 'max_drawdown_pct', 'worst_relative_shortfall_bps',
                  'worst_relative_date', 'floor_violations', 'safe_max_drawdown_pct')
    result['trough'] = metrics['drawdown_trough_date']
    result['peak'] = metrics['drawdown_peak_date']
    if result['trough'] != max(series, key=lambda r: r['protected_drawdown_pct'])['date']:
        raise ValueError('Wrong drawdown date')
    result['months'] = [[m, round(n, 6)] for m, n in maximum.items()]
    result.update(pick(raw, 'experiment', 'observations', 'start_date', 'end_date'))
    return result


def compute():
    output = {}
    for name, presets in CASES.items():
        render = {'baserate': forecast, 'dating': news, 'trust': account}[name]
        output[name] = []
        for options in presets:
            # These are allowlisted arguments. Nothing in the HTML is executed.
            cmd = [f'benchmarks/{name}.py', *options.split(), '--json']
            data = subprocess.check_output([sys.executable, '-I', '-B', *cmd],
                                           cwd=HERE.parent, timeout=40)
            result = render(json.loads(data))
            output[name].append(dict(command='python ' + ' '.join(cmd), **result))
    # Only round the values passed to the renderer. Keep raw data at native precision.
    return json.loads(json.dumps(output, allow_nan=False), parse_float=lambda s: round(float(s), 10))


def split_page(text):
    if text.count(START) != 1:
        raise ValueError('Expected one and only one offline data block')
    prefix, block = text.split(START)
    data, suffix = block.split('</script>', 1)
    return prefix + START, json.loads(data), '</script>' + suffix


def main(argv=None):
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--html', type=Path, help='write a separate file, never overwrite')
    args = cli.parse_args(argv)
    try:
        prefix, existing, suffix = split_page(PAGE.read_text(encoding='utf-8'))
        current = compute()
        if args.html:
            text = json.dumps(current, ensure_ascii=True, allow_nan=False, separators=(',', ':'))
            with args.html.open('x', encoding='utf-8', newline='\n') as f:
                f.write(prefix + text.replace('<', '\\u003c') + suffix)
        elif current != existing:
            raise ValueError('Figures differ from the 12 CLI results')
    except (ValueError, KeyError, OSError, subprocess.SubprocessError) as exc:
        cli.error(str(exc))
    print(('Created' if args.html else 'Verified'), sum(map(len, current.values())),
          'scenarios from', len(current), 'studies.')


if __name__ == '__main__':
    main()
