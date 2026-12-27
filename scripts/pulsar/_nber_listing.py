"""Fallback for transport outages. Never represent a listing as a TSV/RSS receipt."""
import datetime as dt
import hashlib
import html
from html.parser import HTMLParser
import json
import re
import time
import unicodedata
from collections import defaultdict

import _nber as primary

ROOT = 'https://www.nber.org'
LIST = ROOT + '/api/v1/working_page_listing/contentType/working_paper/_/_/search'
MONTHS = 'January February March April May June July August September October November December'.split()


def require(ok, reason):
    if not ok:
        raise ValueError('nber_listing_' + reason)


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def text(s):
    return ' '.join(unicodedata.normalize('NFC', s).split())


class Meta(HTMLParser):
    def __init__(self):
        super().__init__()
        self.tags = defaultdict(list)

    def handle_starttag(self, tag, attrs):
        if tag == 'meta':
            d = dict(attrs)
            self.tags[d.get('name')].append(d.get('content', ''))


def listing(get, cutoff, *, first_page=False):
    rows = {}
    total = None
    previous = None
    for page in range(1, 11):
        url = LIST + '?page=%d&perPage=100&sortBy=public_date' % page
        data = json.loads(get(url, 4000000))
        if total is None:
            total = data['totalResults']
        require(type(total) is int and total >= 10000 and data['totalResults'] == total
                and len(data['results']) == 100, 'truncated')
        for r in data['results']:
            path = r['url']
            require(r['type'] == 'working_paper' and re.fullmatch(r'/papers/w[0-9]{4,5}', path)
                    and path not in rows and type(r['newthisweek']) is bool, 'identity')
            month, year = r['displaydate'].split()
            first = dt.date(int(year), MONTHS.index(month) + 1, 1)
            require(previous is None or first <= previous, 'order')
            previous = first
            authors = [text(html.unescape(re.sub('<[^>]+>', '', a))) for a in r['authors']]
            title = text(html.unescape(re.sub('<[^>]+>', '', r['title'])))
            require(title and authors and all(authors), 'empty')
            rows[path] = dict(title=title, authors=authors, month=first.isoformat(), new=r['newthisweek'])
        if first_page or previous < cutoff.replace(day=1):
            return total, rows
    raise ValueError('nber_listing_no_boundary')


def verify(path, r, body):
    parser = Meta()
    parser.feed(body.decode('utf-8'))
    parser.close()
    tags = parser.tags
    pid = path[8:]
    require(tags['citation_doi'] == ['10.3386/' + pid]
            and tags['citation_technical_report_number'] == [pid], 'doi')
    require(list(map(text, tags['citation_title'])) == [r['title']], 'title')
    require(list(map(text, tags['citation_author'])) == r['authors'], 'authors')
    dates = tags['citation_publication_date']
    require(len(dates) == 1 and re.fullmatch(r'[0-9]{4}/[0-9]{2}/[0-9]{2}', dates[0]), 'date')
    day = dt.date.fromisoformat(dates[0].replace('/', '-'))
    require(day.replace(day=1).isoformat() == r['month'], 'month')
    return day


def confirm_public_release(refs, rss_ids, cutoff, monday, verified, today):
    # Prove the complete interval against BOTH TSVs (already reconciled).
    # Require a stable first page spanning the issue window, including an
    # older boundary. Never infer publication from paper IDs or a missing row.
    get = primary.get
    total, rows = listing(get, cutoff, first_page=True)
    current = {p[8:] for p, v in rows.items() if v['new']}
    require(current == rss_ids and current, 'rss_disagreement')
    published = {pid for pid, v in refs.items() if cutoff.isoformat() <= v['issue_date'] <= verified}
    shown = {p[8:] for p in rows}
    require(shown <= refs.keys() and published <= shown, 'catalog_gap')
    require(rows[next(reversed(rows))]['month'] <= cutoff.replace(day=1).isoformat()
            and refs[next(reversed(rows))[8:]]['issue_date'] < cutoff.isoformat(), 'no_boundary')
    hashes = {}
    for path, row in rows.items():
        ref = refs[path[8:]]
        require(ref['issue_date'] <= verified, 'release_conflict')
        require(primary.normalize(row['title']) == primary.normalize(ref['title'])
                and primary.normalize(', '.join(row['authors'])) == primary.normalize(ref['author']),
                'metadata_conflict')
        if row['new']:
            body = get(ROOT + path, 2000000)
            day = verify(path, row, body)
            require(day == monday and ref['issue_date'] <= day.isoformat(), 'week_conflict')
            hashes[path] = hashlib.sha256(body).hexdigest()
            time.sleep(.35)
    # Ties at the tail can rotate *older* rows. Both snapshots must
    # contain every in-window catalog identity and the same release set.
    total2, again = listing(get, cutoff, first_page=True)
    require(total == total2 and current == {p[8:] for p, v in again.items() if v['new']}
            and all(again.get('/papers/'+p) == rows['/papers/'+p] for p in published | current)
            and all(p[8:] in refs and refs[p[8:]]['issue_date'] <= verified for p in again)
            and refs[next(reversed(again))[8:]]['issue_date'] < cutoff.isoformat()
            and again[next(reversed(again))]['month'] <= cutoff.replace(day=1).isoformat(), 'drift')
    deferred = {p:r['issue_date'] for p,r in refs.items()
                if verified < r['issue_date'] <= today.isoformat()}
    require(deferred and min(deferred.values()) > monday.isoformat(), 'unresolved_older_rows')
    return dict(route='verified_public_release', listing_source=LIST, listing_sha256=digest(rows),
                listing_total=total, second_listing_sha256=digest(again), page_hashes=hashes, public_release=monday.isoformat(),
                coverage_through=verified, deferred_catalog_rows=deferred)


def collect(feed, days, today, get):
    require(0 <= days <= 90, 'window')
    start = today - dt.timedelta(days=days)
    total, rows = listing(get, start)
    failures, records, hashes, current = {}, {}, {}, set()
    for path, r in sorted(rows.items()):
        if r['month'] < start.replace(day=1).isoformat():
            require(not r['new'], 'stale')
            continue
        if r['new']:
            current.add(path)
        body = get(ROOT + path, 2000000)
        hashes[path] = hashlib.sha256(body).hexdigest()
        try:
            day = verify(path, r, body)
        except ValueError as exc:
            failures[path] = str(exc) if str(exc).startswith('nber_listing_') else 'invalid_metadata'
            continue
        require(day <= today, 'future')
        records[path] = day
    require((total, rows) == listing(get, start), 'drift')
    require(current and records, 'empty_release')
    latest = max(records.values())
    monday = today - dt.timedelta(days=today.weekday() or 7)
    require(latest >= monday - dt.timedelta(days=7), 'stale')
    require(all(rows[k]['new'] == (v == latest) for k, v in records.items()), 'release_conflict')
    proof = dict(route='official_listing', metadata_source=LIST, date_source='citation_publication_date',
                 window_start=start.isoformat(), window_end=today.isoformat(),
                 metadata_sha256=digest(rows), listing_total=total, scanned=len(rows),
                 page_hashes=hashes, failures=failures, new_this_week=len(current),
                 latest_observed=latest.isoformat(), scope='official metadata only, not full text')
    items = []
    for path, day in sorted(records.items(), key=lambda x: (x[1], x[0])):
        if day < start:
            continue
        r = rows[path]
        items.append(dict(feed_id=feed['id'], feed_name=feed['name'], title=r['title'],
                          link=ROOT + path + '#fromrss', date=day.isoformat(), date_source=ROOT + path,
                          metadata_source=LIST, metadata_sha256=proof['metadata_sha256'],
                          record_sha256=digest([path, r['title'], r['authors'], day.isoformat()])))
    proof['recent'] = len(items)
    return items, proof


def fetch(feed, days, save):
    try:
        return primary.fetch(feed, days)
    except primary.SourceFailure as error:
        original = error.receipt
        if original['status'] != 'unavailable' or original['http_status'] == 429:
            raise
    end = time.monotonic() + 720

    def get(url, limit):
        if time.monotonic() >= end:
            raise TimeoutError('listing_deadline')
        time.sleep(.35)
        return primary.get(url, limit)

    try:
        items, proof = collect(feed, days, primary.release_today(), get)
    except (OSError, ValueError, KeyError, TypeError, AttributeError) as exc:
        failure = primary.SourceFailure(exc, LIST, 'official_listing')
        failure.receipt['primary'] = original
        raise failure from None
    proof['primary'] = original
    if proof['failures']:
        save({'status': 'incomplete', 'proof': proof, 'candidates': items})
        failure = primary.SourceFailure(ValueError('nber_listing_incomplete'), LIST, 'official_listing')
        failure.receipt.update(primary=original, gaps=proof['failures'], verified_candidates=len(items))
        raise failure
    proof['latest_verified_issue_date'] = proof['latest_observed']
    return items, proof
