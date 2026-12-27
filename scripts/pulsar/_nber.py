"""NBER's public official metadata supplies dates absent from its RSS.

Only the documented w-series is collected. Both official TSV tables must agree,
and every current RSS identity/title must occur in the full metadata snapshot.
No retrieval timestamp, DOI registration date or paper-number estimate is used.
"""
import datetime as dt
import hashlib
import html
import json
import re
import time
import urllib.error
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from zoneinfo import ZoneInfo

BASE = 'https://data.nber.org/nber_paper_chapter_metadata/tsv/'
REF = BASE + 'ref.tsv'
DATES = BASE + 'date.tsv'
RSS = 'https://back.nber.org/rss/new.xml'
DOCS = 'https://www.nber.org/research/data/nber-working-papers-and-chapters-metadata'
ID = re.compile(r'w\d{4,5}')


def release_today():
    return dt.datetime.now(ZoneInfo('America/New_York')).date()


class ReleaseUnverified(ValueError):
    """Keep only observed dates, without attributing a cause to a release gap."""
    def __init__(self, reason, dates):
        super().__init__(reason)
        self.dates = dates


class SourceFailure(ValueError):
    """Keep a current, safe failure receipt without replacing last-good metadata."""
    def __init__(self, error, source_url=None, phase='download'):
        unavailable = isinstance(error, (OSError, TimeoutError))
        if isinstance(error, urllib.error.HTTPError):
            unavailable = error.code in (408, 429, 500, 502, 503, 504)
        status = 'unavailable' if unavailable else 'verification_failed'
        super().__init__('nber_' + status)
        reason = str(error) if isinstance(error, ValueError) else ''
        if not re.fullmatch(r'nber_[a-z_]+', reason):
            reason = 'transport_error' if unavailable else 'source_verification_error'
        self.receipt = {
            'status': status, 'checked_at': dt.datetime.now(dt.timezone.utc).isoformat(),
            'phase': phase, 'source_url': source_url,
            'error_type': type(error).__name__, 'reason': reason,
            'http_status': error.code if isinstance(error, urllib.error.HTTPError) else None,
            'scope': 'official w-series metadata, not full text',
        }
        if isinstance(error, ReleaseUnverified):
            self.receipt.update(error.dates)


def get(url, limit):
    request = urllib.request.Request(url, headers={'User-Agent': 'Trading-Handbook source verifier'})
    deadline = time.monotonic() + 45
    for attempt in range(2):
        try:
            with urllib.request.urlopen(request, timeout=min(22, deadline - time.monotonic())) as response:
                if response.geturl() != url:
                    raise ValueError('nber_unexpected_redirect')
                body = response.read(limit + 1)
            break
        except urllib.error.HTTPError as error:
            if attempt or error.code not in (408, 429, 500, 502, 503, 504):
                raise
            if error.code in (429, 503):
                wait = error.headers.get('Retry-After', '') if error.headers else ''
                if wait and (not wait.isascii() or not wait.isdecimal() or len(wait) > 2 or int(wait) > 1):
                    raise
        except (urllib.error.URLError, TimeoutError, ConnectionError):
            if attempt:
                raise
        if deadline - time.monotonic() <= 2:
            raise TimeoutError('nber_retry_deadline')
        time.sleep(1)
    if len(body) > limit:
        raise ValueError('nber_response_too_large')
    return body


def table(body, header):
    # These TSV files contain literal quotes. CSV quote processing can silently
    # merge hundreds of rows into one title; split tabs without interpreting quotes.
    lines = body.decode('utf-8-sig').splitlines()
    if not lines or lines[0].split('\t') != header:
        raise ValueError('nber_header_invalid')
    records = {}
    for line in lines[1:]:
        fields = line.split('\t')
        if not ID.fullmatch(fields[0]):
            continue  # f/c/h/t records are outside the documented active w-series.
        if len(fields) != len(header) or fields[0] in records:
            raise ValueError('nber_record_invalid_or_duplicate')
        records[fields[0]] = dict(zip(header, fields))
    if not records:
        raise ValueError('nber_metadata_empty')
    return records


def normalize(title):
    return re.sub(r'\W+', '', html.unescape(title)).casefold()


def reconcile(ref_body, date_body, rss_body, days, today=None, *, confirm_listing=None):
    today = today or release_today()
    refs = table(ref_body, ['paper', 'author', 'title', 'issue_date', 'doi'])
    dates = table(date_body, ['paper', 'issue_date'])
    if set(refs) != set(dates):
        raise ValueError('nber_metadata_identity_mismatch')
    future_ids = set()
    for paper, row in refs.items():
        if not row['title'].strip() or row['issue_date'] != dates[paper]['issue_date']:
            raise ValueError('nber_title_or_date_mismatch')
        try:
            day = dt.date.fromisoformat(row['issue_date'])
            if day.isoformat() != row['issue_date']:
                raise ValueError()
        except ValueError:
            raise ValueError('nber_publication_date_invalid') from None
        if day > today:
            future_ids.add(paper)
    root = ET.fromstring(rss_body)
    if root.tag != 'rss':
        raise ValueError('nber_rss_invalid')
    entries = root.findall('./channel/item')
    if not entries:
        raise ValueError('nber_rss_empty')
    rss_ids = set()
    for entry in entries:
        link = urllib.parse.urlsplit(entry.findtext('link', ''))
        match = re.fullmatch(r'/papers/(w\d{4,5})', link.path)
        if link.scheme != 'https' or link.hostname != 'www.nber.org' or not match:
            raise ValueError('nber_rss_identity_invalid')
        paper = match[1]
        if paper in rss_ids or paper not in refs:
            raise ValueError('nber_metadata_missing_current_rss_identity')
        if paper in future_ids:
            raise ValueError('nber_publication_date_future')
        rss_ids.add(paper)
        rss_title = entry.findtext('title', '')
        # NBER's RSS appends its author list using this explicit separator.
        if ' -- by ' not in rss_title:
            raise ValueError('nber_rss_author_missing')
        rss_title, rss_authors = rss_title.rsplit(' -- by ', 1)
        if not normalize(rss_authors) or not normalize(refs[paper]['author']):
            raise ValueError('nber_rss_author_missing')
        if normalize(rss_authors) != normalize(refs[paper]['author']):
            raise ValueError('nber_rss_author_mismatch')
        if normalize(rss_title) != normalize(refs[paper]['title']):
            raise ValueError('nber_rss_title_mismatch')
    # The linked official tables supply dates, not the download time or the
    # paper number. RSS may be capped; at least one verified identity must
    # corroborate the latest issued batch. Unreleased catalog rows do not count.
    latest = max(row['issue_date'] for key, row in refs.items() if key not in future_ids)
    verified = max(refs[paper]['issue_date'] for paper in rss_ids)
    # NBER announces weekly on Mondays. Do not assume an exact hour or a
    # holiday calendar. Exclude an unfinished Monday and tolerate one cycle.
    monday = today - dt.timedelta(days=today.weekday() or 7)
    observed = {'calendar_as_of': today.isoformat(), 'last_completed_monday': monday.isoformat(),
                'latest_catalog_issue_date': latest, 'latest_verified_issue_date': verified}
    cutoff = today - dt.timedelta(days=days)
    if verified < latest:
        if confirm_listing is None:
            raise ReleaseUnverified('nber_rss_behind_catalog', observed)
        # A TSV issue date can precede public release. Never use an unlisted
        # row to advance coverage. Require independent, current release evidence.
        observed.update(confirm_listing(refs, rss_ids, cutoff, monday, verified, today))
    if dt.date.fromisoformat(verified) < monday - dt.timedelta(weeks=1):
        raise ReleaseUnverified('nber_release_currency_unverified', observed)
    recent = [row for row in refs.values() if cutoff.isoformat() <= row['issue_date'] <= verified]
    if any(not normalize(row['author']) for row in recent):
        raise ValueError('nber_metadata_author_missing')
    proof = {**observed, 'metadata_source': REF, 'date_source': DATES, 'identity_crosscheck': RSS,
             'documentation': DOCS, 'metadata_sha256': hashlib.sha256(ref_body).hexdigest(),
             'date_sha256': hashlib.sha256(date_body).hexdigest(),
             'rss_sha256': hashlib.sha256(rss_body).hexdigest(),
             'working_papers': len(refs), 'rss_identities_verified': len(rss_ids),
             'future_catalog_entries_excluded': len(future_ids),
             'window_start': cutoff.isoformat(), 'window_end': observed.get('coverage_through', today.isoformat()),
             'recent': len(recent), 'scope': 'official w-series metadata, not full text'}
    return sorted(recent, key=lambda row: (row['issue_date'], row['paper'])), proof


def fetch(feed, days):
    bodies = []
    for url, limit in ((REF, 25_000_000), (DATES, 5_000_000), (RSS, 2_000_000)):
        try:
            bodies.append(get(url, limit))
        except (OSError, ValueError) as error:
            raise SourceFailure(error, url) from None
    try:
        from _nber_listing import confirm_public_release
        rows, proof = reconcile(*bodies, days, confirm_listing=confirm_public_release)
        # Guard against a valid-looking truncated official snapshot.
        if proof['working_papers'] < 10_000:
            raise ValueError('nber_metadata_snapshot_incomplete')
    except (ValueError, OSError, KeyError, TypeError, AttributeError, ET.ParseError) as error:
        raise SourceFailure(error, phase='crosscheck') from None
    items = [{'feed_id': feed['id'], 'feed_name': feed['name'], 'title': row['title'],
              # Preserve the historical RSS URL identity for seen-set compatibility.
              'link': 'https://www.nber.org/papers/' + row['paper'] + '#fromrss',
              'date': row['issue_date'], 'date_source': DATES,
              'metadata_source': REF, 'metadata_sha256': proof['metadata_sha256'],
              'record_sha256': hashlib.sha256(json.dumps(row, sort_keys=True).encode()).hexdigest()}
             for row in rows]
    return items, proof
