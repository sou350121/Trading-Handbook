"""Address corrections to the exact unpublished draft; content gates run afterwards."""
import json


def _unique(pairs):
    out = {}
    for key, value in pairs:
        if key in out:
            raise ValueError('revision_duplicate_json_key')
        out[key] = value
    return out


def repair_request(draft, feedback=None):
    payload = dict(feedback or {})
    payload.setdefault('rejected_draft', draft)
    payload['numbered_lines'] = [{'line': i + 1, 'text': line.rstrip('\r\n')}
                                 for i, line in enumerate(draft.splitlines(keepends=True))]
    return json.dumps(payload, ensure_ascii=False)


def apply_line_revision(draft, response):
    # Existing full-Markdown revisions remain subject to the unchanged gates.
    if not response.lstrip().startswith('{'):
        return response
    obj = json.loads(response, object_pairs_hook=_unique)
    patches = obj.get('replacements')
    if set(obj) != {'replacements'} or not isinstance(patches, list) or not 1 <= len(patches) <= 12:
        raise ValueError('revision_invalid_patches')
    lines = draft.splitlines(keepends=True)
    seen = set()
    for patch in patches:
        if not isinstance(patch, dict) or set(patch) != {'line', 'new'}:
            raise ValueError('revision_invalid_patch')
        number, replacement = patch['line'], patch['new']
        if type(number) is not int or number < 1 or number > len(lines) or number in seen or not isinstance(replacement, str):
            raise ValueError('revision_invalid_line')
        seen.add(number)
    for patch in patches:
        i = patch['line'] - 1
        ending = '\r\n' if lines[i].endswith('\r\n') else '\n' if lines[i].endswith('\n') else ''
        lines[i] = patch['new'] + ending
    revised = ''.join(lines)
    if not revised.strip() or len(revised.encode('utf-8')) > 200_000:
        raise ValueError('revision_outside_draft_bounds')
    return revised
