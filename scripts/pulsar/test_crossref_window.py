import unittest
from unittest.mock import patch
import journal_radar as radar


URL = "https://api.crossref.org/journals/0960-1627/works?filter=kept&rows=1000&sort=created"


def response(n, returned=None):
    return {"status": "ok", "message": {"total-results": n, "items": [
        {"DOI": "10.1111/" + str(i)} for i in range(n if returned is None else returned)]}}


class CrossrefWindow(unittest.TestCase):
    def test_small_and_empty(self):
        for n in (0, 1, 100):
            with patch.object(radar, "http_json", return_value=response(n)) as read:
                self.assertEqual(len(radar.crossref_window(URL)), n)
                read.assert_called_once_with(URL.replace("1000", "100"), retries=2)

    def test_refetch_not_merged(self):
        with patch.object(radar, "http_json", side_effect=[response(101, 100), response(103)]) as read:
            self.assertEqual(len(radar.crossref_window(URL)), 103)
            read.assert_called_with(URL)

    def test_transport_fallback(self):
        with patch.object(radar, "http_json", side_effect=[TimeoutError(), response(1)]) as read:
            self.assertEqual(len(radar.crossref_window(URL)), 1)
            read.assert_called_with(URL, retries=1, timeout=50)

    def test_invalid_and_incomplete(self):
        duplicate = response(2)
        duplicate["message"]["items"][1] = {"DOI": "10.1111/0 "}
        for bad in (duplicate, response(2, 1), response(True, 1), {}, response(None, 0)):
            with patch.object(radar, "http_json", return_value=bad):
                with self.assertRaises(ValueError):
                    radar.crossref_window(URL)
        with patch.object(radar, "http_json", side_effect=[response(101, 100), response(101, 100)]):
            with self.assertRaises(ValueError):
                radar.crossref_window(URL)

    def test_overflow_is_not_an_empty_success(self):
        with patch.object(radar, "http_json", return_value=response(1001, 100)), patch.object(radar._health, "fail") as fail:
            self.assertEqual(radar.fetch_journal({"issn": "0960-1627", "name": "sample"}, 9), [])
            fail.assert_called_once_with("sample", "pagination_required")
