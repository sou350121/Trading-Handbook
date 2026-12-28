import unittest
from xml.etree.ElementTree import ParseError
from practitioner_radar import parse_feed_document

URL='https://blog.quantinsti.com/rss/'
SAMPLE=(b'<rss xmlns:content="http://purl.org/rss/1.0/modules/content/"><channel>'
        b'<link>https://blog.quantinsti.com/</link><item><title>Title</title>'
        b'<link>https://blog.quantinsti.com/test/</link><pubDate>Wed, 16 Dec 2026 10:03:32 GMT</pubDate>'
        b'<content:encoded><![CDATA[<p>\x0bTest</p>]]></content:encoded></item></channel></rss>')

class BodyRecovery(unittest.TestCase):
    def parse(self, raw, name='quantinsti', effective=URL, code=200):
        self.receipt={'http_status':code}
        return parse_feed_document(name,URL,effective,raw,self.receipt)

    def test_exact_visible_text_only(self):
        repaired=self.parse(SAMPLE)
        self.assertIn('normalization', self.receipt)
        clean=self.parse(SAMPLE.replace(b'\x0b',b' '))
        self.assertNotIn('normalization',self.receipt)
        self.assertEqual(list(repaired.itertext()),list(clean.itertext()))

    def test_metadata_never_corrected(self):
        for field in (b'Title',b'Wed,',b'https://blog.quantinsti.com/test/'):
            with self.assertRaises(ParseError):
                self.parse(SAMPLE.replace(b'\x0b',b'').replace(field,b'<![CDATA[<p>\x0b]]>'))

    def test_wrong_publisher_or_response(self):
        for kw in (dict(name='other'),dict(effective=URL+'?next=1'),dict(code=503)):
            with self.assertRaises(ParseError):
                self.parse(SAMPLE,**kw)

    def test_reject_other_damage(self):
        for raw in (SAMPLE[:-5],SAMPLE.replace(b'\x0b',b'\x01'),SAMPLE.replace(b'\x0b',b'\x0b\x0b'),
                    SAMPLE.replace(b'quantinsti.com',b'example.org'),SAMPLE.replace(b'content:encoded',b'description'),
                    SAMPLE.replace(b'<p>',b'<a>')):
            with self.assertRaises(ParseError):
                self.parse(raw)
