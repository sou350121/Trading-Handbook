import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from _line_revision import apply_line_revision, repair_request
import distill_pass_b as w

class LineEdits(unittest.TestCase):
    def test_repeated_text_has_distinct_addresses(self):
        self.assertEqual(apply_line_revision('same\nsame\n', '{"replacements":[{"line":2,"new":"fixed"}]}'), 'same\nfixed\n')
    def test_crlf_and_final_line_are_preserved(self):
        self.assertEqual(apply_line_revision('a\r\nb', '{"replacements":[{"line":1,"new":"fixed"}]}'), 'fixed\r\nb')
    def test_numbering_matches_exact_input(self):
        self.assertEqual(json.loads(repair_request('a\n\nb'))['numbered_lines'], [{'line':1,'text':'a'},{'line':2,'text':''},{'line':3,'text':'b'}])
    def test_existing_markdown_revision_is_unchanged(self):
        self.assertEqual(apply_line_revision('old', '# Full revised page'), '# Full revised page')
    def test_invalid_addresses_and_shapes_are_rejected(self):
        for edits in [[{'line':True,'new':'x'}],[{'line':0,'new':'x'}],[{'line':3,'new':'x'}],[{'line':1,'new':'x'},{'line':1,'new':'y'}],[{'line':1,'new':2}],[{'old':'a','new':'x'}],[]]:
            with self.subTest(edits=edits), self.assertRaises(ValueError):
                apply_line_revision('a\nb', json.dumps({'replacements':edits}))
    def test_duplicate_json_keys_are_rejected(self):
        with self.assertRaises(ValueError):apply_line_revision('a','{"replacements":[{"line":1,"line":2,"new":"x"}]}')
    def test_oversize_or_empty_drafts_are_rejected(self):
        for value in ['', 'x'*200001]:
            with self.assertRaises(ValueError):apply_line_revision('a',json.dumps({'replacements':[{'line':1,'new':value}]}))

class Pipeline(unittest.TestCase):
    def test_fact_rejection_is_repaired_and_independently_reviewed_again(self):
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder);d={'msgid':'test_1','pos':1,'zone':'methods','title':'Test'}
            meta=root/'metadata.json';raw=root/'test_1_1.json'
            meta.write_text(json.dumps(d));raw.write_text(json.dumps({'body':'public source '*40}))
            calls=[];reviews=[]
            def ask(prompt,**options):
                calls.append(options.get('model'))
                if len(calls)==1:return '# Test\n\nBad claim\n'
                numbered=json.loads(prompt.rsplit('\n',1)[-1])['numbered_lines']
                line=next(x['line'] for x in numbered if x['text']=='Bad claim')
                return json.dumps({'replacements':[{'line':line,'new':'Corrected claim'}]})
            def review(md,*args,**options):
                reviews.append(md)
                return {'passed':len(reviews)>1,'issues':['wrong condition'] if len(reviews)==1 else []}
            with patch.dict(w.os.environ,{'TRADING_DEEPSEEK_REPAIR_MODEL':'deepseek-v4-pro'}),patch.object(w,'ROOT',root),patch.object(w,'RAW',root),patch.object(w,'ask',ask),patch.object(w,'build',lambda *a:'complete source'),patch.object(w,'slugify',lambda d:'test'),patch.object(w,'validate_page'),patch.object(w,'review_page',review),patch.object(w,'save_review'):
                w.do_one(d,(meta,meta.read_bytes()),raw)
            out=root/'foundations/methods/test.md'
            self.assertTrue(out.exists());self.assertIn('Corrected claim',out.read_text())
            self.assertEqual(calls,[None,'deepseek-v4-pro']);self.assertEqual(len(reviews),2)
    def test_invalid_revision_never_creates_a_page(self):
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder);d={'msgid':'test_1','pos':1,'zone':'methods','title':'Test'}
            meta=root/'metadata.json';raw=root/'test_1_1.json';meta.write_text(json.dumps(d));raw.write_text(json.dumps({'body':'public source '*40}))
            with patch.dict(w.os.environ,{'TRADING_DEEPSEEK_REPAIR_MODEL':'deepseek-v4-pro'}),patch.object(w,'ROOT',root),patch.object(w,'RAW',root),patch.object(w,'ask',side_effect=['# Test\nBad claim','{"replacements":[{"line":999,"new":"x"}]}']),patch.object(w,'build',lambda *a:'complete source'),patch.object(w,'slugify',lambda d:'test'),patch.object(w,'validate_page'),patch.object(w,'review_page',return_value={'passed':False,'issues':['wrong condition']}),patch.object(w,'save_review'):
                w.do_one(d,(meta,meta.read_bytes()),raw)
            self.assertFalse((root/'foundations/methods/test.md').exists())

if __name__=='__main__':unittest.main()
